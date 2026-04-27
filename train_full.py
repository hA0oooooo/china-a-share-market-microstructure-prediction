from __future__ import annotations

import sys
import time
import argparse
from datetime import timedelta
from pathlib import Path
from typing import Any

import torch
import torch.distributed as dist
from torch import nn
from torch.utils.data import DataLoader, DistributedSampler

PROJECT_ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from config import default_config, full_train_config_to_dict
from datasets.full_dataset import build_full_train_dataset
from models import CrossSectionalResidualTemporalTransformer
from utils.distributed import cleanup_distributed, discover_distributed_context, init_distributed
from utils.io import ensure_dir, write_json
from utils.runlog import setup_logger, tee_stderr
from utils.seed import seed_everything

def _configure_torch_runtime(config) -> None:
    try:
        torch.set_num_threads(max(1, int(config.full_train.torch_num_threads)))
    except RuntimeError:
        pass
    try:
        torch.set_num_interop_threads(max(1, int(config.full_train.torch_num_interop_threads)))
    except RuntimeError:
        pass
    if hasattr(torch, "set_float32_matmul_precision"):
        torch.set_float32_matmul_precision("high")
    if torch.cuda.is_available():
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
        torch.backends.cudnn.benchmark = True


def _count_parameters(model: nn.Module) -> tuple[int, int]:
    total = sum(parameter.numel() for parameter in model.parameters())
    trainable = sum(parameter.numel() for parameter in model.parameters() if parameter.requires_grad)
    return total, trainable


def _unwrap(model: nn.Module) -> nn.Module:
    return model.module if hasattr(model, "module") else model


def _build_optimizer(model: nn.Module, config) -> torch.optim.Optimizer:
    kwargs: dict[str, Any] = {
        "lr": config.full_train.learning_rate,
        "weight_decay": config.full_train.weight_decay,
    }
    if torch.cuda.is_available() and "fused" in torch.optim.AdamW.__init__.__code__.co_varnames:
        kwargs["fused"] = True
    return torch.optim.AdamW(model.parameters(), **kwargs)


def _build_scheduler(optimizer: torch.optim.Optimizer, total_steps: int, learning_rate: float, min_learning_rate: float, warmup_ratio: float):
    warmup_steps = max(1, int(total_steps * warmup_ratio))
    lr_floor = float(min_learning_rate) / float(learning_rate)

    def lr_lambda(step: int) -> float:
        if step < warmup_steps:
            return float(step + 1) / float(warmup_steps)
        progress = (step - warmup_steps) / max(1, total_steps - warmup_steps)
        cosine = 0.5 * (1.0 + torch.cos(torch.tensor(progress * torch.pi)).item())
        return lr_floor + (1.0 - lr_floor) * cosine

    return torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda=lr_lambda)


def _move_batch(batch: dict[str, torch.Tensor], device: torch.device) -> dict[str, torch.Tensor]:
    non_blocking = device.type == "cuda"
    return {key: value.to(device, non_blocking=non_blocking) for key, value in batch.items()}


def _forward(model: nn.Module, batch: dict[str, torch.Tensor]) -> torch.Tensor:
    output = model(
        raw=batch["raw"],
        mask=batch["mask"],
        time_valid=batch["time_valid"],
        stock_ids=batch["stockid"],
        exchange_ids=batch["exchange_ids"],
        time_ids_window=batch["time_ids_window"],
    )
    return output["pred_label_a"]

def _masked_mean(value: torch.Tensor, valid: torch.Tensor, dim: int, keepdim: bool = True) -> torch.Tensor:
    weight = valid.to(dtype=value.dtype)
    return (value * weight).sum(dim=dim, keepdim=keepdim) / weight.sum(dim=dim, keepdim=keepdim).clamp_min(1.0)


def _loss(pred: torch.Tensor, batch: dict[str, torch.Tensor], config) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    pred = pred.float()
    target = batch["target_a"].float()
    weight = batch["weight"].float()
    valid = torch.isfinite(target) & (weight > 0)
    target = torch.nan_to_num(target, nan=0.0, posinf=0.0, neginf=0.0)
    err2 = (pred - target).square()
    loss_sum = err2[valid].sum() if torch.any(valid) else err2.sum() * 0.0
    weight_sum = valid.float().sum().clamp_min(1.0)
    raw_mse = loss_sum / weight_sum

    pred_mean = _masked_mean(pred, valid, dim=1)
    target_mean = _masked_mean(target, valid, dim=1)
    pred_centered = pred - pred_mean
    target_centered = target - target_mean
    cs_err2 = (pred_centered - target_centered).square()
    cs_loss_sum = cs_err2[valid].sum() if torch.any(valid) else cs_err2.sum() * 0.0
    cs_mse = cs_loss_sum / weight_sum

    valid_float = valid.to(dtype=pred.dtype)
    cov = (pred_centered * target_centered * valid_float).sum(dim=1)
    pred_var = (pred_centered.square() * valid_float).sum(dim=1)
    target_var = (target_centered.square() * valid_float).sum(dim=1)
    corr_valid = (valid_float.sum(dim=1) > 1) & (pred_var > 1e-12) & (target_var > 1e-12)
    corr = cov / (pred_var * target_var).clamp_min(1e-24).sqrt()
    corr_loss = (1.0 - corr[corr_valid]).mean() if torch.any(corr_valid) else pred.new_zeros(())

    loss = (
        raw_mse
        + float(config.full_train.cross_sectional_loss_weight) * cs_mse
        + float(config.full_train.correlation_loss_weight) * corr_loss
    )
    return loss, loss_sum.detach(), weight_sum.detach(), cs_loss_sum.detach(), corr_loss.detach()


def _save_checkpoint(path: Path, model: nn.Module, optimizer, scheduler, epoch: int, global_step: int, metrics: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "model": _unwrap(model).state_dict(),
            "optimizer": optimizer.state_dict(),
            "scheduler": scheduler.state_dict() if scheduler is not None else None,
            "epoch": epoch,
            "global_step": global_step,
            "metrics": metrics,
        },
        path,
    )


def _load_init_checkpoint(model: nn.Module, checkpoint_path: Path, logger) -> None:
    checkpoint = torch.load(checkpoint_path, map_location="cpu")
    state = checkpoint.get("model", checkpoint)
    current = model.state_dict()
    matched = {key: value for key, value in state.items() if key in current and current[key].shape == value.shape}
    missing = sorted(set(current) - set(matched))
    skipped = sorted(key for key, value in state.items() if key not in current or current[key].shape != value.shape)
    model.load_state_dict(matched, strict=False)
    logger.info(
        "initialized_from=%s matched=%s missing=%s skipped=%s",
        checkpoint_path,
        len(matched),
        len(missing),
        len(skipped),
    )


def _load_resume_checkpoint(model: nn.Module, checkpoint_path: Path, logger) -> tuple[int, int]:
    checkpoint = torch.load(checkpoint_path, map_location="cpu")
    state = checkpoint.get("model", checkpoint)
    model.load_state_dict(state, strict=True)
    start_epoch = int(checkpoint.get("epoch", -1)) + 1
    global_step = int(checkpoint.get("global_step", 0))
    logger.info("resumed_from=%s start_epoch=%s global_step=%s", checkpoint_path, start_epoch, global_step)
    return start_epoch, global_step


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--experiment-name", type=str, default="")
    parser.add_argument("--seed", type=int, default=-1)
    parser.add_argument("--init-checkpoint", type=str, default="")
    parser.add_argument("--resume-checkpoint", type=str, default="")
    return parser.parse_args()


def main() -> None:
    args = _parse_args()
    config = default_config(PROJECT_ROOT)
    if args.experiment_name.strip():
        config.full_train.experiment_name = args.experiment_name.strip()
    if args.seed >= 0:
        config.full_train.seed = int(args.seed)
    _configure_torch_runtime(config)
    runtime_ctx = init_distributed(
        discover_distributed_context(),
        timeout=timedelta(minutes=config.full_train.distributed_timeout_minutes),
    )
    device = torch.device("cuda", runtime_ctx.local_rank) if torch.cuda.is_available() else torch.device("cpu")

    experiment_dir = ensure_dir(config.paths.experiment_dir / config.full_train.experiment_name / "full_train")
    log_dir = ensure_dir(config.paths.log_dir / "train_full" / config.full_train.experiment_name)
    log_path = log_dir / ("train.log" if runtime_ctx.is_main_process else f"train_rank{runtime_ctx.rank}.log")
    stderr_capture = tee_stderr(log_path)
    logger = setup_logger(f"train_full_rank_{runtime_ctx.rank}", log_path, stdout=runtime_ctx.is_main_process)

    try:
        seed_everything(config.full_train.seed + runtime_ctx.rank)
        if runtime_ctx.is_main_process:
            config_payload = full_train_config_to_dict(config)
            if args.init_checkpoint.strip():
                config_payload["full_train"]["init_checkpoint"] = args.init_checkpoint.strip()
            if args.resume_checkpoint.strip():
                config_payload["full_train"]["resume_checkpoint"] = args.resume_checkpoint.strip()
            write_json(experiment_dir / "config.json", config_payload)

        dataset = build_full_train_dataset(config)
        sampler = (
            DistributedSampler(dataset, num_replicas=runtime_ctx.world_size, rank=runtime_ctx.rank, shuffle=True, seed=config.full_train.seed)
            if runtime_ctx.enabled
            else None
        )
        loader = DataLoader(
            dataset,
            batch_size=config.full_train.per_device_train_batch_size,
            sampler=sampler,
            shuffle=sampler is None,
            num_workers=config.full_train.num_workers,
            pin_memory=True,
            persistent_workers=config.full_train.num_workers > 0,
            prefetch_factor=config.full_train.prefetch_factor if config.full_train.num_workers > 0 else None,
        )

        model = CrossSectionalResidualTemporalTransformer(config.csrt, config.data.num_features).to(device)
        total_params, trainable_params = _count_parameters(model)
        logger.info("start full-data training")
        logger.info("device=%s world_size=%s rank=%s local_rank=%s", device, runtime_ctx.world_size, runtime_ctx.rank, runtime_ctx.local_rank)
        logger.info(
            "dataset_windows train=%s architecture=%s model_params total=%s trainable=%s",
            len(dataset),
            config.csrt.architecture,
            total_params,
            trainable_params,
        )

        start_epoch = 0
        global_step = 0
        init_checkpoint = args.init_checkpoint.strip() or config.full_train.init_checkpoint.strip()
        resume_checkpoint = args.resume_checkpoint.strip() or config.full_train.resume_checkpoint.strip()

        if resume_checkpoint:
            start_epoch, global_step = _load_resume_checkpoint(model, Path(resume_checkpoint), logger)
        elif init_checkpoint:
            _load_init_checkpoint(model, Path(init_checkpoint), logger)

        if runtime_ctx.enabled:
            model = torch.nn.parallel.DistributedDataParallel(
                model,
                device_ids=[runtime_ctx.local_rank] if device.type == "cuda" else None,
                broadcast_buffers=False,
            )

        optimizer = _build_optimizer(model, config)
        if resume_checkpoint:
            run_epochs = max(1, int(config.full_train.resume_extra_epochs))
            run_learning_rate = float(config.full_train.resume_learning_rate)
            run_min_learning_rate = float(config.full_train.resume_min_learning_rate)
            run_warmup_ratio = float(config.full_train.resume_warmup_ratio)
            for group in optimizer.param_groups:
                group["lr"] = run_learning_rate
        else:
            run_epochs = max(1, int(config.full_train.max_epochs))
            run_learning_rate = float(config.full_train.learning_rate)
            run_min_learning_rate = float(config.full_train.min_learning_rate)
            run_warmup_ratio = float(config.full_train.warmup_ratio)

        total_steps = max(1, len(loader) * run_epochs)
        scheduler = _build_scheduler(optimizer, total_steps, run_learning_rate, run_min_learning_rate, run_warmup_ratio)
        amp_enabled = device.type == "cuda"
        amp_dtype = torch.bfloat16 if amp_enabled and torch.cuda.is_bf16_supported() else torch.float16
        scaler = torch.amp.GradScaler("cuda", enabled=amp_enabled and amp_dtype == torch.float16)
        end_epoch = start_epoch + run_epochs

        logger.info(
            "train_plan start_epoch=%s end_epoch=%s run_epochs=%s lr=%.6g min_lr=%.6g warmup_ratio=%.4f resume=%s",
            start_epoch,
            end_epoch - 1,
            run_epochs,
            run_learning_rate,
            run_min_learning_rate,
            run_warmup_ratio,
            bool(resume_checkpoint),
        )

        for epoch in range(start_epoch, end_epoch):
            if sampler is not None:
                sampler.set_epoch(epoch)
            model.train()
            epoch_start = time.perf_counter()
            previous_step_end = epoch_start
            totals = torch.zeros(5, device=device, dtype=torch.float64)
            if device.type == "cuda":
                torch.cuda.reset_peak_memory_stats(device)

            for step, batch in enumerate(loader):
                data_time = time.perf_counter() - previous_step_end
                batch = _move_batch(batch, device)
                step_start = time.perf_counter()
                optimizer.zero_grad(set_to_none=True)
                with torch.amp.autocast(device_type="cuda" if device.type == "cuda" else "cpu", dtype=amp_dtype, enabled=amp_enabled):
                    pred = _forward(model, batch)
                    loss, loss_sum, weight_sum, cs_loss_sum, corr_loss = _loss(pred, batch, config)
                if not torch.isfinite(loss):
                    raise RuntimeError(f"non-finite loss at epoch={epoch} step={step}: {float(loss)}")

                if scaler.is_enabled():
                    scaler.scale(loss).backward()
                    scaler.unscale_(optimizer)
                    torch.nn.utils.clip_grad_norm_(model.parameters(), config.full_train.gradient_clip_norm)
                    scaler.step(optimizer)
                    scaler.update()
                else:
                    loss.backward()
                    torch.nn.utils.clip_grad_norm_(model.parameters(), config.full_train.gradient_clip_norm)
                    optimizer.step()
                scheduler.step()

                global_step += 1

                step_time = time.perf_counter() - step_start
                totals[0] += loss_sum.double()
                totals[1] += weight_sum.double()
                totals[2] += cs_loss_sum.double()
                totals[3] += corr_loss.double()
                totals[4] += float(batch["raw"].shape[0])
                previous_step_end = time.perf_counter()

                if runtime_ctx.is_main_process and (step + 1) % config.full_train.log_every_n_steps == 0:
                    windows = float(batch["raw"].shape[0] * runtime_ctx.world_size)
                    logger.info(
                        "epoch=%s step=%s/%s loss=%.8f windows_per_sec=%.2f data_time=%.4f step_time=%.4f lr=%.6g",
                        epoch,
                        step + 1,
                        len(loader),
                        float(loss.detach().cpu()),
                        windows / max(step_time, 1e-6),
                        data_time,
                        step_time,
                        float(optimizer.param_groups[0]["lr"]),
                    )

            if runtime_ctx.enabled:
                dist.all_reduce(totals, op=dist.ReduceOp.SUM)
            epoch_seconds = time.perf_counter() - epoch_start
            metrics = {
                "epoch": epoch,
                "train_mse": float(totals[0].item() / max(totals[1].item(), 1.0)),
                "train_cs_mse": float(totals[2].item() / max(totals[1].item(), 1.0)),
                "train_corr_loss": float(totals[3].item() / max(len(loader) * runtime_ctx.world_size, 1)),
                "windows": int(totals[4].item()),
                "epoch_seconds": epoch_seconds,
                "lr": float(optimizer.param_groups[0]["lr"]),
                "max_gpu_mem_mb": float(torch.cuda.max_memory_allocated(device) / (1024.0 * 1024.0)) if device.type == "cuda" else 0.0,
            }
            if runtime_ctx.is_main_process:
                logger.info(
                    "epoch=%s train_mse=%.8f train_cs_mse=%.8f train_corr_loss=%.6f windows_per_sec=%.2f max_gpu_mem_mb=%.1f",
                    epoch,
                    metrics["train_mse"],
                    metrics["train_cs_mse"],
                    metrics["train_corr_loss"],
                    metrics["windows"] / max(epoch_seconds, 1e-6),
                    metrics["max_gpu_mem_mb"],
                )
                _save_checkpoint(experiment_dir / f"epoch_{epoch:02d}.pt", model, optimizer, scheduler, epoch, global_step, metrics)
                _save_checkpoint(experiment_dir / "last.pt", model, optimizer, scheduler, epoch, global_step, metrics)
    finally:
        stderr_capture.close()
        cleanup_distributed()


if __name__ == "__main__":
    main()
