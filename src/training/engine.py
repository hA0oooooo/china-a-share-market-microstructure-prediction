from __future__ import annotations

import inspect
import math
import time
from logging import Logger
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.distributed as dist
from torch import nn
from torch.utils.data import DataLoader

from config import ProjectConfig
from training.ema import ModelEMA
from training.losses import compute_multitask_loss, inverse_target_torch
from training.metrics import weighted_r2_from_sums
from utils.distributed import DistributedContext
from utils.io import append_jsonl


class Trainer:
    def __init__(
        self,
        config: ProjectConfig,
        model: nn.Module,
        device: torch.device,
        metrics_path: Path,
        distributed_ctx: DistributedContext | None = None,
        logger: Logger | None = None,
    ) -> None:
        self.config = config
        self.model = model
        self.device = device
        self.metrics_path = metrics_path
        self.distributed_ctx = distributed_ctx or DistributedContext(enabled=False)
        self.logger = logger
        self._amp_enabled = device.type == "cuda"
        self._amp_dtype = self._select_amp_dtype()
        self._common_train_steps = 0
        self.global_step = 0
        self.scaler = torch.amp.GradScaler(
            "cuda",
            enabled=self._amp_enabled and self._amp_dtype == torch.float16,
        )
        self.optimizer = self._build_optimizer()
        self.scheduler = None
        self.ema = ModelEMA(model, decay=config.train.ema_decay)
        self.snapshot_dir: Path | None = None

    def _select_amp_dtype(self) -> torch.dtype:
        if self.device.type != "cuda":
            return torch.float32
        if torch.cuda.is_bf16_supported():
            return torch.bfloat16
        return torch.float16

    def _build_optimizer(self) -> torch.optim.Optimizer:
        kwargs: dict[str, Any] = {
            "lr": self.config.train.learning_rate,
            "weight_decay": self.config.train.weight_decay,
        }
        if self.device.type == "cuda" and "fused" in inspect.signature(torch.optim.AdamW).parameters:
            kwargs["fused"] = True
        return torch.optim.AdamW(self.model.parameters(), **kwargs)

    def _move_batch_to_device(self, batch: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
        non_blocking = self.device.type == "cuda"
        return {key: value.to(self.device, non_blocking=non_blocking) for key, value in batch.items()}

    def _log(self, message: str) -> None:
        if self.logger is not None:
            self.logger.info(message)

    def _ensure_finite_outputs(self, outputs: dict[str, torch.Tensor], context: str) -> None:
        bad = [name for name, tensor in outputs.items() if not torch.isfinite(tensor).all()]
        if bad:
            raise RuntimeError(f"Non-finite model outputs detected during {context}: {bad}")

    def _parameters_are_finite(self) -> bool:
        for parameter in self.model.parameters():
            if parameter.requires_grad and not torch.isfinite(parameter).all():
                return False
        return True

    def attach_scheduler(self, num_training_steps: int) -> None:
        warmup_steps = max(1, int(num_training_steps * self.config.train.warmup_ratio))

        def lr_lambda(step: int) -> float:
            if step < warmup_steps:
                return float(step + 1) / float(warmup_steps)
            progress = (step - warmup_steps) / max(1, num_training_steps - warmup_steps)
            return 0.5 * (1.0 + math.cos(math.pi * progress))

        self.scheduler = torch.optim.lr_scheduler.LambdaLR(self.optimizer, lr_lambda=lr_lambda)

    def _forward_model(self, model: nn.Module, batch: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
        return model(
            batch["raw"],
            batch["gauss"],
            batch["mask"],
            batch["time_valid"],
            batch["exchange_onehot"],
            stock_ids=batch["stockid"],
            time_ids_window=batch["time_ids_window"],
            exchange_ids=batch["exchange_ids"],
        )

    def _eval_metrics_from_outputs(
        self,
        outputs: dict[str, torch.Tensor],
        batch: dict[str, torch.Tensor],
    ) -> torch.Tensor:
        _, loss_parts = compute_multitask_loss(self.config, outputs, batch)
        pred_raw = inverse_target_torch(outputs["pred_A_last"])
        valid = torch.isfinite(batch["target_a"]) & (batch["weight"] > 0)
        metrics = torch.zeros(12, device=self.device, dtype=torch.float64)
        metrics[0] += loss_parts["loss_sum_a_main"].double()
        metrics[1] += loss_parts["weight_sum_a_main"].double()
        metrics[2] += loss_parts["loss_sum_a_aux"].double()
        metrics[3] += loss_parts["weight_sum_a_aux"].double()
        metrics[4] += loss_parts["loss_sum_b"].double()
        metrics[5] += loss_parts["weight_sum_b"].double()
        metrics[10] += loss_parts["loss_sum_c"].double()
        metrics[11] += loss_parts["weight_sum_c"].double()
        if torch.any(valid):
            weight = batch["weight"][valid].double()
            target = batch["target_a"][valid].double()
            err2 = (pred_raw[valid].double() - target).square()
            metrics[6] += weight.sum()
            metrics[7] += (weight * target).sum()
            metrics[8] += (weight * target.square()).sum()
            metrics[9] += (weight * err2).sum()
        return metrics

    @torch.inference_mode()
    def _evaluate_model(self, eval_model: nn.Module, loader: DataLoader) -> dict[str, float]:
        eval_model.eval()
        aggregates = torch.zeros(12, device=self.device, dtype=torch.float64)
        for batch in loader:
            batch = self._move_batch_to_device(batch)
            with torch.amp.autocast(
                device_type="cuda" if self.device.type == "cuda" else "cpu",
                dtype=self._amp_dtype,
                enabled=self._amp_enabled,
            ):
                outputs = self._forward_model(eval_model, batch)
            self._ensure_finite_outputs(outputs, context="evaluation")
            aggregates += self._eval_metrics_from_outputs(outputs, batch)

        if self.distributed_ctx.enabled:
            dist.all_reduce(aggregates, op=dist.ReduceOp.SUM)
        return {
            "val_loss_a": float(aggregates[0].item() / max(aggregates[1].item(), 1e-6)),
            "val_loss_a_aux": float(aggregates[2].item() / max(aggregates[3].item(), 1e-6)),
            "val_loss_b": float(aggregates[4].item() / max(aggregates[5].item(), 1e-6)),
            "val_loss_c": float(aggregates[10].item() / max(aggregates[11].item(), 1e-6)),
            "val_r2_original": weighted_r2_from_sums(
                float(aggregates[6].item()),
                float(aggregates[7].item()),
                float(aggregates[8].item()),
                float(aggregates[9].item()),
            ),
        }

    def _save_checkpoint(self, path: Path, payload: dict[str, Any]) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        torch.save(payload, path)

    def _cleanup_old_snapshots(self) -> None:
        if self.snapshot_dir is None:
            return
        keep = max(1, int(self.config.train.checkpoint_keep_limit))
        snapshots = sorted(self.snapshot_dir.glob("epoch_*_step_*.pt"))
        if len(snapshots) <= keep:
            return
        for path in snapshots[:-keep]:
            path.unlink(missing_ok=True)

    def _snapshot_payload(self, metrics: dict[str, Any]) -> dict[str, Any]:
        return {
            "model": self.ema.ema_model.state_dict(),
            "metrics": metrics,
            "selection_key": "val_r2_original",
        }

    def fit(
        self,
        train_loader: DataLoader,
        valid_loader: DataLoader,
        checkpoint_path: Path,
        walk_forward_loader: DataLoader | None = None,
    ) -> dict[str, Any]:
        self.snapshot_dir = checkpoint_path.parent / "checkpoints"
        self.snapshot_dir.mkdir(parents=True, exist_ok=True)
        self._common_train_steps = len(train_loader)
        if self.distributed_ctx.enabled:
            common_steps = torch.tensor([self._common_train_steps], device=self.device, dtype=torch.int64)
            dist.all_reduce(common_steps, op=dist.ReduceOp.MIN)
            self._common_train_steps = int(common_steps.item())
        num_training_steps = max(1, self._common_train_steps * self.config.train.max_epochs)
        self.attach_scheduler(num_training_steps)

        best_r2 = -float("inf")
        best_metrics: dict[str, Any] = {}
        for epoch in range(self.config.train.max_epochs):
            sampler = getattr(train_loader, "sampler", None)
            if hasattr(sampler, "set_epoch"):
                sampler.set_epoch(epoch)

            train_metrics = self.train_one_epoch(train_loader, epoch)
            if self.device.type == "cuda":
                torch.cuda.empty_cache()
            valid_metrics = self._evaluate_model(self.ema.ema_model, valid_loader)

            selection_key = "val_r2_original"
            selection_r2 = valid_metrics[selection_key]
            improved = selection_r2 > best_r2
            if improved:
                best_r2 = selection_r2
                best_metrics = {"epoch": epoch, **train_metrics, **valid_metrics, "selection_r2": selection_r2}
                if walk_forward_loader is not None and len(walk_forward_loader.dataset) > 0:
                    if self.device.type == "cuda":
                        torch.cuda.empty_cache()
                    wf_metrics = self._evaluate_model(self.ema.ema_model, walk_forward_loader)
                    best_metrics.update({f"wf_{key}": value for key, value in wf_metrics.items()})
                if self.distributed_ctx.is_main_process:
                    payload = self._snapshot_payload(best_metrics)
                    self._save_checkpoint(checkpoint_path, payload)

            epoch_payload = {
                "epoch": epoch,
                **train_metrics,
                **valid_metrics,
                "best_r2_original": float(best_r2),
                "selection_key": selection_key,
            }
            if self.distributed_ctx.is_main_process:
                append_jsonl(self.metrics_path, epoch_payload)
                log_parts = [
                    f"epoch={epoch}",
                    f"train_loss={train_metrics['train_loss']:.6f}",
                    f"train_loss_a_main={train_metrics['train_loss_a_main']:.6f}",
                    f"train_loss_a_aux={train_metrics['train_loss_a_aux']:.6f}",
                    f"train_loss_b={train_metrics['train_loss_b']:.6f}",
                    f"train_loss_c={train_metrics['train_loss_c']:.6f}",
                    f"val_loss_a={valid_metrics['val_loss_a']:.6f}",
                    f"val_loss_a_aux={valid_metrics['val_loss_a_aux']:.6f}",
                    f"val_loss_b={valid_metrics['val_loss_b']:.6f}",
                    f"val_loss_c={valid_metrics['val_loss_c']:.6f}",
                    f"val_r2_original={valid_metrics['val_r2_original']:.6f}",
                ]
                log_parts.append(f"windows_per_sec={train_metrics['windows_per_sec']:.2f}")
                self._log(" ".join(log_parts))
        return best_metrics

    def train_one_epoch(self, loader: DataLoader, epoch: int) -> dict[str, float]:
        self.model.train()
        if self.device.type == "cuda":
            torch.cuda.reset_peak_memory_stats(self.device)

        totals = {
            "loss_sum_total": 0.0,
            "weight_sum_total": 0.0,
            "loss_sum_a_main": 0.0,
            "weight_sum_a_main": 0.0,
            "loss_sum_a_aux": 0.0,
            "weight_sum_a_aux": 0.0,
            "loss_sum_b": 0.0,
            "weight_sum_b": 0.0,
            "loss_sum_c": 0.0,
            "weight_sum_c": 0.0,
        }
        window_sum_total = 0.0
        data_time_total = 0.0
        step_time_total = 0.0
        step_count_total = 0.0
        epoch_start = time.perf_counter()
        previous_step_end = epoch_start

        for step, batch in enumerate(loader):
            if step >= self._common_train_steps:
                break
            data_time = time.perf_counter() - previous_step_end
            batch = self._move_batch_to_device(batch)
            step_start = time.perf_counter()

            with torch.amp.autocast(
                device_type="cuda" if self.device.type == "cuda" else "cpu",
                dtype=self._amp_dtype,
                enabled=self._amp_enabled,
            ):
                outputs = self._forward_model(self.model, batch)
                self._ensure_finite_outputs(outputs, context=f"train epoch={epoch} step={step}")
                loss, loss_parts = compute_multitask_loss(self.config, outputs, batch)

            if not torch.isfinite(loss):
                raise RuntimeError(f"Non-finite loss detected at epoch={epoch}, step={step}: {loss.item()}")

            self.optimizer.zero_grad(set_to_none=True)
            if self.scaler.is_enabled():
                self.scaler.scale(loss).backward()
                self.scaler.unscale_(self.optimizer)
                grad_norm = torch.nn.utils.clip_grad_norm_(self.model.parameters(), self.config.train.gradient_clip_norm)
                if not torch.isfinite(grad_norm):
                    if self.config.train.skip_nonfinite_gradients:
                        self.optimizer.zero_grad(set_to_none=True)
                        if self.logger is not None:
                            self.logger.warning(
                                "skip optimizer step at epoch=%s step=%s: non-finite grad norm %s",
                                epoch,
                                step,
                                float(grad_norm),
                            )
                        previous_step_end = time.perf_counter()
                        continue
                    raise RuntimeError(f"Non-finite grad norm at epoch={epoch} step={step}: {float(grad_norm)}")
                self.scaler.step(self.optimizer)
                self.scaler.update()
            else:
                loss.backward()
                grad_norm = torch.nn.utils.clip_grad_norm_(self.model.parameters(), self.config.train.gradient_clip_norm)
                if not torch.isfinite(grad_norm):
                    if self.config.train.skip_nonfinite_gradients:
                        self.optimizer.zero_grad(set_to_none=True)
                        if self.logger is not None:
                            self.logger.warning(
                                "skip optimizer step at epoch=%s step=%s: non-finite grad norm %s",
                                epoch,
                                step,
                                float(grad_norm),
                            )
                        previous_step_end = time.perf_counter()
                        continue
                    raise RuntimeError(f"Non-finite grad norm at epoch={epoch} step={step}: {float(grad_norm)}")
                self.optimizer.step()
            if not self._parameters_are_finite():
                raise RuntimeError(f"Model parameters became non-finite at epoch={epoch} step={step}")
            if self.scheduler is not None:
                self.scheduler.step()

            self.global_step += 1
            if (
                self.global_step >= self.config.train.ema_update_after_step
                and self.global_step % self.config.train.ema_update_every == 0
            ):
                self.ema.update(self.model)

            should_checkpoint = (
                self.distributed_ctx.is_main_process
                and self.snapshot_dir is not None
                and epoch >= int(self.config.train.checkpoint_start_epoch)
                and self.global_step % int(self.config.train.checkpoint_every_n_steps) == 0
            )
            if should_checkpoint:
                snapshot_metrics = {
                    "epoch": epoch,
                    "step": step + 1,
                    "global_step": self.global_step,
                    "lr": float(self.optimizer.param_groups[0]["lr"]),
                }
                snapshot_path = self.snapshot_dir / f"epoch_{epoch:02d}_step_{step + 1:05d}.pt"
                self._save_checkpoint(snapshot_path, self._snapshot_payload(snapshot_metrics))
                self._cleanup_old_snapshots()

            step_time = time.perf_counter() - step_start
            batch_windows = float(batch["raw"].shape[0])

            for key in totals:
                totals[key] += float(loss_parts[key].detach().cpu())
            window_sum_total += batch_windows
            data_time_total += data_time
            step_time_total += step_time
            step_count_total += 1.0
            previous_step_end = time.perf_counter()

            should_log_step = (
                self.distributed_ctx.is_main_process
                and self.logger is not None
                and (step + 1) <= self._common_train_steps
                and (step + 1) % self.config.train.log_every_n_steps == 0
            )
            if should_log_step:
                global_windows = batch_windows * max(self.distributed_ctx.world_size, 1)
                windows_per_sec = float(global_windows / max(step_time, 1e-6))
                self._log(
                    f"epoch={epoch} step={step + 1}/{self._common_train_steps} "
                    f"loss={float(loss_parts['loss_sum_total'].detach().cpu()) / max(float(loss_parts['weight_sum_total'].detach().cpu()), 1e-6):.6f} "
                    f"windows_per_sec={windows_per_sec:.2f} "
                    f"data_time={data_time:.4f} step_time={step_time:.4f}"
                )

        epoch_seconds = time.perf_counter() - epoch_start
        metrics_tensor = torch.tensor(
            [
                totals["loss_sum_total"],
                totals["weight_sum_total"],
                totals["loss_sum_a_main"],
                totals["weight_sum_a_main"],
                totals["loss_sum_a_aux"],
                totals["weight_sum_a_aux"],
                totals["loss_sum_b"],
                totals["weight_sum_b"],
                totals["loss_sum_c"],
                totals["weight_sum_c"],
                window_sum_total,
                data_time_total,
                step_time_total,
                step_count_total,
                epoch_seconds,
                float(self.optimizer.param_groups[0]["lr"]),
                float(torch.cuda.max_memory_allocated(self.device) / (1024.0 * 1024.0)) if self.device.type == "cuda" else 0.0,
            ],
            device=self.device,
            dtype=torch.float64,
        )
        return {
            "train_loss": float(metrics_tensor[0].item() / max(metrics_tensor[1].item(), 1e-6)),
            "train_loss_a_main": float(metrics_tensor[2].item() / max(metrics_tensor[3].item(), 1e-6)),
            "train_loss_a_aux": float(metrics_tensor[4].item() / max(metrics_tensor[5].item(), 1e-6)),
            "train_loss_b": float(metrics_tensor[6].item() / max(metrics_tensor[7].item(), 1e-6)),
            "train_loss_c": float(metrics_tensor[8].item() / max(metrics_tensor[9].item(), 1e-6)),
            "windows_per_sec": float(metrics_tensor[10].item() / max(metrics_tensor[14].item(), 1e-6)),
            "data_time": float(metrics_tensor[11].item() / max(metrics_tensor[13].item(), 1.0)),
            "step_time": float(metrics_tensor[12].item() / max(metrics_tensor[13].item(), 1.0)),
            "lr": float(metrics_tensor[15].item()),
            "max_gpu_mem_mb": float(metrics_tensor[16].item()),
            "epoch_seconds": float(metrics_tensor[14].item()),
        }

    @torch.no_grad()
    def collect_predictions(self, loader: DataLoader) -> dict[str, np.ndarray]:
        eval_model = self.model.module if hasattr(self.model, "module") else self.model
        eval_model.eval()
        payload: dict[str, list[np.ndarray]] = {
            "row_index": [],
            "stockid": [],
            "dateid": [],
            "timeid": [],
            "prediction": [],
            "target": [],
            "weight": [],
        }
        for batch in loader:
            batch = self._move_batch_to_device(batch)
            with torch.amp.autocast(
                device_type="cuda" if self.device.type == "cuda" else "cpu",
                dtype=self._amp_dtype,
                enabled=self._amp_enabled,
            ):
                outputs = self._forward_model(eval_model, batch)
            pred_raw = inverse_target_torch(outputs["pred_A_last"]).float().detach().cpu().numpy().reshape(-1)
            payload["row_index"].append(batch["row_index"].detach().cpu().numpy().reshape(-1))
            payload["stockid"].append(batch["stockid"].detach().cpu().numpy().reshape(-1))
            payload["dateid"].append(batch["dateid"].detach().cpu().numpy().reshape(-1))
            payload["timeid"].append(batch["timeid"].detach().cpu().numpy().reshape(-1))
            payload["prediction"].append(pred_raw)
            payload["target"].append(batch["target_a"].float().detach().cpu().numpy().reshape(-1))
            payload["weight"].append(batch["weight"].float().detach().cpu().numpy().reshape(-1))

        return {
            key: np.concatenate(value, axis=0) if value else np.empty((0,), dtype=np.float32)
            for key, value in payload.items()
        }
