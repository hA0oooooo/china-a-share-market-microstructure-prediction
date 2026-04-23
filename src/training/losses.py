from __future__ import annotations

import torch

from config import ProjectConfig


def target_transform_torch(target: torch.Tensor) -> torch.Tensor:
    return torch.sign(target) * torch.log1p(torch.abs(target))


def inverse_target_torch(target: torch.Tensor) -> torch.Tensor:
    return torch.sign(target) * torch.expm1(torch.abs(target))


def weighted_huber_components(
    pred: torch.Tensor,
    target: torch.Tensor,
    weight: torch.Tensor,
    delta: float,
) -> tuple[torch.Tensor, torch.Tensor]:
    if not torch.isfinite(pred).all():
        raise RuntimeError("Non-finite predictions reached the loss function.")
    valid = torch.isfinite(target) & (weight > 0)
    if not torch.any(valid):
        zero = pred.new_zeros(())
        return zero, zero

    diff = pred[valid] - target[valid]
    abs_diff = diff.abs()
    quadratic = torch.clamp(abs_diff, max=delta)
    linear = abs_diff - quadratic
    loss = 0.5 * quadratic.square() + delta * linear
    weighted = loss * weight[valid]
    return weighted.sum(), weight[valid].sum()


def compute_multitask_loss(
    config: ProjectConfig,
    outputs: dict[str, torch.Tensor],
    batch: dict[str, torch.Tensor],
) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
    target_a_last = target_transform_torch(batch["target_a"])
    loss_sum_a_main, weight_sum_a_main = weighted_huber_components(
        outputs["pred_A_last"],
        target_a_last,
        batch["weight"],
        delta=config.train.huber_delta,
    )
    loss_sum_b, weight_sum_b = weighted_huber_components(
        outputs["pred_B_last"],
        batch["target_bc"][..., 0],
        batch["weight"],
        delta=config.train.huber_delta,
    )
    loss_sum_c, weight_sum_c = weighted_huber_components(
        outputs["pred_C_last"],
        batch["target_bc"][..., 1],
        batch["weight"],
        delta=config.train.huber_delta,
    )

    aux_k = min(int(config.train.aux_last_k), int(outputs["pred_A_aux"].shape[1]))
    aux_pred = outputs["pred_A_aux"][:, -aux_k:]
    aux_target = target_transform_torch(batch["target_a_window"][:, -aux_k:])
    aux_weight = batch["scored_mask_window"][:, -aux_k:]
    loss_sum_a_aux, weight_sum_a_aux = weighted_huber_components(
        aux_pred,
        aux_target,
        aux_weight,
        delta=config.train.huber_delta,
    )

    total_loss_sum = (
        config.train.label_a_weight * loss_sum_a_main
        + config.train.aux_b_loss_weight * loss_sum_b
        + config.train.aux_c_loss_weight * loss_sum_c
        + config.train.aux_labela_weight * loss_sum_a_aux
    )
    total_weight_sum = (
        config.train.label_a_weight * weight_sum_a_main
        + config.train.aux_b_loss_weight * weight_sum_b
        + config.train.aux_c_loss_weight * weight_sum_c
        + config.train.aux_labela_weight * weight_sum_a_aux
    )
    total_loss = total_loss_sum / total_weight_sum.clamp_min(1.0)
    return total_loss, {
        "loss_sum_total": total_loss_sum,
        "weight_sum_total": total_weight_sum,
        "loss_sum_a_main": loss_sum_a_main,
        "weight_sum_a_main": weight_sum_a_main,
        "loss_sum_a_aux": loss_sum_a_aux,
        "weight_sum_a_aux": weight_sum_a_aux,
        "loss_sum_b": loss_sum_b,
        "weight_sum_b": weight_sum_b,
        "loss_sum_c": loss_sum_c,
        "weight_sum_c": weight_sum_c,
    }
