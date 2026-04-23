from __future__ import annotations

import os
from dataclasses import dataclass
from datetime import timedelta

import torch
import torch.distributed as dist


@dataclass(slots=True)
class DistributedContext:
    enabled: bool
    rank: int = 0
    world_size: int = 1
    local_rank: int = 0

    @property
    def is_main_process(self) -> bool:
        return self.rank == 0


def discover_distributed_context() -> DistributedContext:
    world_size = int(os.environ.get("WORLD_SIZE", "1"))
    if world_size <= 1:
        return DistributedContext(enabled=False)

    rank = int(os.environ["RANK"])
    local_rank = int(os.environ["LOCAL_RANK"])
    return DistributedContext(
        enabled=True,
        rank=rank,
        world_size=world_size,
        local_rank=local_rank,
    )


def _bind_cuda_device(local_rank: int) -> torch.device | None:
    if not torch.cuda.is_available():
        return None
    device = torch.device("cuda", local_rank)
    torch.cuda.set_device(device)
    return device


def init_distributed(
    distributed_ctx: DistributedContext | None = None,
    timeout: timedelta | None = None,
) -> DistributedContext:
    distributed_ctx = distributed_ctx or discover_distributed_context()
    if not distributed_ctx.enabled:
        return distributed_ctx
    device = _bind_cuda_device(distributed_ctx.local_rank)
    if dist.is_available() and dist.is_initialized():
        return distributed_ctx

    backend = "nccl" if device is not None else "gloo"
    init_kwargs = dict(
        backend=backend,
        timeout=timeout or timedelta(hours=3),
    )
    if device is not None:
        init_kwargs["device_id"] = device
    dist.init_process_group(**init_kwargs)
    return distributed_ctx


def cleanup_distributed() -> None:
    if dist.is_available() and dist.is_initialized():
        dist.destroy_process_group()


def ddp_barrier() -> None:
    if dist.is_available() and dist.is_initialized():
        if torch.cuda.is_available() and str(dist.get_backend()) == "nccl":
            dist.barrier(device_ids=[torch.cuda.current_device()])
            return
        dist.barrier()
