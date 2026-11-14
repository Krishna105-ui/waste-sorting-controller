"""Device set-up shared by every training and evaluation script."""
from __future__ import annotations

import random

import numpy as np
import torch


def seed_everything(seed):
    random.seed(seed)
    np.random.seed(seed % 2**32)
    torch.manual_seed(seed)


def setup_cuda(reserve_mib=200, benchmark=True):
    """Select the GPU and cap this process at the memory that is free right now.

    On Windows the NVIDIA driver moves allocations into shared system RAM when the dedicated
    memory runs out, which makes training 10 to 100 times slower instead of failing. With the cap,
    a configuration that does not fit fails at once with an out-of-memory error (measured during
    the hardware probe, docs/DESIGN.md section 2).
    Returns (device, info).
    """
    if not torch.cuda.is_available():
        return torch.device("cpu"), {"device": "cpu"}
    free, total = torch.cuda.mem_get_info()
    budget = max(256 * 2**20, free - reserve_mib * 2**20)
    torch.cuda.set_per_process_memory_fraction(min(0.97, budget / total))
    torch.backends.cudnn.benchmark = benchmark
    return torch.device("cuda"), {
        "device": torch.cuda.get_device_name(0), "memory_total_mib": total // 2**20,
        "memory_free_at_start_mib": free // 2**20, "memory_budget_mib": budget // 2**20,
        "torch": torch.__version__, "cuda": torch.version.cuda, "cudnn": torch.backends.cudnn.version()}
