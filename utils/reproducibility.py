"""Seed each independent fit before constructing datasets, loaders and models.

This controls RNG streams, not equality of weights across architectures or
bitwise reproducibility across devices/PyTorch versions. Do not reseed epochs.
"""

import random

import numpy as np
import torch


def seed_everything(seed: int = 42) -> None:
    """Seed Python, NumPy and Torch; prefer deterministic cuDNN kernels."""
    random.seed(seed)
    np.random.seed(seed % (2**32))
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True


def seed_worker(worker_id: int) -> None:
    """Seed augmentation RNGs from the unique Torch seed assigned to a worker."""
    worker_seed = torch.initial_seed() % (2**32)
    np.random.seed(worker_seed)
    random.seed(worker_seed)


def dataloader_seed_kwargs(seed: int = 42) -> dict:
    """New loader-local RNG, independent of model initialization/dropout.

    Call separately for each loader; do not share the generator with validation.
    Works with num_workers=0 as well as persistent multiprocessing workers.
    """
    return {
        "generator": torch.Generator().manual_seed(seed),
        "worker_init_fn": seed_worker,
    }
