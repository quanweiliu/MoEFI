import random
import torch
import numpy as np


def set_random_seed(seed: int, deterministic: bool = True,):
    """
    Set random seeds for Python, NumPy, and PyTorch.
    """
    random.seed(seed)
    np.random.seed(seed)

    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)

    if deterministic:
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False

        torch.use_deterministic_algorithms(
            True,
            warn_only=True,
        )
    else:
        torch.backends.cudnn.deterministic = False
        torch.backends.cudnn.benchmark = True


def seed_worker(worker_id):
    """
    Set NumPy and Python seeds for each DataLoader worker.
    DataLoader 会在启动每个 worker 时自动调用该函数
    worker_id 的作用是由 DataLoader 内部间接体现的，不需要手动参与计算。
    """
    worker_seed = (torch.initial_seed() % 2**32)

    np.random.seed(worker_seed)
    random.seed(worker_seed)