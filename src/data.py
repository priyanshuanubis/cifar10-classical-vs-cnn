"""CIFAR-10 dataset loading and stratified splitting utilities."""

import numpy as np
from sklearn.model_selection import train_test_split
from torchvision import datasets

from src.config import DATA_DIR, SEED


def load_cifar10_numpy(val_size: int = 5000):
    """Load CIFAR-10 as uint8 (N, 32, 32, 3) arrays with a stratified validation split."""
    train_ds = datasets.CIFAR10(root=DATA_DIR, train=True, download=True)
    test_ds = datasets.CIFAR10(root=DATA_DIR, train=False, download=True)

    X_full = np.asarray(train_ds.data, dtype=np.uint8)
    y_full = np.asarray(train_ds.targets, dtype=np.int64)
    X_test = np.asarray(test_ds.data, dtype=np.uint8)
    y_test = np.asarray(test_ds.targets, dtype=np.int64)

    X_train, X_val, y_train, y_val = train_test_split(
        X_full, y_full, test_size=val_size, stratify=y_full, random_state=SEED
    )
    return X_train, y_train, X_val, y_val, X_test, y_test


def stratified_subset(X: np.ndarray, y: np.ndarray, n_samples: int, seed: int = SEED):
    """Return a stratified subset of size n_samples for expensive kernel/ablation runs."""
    if n_samples is None or n_samples <= 0 or n_samples >= len(y):
        return X, y
    X_sub, _, y_sub, _ = train_test_split(
        X, y, train_size=n_samples, stratify=y, random_state=seed
    )
    return X_sub, y_sub
