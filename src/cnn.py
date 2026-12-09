"""Custom ResNet-style CNN for CIFAR-10 with BatchNorm, Dropout, and augmentation."""

import time
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Subset
from torchvision import datasets, transforms

from src.config import CIFAR10_MEAN, CIFAR10_STD, DATA_DIR, SEED


class ResidualBlock(nn.Module):
    """Two-layer 3x3 residual block with BatchNorm and optional spatial Dropout."""

    def __init__(self, in_ch: int, out_ch: int, stride: int = 1, dropout: float = 0.1):
        super().__init__()
        self.conv1 = nn.Conv2d(in_ch, out_ch, kernel_size=3, stride=stride, padding=1, bias=False)
        self.bn1 = nn.BatchNorm2d(out_ch)
        self.conv2 = nn.Conv2d(out_ch, out_ch, kernel_size=3, stride=1, padding=1, bias=False)
        self.bn2 = nn.BatchNorm2d(out_ch)
        self.relu = nn.ReLU(inplace=True)
        self.drop = nn.Dropout2d(dropout) if dropout > 0 else nn.Identity()

        self.shortcut = nn.Identity()
        if stride != 1 or in_ch != out_ch:
            self.shortcut = nn.Sequential(
                nn.Conv2d(in_ch, out_ch, kernel_size=1, stride=stride, bias=False),
                nn.BatchNorm2d(out_ch),
            )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = self.relu(self.bn1(self.conv1(x)))
        out = self.drop(out)
        out = self.bn2(self.conv2(out))
        return self.relu(out + self.shortcut(x))


class CifarResNet(nn.Module):
    """Lightweight 3-stage ResNet-style CNN tailored for 32x32 CIFAR-10 images."""

    def __init__(self, num_classes: int = 10):
        super().__init__()
        self.stem = nn.Sequential(
            nn.Conv2d(3, 64, kernel_size=3, stride=1, padding=1, bias=False),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
        )
        self.stage1 = ResidualBlock(64, 64, stride=1, dropout=0.05)
        self.stage2 = ResidualBlock(64, 128, stride=2, dropout=0.10)
        self.stage3 = ResidualBlock(128, 256, stride=2, dropout=0.15)
        self.pool = nn.AdaptiveAvgPool2d((1, 1))
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Dropout(0.25),
            nn.Linear(256, num_classes),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.stem(x)
        x = self.stage1(x)
        x = self.stage2(x)
        x = self.stage3(x)
        return self.classifier(self.pool(x))


def get_cnn_dataloaders(batch_size: int = 128, val_size: int = 5000):
    """Create train, validation, and test DataLoaders with standard CIFAR-10 augmentation."""
    train_tf = transforms.Compose([
        transforms.RandomCrop(32, padding=4),
        transforms.RandomHorizontalFlip(),
        transforms.ToTensor(),
        transforms.Normalize(CIFAR10_MEAN, CIFAR10_STD),
    ])
    eval_tf = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize(CIFAR10_MEAN, CIFAR10_STD),
    ])

    full_train = datasets.CIFAR10(root=DATA_DIR, train=True, download=True, transform=train_tf)
    full_val = datasets.CIFAR10(root=DATA_DIR, train=True, download=False, transform=eval_tf)
    test_ds = datasets.CIFAR10(root=DATA_DIR, train=False, download=True, transform=eval_tf)

    rng = np.random.default_rng(SEED)
    indices = rng.permutation(len(full_train))
    val_idx, train_idx = indices[:val_size], indices[val_size:]

    train_loader = DataLoader(Subset(full_train, train_idx), batch_size=batch_size, shuffle=True, num_workers=2)
    val_loader = DataLoader(Subset(full_val, val_idx), batch_size=batch_size, shuffle=False, num_workers=2)
    test_loader = DataLoader(test_ds, batch_size=batch_size, shuffle=False, num_workers=2)
    return train_loader, val_loader, test_loader


def train_and_evaluate_cnn(epochs: int = 25, batch_size: int = 128, lr: float = 1e-3):
    """Train CifarResNet, restore best validation checkpoint, and evaluate on test set."""
    torch.manual_seed(SEED)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    train_loader, val_loader, test_loader = get_cnn_dataloaders(batch_size=batch_size)

    model = CifarResNet(num_classes=10).to(device)
    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)

    history = {"train_loss": [], "val_loss": [], "train_acc": [], "val_acc": []}
    best_val_acc, best_state = 0.0, None

    t0 = time.perf_counter()
    for epoch in range(1, epochs + 1):
        model.train()
        tr_loss, tr_correct, tr_total = 0.0, 0, 0
        for xb, yb in train_loader:
            xb, yb = xb.to(device), yb.to(device)
            optimizer.zero_grad()
            logits = model(xb)
            loss = criterion(logits, yb)
            loss.backward()
            optimizer.step()

            tr_loss += loss.item() * len(yb)
            tr_correct += (logits.argmax(1) == yb).sum().item()
            tr_total += len(yb)
        scheduler.step()

        model.eval()
        va_loss, va_correct, va_total = 0.0, 0, 0
        with torch.no_grad():
            for xb, yb in val_loader:
                xb, yb = xb.to(device), yb.to(device)
                logits = model(xb)
                va_loss += criterion(logits, yb).item() * len(yb)
                va_correct += (logits.argmax(1) == yb).sum().item()
                va_total += len(yb)

        tr_acc = tr_correct / tr_total
        va_acc = va_correct / va_total
        history["train_loss"].append(tr_loss / tr_total)
        history["val_loss"].append(va_loss / va_total)
        history["train_acc"].append(tr_acc)
        history["val_acc"].append(va_acc)

        print(f"[CNN] Epoch {epoch:02d}/{epochs} | Train Acc: {tr_acc:.4f} | Val Acc: {va_acc:.4f}")

        if va_acc > best_val_acc:
            best_val_acc = va_acc
            best_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}

    train_time = time.perf_counter() - t0
    model.load_state_dict(best_state)
    model.eval()

    preds, targets = [], []
    t1 = time.perf_counter()
    with torch.no_grad():
        for xb, yb in test_loader:
            preds.append(model(xb.to(device)).argmax(1).cpu().numpy())
            targets.append(yb.numpy())
    infer_time = time.perf_counter() - t1

    return np.concatenate(targets), np.concatenate(preds), train_time, infer_time, history
