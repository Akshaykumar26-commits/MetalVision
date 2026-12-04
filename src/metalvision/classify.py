"""Defect classification on NEU-DET: data, baseline CNN, training and evaluation (issue #6).

Design rules that keep the numbers honest:
  * the split comes from ``split.py`` (fixed seed, duplicates removed),
  * input normalisation uses the TRAIN images only,
  * the model with the best VALIDATION macro-F1 is kept,
  * the TEST set is evaluated exactly once, after training has finished.
"""

from __future__ import annotations

import csv
import json
import time
from pathlib import Path

import cv2
import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader, Dataset

from metalvision import data, split

REPO = Path(__file__).resolve().parents[2]


# ----------------------------------------------------------------------------- data
class NeuDataset(Dataset):
    """Greyscale NEU images held in memory as float tensors of shape (1, H, W)."""

    def __init__(
        self,
        samples: list[tuple[Path, str]],
        mean: float,
        std: float,
        image_size: int = 200,
        augment: bool = False,
        seed: int = 0,
    ):
        self.labels = [data.CLASSES.index(c) for _, c in samples]
        imgs = []
        for path, _ in samples:
            g = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
            if g.shape != (image_size, image_size):
                g = cv2.resize(g, (image_size, image_size), interpolation=cv2.INTER_AREA)
            imgs.append(g)
        self.images = torch.from_numpy(np.stack(imgs)).float().div(255.0).unsqueeze(1)
        self.mean, self.std, self.augment = mean, std, augment
        self.gen = torch.Generator().manual_seed(seed)

    def __len__(self) -> int:
        return len(self.labels)

    def _augment(self, x: torch.Tensor) -> torch.Tensor:
        # Flips keep defect shape; brightness/contrast jitter mimics the lighting variation seen in EDA.
        if torch.rand(1, generator=self.gen) < 0.5:
            x = x.flip(-1)
        if torch.rand(1, generator=self.gen) < 0.5:
            x = x.flip(-2)
        contrast = 0.8 + 0.4 * torch.rand(1, generator=self.gen)
        brightness = (torch.rand(1, generator=self.gen) - 0.5) * 0.2
        return ((x - 0.5) * contrast + 0.5 + brightness).clamp(0, 1)

    def __getitem__(self, i: int):
        x = self.images[i]
        if self.augment:
            x = self._augment(x)
        return (x - self.mean) / self.std, self.labels[i]


def train_mean_std(samples: list[tuple[Path, str]]) -> tuple[float, float]:
    vals = np.concatenate([cv2.imread(str(p), cv2.IMREAD_GRAYSCALE).ravel() for p, _ in samples]) / 255.0
    return float(vals.mean()), float(vals.std())


# ---------------------------------------------------------------------------- model
class BaselineCNN(nn.Module):
    """Small CNN trained from scratch: 4 x (conv3x3-BN-ReLU-maxpool) + global pooling."""

    def __init__(self, num_classes: int = len(data.CLASSES), width: int = 16, dropout: float = 0.3):
        super().__init__()
        chans = [1, width, width * 2, width * 4, width * 8]
        layers: list[nn.Module] = []
        for cin, cout in zip(chans[:-1], chans[1:]):
            layers += [nn.Conv2d(cin, cout, 3, padding=1, bias=False), nn.BatchNorm2d(cout), nn.ReLU(inplace=True), nn.MaxPool2d(2)]
        self.features = nn.Sequential(*layers)
        self.head = nn.Sequential(nn.AdaptiveAvgPool2d(1), nn.Flatten(), nn.Dropout(dropout), nn.Linear(chans[-1], num_classes))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.head(self.features(x))


class GrayToRGB(nn.Module):
    """Wrap an ImageNet model so it accepts our 1-channel input (the channel is repeated 3 times)."""

    def __init__(self, net: nn.Module):
        super().__init__()
        self.net = net

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x.repeat(1, 3, 1, 1))


def build_model(name: str, num_classes: int = len(data.CLASSES), pretrained: bool = True) -> nn.Module:
    """'baseline_cnn' (from scratch), or 'resnet18' / 'mobilenet_v2' (ImageNet weights if pretrained)."""
    if name == "baseline_cnn":
        return BaselineCNN(num_classes)
    from torchvision import models

    if name == "resnet18":
        net = models.resnet18(weights=models.ResNet18_Weights.IMAGENET1K_V1 if pretrained else None)
        net.fc = nn.Linear(net.fc.in_features, num_classes)
        return GrayToRGB(net)
    if name == "mobilenet_v2":
        net = models.mobilenet_v2(weights=models.MobileNet_V2_Weights.IMAGENET1K_V1 if pretrained else None)
        net.classifier[1] = nn.Linear(net.classifier[1].in_features, num_classes)
        return GrayToRGB(net)
    raise ValueError(f"unknown model: {name!r}")


def count_parameters(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


# ------------------------------------------------------------------------- metrics
def compute_metrics(y_true: list[int], y_pred: list[int]) -> dict:
    from sklearn.metrics import accuracy_score, confusion_matrix, precision_recall_fscore_support

    labels = list(range(len(data.CLASSES)))
    p, r, f, _ = precision_recall_fscore_support(y_true, y_pred, labels=labels, zero_division=0)
    return {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "macro_precision": float(p.mean()),
        "macro_recall": float(r.mean()),
        "macro_f1": float(f.mean()),
        "per_class": {c: {"precision": float(p[i]), "recall": float(r[i]), "f1": float(f[i])} for i, c in enumerate(data.CLASSES)},
        "confusion_matrix": confusion_matrix(y_true, y_pred, labels=labels).tolist(),
    }


@torch.no_grad()
def predict(model: nn.Module, loader: DataLoader, device: str) -> tuple[list[int], list[int], float]:
    model.eval()
    ys, ps, loss_sum, n = [], [], 0.0, 0
    crit = nn.CrossEntropyLoss(reduction="sum")
    for x, y in loader:
        x, y = x.to(device), y.to(device)
        out = model(x)
        loss_sum += crit(out, y).item()
        n += len(y)
        ys += y.tolist()
        ps += out.argmax(1).tolist()
    return ys, ps, loss_sum / max(n, 1)


# ------------------------------------------------------------------------- training
def set_seed(seed: int) -> None:
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.use_deterministic_algorithms(False)


def run_experiment(cfg: dict) -> dict:
    """Train according to a config dict, evaluate once on test, save everything under results/<name>/."""
    name = cfg["name"]
    seed = int(cfg.get("seed", 42))
    device = cfg.get("device") or ("cuda" if torch.cuda.is_available() else "cpu")
    set_seed(seed)

    sp = split.load_split(REPO / cfg.get("split_file", f"splits/neu_seed{seed}.json"))
    train_s, val_s, test_s = (split.split_paths(sp, k) for k in ("train", "val", "test"))
    mean, std = train_mean_std(train_s)
    size = int(cfg.get("image_size", 200))
    ds_train = NeuDataset(train_s, mean, std, size, augment=bool(cfg.get("augment", False)), seed=seed)
    ds_val = NeuDataset(val_s, mean, std, size)
    ds_test = NeuDataset(test_s, mean, std, size)
    bs = int(cfg.get("batch_size", 32))
    g = torch.Generator().manual_seed(seed)
    dl_train = DataLoader(ds_train, batch_size=bs, shuffle=True, generator=g)
    dl_val = DataLoader(ds_val, batch_size=bs)
    dl_test = DataLoader(ds_test, batch_size=bs)

    model = build_model(cfg["model"], pretrained=bool(cfg.get("pretrained", True))).to(device)
    opt = torch.optim.Adam(model.parameters(), lr=float(cfg.get("lr", 1e-3)), weight_decay=float(cfg.get("weight_decay", 0.0)))
    crit = nn.CrossEntropyLoss()
    epochs = int(cfg.get("epochs", 25))
    patience = int(cfg.get("patience", 8))

    out_dir = REPO / "results" / name
    out_dir.mkdir(parents=True, exist_ok=True)
    ckpt = REPO / "runs" / f"{name}.pt"
    ckpt.parent.mkdir(exist_ok=True)

    history, best_f1, best_epoch, t0 = [], -1.0, 0, time.time()
    for epoch in range(1, epochs + 1):
        model.train()
        tl, tn, correct = 0.0, 0, 0
        for x, y in dl_train:
            x, y = x.to(device), y.to(device)
            opt.zero_grad()
            out = model(x)
            loss = crit(out, y)
            loss.backward()
            opt.step()
            tl += loss.item() * len(y)
            tn += len(y)
            correct += (out.argmax(1) == y).sum().item()
        yv, pv, vloss = predict(model, dl_val, device)
        vm = compute_metrics(yv, pv)
        row = {"epoch": epoch, "train_loss": tl / tn, "train_acc": correct / tn, "val_loss": vloss, "val_acc": vm["accuracy"], "val_macro_f1": vm["macro_f1"]}
        history.append(row)
        print({k: (round(v, 4) if isinstance(v, float) else v) for k, v in row.items()}, flush=True)
        if vm["macro_f1"] > best_f1:
            best_f1, best_epoch = vm["macro_f1"], epoch
            torch.save(model.state_dict(), ckpt)
        elif epoch - best_epoch >= patience:
            print(f"early stop at epoch {epoch} (best epoch {best_epoch})")
            break

    # Final, single evaluation on the held-out test set with the best-validation weights.
    model.load_state_dict(torch.load(ckpt, map_location=device))
    yt, pt, tloss = predict(model, dl_test, device)
    test = compute_metrics(yt, pt)
    result = {
        "name": name,
        "model": cfg["model"],
        "seed": seed,
        "device": device,
        "augment": bool(cfg.get("augment", False)),
        "parameters": count_parameters(model),
        "n_train": len(ds_train),
        "n_val": len(ds_val),
        "n_test": len(ds_test),
        "best_epoch": best_epoch,
        "epochs_run": len(history),
        "best_val_macro_f1": best_f1,
        "final_train_acc": history[best_epoch - 1]["train_acc"],
        "final_val_acc": history[best_epoch - 1]["val_acc"],
        "train_minus_val_acc_at_best": history[best_epoch - 1]["train_acc"] - history[best_epoch - 1]["val_acc"],
        "test": test,
        "test_loss": tloss,
        "seconds": round(time.time() - t0, 1),
    }
    (out_dir / "metrics.json").write_text(json.dumps(result, indent=2))
    with open(out_dir / "history.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(history[0]))
        w.writeheader()
        w.writerows(history)
    save_figures(history, test["confusion_matrix"], out_dir)
    return result


def save_figures(history: list[dict], cm: list[list[int]], out_dir: Path) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    ep = [h["epoch"] for h in history]
    fig, ax = plt.subplots(1, 2, figsize=(9, 3.4))
    ax[0].plot(ep, [h["train_loss"] for h in history], label="train")
    ax[0].plot(ep, [h["val_loss"] for h in history], label="validation")
    ax[0].set_title("Loss")
    ax[0].set_xlabel("epoch")
    ax[0].legend()
    ax[1].plot(ep, [h["train_acc"] for h in history], label="train")
    ax[1].plot(ep, [h["val_acc"] for h in history], label="validation")
    ax[1].set_title("Accuracy")
    ax[1].set_xlabel("epoch")
    ax[1].legend()
    fig.tight_layout()
    fig.savefig(out_dir / "curves.png", dpi=120)
    plt.close(fig)

    arr = np.array(cm)
    fig, ax = plt.subplots(figsize=(5.2, 4.6))
    ax.imshow(arr, cmap="Blues")
    ax.set_xticks(range(len(data.CLASSES)), data.CLASSES, rotation=40, ha="right", fontsize=7)
    ax.set_yticks(range(len(data.CLASSES)), data.CLASSES, fontsize=7)
    ax.set_xlabel("predicted")
    ax.set_ylabel("true")
    ax.set_title("Test confusion matrix")
    for i in range(arr.shape[0]):
        for j in range(arr.shape[1]):
            ax.text(j, i, int(arr[i, j]), ha="center", va="center", color="white" if arr[i, j] > arr.max() / 2 else "black", fontsize=8)
    fig.tight_layout()
    fig.savefig(out_dir / "confusion_matrix.png", dpi=120)
    plt.close(fig)
