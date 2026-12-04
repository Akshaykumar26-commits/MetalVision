"""Figures for the project documentation (issue #22), drawn from the real results.

Run:  python scripts/make_report_figures.py
Writes docs/figures/pipeline.png and docs/figures/model_comparison.png
"""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "docs" / "figures"


def box(ax, x, y, w, h, text, color):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.02,rounding_size=0.05", fc=color, ec="#333", lw=1))
    ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", fontsize=8.5)


def arrow(ax, x0, y0, x1, y1):
    ax.add_patch(FancyArrowPatch((x0, y0), (x1, y1), arrowstyle="-|>", mutation_scale=12, lw=1.2, color="#333"))


def pipeline() -> None:
    fig, ax = plt.subplots(figsize=(11, 4.2))
    ax.set_xlim(0, 11)
    ax.set_ylim(0, 4.2)
    ax.axis("off")
    blue, green, orange = "#dbe9f6", "#dff0d8", "#fde8cf"

    ax.text(0.1, 3.95, "Defect classification (NEU-DET, 1,800 images)", fontsize=9, weight="bold")
    steps = [
        ("NEU-DET\n6 classes\n300 each", blue),
        ("Checks + EDA\nduplicate removed\nlabel findings", blue),
        ("Seeded split\n70/15/15\nseed 42", blue),
        ("Train 3 models\n(CNN, ResNet18,\nMobileNetV2)\n3 seeds each", green),
        ("Evaluate\nvalidation picks\nthe epoch; test\nused once", green),
        ("ONNX export\nsame output on\n270 test images", orange),
        ("Windows app\n(.exe, offline)", orange),
    ]
    w, gap, y = 1.28, 0.28, 2.55
    for i, (t, c) in enumerate(steps):
        x = 0.1 + i * (w + gap)
        box(ax, x, y - 0.1, w, 1.2, t, c)
        if i:
            arrow(ax, x - gap, y + 0.5, x, y + 0.5)

    ax.text(0.1, 1.95, "Grain-size analysis (ASTM E112)", fontsize=9, weight="bold")
    g_steps = [
        ("Micrograph\n+ scale (um/px)", blue),
        ("CLAHE\n(local contrast)", green),
        ("Otsu threshold\n+ opening", green),
        ("Count boundary\ncrossings on\ntest lines", green),
        ("Mean intercept l,\nthen ASTM G from\nthe E112 formula", orange),
    ]
    for i, (t, c) in enumerate(g_steps):
        x = 0.1 + i * (w + gap + 0.35)
        box(ax, x, 0.45, w + 0.2, 1.0, t, c)
        if i:
            arrow(ax, x - gap - 0.15, 0.95, x, 0.95)
    ax.text(0.1, 0.12, "Both tools run in the same offline desktop app.", fontsize=8.5, style="italic")
    fig.tight_layout()
    fig.savefig(OUT / "pipeline.png", dpi=150)
    plt.close(fig)


def model_comparison() -> None:
    runs: dict[str, list[float]] = {}
    for path in sorted((ROOT / "results").glob("*/metrics.json")):
        m = json.loads(path.read_text(encoding="utf-8"))
        if "test" in m and "model" in m:
            runs.setdefault(m["model"], []).append(m["test"]["accuracy"] * 100)
    order = [("baseline_cnn", "Baseline CNN\n(98k params, scratch)"), ("mobilenet_v2", "MobileNetV2\n(2.2M, pretrained)"), ("resnet18", "ResNet18\n(11.2M, pretrained)")]
    fig, ax = plt.subplots(figsize=(6.4, 3.8))
    for i, (key, label) in enumerate(order):
        vals = np.array(runs[key])
        ax.scatter([i] * len(vals), vals, s=60, color="#4c78a8", zorder=3, label="one seed" if i == 0 else None)
        ax.hlines(vals.mean(), i - 0.25, i + 0.25, color="#e45756", lw=2.5, zorder=4, label="mean of 3 seeds" if i == 0 else None)
        ax.text(i + 0.3, vals.mean(), f"{vals.mean():.1f}%", va="center", fontsize=9)
    ax.set_xticks(range(len(order)), [l for _, l in order], fontsize=8.5)
    ax.set_ylabel("test accuracy (%), 270 images")
    ax.set_ylim(97, 100.4)
    ax.grid(axis="y", alpha=0.3)
    ax.legend(loc="lower right", fontsize=8)
    ax.set_title("Test accuracy per training seed (fixed split)", fontsize=10)
    fig.tight_layout()
    fig.savefig(OUT / "model_comparison.png", dpi=150)
    plt.close(fig)


if __name__ == "__main__":
    OUT.mkdir(parents=True, exist_ok=True)
    pipeline()
    model_comparison()
    print("wrote", [p.name for p in OUT.glob("*.png")])
