"""Summarise classifier runs across seeds (issue #7).

Reads results/<run>/metrics.json, groups runs by model + augmentation setting, and
writes results/classifier_comparison.csv and results/classifier_comparison.md.

Run:  python scripts/aggregate_results.py
"""

from __future__ import annotations

import csv
import json
import statistics as st
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results"


def load_runs() -> list[dict]:
    runs = []
    for path in sorted(RESULTS.glob("*/metrics.json")):
        m = json.loads(path.read_text(encoding="utf-8"))
        if "test" in m and "model" in m:
            runs.append(m)
    return runs


def summarise(runs: list[dict]) -> list[dict]:
    groups: dict[tuple[str, bool], list[dict]] = defaultdict(list)
    for r in runs:
        groups[(r["model"], bool(r.get("augment", False)))].append(r)
    rows = []
    for (model, aug), rs in sorted(groups.items()):
        acc = [r["test"]["accuracy"] * 100 for r in rs]
        f1 = [r["test"]["macro_f1"] for r in rs]
        n_test = rs[0]["n_test"]
        rows.append(
            {
                "model": model,
                "augment": aug,
                "seeds": len(rs),
                "parameters": rs[0]["parameters"],
                "test_acc_mean": round(st.mean(acc), 2),
                "test_acc_std": round(st.stdev(acc), 2) if len(acc) > 1 else 0.0,
                "test_acc_min": round(min(acc), 2),
                "test_acc_max": round(max(acc), 2),
                "macro_f1_mean": round(st.mean(f1), 4),
                "macro_f1_std": round(st.stdev(f1), 4) if len(f1) > 1 else 0.0,
                "test_errors_per_seed": [round((1 - r["test"]["accuracy"]) * n_test) for r in rs],
                "seconds_mean": round(st.mean(r["seconds"] for r in rs)),
            }
        )
    return rows


def main() -> None:
    rows = summarise(load_runs())
    with open(RESULTS / "classifier_comparison.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    lines = [
        "| model | augment | seeds | params | test acc % (mean ± std) | range | macro-F1 (mean ± std) | test errors per seed | CPU s/run |",
        "|---|---|---|---|---|---|---|---|---|",
    ]
    for r in rows:
        lines.append(
            f"| {r['model']} | {r['augment']} | {r['seeds']} | {r['parameters']:,} | "
            f"{r['test_acc_mean']:.2f} ± {r['test_acc_std']:.2f} | {r['test_acc_min']:.2f}-{r['test_acc_max']:.2f} | "
            f"{r['macro_f1_mean']:.4f} ± {r['macro_f1_std']:.4f} | {r['test_errors_per_seed']} | {r['seconds_mean']} |"
        )
    (RESULTS / "classifier_comparison.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("wrote results/classifier_comparison.md and .csv")


if __name__ == "__main__":
    main()
