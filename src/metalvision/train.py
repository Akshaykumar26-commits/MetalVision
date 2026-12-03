"""Command-line entry point:  python -m metalvision.train --config configs/baseline_cnn.yaml"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import yaml

from metalvision import classify


def main() -> None:
    parser = argparse.ArgumentParser(description="Train and evaluate a NEU-DET classifier")
    parser.add_argument("--config", required=True, type=Path)
    args = parser.parse_args()
    cfg = yaml.safe_load(args.config.read_text())
    result = classify.run_experiment(cfg)
    t = result["test"]
    print(json.dumps({"name": result["name"], "test_accuracy": round(t["accuracy"], 4), "test_macro_f1": round(t["macro_f1"], 4), "parameters": result["parameters"], "seconds": result["seconds"]}, indent=2))


if __name__ == "__main__":
    main()
