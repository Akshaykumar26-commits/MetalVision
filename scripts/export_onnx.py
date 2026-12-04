"""Export the trained MobileNetV2 to ONNX and verify it against PyTorch (issue #18).

The demo model is the seed-42 run. Seed 42 was the first run, so it was fixed before
the other seeds were seen; it is NOT the best-scoring seed (see EXP-007).

Run:  python scripts/export_onnx.py
Writes models/mobilenet_v2_neu.onnx and models/mobilenet_v2_neu.json
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from metalvision import classify, data, split  # noqa: E402

RUN = "mobilenet_v2_seed42"
OUT = ROOT / "models"


def main() -> None:
    OUT.mkdir(exist_ok=True)
    sp = split.load_split(ROOT / "splits" / "neu_seed42.json")
    train_s = split.split_paths(sp, "train")
    test_s = split.split_paths(sp, "test")
    mean, std = classify.train_mean_std(train_s)

    model = classify.build_model("mobilenet_v2", pretrained=False)
    model.load_state_dict(torch.load(ROOT / "runs" / f"{RUN}.pt", map_location="cpu"))
    model.eval()

    onnx_path = OUT / "mobilenet_v2_neu.onnx"
    dummy = torch.zeros(1, 1, 200, 200)
    torch.onnx.export(
        model,
        dummy,
        str(onnx_path),
        input_names=["image"],
        output_names=["logits"],
        dynamic_axes={"image": {0: "batch"}, "logits": {0: "batch"}},
        opset_version=17,
        dynamo=False,
    )

    # Parity check on the whole test split: same predictions, tiny logit differences.
    import onnxruntime as ort

    sess = ort.InferenceSession(str(onnx_path), providers=["CPUExecutionProvider"])
    ds = classify.NeuDataset(test_s, mean, std)
    x = torch.stack([ds[i][0] for i in range(len(ds))])
    y = np.array(ds.labels)
    with torch.no_grad():
        torch_logits = model(x).numpy()
    onnx_logits = sess.run(None, {"image": x.numpy()})[0]
    max_diff = float(np.abs(torch_logits - onnx_logits).max())
    same = float((torch_logits.argmax(1) == onnx_logits.argmax(1)).mean())
    onnx_acc = float((onnx_logits.argmax(1) == y).mean())

    run_metrics = json.loads((ROOT / "results" / RUN / "metrics.json").read_text(encoding="utf-8"))
    meta = {
        "model": "MobileNetV2 (ImageNet-pretrained, fine-tuned on NEU-DET)",
        "source_run": RUN,
        "classes": list(data.CLASSES),
        "image_size": 200,
        "mean": mean,
        "std": std,
        "test_accuracy_this_run": run_metrics["test"]["accuracy"],
        "test_macro_f1_this_run": run_metrics["test"]["macro_f1"],
        "n_test": len(ds),
        "onnx_max_abs_logit_diff_vs_torch": max_diff,
        "onnx_prediction_agreement_with_torch": same,
        "onnx_test_accuracy": onnx_acc,
    }
    (OUT / "mobilenet_v2_neu.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    print(json.dumps(meta, indent=2))
    print("onnx size MB:", round(onnx_path.stat().st_size / 1e6, 2))
    assert same == 1.0 and max_diff < 1e-3, "ONNX output does not match PyTorch"


if __name__ == "__main__":
    main()
