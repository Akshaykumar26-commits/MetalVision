# MetalVision

**Lightweight, reproducible computer-vision and LLM tooling for steel microstructure and surface-defect inspection.**

> **Research question:** How well can small, reproducible computer-vision models and LLM tooling automate routine steel-microstructure and surface-defect inspection, and where do they fail?

Status: early development. Results below are filled in only from experiments that are logged in [`docs/experiments_log.md`](docs/experiments_log.md).

## Why this project

Grain-size measurement and surface-defect inspection are routine in a steel plant and a metallography lab, and both still depend heavily on manual judgement. This project automates them step by step and measures every step honestly, including failures.

## Modules

| # | Module | Method | Status |
|---|---|---|---|
| 1 | Grain-size analyser | OpenCV (CLAHE, Otsu, morphology) + ASTM E112 linear intercept | code done; real-image validation pending |
| 2 | Surface-defect classifier | PyTorch: baseline CNN, ResNet18 and MobileNetV2 transfer learning on NEU surface-defect data | done (single fixed split; augmentation study next) |
| 3 | Surface-defect detector | YOLOv8n on NEU-DET | planned |
| 4 | Offline demo app | Tkinter + ONNX Runtime, packaged as a Windows .exe | done (see Run the demo) |
| 5 | LLM defect-report assistant | Prompted LLM + small RAG, JSON output, guardrails, evaluation harness | planned |
| 6 | Research extensions | Model comparison, data-efficiency, Grad-CAM, domain shift | planned |

## Results

| Experiment | Metric | Value |
|---|---|---|
| Grain size vs ImageJ | mean absolute error (ASTM G) | _to be measured_ |
| Defect classifier: baseline CNN from scratch (270-image test set, 3 seeds) | accuracy | 98.6 ± 0.9 % ([EXP-006/007](docs/experiments_log.md)) |
| Defect classifier: MobileNetV2 pretrained (same test set, 3 seeds) | accuracy | 99.6 ± 0.6 % ([EXP-007](docs/experiments_log.md)) |
| Defect classifier: ResNet18 pretrained (same test set, 3 seeds) | accuracy | 99.8 ± 0.4 % ([EXP-007](docs/experiments_log.md)) |
| Defect detector | mAP@0.5 / mAP@0.5:0.95 | _to be measured_ |
| LLM assistant | JSON validity / hallucination rate | _to be measured_ |

## Documentation

- [Project documentation](docs/PROJECT_DOCUMENTATION.md) (report-style, with a Word copy [docs/MetalVision_Project_Documentation.docx](docs/MetalVision_Project_Documentation.docx)); Appendix A lists the interview points.
- [Interview guide](docs/INTERVIEW_GUIDE.md): pitch, demo script, questions and answers.
- [Experiment log](docs/experiments_log.md): every experiment, including the failed hypotheses.

## Run the demo

**Easiest (any Windows 10/11 PC, no Python needed):** unzip `MetalVision-demo-win64.zip`, open the `MetalVision` folder, double-click `MetalVision.exe`. The zip is built locally (see below), not published. It contains a few NEU test images for private demonstration only.

**From source:**

```bash
pip install -r requirements.txt
python -m metalvision.app
```

**Build the .exe yourself** (output goes to `C:\MetalVision-build`, outside OneDrive):

```powershell
python scripts\export_onnx.py                    # trained model -> models/mobilenet_v2_neu.onnx (needs runs/*.pt from training)
python scripts\make_demo_samples.py              # a few held-out test images -> demo_samples/ (git-ignored)
powershell -ExecutionPolicy Bypass -File packaging\build.ps1
powershell -ExecutionPolicy Bypass -File packaging\smoke_test.ps1   # simulates a PC without Python
powershell -ExecutionPolicy Bypass -File packaging\make_zip.ps1
```

Command-line checks: `MetalVision.exe --selftest`, `--classify IMAGE --out result.json`, `--grain IMAGE --scale UM_PER_PX`.

## Repository layout

```
src/metalvision/   core package (grain, classify, detect, llm, utils)
configs/           one YAML per experiment
notebooks/         Colab-ready notebooks
app/               Streamlit demo
tests/             pytest tests
docs/              abstract, methodology, experiments log, related work, limitations
results/           metrics (JSON/CSV) and figures from logged experiments
```

## Setup

```bash
python -m venv .venv
# Windows: .venv\Scripts\activate    macOS/Linux: source .venv/bin/activate
pip install -r requirements.txt
```

Datasets are **not** stored in this repository. Download instructions will live in `docs/datasets.md`.

## Contributing / workflow

Work is tracked in GitHub Issues. Each issue gets its own `feature/<n>-<name>` branch and a pull request that closes it. See [CONTRIBUTING.md](CONTRIBUTING.md).

## License

MIT, see [LICENSE](LICENSE).
