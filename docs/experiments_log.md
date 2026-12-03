# Experiments log

One entry per experiment. Newest at the bottom. Never delete failed experiments.

## Template

### EXP-000 · YYYY-MM-DD · short title
- **Hypothesis:**
- **Setup:** (dataset, split, config file, seed, commit hash)
- **Result:** (numbers, link to `results/...`)
- **Conclusion / next step:**

### EXP-003 · 2026-12-04 · CLAHE on/off for grain-boundary segmentation (issue #3)
- **Hypothesis:** CLAHE before Otsu improves boundary segmentation when illumination is uneven and the image is noisy.
- **Setup:** synthetic grid micrograph (200x200, 3 px boundaries, known truth), left-to-right brightness gradient of +/-40 grey levels, Gaussian noise sigma 0/10/20, NumPy seed 0. Score = IoU of mask vs known boundary pixels. Script: `scripts/grain_demo.py`. One image per setting, so these are indicative only.
- **Result:**

  | noise sigma | CLAHE off | CLAHE on |
  |---|---|---|
  | 0 | 0.796 | 0.792 |
  | 10 | 0.795 | 0.832 |
  | 20 | 0.794 | 0.819 |

  Figure: `results/grain_synthetic_demo.png` (clean | degraded | mask).
- **Conclusion / next step:** CLAHE helps a little under noise and uneven lighting (+0.02 to +0.04 IoU) and is neutral on clean input. Global Otsu still leaves small gaps on the brightest edge of the gradient, so an adaptive threshold is worth testing later. This is a synthetic test, not real micrographs; real-image validation is issue #5.
