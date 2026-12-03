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

### EXP-004 · 2026-12-04 · Linear-intercept grain size on a synthetic grid (issue #4)
- **Hypothesis:** the Heyn intercept count on the segmented mask recovers the known grain size, and `astm_grain_size_number` matches ASTM E112.
- **Setup:** synthetic grid (200x200 px, boundaries every 40 px, scale 1 um/px so true mean intercept = 40 um, true G = 5.99). 20 horizontal + 20 vertical test lines, `segment(preprocess(img))`. pytest checks of the G formula: G(319.1 um) = 0.00, G(56.4 um) = 5.00 (ASTM E112 table lists 320 and 56 um), halving the intercept adds exactly 2.0 to G.
- **Result:** mean intercept 43.5 um (+8.7 %), G = 5.75 vs true 5.99 (error 0.24 G). 8/8 tests pass.
- **Conclusion / next step:** the positive bias comes from the synthetic grid itself: a test line that lies inside a full-length horizontal boundary counts as one crossing instead of five. Real grain structures do not have straight boundaries running along the whole image, so this bias is specific to this test image. Real-image validation against ImageJ is issue #5; the Voronoi test (issue #11) will check the bias without that artefact.
