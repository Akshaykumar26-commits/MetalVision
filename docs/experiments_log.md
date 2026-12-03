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

### EXP-001 · 2026-12-04 · Exploratory data analysis of NEU-DET (issue #2)
- **Hypothesis:** the dataset is clean and balanced enough to train a 6-class classifier directly from the filename labels.
- **Setup:** all 1,800 images (train + valid copies combined), `python scripts/eda.py`, outputs in `results/eda_summary.json`, `results/eda_samples.png` (seed 0), `results/eda_boxes.png`.
- **Result:**
  - Balanced: exactly 300 images per class; all 200x200; stored as 3-channel JPG with identical channels (true greyscale).
  - Brightness differs strongly by class: mean grey level 95 (scratches) to 177 (pitted_surface); patches have the highest within-image contrast (std 54), inclusions the lowest (std 13). Lighting also varies within a class, e.g. a visible vertical brightness band in many images.
  - Boxes: 4,189 in total, 1.6 (pitted_surface) to 2.95 (inclusion) per image. Median box area as a share of the image: inclusion 4.5 %, scratches 7 %, patches 9 %, rolled-in_scale 12 %, crazing 21 %, **pitted_surface 51 %** (diffuse defect, 10-90 % range 7.5 % to 96 %).
  - **Label noise / multi-label images:** 123 of 1,800 images (6.8 %) also contain boxes of a different class than the filename (188 boxes, mostly scratches + inclusion 71, pitted_surface + patches 55, patches + inclusion 52). No image has only other-class boxes, so the filename class is always one of the defects present.
  - **One exact duplicate pair:** `patches_101.jpg` and `patches_105.jpg` (both in the train copy).
- **Conclusion / next step:**
  - Use the filename as the single-label class for Module 2 but report this as a limitation: some images legitimately contain two defect types, which puts a ceiling on single-label accuracy and explains likely confusions (e.g. scratches vs inclusion, pitted_surface vs patches). Check the confusion matrix against these pairs.
  - Remove one of the duplicate pair before splitting so identical images cannot land in both train and test.
  - Brightness differs a lot between and within classes, so normalise inputs and avoid augmentations that destroy brightness cues blindly; test brightness/contrast jitter in the augmentation ablation (issue #8).
  - Pitted_surface boxes are very large, so expect low mAP for it in the detector (issue #10).
