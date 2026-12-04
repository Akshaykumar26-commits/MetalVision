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

### EXP-006 · 2026-12-04 · Baseline CNN trained from scratch (issue #6)
- **Hypothesis:** a small CNN trained from scratch, without augmentation, already separates the six NEU defect classes well; this is the reference for transfer learning (issue #7) and the augmentation ablation (issue #8).
- **Setup:** `python -m metalvision.train --config configs/baseline_cnn.yaml`. Split `splits/neu_seed42.json`: stratified, seed 42, duplicate `patches_105.jpg` removed, 1,259 train / 270 val / 270 test (45 per class in test). Input 200x200 greyscale, standardised with train mean/std. Model: 4 conv blocks (16-32-64-128 channels, BatchNorm, ReLU, max-pool) + global pooling + dropout 0.3, 98,166 parameters. Adam, lr 1e-3, batch 32, max 30 epochs, early stopping on validation macro-F1 (patience 8). No augmentation. CPU only (PyTorch 2.15 CPU build), 590 s. Test set evaluated once, with the best-validation weights (epoch 16 of 24 run).
- **Result (test, 270 images):** accuracy **97.8 %** (264/270), macro precision 0.980, macro recall 0.978, **macro-F1 0.978**. Best validation macro-F1 0.985.

  | class | precision | recall | F1 |
  |---|---|---|---|
  | crazing | 0.978 | 1.000 | 0.989 |
  | inclusion | 0.900 | 1.000 | 0.947 |
  | patches | 1.000 | 0.978 | 0.989 |
  | pitted_surface | 1.000 | 0.933 | 0.966 |
  | rolled-in_scale | 1.000 | 1.000 | 1.000 |
  | scratches | 1.000 | 0.956 | 0.977 |

  The 6 errors: pitted_surface -> inclusion (3), scratches -> inclusion (2), patches -> crazing (1). Files: `results/baseline_cnn/` (`metrics.json`, `history.csv`, `curves.png`, `confusion_matrix.png`).
- **Caveats:**
  - One seed and a 270-image test set: one image is 0.37 percentage points, and a rough 95 % interval for 97.8 % is about 95.2-99.2 %. Differences below about 1-2 points between models are not meaningful without more seeds.
  - Training accuracy in `history.csv` is averaged during the epoch with dropout/BatchNorm in training mode, so it is lower than validation accuracy and the train-minus-validation gap (-2.3 pts) is NOT a valid overfitting measure. For the augmentation ablation (issue #8) the train set must be re-evaluated in eval mode.
  - Labels come from filenames; 6.8 % of images contain a second defect class (EXP-001). I checked whether the errors come from those images: **they do not**. The test set has 19 multi-defect images and all 19 were classified correctly; all 6 errors are single-defect images (`patches_160` -> crazing; `pitted_surface_112/_49/_68` -> inclusion; `scratches_34/_73` -> inclusion). So the label-noise explanation proposed in EXP-001 is not supported for this model. With only 19 multi-defect test images this is weak evidence either way.
- **Conclusion / next step:** the dataset is easy at image level, so even a 98k-parameter model reaches about 98 %. Transfer learning (issue #7) can only add a little headroom; the comparison must use several seeds before claiming a winner. The errors worth inspecting by eye (and later with Grad-CAM, Module 6) are the 5 images predicted as inclusion.

### EXP-007 · 2026-12-04 · Transfer learning vs from-scratch baseline, 3 seeds (issue #7)
- **Hypothesis:** ImageNet-pretrained ResNet18 and MobileNetV2, fine-tuned end to end, beat the 98k-parameter baseline CNN on the NEU test set.
- **Setup:** same split for every run (`splits/neu_seed42.json`, 1,259 / 270 / 270, duplicate removed); only the training seed changes (42, 43, 44: weight initialisation of the new layers, batch order). Pretrained models: torchvision ImageNet weights, the 1-channel image repeated to 3 channels, standardised with the train mean/std of our data (not ImageNet statistics), all layers trained, Adam lr 3e-4, batch 32, max 15 epochs, early stopping on validation macro-F1 (patience 5). Baseline: as EXP-006 (lr 1e-3, max 30 epochs, patience 8). No augmentation anywhere. CPU only. Table produced by `python scripts/aggregate_results.py` (`results/classifier_comparison.md`, `.csv`); per-run files in `results/<run>/`. Test set evaluated once per run with best-validation weights.
- **Result (test accuracy, 270 images, mean ± std over 3 seeds; per-seed values in brackets):**

  | model | parameters | test accuracy % | macro-F1 | test errors per seed | epochs to best val |
  |---|---|---|---|---|---|
  | baseline CNN (scratch) | 98,166 | 98.64 ± 0.93 (97.78, 98.52, 99.63) | 0.9865 ± 0.0092 | 6, 4, 1 | 16, 17, 24 |
  | MobileNetV2 (pretrained) | 2,231,558 | 99.63 ± 0.64 (98.89, 100, 100) | 0.9963 ± 0.0064 | 3, 0, 0 | 1, 2, 1 |
  | ResNet18 (pretrained) | 11,179,590 | 99.75 ± 0.43 (100, 99.26, 100) | 0.9975 ± 0.0043 | 0, 2, 0 | 7, 4, 8 |

  Total test errors over the three seeds (810 predictions per model): baseline 11, MobileNetV2 3, ResNet18 2. Remaining errors: MobileNetV2 seed 42, scratches -> inclusion (3); ResNet18 seed 43, crazing -> patches (2); the baseline errors were mostly into `inclusion` (EXP-006).
- **Caveats:**
  - Only the seed changes; the split is fixed, so variance caused by *which images* are in the test set is not measured. A different split could shift every number by about a point.
  - With 270 test images one image is 0.37 points, and 3 seeds give a very rough standard deviation.
  - The pretrained models reach 100 % validation accuracy, so "best epoch" is chosen among ties (the first one wins): MobileNetV2 stopped at epoch 1-2. The validation set no longer discriminates between these models, and the early-stopping choice is partly arbitrary.
  - The single-seed baseline in EXP-006 (97.78 %) was the lowest of the three baseline seeds, so quoting it alone understated the baseline.
- **Conclusion / next step:** pretrained models are about one point better than the baseline on average (99.6-99.8 % vs 98.6 %), make fewer errors in most seeds and converge in 1-8 epochs instead of 16-24. That is suggestive but not conclusive given the noise above. ResNet18 vs MobileNetV2 (0.12 points apart) cannot be separated; MobileNetV2 has 5x fewer parameters. The task is nearly saturated at image level, so more interesting questions are robustness (augmentation, issue #8; data efficiency and domain shift, Module 6) rather than another point of accuracy. A stronger claim needs repeated random splits and a significance test. Inference time was not measured.

### EXP-008 · 2026-12-04 · ONNX export and packaged Windows demo (issue #18)
- **Question:** does the deployed model behave exactly like the trained one, and does the packaged app work on a machine without Python?
- **Setup:** the demo model is the MobileNetV2 **seed-42** run. Seed 42 was the first run (fixed before the other seeds were seen), not the best-scoring one, so the demo does not cherry-pick the 100 % runs of EXP-007. Exported with `scripts/export_onnx.py` (opset 17, dynamic batch) and run with onnxruntime (CPU). Packaged with PyInstaller (`packaging/build.ps1`, one-folder build, PyTorch excluded); checked with `packaging/smoke_test.ps1`.
- **Result:**
  - ONNX file 8.9 MB. On all 270 test images the ONNX and PyTorch predictions agree 100 %, largest difference in the raw scores 1.5e-5. ONNX test accuracy 98.89 % (267/270), identical to the PyTorch run in EXP-007.
  - Packaged folder 236 MB (zip 92 MB). A copy of the folder moved to a new location and run with Python removed from PATH: self-test passed, window opened and stayed up. The zip was also extracted into a new folder and its self-test passed.
  - Through the packaged exe, 18 held-out test images (the first 3 per class) were classified 18/18 correctly. That checks the packaging, it is not a performance estimate: the estimate is the 270-image result above.
  - Driving the window code from a script on real test images (one per class) gave the right class each time (confidence 99.2-100 %).
- **Limits:** tested only on this Windows 11 PC, not on a second physical machine; the exe is unsigned, so Windows SmartScreen may warn; very different image types (not 200x200 NEU-style steel) will give meaningless predictions; grain-size results are still validated on a synthetic grid only (issues #5 and #11 pending).
