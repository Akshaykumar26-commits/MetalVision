# MetalVision: Reproducible Computer Vision for Steel Surface-Defect Classification and Grain-Size Measurement

**Project documentation**

Author: Akshay Kumar Aithagani, B.Tech Metallurgical and Materials Engineering, RGUKT Basar (2027)
Repository: https://github.com/Akshaykumar26-commits/MetalVision
Version: 0.1.0, documentation date 4 December 2026

> How to read this document. Sections 1 to 10 describe the project like a short technical report. Every number in it comes from `docs/experiments_log.md` in the repository. **Appendix A at the end collects the points to use in interviews**, including what is not built yet.

---

## Abstract

Visual inspection of steel, whether of strip surfaces or of etched microstructures, still depends heavily on human judgement. This project builds a small, fully reproducible toolkit that automates two such tasks and measures every step honestly. The first tool classifies six surface-defect types of hot-rolled steel strip (NEU-DET, 1,800 greyscale images) with convolutional neural networks. A 98k-parameter CNN trained from scratch reaches 98.6 ± 0.9 % test accuracy, and ImageNet-pretrained MobileNetV2 and ResNet18 reach 99.6 ± 0.6 % and 99.8 ± 0.4 % (270 held-out images, three training seeds, one fixed split). The second tool estimates the ASTM E112 grain size number from a micrograph using CLAHE, Otsu thresholding and the linear-intercept method; so far it has been validated only on a synthetic grid, where it reads about 9 % high. The classifier was exported to ONNX (identical predictions on all test images) and packaged, together with the grain-size tool, as an offline Windows desktop application that runs without Python. Data checks found 123 images carrying a second defect label and one duplicate image; one hypothesis about the errors was tested and rejected. A YOLO detector, validation of grain size against ImageJ, and an LLM report assistant are planned and not yet built.

## Contents

1. Introduction
2. Background
3. Dataset
4. Methodology
5. System design and implementation
6. Experiments and results
7. Discussion and limitations
8. Project management and reproducibility
9. Future work
10. Conclusion
11. References

Appendix A: Interview points. Appendix B: Glossary. Appendix C: Experiment index.

---

## 1. Introduction

### 1.1 Motivation
In a steel plant and in a metallography laboratory, two routine tasks depend on a person looking at an image: deciding whether a rolled strip surface has a defect and of what type, and judging the grain size of an etched sample. Both are slow, subjective and hard to repeat. The author works with both kinds of images in coursework (Materials Characterization, Non-Destructive Testing) and spent a summer internship (April to June 2026) at the Special Bar Mill of RINL, Visakhapatnam Steel Plant, which motivated applying computer vision to inspection tasks.

### 1.2 Objectives
1. Build a defect classifier for hot-rolled steel surface images and measure how well it generalises to images it has not seen.
2. Compare a small network trained from scratch with fine-tuned pretrained networks, with enough repeats to know how much of a difference is noise.
3. Implement the ASTM E112 linear-intercept grain-size measurement in code and test it.
4. Deliver the result as an offline application that can be demonstrated on any Windows PC.
5. Keep every experiment reproducible and every claim traceable to a logged run.

### 1.3 Research question
How well can small, reproducible computer-vision models automate routine steel-microstructure and surface-defect inspection, and where do they fail?

### 1.4 What this project contributes
- A reproducible classification pipeline (fixed split, fixed seeds, saved configs, one command per run).
- A three-model, three-seed comparison with the noise made visible, not hidden.
- Data-quality findings on a widely used benchmark (second-label images, a duplicate) and a documented test of what they do to the errors.
- A working offline application and a verified packaging process.
- An experiment log that includes a wrong hypothesis and its correction.

### 1.5 Scope and honesty statement
Built and measured: defect classification, grain-size code with synthetic validation, ONNX export, desktop app. **Not built:** defect detection with YOLO (so no mAP), real-micrograph validation against ImageJ, data-augmentation study, an LLM-based report assistant.

---

## 2. Background

### 2.1 Surface defects of hot-rolled strip
The dataset covers six defect classes. The short descriptions below are general metallurgical descriptions; the dataset authors give their own definitions.

| Class | Typical description |
|---|---|
| Crazing | Network of fine surface cracks |
| Inclusion | Non-metallic particles at or near the surface, often elongated in the rolling direction |
| Patches | Irregular areas whose surface appearance differs from the surroundings |
| Pitted surface | Small pits or holes in the surface |
| Rolled-in scale | Oxide scale pressed into the surface during rolling |
| Scratches | Linear marks from mechanical contact |

### 2.2 Grain size and ASTM E112
Grain size controls strength and toughness of metals. ASTM E112 defines the grain size number G; a larger G means finer grains. In the linear-intercept method, straight test lines are laid over the micrograph, the boundary crossings are counted, and the mean lineal intercept is

l = (total test-line length) / (number of crossings).

With l in millimetres, the grain size number is

G = -6.6457 · log10(l) - 3.298.

Halving the grain size therefore adds exactly 2 to G. The code reproduces the ASTM table values: G = 0 at about 319 µm and G = 5 at about 56 µm (the standard's table lists 320 and 56 µm).

### 2.3 Convolutional networks and transfer learning
A convolutional neural network (CNN) learns image filters from data. Transfer learning starts from a network already trained on a large dataset (here ImageNet) and fine-tunes it on the new task. This usually needs less data and converges faster than training from scratch.

### 2.4 Evaluation measures
Accuracy is the fraction of correct predictions. Precision is the share of correct answers among the images predicted as a class; recall is the share of a class's true images that were found; F1 is their harmonic mean; macro-F1 averages F1 over classes. A confusion matrix shows which classes are mistaken for which.

---

## 3. Dataset

### 3.1 NEU-DET
| Property | Value |
|---|---|
| Content | 1,800 greyscale images of hot-rolled steel strip, 200 × 200 pixels |
| Classes | 6, with exactly 300 images each |
| Annotations | Pascal-VOC bounding boxes (several defects per image are common), 4,189 boxes in total |
| Authors | Kechen Song and Yunhui Yan, Northeastern University, 2013 |
| Copy used | Kaggle "NEU Steel Surface Defect Detect Train/Valid Split" (1,700 + 100 images) |
| Licence | Unknown on the Kaggle page: used for research, cited, never redistributed. The images are not stored in the repository. |

### 3.2 Exploratory findings (EXP-001)
![Sample images, six per class](../results/eda_samples.png)

![Boxes per class and box size as a share of the image](../results/eda_boxes.png)

- **Balanced and clean in format:** 300 images per class, all 200 × 200, true greyscale stored as 3-channel JPG.
- **Brightness differs a lot between classes:** mean grey level from 95 (scratches) to 177 (pitted surface). Many images also show a vertical brightness band.
- **Box sizes differ strongly:** the median box covers 4.5 % of the image for inclusions, 7 % for scratches, 21 % for crazing, and 51 % for pitted surface (a diffuse defect).
- **Second-label images:** 123 of 1,800 images (6.8 %) also contain boxes of another class than the filename (188 boxes; mostly scratches with inclusion, pitted surface with patches, patches with inclusion). The filename class is always one of the defects present.
- **One exact duplicate pair:** `patches_101.jpg` and `patches_105.jpg`.

### 3.3 Decisions that follow from the findings
- The filename is used as the single label, and the second-label images are reported as a limitation.
- One image of the duplicate pair is removed before splitting, so identical images cannot be in both training and test sets.
- Inputs are standardised, and brightness/contrast variation is a planned robustness study.

---

## 4. Methodology

### 4.1 Data split
The provided validation set has only 100 images, so all images were pooled, the duplicate removed (1,799 images), and a stratified split made with a fixed random seed (42): **1,259 training, 270 validation, 270 test** (45 test images per class). The split is stored in `splits/neu_seed42.json` so that anyone can reproduce it.

### 4.2 Preprocessing
Greyscale images at 200 × 200, scaled to [0, 1] and standardised with the **training-set** mean and standard deviation only (0.5003 and 0.2115). Using test data for these statistics would leak information.

### 4.3 Models
| Model | Parameters | Notes |
|---|---|---|
| Baseline CNN | 98,166 | Four blocks of 3×3 convolution, batch normalisation, ReLU and max-pooling (16, 32, 64, 128 channels), global pooling, dropout 0.3, linear layer. Trained from scratch. |
| MobileNetV2 | 2,231,558 | ImageNet-pretrained, last layer replaced, all layers fine-tuned. |
| ResNet18 | 11,179,590 | ImageNet-pretrained, last layer replaced, all layers fine-tuned. |

The pretrained networks expect three channels, so the single grey channel is repeated three times.

### 4.4 Training
Cross-entropy loss and the Adam optimiser (learning rate 1e-3 for the baseline, 3e-4 for the pretrained models), batch size 32, at most 30 (baseline) or 15 (pretrained) epochs, **early stopping on validation macro-F1**. No data augmentation in any reported run. Everything was trained on a laptop CPU.

### 4.5 Evaluation protocol
1. The validation set chooses the epoch and stops training.
2. The **test set is evaluated exactly once** per run, with the best-validation weights.
3. Each model is trained with three seeds (42, 43, 44) on the same split; mean and standard deviation are reported.

### 4.6 Grain-size method
1. Convert to greyscale and apply CLAHE (clip limit 2.0, 8 × 8 tiles) to even out local contrast.
2. Blur lightly (5 × 5 Gaussian) and apply Otsu's threshold, inverted, so dark boundaries become white.
3. Remove small specks with a 3 × 3 morphological opening.
4. Lay 20 horizontal and 20 vertical test lines; every run of boundary pixels is one crossing.
5. Mean intercept in micrometres = line length × scale / crossings, then G from the E112 formula. The scale (µm per pixel) is an input.

### 4.7 Deployment
The seed-42 MobileNetV2 was exported to ONNX (opset 17) and is run with ONNX Runtime, so the application does not need PyTorch. Seed 42 was the first run, fixed before the other seeds were seen; it is not the best-scoring seed. The application is packaged with PyInstaller.

---

## 5. System design and implementation

![Pipeline of the two tools and their path to the application](figures/pipeline.png)

### 5.1 Repository layout
| Path | Purpose |
|---|---|
| `src/metalvision/data.py`, `split.py` | Data location and checks, seeded split with duplicate removal |
| `src/metalvision/classify.py`, `train.py` | Datasets, models, training loop, metrics, one-command training from a config |
| `src/metalvision/grain.py` | Grain segmentation, intercept counting, ASTM G, overlay |
| `src/metalvision/infer.py`, `app.py` | ONNX inference and the Tkinter desktop application |
| `configs/` | One YAML file per experiment |
| `scripts/` | EDA, result aggregation, ONNX export, report figures, demo samples |
| `packaging/` | PyInstaller build, clean-machine smoke test, zip assembly |
| `results/` | Metrics (JSON/CSV) and figures of every logged run |
| `docs/` | Experiment log, dataset notes, interview guide, this document |
| `tests/` | 36 automated tests |

### 5.2 Software environment (development PC, Windows 11, CPU only)
Python 3.12, PyTorch 2.15 (CPU build), torchvision 0.29, OpenCV, NumPy, scikit-learn, ONNX Runtime 1.32, PyInstaller 6.22, pytest.

### 5.3 The desktop application
![Defect classifier tab](figures/app_defect.png)

![Grain-size analyser tab](figures/app_grain.png)

The window has two tabs. The defect tab loads an image and shows the predicted class with a probability bar for every class; predictions below 70 % confidence are flagged as uncertain. The grain tab loads a micrograph (or a synthetic example), takes the scale in µm per pixel, and shows the detected boundaries in red with the mean intercept, the G number and the crossing count. Both tabs state the limits of the tool on screen. Command-line options (`--selftest`, `--classify`, `--grain`) allow headless checks.

### 5.4 Testing
36 automated tests cover the data checks, the split (disjoint, stratified, duplicate-free, reproducible), the model and metric code, the grain-size mathematics, the ONNX inference and the self-test. One test re-computes the 98.9 % accuracy of the deployed model on the real test split.

---

## 6. Experiments and results

All values are on the 270-image test set unless stated. One test image is 0.37 percentage points.

### 6.1 Baseline CNN (EXP-006)
The first baseline run (seed 42) reached 97.8 % (264 of 270), macro-F1 0.978, in 590 s on the CPU. The six errors were pitted surface read as inclusion (3), scratches read as inclusion (2) and patches read as crazing (1).

![Baseline learning curves](../results/baseline_cnn/curves.png)

![Baseline confusion matrix on the test set](../results/baseline_cnn/confusion_matrix.png)

### 6.2 Transfer learning versus from scratch (EXP-007)
| Model | Parameters | Test accuracy % (mean ± std, 3 seeds) | Per seed | Macro-F1 | Test errors per seed | Epochs to best validation |
|---|---|---|---|---|---|---|
| Baseline CNN | 98,166 | 98.64 ± 0.93 | 97.78, 98.52, 99.63 | 0.9865 | 6, 4, 1 | 16, 17, 24 |
| MobileNetV2 | 2,231,558 | 99.63 ± 0.64 | 98.89, 100, 100 | 0.9963 | 3, 0, 0 | 1, 2, 1 |
| ResNet18 | 11,179,590 | 99.75 ± 0.43 | 100, 99.26, 100 | 0.9975 | 0, 2, 0 | 7, 4, 8 |

![Test accuracy per training seed](figures/model_comparison.png)

Over the three seeds (810 predictions per model) the baseline made 11 errors, MobileNetV2 3 and ResNet18 2. The pretrained models were about one point better on average and reached their best validation score in 1 to 8 epochs against 16 to 24 for the baseline. ResNet18 and MobileNetV2 are 0.12 points apart, far less than the run-to-run spread, so **no winner can be named**; MobileNetV2 has five times fewer parameters.

### 6.3 Was the label noise the cause of the errors? (EXP-006)
Hypothesis from the data analysis: errors come from the 6.8 % of images with a second defect label. Test: of 270 test images, 19 are second-label images, and **all 19 were classified correctly**; all six errors of the baseline were single-defect images. The hypothesis is **not supported**, and the log was corrected. With only 19 such images the evidence is weak either way.

### 6.4 Grain-size analysis
**CLAHE on and off (EXP-003).** On a synthetic grid with uneven lighting and noise, the overlap with the true boundaries (IoU) was:

| Noise | CLAHE off | CLAHE on |
|---|---|---|
| none | 0.796 | 0.792 |
| medium | 0.795 | 0.832 |
| high | 0.794 | 0.819 |

CLAHE helps a little under noise and uneven lighting and is neutral on clean input (one image per setting, indicative only).

![Grain segmentation on the synthetic test image: clean, degraded, detected boundaries](../results/grain_synthetic_demo.png)

**Intercept method (EXP-004).** On the synthetic grid with a true mean intercept of 40 µm (G = 5.99) the code measures 43.5 µm (G = 5.75), 9 % high. The bias comes from the test image itself: a test line lying inside a full-length boundary counts as one crossing instead of five. Real grains do not have such boundaries. **This has not been checked on real micrographs.**

### 6.5 Deployment checks (EXP-008)
- The ONNX file is 8.9 MB and gives the same predictions as PyTorch on all 270 test images (largest difference in the raw scores 1.5e-5), accuracy 98.89 %.
- The packaged folder is 236 MB (zip 92 MB). A copy moved to a new location and run with Python removed from the path passed the self-test and opened the window; the extracted zip passed too.
- Through the packaged application 18 held-out sample images were classified 18 of 18 correctly. This checks the packaging; it is not a performance estimate.

---

## 7. Discussion and limitations

### 7.1 What the results say
- At image level the task is almost saturated: even a 98k-parameter network reaches about 98.6 %. Pretrained networks gain roughly one point and train faster.
- Because accuracy is so high, the more interesting questions are robustness (lighting, other cameras, other defect types) and localisation, not the next decimal of accuracy.

### 7.2 Limitations (threats to validity)
1. **One fixed split.** Only the training seed varied, so variation caused by which images are in the test set is not measured; it could move every number by about a point.
2. **Small test set.** 270 images; the rough 95 % interval for 97.8 % is 95 to 99 %.
3. **Saturated validation.** The pretrained models reach 100 % validation accuracy, so choosing the best epoch is partly a tie-break.
4. **Single dataset.** No test on a second dataset or on other cameras; a real factory would face domain shift.
5. **Closed set.** The network has no "none of the above" class, so non-NEU images still receive a (possibly confident) answer.
6. **Labels from filenames**, with 6.8 % of images carrying a second defect.
7. **Grain size** is validated only on a synthetic image.
8. **Training accuracy was measured with dropout active**, so the train-versus-validation gap in the logs is not a valid measure of overfitting.
9. **The packaged application was tested on one PC**, is unsigned, and Windows SmartScreen may warn.

---

## 8. Project management and reproducibility

### 8.1 Issue-driven development
Each unit of work was a GitHub issue, built on its own branch (`feature/<n>-name`), merged by a pull request that closes the issue, with the results and caveats in the pull-request text. Closed so far: issues #1, #2, #3, #4, #6, #7, #18, #19 (pull requests #12 to #17, #20, #21); this documentation is issue #22. Open: #5 (ImageJ validation), #8 (augmentation), #9 and #10 (YOLO), #11 (synthetic Voronoi grains).

### 8.2 Reproducing the results
```
pip install -r requirements.txt
python -m metalvision.data                                   # checks the data layout
python -m metalvision.split                                  # writes the seeded split
python -m metalvision.train --config configs/resnet18_seed42.yaml
python scripts/aggregate_results.py                          # comparison table
python -m metalvision.app                                    # the demo window
```
The data is not in the repository; `docs/datasets.md` gives the download steps.

### 8.3 Research hygiene
Every number in the README comes from a logged run with its configuration and seed. Negative and corrected results stay in the log (EXP-006 contains the rejected hypothesis).

---

## 9. Future work

| Item | Why |
|---|---|
| Validate grain size against ImageJ on 10 or more public micrographs (issue #5) | The only real-world check of the grain tool; needs hand measurements |
| Synthetic Voronoi grains with known size (issue #11) | Checks the bias without the grid artefact |
| YOLOv8 detector with precision, recall and mAP (issues #9, #10) | Localisation, and the standard detection metrics |
| Augmentation study with a correct overfitting measure (issue #8) | Robustness to the brightness variation seen in the data |
| Repeated random splits and a significance test | A firmer model comparison |
| Second dataset (for example GC10-DET) and Grad-CAM | Domain shift and a look at what the network uses |
| LLM report assistant with retrieval, JSON output and an evaluation set | Cause-and-remedy text from the model output, with measured hallucination rate and JSON validity |
| Code signing and a second-PC test of the application | Smoother demonstration |

---

## 10. Conclusion

MetalVision shows an end-to-end, honestly measured workflow from data checks to a runnable application. Pretrained networks classify the six surface-defect types of NEU-DET with about 99.6 to 99.8 % test accuracy, about one point above a small network trained from scratch, with the run-to-run spread made explicit. The grain-size tool is implemented and tested on synthetic data but not yet validated on real micrographs, and detection and language-model components are still ahead. The main value of the project is the discipline: held-out evaluation, repeated runs, documented caveats, a corrected hypothesis, and a result that anyone can rerun.

---

## 11. References

1. K. Song and Y. Yan, "A noise robust method based on completed local binary patterns for hot-rolled steel strip surface defects," *Applied Surface Science*, vol. 285, pp. 858-864, 2013. (NEU surface-defect database; check page numbers before formal citation.)
2. ASTM E112, *Standard Test Methods for Determining Average Grain Size*, ASTM International.
3. K. He, X. Zhang, S. Ren and J. Sun, "Deep residual learning for image recognition," CVPR, 2016.
4. M. Sandler, A. Howard, M. Zhu, A. Zhmoginov and L.-C. Chen, "MobileNetV2: inverted residuals and linear bottlenecks," CVPR, 2018.
5. J. Deng et al., "ImageNet: a large-scale hierarchical image database," CVPR, 2009.
6. N. Otsu, "A threshold selection method from gray-level histograms," *IEEE Transactions on Systems, Man, and Cybernetics*, vol. 9, no. 1, pp. 62-66, 1979.
7. K. Zuiderveld, "Contrast limited adaptive histogram equalization," in *Graphics Gems IV*, Academic Press, 1994, pp. 474-485.
8. D. P. Kingma and J. Ba, "Adam: a method for stochastic optimization," ICLR, 2015.
9. A. Paszke et al., "PyTorch: an imperative style, high-performance deep learning library," NeurIPS, 2019.

<!-- pagebreak -->

# Appendix A: Interview points

Use this appendix as a checklist. The longer version with questions and answers is `docs/INTERVIEW_GUIDE.md`.

## A.1 The pitch

**30 seconds.** (Adapt the second sentence to what you really observed at the plant; only say what is true.) "I'm a metallurgy student. In my coursework and at the Vizag steel plant I came across inspection that depends on people judging images by eye, so I built MetalVision: a CNN that classifies six surface defects of hot-rolled steel, and a grain-size tool that follows the ASTM linear-intercept method. I measured everything on held-out data, repeated the runs with different seeds, and packaged it as an offline Windows app."

**Closing line for any answer.** "The part I have not built yet is X, and here is how I would do it."

## A.2 Facts to remember cold

- Data: NEU-DET, 1,800 images, 6 classes, 300 each, 200 × 200 greyscale.
- Split: 1,259 train, 270 validation, 270 test, seed 42, one duplicate image removed.
- Baseline CNN: 98,166 parameters, **98.6 ± 0.9 %**. MobileNetV2: 2.2 M parameters, **99.6 ± 0.6 %**. ResNet18: 11.2 M parameters, **99.8 ± 0.4 %**. Three seeds, one split, 270 test images.
- Demo model: MobileNetV2, seed 42, **98.9 %** (267 of 270), chosen because it was run first, not because it scored best.
- ONNX: 8.9 MB, identical predictions to PyTorch on all test images. Packaged app: 236 MB folder, 92 MB zip.
- Grain tool on the synthetic grid: 43.5 µm against a true 40 µm (G 5.75 against 5.99), +9 %. Not yet validated on real images.
- Findings: 123 images (6.8 %) with a second defect label; all 19 such test images were classified correctly, so label noise did not cause the errors.
- 36 automated tests; 8 issues and 8 pull requests closed.
- Formula: G = -6.6457 log10(l in mm) - 3.298, halving the grain size adds 2.

## A.3 Strengths to emphasise

1. **Domain plus AI.** The project applies computer vision to a problem the author understands from coursework and an internship, which few computer-science candidates can do.
2. **Measured, not claimed.** Held-out test set used once, three seeds, noise shown, caveats written next to every number.
3. **Honest science.** A hypothesis was tested and rejected, and the log was corrected.
4. **Data checking before modelling.** Found second-label images and a duplicate before training.
5. **Delivered, not just trained.** ONNX export with a parity check, an offline application, and a clean-machine smoke test.
6. **Engineering habits.** Issues, branches, pull requests, tests, configuration files, fixed seeds.
7. **Learning speed.** Started with only college-lab Python and built all of this within days (say it plainly, together with the AI-assistant note in A.6).

## A.4 Weaknesses to admit, and how to say them

| Weakness | What to say |
|---|---|
| Grain size not validated on real images | "It is tested on synthetic data and the code is unit-tested; comparing it with my own ImageJ measurements is the next step." |
| No YOLO or mAP | "I know IoU and mAP conceptually; I planned a YOLOv8 detector next and have not built it." |
| No LLM or prompt-engineering component | "That module is planned, not built. Here is how I would evaluate it: JSON validity, accuracy, hallucination rate, consistency across runs." |
| One split, three seeds | "The differences between the pretrained models are within noise; a stronger claim needs repeated splits." |
| Saturated task | "Because the accuracy is near its ceiling, I would now test robustness and a second dataset." |
| Early-career programmer | "Python in college labs only. I worked with an AI coding assistant, ran every experiment, and I can walk through every file." |

## A.5 Mapping to the TensorGo roles (from the campus notice dated 03-12-2026)

**Computer Vision Intern**

| Notice asks for | Evidence in this project |
|---|---|
| Python and data processing | The whole pipeline: data checks, split, metrics, aggregation |
| OpenCV, NumPy, PyTorch | OpenCV for CLAHE, thresholding and morphology; NumPy; PyTorch training |
| Training, validation, loss functions, overfitting | Cross-entropy training, validation-based early stopping, learning curves, discussion of overfitting and of the dropout caveat |
| Image data handling and preprocessing | Greyscale handling, standardisation with training statistics, CLAHE |
| Previous projects or coursework in computer vision | This project |
| Fine-tuning and transfer learning | ResNet18 and MobileNetV2 fine-tuning, compared with scratch training |
| Precision, recall | Per-class and macro metrics, confusion matrices |
| **YOLO, object detection, mAP** | **Not built** (planned, issues #9 and #10) |
| Benchmarking and documenting findings | Experiment log, three-seed comparison, this document |
| Awareness of LLMs and generative AI | Conceptual knowledge only |

**Prompt Engineer Intern.** The notice asks for LLM, RAG, guardrail, prompt-injection and evaluation skills. This repository contains **no LLM component**. What transfers is the evaluation discipline: a labelled test set, fixed protocols, honest metrics and written experiment records. Do not present the project as prompt-engineering experience.

**Common competencies in the notice.** Analytical thinking (the rejected hypothesis), communication (this documentation), attention to detail (duplicate image, encoding bug, dropout caveat), adaptability and learning speed.

## A.6 Be honest about how it was built
Say it plainly if asked: "I used an AI coding assistant as a pair-programmer. I chose the problem and the data, ran the experiments, read the results, and corrected explanations that turned out wrong. I can explain every file." Do not claim to have written everything alone. Before the interview, open each file in `src/metalvision/` and explain it aloud without notes. TensorGo's notice says that its online assessment must be completed without external or AI assistance: do that assessment yourself.

## A.7 Resume lines

Safe now, with these limits:
- "Built a PyTorch pipeline for 6-class hot-rolled steel defect classification (NEU-DET, 1,800 images, seeded stratified split): from-scratch CNN 98.6 % versus ImageNet-pretrained ResNet18/MobileNetV2 99.6-99.8 % test accuracy (270 held-out images, 3 seeds)."
- "Exported the classifier to ONNX (identical predictions on all test images) and packaged an offline Windows desktop application (OpenCV, ONNX Runtime, Tkinter, PyInstaller)."
- "Implemented ASTM E112 linear-intercept grain-size measurement in OpenCV with unit tests; validated on synthetic images, real-micrograph validation in progress."

**Do not claim until it exists:** mAP or YOLO results, any LLM, RAG or prompt-evaluation work, "validated against ImageJ", "production" or "deployed in a plant". Also fix the resume itself: remove the duplicated internship bullet and add the GitHub link.

## A.8 Stories for "tell me about a problem"
1. **A hypothesis I disproved.** I assumed errors came from images with two defect labels; I tested it, all 19 such test images were correct, and I corrected the log.
2. **A bias I explained.** Grain size read 9 % high; I traced it to the artificial test image and documented it instead of tuning it away.
3. **Data quality first.** Found a byte-identical duplicate before it could leak into the test set.
4. **A misleading metric.** Training accuracy with dropout on made the overfitting gap look negative; I recorded why it is not valid and what to do instead.
5. **Engineering.** Fixed a text-encoding bug that garbled a symbol in a results table, and verified the packaged application on a relocated copy with Python removed from the path.

## A.9 Questions to ask the interviewer
- What kind of images or data would an intern work with, and who labels it?
- How does the team evaluate a model before it is used: held-out sets, repeated runs, a review step?
- What does the path from a notebook experiment to a deployed model look like here?
- What would a good first three months look like for this internship?
- Which skills would you want me to build first: detection, data pipelines, evaluation?

## A.10 Demonstration checklist (5 minutes)
1. Open the application and read the header: model name, 98.9 %, 270 images, one run.
2. Classify two or three sample images and point at the probability bars; then a non-steel image to show the limits.
3. Grain tab: synthetic example, analyse, explain the 9 % bias.
4. Open GitHub: closed issues, merged pull requests, the experiment log.
5. End with the gaps and the next steps.

If the application does not start: show the repository and the figures, and say the packaged version was tested on your laptop.

## A.11 Last-day checklist
- [ ] Both registrations (RGUKT form and TensorGo portal) completed before 5 December 2026, 10:00 AM.
- [ ] Application started once on the laptop you will bring, and once on another PC if possible.
- [ ] Pitch rehearsed aloud three times.
- [ ] Each source file explained aloud without notes.
- [ ] The not-built list memorised.

---

# Appendix B: Glossary

| Term | Meaning |
|---|---|
| ASTM E112 | Standard methods for determining average grain size; defines the grain size number G |
| CLAHE | Contrast-limited adaptive histogram equalisation: local contrast boost with a cap on noise amplification |
| Otsu threshold | Automatic threshold that minimises the variance inside the two pixel groups |
| Morphological opening | Erosion followed by dilation; removes specks smaller than the kernel |
| CNN | Convolutional neural network |
| Transfer learning | Fine-tuning a network pretrained on another dataset (here ImageNet) |
| Overfitting | The model memorises the training images and does worse on new ones |
| Early stopping | Stop training when the validation score stops improving |
| Seed | Number that fixes random choices, so a run can be repeated |
| Stratified split | A split that keeps the class proportions in every subset |
| Precision, recall, F1 | Share correct among predictions, share found among true cases, and their harmonic mean |
| Macro-F1 | F1 averaged over classes, each class counted equally |
| Confusion matrix | Table of true classes against predicted classes |
| Softmax | Turns raw scores into probabilities that add to 1 |
| IoU | Intersection over union: overlap of a predicted and a true region |
| mAP | Mean average precision: area under the precision-recall curve, averaged over classes (detection metric, not computed here) |
| ONNX | Open format for exchanging trained models |
| ONNX Runtime | Library that runs ONNX models efficiently on a CPU |
| PyInstaller | Tool that bundles a Python program and its libraries into a Windows executable |
| Domain shift | A model meets data that differs from its training data (new camera, lighting, steel grade) |
| RAG | Retrieval-augmented generation: retrieved documents are added to a language-model prompt |

# Appendix C: Experiment index

The numbers are not consecutive: EXP-002 and EXP-005 were never used because no experiment was run for them (issue #1 is documentation and issue #5 is not done yet).

| ID | Date | Question | Headline result |
|---|---|---|---|
| EXP-001 | 2026-12-04 | Is NEU-DET clean and balanced? | Balanced; 123 second-label images; one duplicate |
| EXP-003 | 2026-12-04 | Does CLAHE help segmentation? | Slightly, under noise and uneven light (+0.02 to +0.04 IoU) |
| EXP-004 | 2026-12-04 | Does the intercept method recover the grain size? | 43.5 µm against a true 40 µm (G 5.75 against 5.99) on a synthetic grid |
| EXP-006 | 2026-12-04 | How good is a small CNN from scratch? | 97.8 % (seed 42); label-noise hypothesis rejected |
| EXP-007 | 2026-12-04 | Does transfer learning help? | 98.6 → 99.6 / 99.8 %, three seeds, about one point, suggestive |
| EXP-008 | 2026-12-04 | Does the deployed model match, and does the package run elsewhere? | Identical on 270 images; clean-PC test passed |
