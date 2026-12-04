# MetalVision: interview guide

Everything here comes from this repository. If a number is not in `docs/experiments_log.md`, do not say it.

## 1. The pitch

**30 seconds.** (Adapt the second sentence to what you really observed at the plant or in your lab work; only say what is true.) "I'm a metallurgy student. In my coursework and at the Vizag steel plant I came across inspection that still depends on people judging images by eye. So I built MetalVision, a small toolkit that does two of those jobs with code: it classifies surface defects on hot-rolled steel strip with a CNN, and it estimates grain size from a micrograph using the ASTM linear-intercept method. I measured everything on held-out data, and I log my failed ideas as well as the results."

**2 minutes: add these four points.**
1. *Data:* the public NEU-DET set, 1,800 greyscale images, 6 defect types, 300 each. Before training I checked it and found 123 images that contain a second defect type, and one duplicate image, which I removed so it could not sit in both train and test.
2. *Models:* a small CNN trained from scratch as a baseline, then ImageNet-pretrained ResNet18 and MobileNetV2. I ran 3 seeds each on one fixed split: 98.6% for the baseline and about 99.6-99.8% for the pretrained models on 270 test images. I treat that as "about one point better, suggestive", not proof.
3. *Delivery:* I exported the model to ONNX, checked it gives identical predictions to PyTorch, and packaged an offline Windows app you can run without Python.
4. *Honest gaps:* grain-size is only checked on a synthetic grid so far, the YOLO detector and the LLM assistant are planned and not built.

## 2. What exists and what does not

| Module | Status | Evidence |
|---|---|---|
| Dataset checks and EDA | **Built** | `docs/datasets.md`, EXP-001, `results/eda_*` |
| Grain-size analyser (CLAHE, Otsu, intercept, ASTM G) | **Built, validated on synthetic only** | EXP-003, EXP-004 |
| Defect classifier: baseline, ResNet18, MobileNetV2, 3 seeds | **Built** | EXP-006, EXP-007, `results/classifier_comparison.md` |
| ONNX export, desktop app, Windows .exe | **Built** | EXP-008 |
| Validation of grain size against ImageJ (issue #5) | **Not done** | needs your own ImageJ readings |
| Synthetic Voronoi grain test (issue #11) | **Not done** | |
| Augmentation study (issue #8) | **Not done** | |
| YOLO detector, mAP (issues #9, #10) | **Not done** | do not claim any mAP |
| LLM defect-report assistant, RAG, prompt evaluation | **Not built** | do not claim prompt-engineering project experience from this repo |

## 3. The numbers, and exactly how to say them

| Claim | Number | Say it like this |
|---|---|---|
| Baseline CNN, 98k parameters | 98.6 ± 0.9% test accuracy (3 seeds) | "about 98.6%, from 97.8 to 99.6 depending on the seed" |
| MobileNetV2 pretrained | 99.6 ± 0.6% | "about 99.6%" |
| ResNet18 pretrained | 99.8 ± 0.4% | "about 99.8%; I can't separate it from MobileNetV2" |
| The demo model | 98.9% (267 of 270) | "this one run, which I picked before seeing the other seeds" |
| Grain size on a synthetic grid | 43.5 um vs true 40 um (+9%), G 5.75 vs 5.99 | "a bias I traced to the test image itself, not yet checked on real micrographs" |

Always add: **270 test images, one fixed split, 3 seeds.** One image is 0.37 percentage points, so differences under about 1-2 points are noise. Never say "99.8% accurate" without that context.

## 4. Five-minute live demo

Prepare: the zip is at `C:\MetalVision-build\MetalVision-demo-win64.zip` on your laptop (92 MB; copy it to a USB stick or your own cloud storage). Unzip it and open `MetalVision.exe` once before the interview to make sure it starts. `README_DEMO.txt` inside the zip has troubleshooting steps.

1. **(30 s)** Show the window header: model name and "held-out test accuracy 98.9% (270 images, one run)". Say what that means.
2. **(90 s)** *Defect classifier tab.* Open 2-3 images from `demo_samples` (file names start with the true class). Point at the probability bars. Then, if you want to show the limits, open a **non-steel image** (a phone photo): it will still give an answer, often a confident one, which is exactly the point. Read out the note on the screen: the model only knows NEU-style images, and it has no "none of the above" class.
3. **(90 s)** *Grain-size tab.* "Use synthetic example", Analyse. Explain red = detected boundaries, 184 crossings, mean intercept 43.5 um, G 5.75. Say the truth is 40 um / G 5.99 and why it reads high.
4. **(60 s)** Switch to GitHub: closed issues, merged pull requests, `docs/experiments_log.md`. Open EXP-001 and EXP-006.
5. **(30 s)** Close with the gaps list from section 2 and what you would do next.

**If the .exe will not run** (blocked by antivirus or SmartScreen): click "More info" then "Run anyway"; otherwise show the repo and the figures in `results/`, and say the packaged version was tested on your laptop. Do not improvise numbers.

## 5. Design decisions and why

- **Why re-split the data:** the copy you downloaded has only 100 validation images. I pooled all 1,800, removed the duplicate, and made a stratified 70/15/15 split with a fixed seed, saved in `splits/neu_seed42.json` so anyone can reproduce it.
- **Why the test set is touched once:** the best epoch is chosen on validation; test is evaluated one time at the end. Otherwise the test score is optimistic.
- **Why standardise with train statistics only:** using test statistics would leak information.
- **Why 3 seeds:** one run can be lucky. My first baseline run (97.8%) was the lowest of three.
- **Why MobileNetV2 for the demo:** 2.2 M parameters, 9 MB, fast on a CPU. I used the seed-42 run because it was fixed first, not the best one.
- **Why ONNX Runtime:** the packaged app needs no PyTorch, so it is 92 MB zipped instead of several hundred.
- **Why CLAHE then Otsu:** CLAHE evens contrast in small tiles; Otsu picks the threshold that best separates dark boundaries from the background, with no manual threshold.

## 6. Stories that show real work (use them for "tell me about a problem")

1. **A guess I disproved.** From the EDA, 6.8% of images contain a second defect. I assumed the classifier's errors came from those images. I checked: all 19 such images in the test set were classified correctly and all 6 errors were single-defect images. I corrected the log instead of leaving the wrong explanation.
2. **A bias I explained.** The grain-size code read 9% high on my synthetic grid. The cause was test lines landing inside full-length boundary rows of the fake image, which a real micrograph does not have. I logged it as a limitation rather than tuning it away.
3. **Data quality before modelling.** Found a byte-identical duplicate image and removed it before splitting.
4. **A misleading metric.** Training accuracy was measured with dropout on, so the train-minus-validation gap was negative and meaningless. I wrote that down in the log and planned the augmentation study to measure it properly.
5. **Engineering details.** Fixed a Windows text-encoding bug that garbled the "±" sign; moved the build outside OneDrive; ran a smoke test on a relocated copy with Python removed from the path.

## 7. Likely questions and answers

### Computer vision and deep learning
- **What is overfitting, and how did you check?** The model memorises training images and does worse on new ones. You see training loss falling while validation loss stalls or rises. I used a separate validation set and early stopping. (Caveat: my train accuracy was measured with dropout on, so I did not use it as a measure of the gap.)
- **Why transfer learning?** Pretrained networks already know edges and textures from ImageNet; fine-tuning needs less data and converged in 1-8 epochs against 16-24 from scratch.
- **Train, validation, test?** Train fits the weights, validation chooses settings and the stopping epoch, test is touched once for the final number.
- **Precision, recall, F1?** Precision = correct among what I predicted as this class; recall = correct among all true images of this class; F1 is their harmonic mean. Macro-F1 averages over classes, treating each equally.
- **What is a confusion matrix?** Rows are true classes, columns predicted. Mine showed the errors going into `inclusion`.
- **IoU, mAP?** *(Concept only, I have not built the detector.)* IoU = overlap area / union area of a predicted and a true box. A detection counts as correct above an IoU threshold (often 0.5). Average precision is the area under the precision-recall curve for one class; mAP averages it over classes.
- **What loss did you use?** Cross-entropy on the softmax outputs.
- **What is softmax?** Turns raw scores into probabilities that sum to 1. The app flags confidence below 70% as uncertain.
- **What is batch normalisation / dropout?** BN normalises activations per batch for stable training; dropout randomly switches off units during training to reduce overfitting.
- **What would fail in a real factory?** Different cameras, lighting and steel grades (domain shift), new defect types, and class imbalance. My model was trained on one dataset, and I have not tested another one.
- **Why is 100% test accuracy suspicious?** With 270 images a few lucky seeds can reach it. The task is nearly saturated and the test set is small, so I report the mean over seeds.
- **How is the ONNX model verified?** Same predictions as PyTorch on all 270 test images, maximum score difference 1.5e-5.

### Image processing and metallurgy
- **What does CLAHE do?** Contrast-limited adaptive histogram equalisation: equalises contrast in small tiles and caps the amplification so noise is not blown up.
- **How does Otsu work?** It tries every threshold and picks the one that minimises the combined variance inside the two pixel groups.
- **How do you get the ASTM grain size number?** Count boundary crossings along test lines; mean intercept = total line length / crossings; `G = -6.6457 log10(l in mm) - 3.298`. Halving the grain size adds 2 to G.
- **How would you validate it on real micrographs?** Measure the same images by hand in ImageJ with the same method, then report the mean absolute error in G. That is issue #5 and it is not done yet.
- **Link the defects to rolling.** Rolled-in scale: oxide pressed into the surface during hot rolling. Inclusions: non-metallic particles from steelmaking that get elongated by rolling. Scratches: mechanical contact with rolls or guides. Pitting: local surface attack or scale removal. (Connect these to what you saw at the Special Bar Mill; say only what you actually observed.)
- **Your internship?** Reheating, rolling, sizing and cooling at the Special Bar Mill; how temperature and rolling affect microstructure. Be specific about what you personally did.

### Prompt engineering and LLMs (the TensorGo prompt-engineer role)
This repo contains **no LLM component yet**. If asked, answer from concepts and say so:
- **Temperature, top-p, top-k, max tokens?** Temperature rescales the probability distribution (lower is more deterministic); top-p keeps the smallest set of tokens whose probability adds to p; top-k keeps the k most likely tokens; max tokens caps the output length.
- **What is RAG?** Retrieve relevant documents (via embeddings in a vector store) and put them into the prompt so the model answers from them, which reduces hallucination.
- **Prompt injection?** Untrusted text that tries to override the instructions; mitigate with role separation, input handling, output validation and refusing to follow instructions found in data.
- **How would you evaluate an LLM?** A labelled test set; measure accuracy/F1, JSON validity, hallucination rate and consistency across runs. "That is the module I planned next; I have not built it yet."

### Behavioural
- **Weaknesses?** "I'm early in my programming experience. I had only used Python in college labs, so I leaned on an AI coding assistant to move faster, and I'm making sure I can explain and re-derive every part."
- **Why this project?** It connects my degree (characterisation, rolling, heat treatment) to AI, and every step is measured.
- **What would you do next?** Finish the ImageJ validation, test on a second dataset, train YOLO for localisation, add the LLM report assistant.

## 8. Be honest about how it was built

You worked with an AI coding assistant. If asked, say so plainly: you chose the problem and the data, ran the experiments, read the logs and corrected explanations that turned out wrong, and you can walk through every file. Do **not** claim you wrote everything alone. Before the interview, open each file in `src/metalvision/` and practise explaining it without notes. TensorGo's own notice says the online assessment must be done without AI help: do that assessment yourself.

## 9. Resume lines

Safe **now** (with these exact limits):
- "Built a PyTorch pipeline for 6-class hot-rolled steel defect classification (NEU-DET, 1,800 images, seeded stratified split): from-scratch CNN 98.6% vs ImageNet-pretrained ResNet18/MobileNetV2 99.6-99.8% test accuracy (270 held-out images, 3 seeds)."
- "Exported the model to ONNX (identical predictions on all test images) and packaged an offline Windows desktop app (OpenCV, ONNX Runtime, Tkinter, PyInstaller)."
- "Implemented ASTM E112 linear-intercept grain-size measurement in OpenCV with unit tests; validated on synthetic images, real-micrograph validation in progress."

Do **not** put on the resume until it exists: mAP or YOLO results, any LLM / RAG / prompt-evaluation claim, "validated against ImageJ".

## 10. Where things are

| To show | Open |
|---|---|
| The story of every experiment | `docs/experiments_log.md` |
| The model comparison table | `results/classifier_comparison.md` |
| Data findings | `results/eda_samples.png`, `results/eda_boxes.png`, EXP-001 |
| Confusion matrix and curves | `results/baseline_cnn/`, `results/resnet18_seed42/` |
| Grain-size code | `src/metalvision/grain.py` |
| Training code | `src/metalvision/classify.py` |
| The split | `splits/neu_seed42.json`, `src/metalvision/split.py` |
| The app | `src/metalvision/app.py`, `src/metalvision/infer.py` |
| Git history | GitHub: closed issues, merged pull requests |

## 11. Preparation checklist

- [ ] Both registrations done (RGUKT form and TensorGo portal) before **5 Dec, 10:00 AM**.
- [ ] Run the .exe on the laptop you will bring, and on a second PC if you can.
- [ ] Say the 2-minute pitch out loud three times.
- [ ] Explain each source file in `src/metalvision/` without looking.
- [ ] Re-derive `G = -6.6457 log10(l_mm) - 3.298` and explain every symbol.
- [ ] Practise the five stories in section 6.
- [ ] Memorise the gaps list in section 2, so you are never surprised by a question about YOLO or LLMs.
