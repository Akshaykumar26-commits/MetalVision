MetalVision demo (Windows 10/11, 64-bit)
=========================================

What this is
  A small offline app from a personal project: it classifies hot-rolled steel surface
  defects (6 types) with an AI model, and estimates grain size from a micrograph.
  It needs no internet and no Python.

How to run
  1. Unzip the whole folder anywhere (for example the Desktop).
  2. Open the MetalVision folder and double-click MetalVision.exe.
     Keep the files in that folder together; do not move the .exe on its own.
  3. Tab "Defect classifier": click "Open image...", choose a picture from the
     demo_samples folder (file names start with the true defect type).
  4. Tab "Grain-size analyser": click "Use synthetic example", then "Analyse".
     For a real micrograph enter its scale (micrometres per pixel) first.

If Windows warns "Windows protected your PC"
  The app is not code-signed (it is a student project). Click "More info", then "Run anyway".
  If your antivirus blocks it, add the folder as an exception or run it on your own laptop.

If it does not start
  - Install the "Microsoft Visual C++ Redistributable 2015-2022 (x64)" from Microsoft, then retry.
  - From a Command Prompt in the folder, run:  MetalVision.exe --selftest
    It writes selftest_result.json; "passed": true means the model and libraries load.

What the numbers mean (be careful quoting them)
  - Model: MobileNetV2 fine-tuned on the NEU-DET steel defect images (200x200, 1,800 images).
  - On 270 held-out images this exact model scored 98.9 percent (3 errors). Across 3 training
    runs the average was 99.6 percent, so small differences are noise.
  - It only works on images like the training data; on anything else the answer is not meaningful.
  - Grain size: checked only on a synthetic grid so far (about 9 percent high there);
    comparison with ImageJ on real micrographs is still pending.

The sample images come from the public NEU surface-defect database (Song and Yan, 2013).
Its licence is not stated, so they are for private demonstration only; do not publish them.

Source code and experiment log: https://github.com/Akshaykumar26-commits/MetalVision
