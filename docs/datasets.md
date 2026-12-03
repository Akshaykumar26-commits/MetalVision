# Datasets

## NEU-DET (hot-rolled steel strip surface defects)

| | |
|---|---|
| Content | 1,800 greyscale images, 200 x 200 px, 300 per class |
| Classes | crazing, inclusion, patches, pitted_surface, rolled-in_scale, scratches |
| Annotations | Pascal-VOC XML bounding boxes (several defects per image are common) |
| Original authors | Kechen Song and Yunhui Yan, Northeastern University (NEU), published 2013 |
| Official host | [IEEE DataPort, DOI 10.21227/j84r-f770](https://ieee-dataport.org/documents/neu-det) |
| Copy used here | Kaggle: [NEU Steel Surface Defect Detect Train/Valid Split](https://www.kaggle.com/datasets/sovitrath/neu-steel-surface-defect-detect-trainvalid-split) (1,700 train + 100 valid) |
| Licence | **Unknown** on the Kaggle page. Treat as research-use only: cite the authors, do not redistribute the images. |

The images are **not stored in this repository** (`data/` is git-ignored).

### Download (manual, free Kaggle account)
1. Sign in to Kaggle and open the dataset page above, then click Download.
2. Unzip so the folders sit directly under `data/`:

```
data/
  train_images/        1700 .jpg   (names like crazing_10.jpg, rolled-in_scale_12.jpg)
  train_annotations/   1700 .xml
  valid_images/         100 .jpg
  valid_annotations/    100 .xml
```

3. Verify:

```bash
python -m metalvision.data
```

(run from the repository root with `src` on the path, e.g. `PYTHONPATH=src python -m metalvision.data`; on PowerShell: `$env:PYTHONPATH="src"; python -m metalvision.data`).

### Facts verified on the downloaded copy (2026-12-04)
- 1,800 images, exactly 300 per class; every image has a matching XML; no file appears in both train and valid.
- 3,957 boxes in train and 232 in valid; no annotation is empty.
- Images are stored as 3-channel JPG although they are greyscale.
- The class of an image is its filename prefix (`class_from_filename` in `src/metalvision/data.py`).

### How it is used
- **Classifier (Module 2):** all 1,800 images are re-split with a fixed seed into train/val/test (stratified by class). The provided 100-image validation set is too small for reliable test numbers. The split is saved so results are reproducible.
- **Detector (Module 3):** boxes are converted from VOC XML to YOLO format (issue #9).

### Citation
Song, K. and Yan, Y., "A noise robust method based on completed local binary patterns for hot-rolled steel strip surface defects", *Applied Surface Science*, 2013. (Check the exact reference on the official page before citing in the report.)

## Planned later
- GC10-DET (10 classes of steel-sheet defects) for the domain-shift experiment (Module 6). Several copies exist (Roboflow CC BY 4.0, Zenodo, Hugging Face); counts differ between copies, so record the one used.
- Public etched micrographs for grain-size validation (issue #5). Record source and licence for every image.
