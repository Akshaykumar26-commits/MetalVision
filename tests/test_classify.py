import cv2
import numpy as np
import torch

from metalvision import classify, data


def test_baseline_output_shape_and_size():
    model = classify.BaselineCNN()
    out = model(torch.zeros(2, 1, 200, 200))
    assert out.shape == (2, len(data.CLASSES))
    assert 50_000 < classify.count_parameters(model) < 200_000


def test_metrics_on_known_predictions():
    y_true = [0, 0, 1, 1, 2, 2]
    y_pred = [0, 1, 1, 1, 2, 0]
    m = classify.compute_metrics(y_true, y_pred)
    assert abs(m["accuracy"] - 4 / 6) < 1e-9
    assert m["confusion_matrix"][0][1] == 1  # one class-0 image predicted as class 1
    assert m["per_class"]["crazing"]["recall"] == 0.5


def test_dataset_shapes_and_normalisation(tmp_path):
    samples = []
    for i in range(4):
        p = tmp_path / f"crazing_{i}.png"
        cv2.imwrite(str(p), np.full((200, 200), 100 + i * 20, dtype=np.uint8))
        samples.append((p, "crazing"))
    mean, std = classify.train_mean_std(samples)
    ds = classify.NeuDataset(samples, mean, std)
    x, y = ds[0]
    assert x.shape == (1, 200, 200) and y == 0
    stacked = torch.stack([ds[i][0] for i in range(4)])
    assert abs(float(stacked.mean())) < 1e-4  # standardised with the same images


def test_augmentation_keeps_range():
    samples = []
    ds = classify.NeuDataset.__new__(classify.NeuDataset)
    ds.gen = torch.Generator().manual_seed(0)
    x = torch.rand(1, 200, 200)
    for _ in range(20):
        y = ds._augment(x)
        assert y.shape == x.shape and float(y.min()) >= 0 and float(y.max()) <= 1


def test_pretrained_architectures_output_shape_without_downloading():
    for name in ("resnet18", "mobilenet_v2"):
        model = classify.build_model(name, pretrained=False)
        model.eval()
        assert model(torch.zeros(2, 1, 200, 200)).shape == (2, len(data.CLASSES))
