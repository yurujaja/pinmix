import json

import numpy as np
import pytest
import torch

from pinmix import evaluate, train


def test_sample_labelled_stays_on_labels():
    mask = torch.zeros(2, 50, dtype=torch.bool)
    mask[0, [3, 7]] = True
    index, counts = train.sample_labelled(mask, 100, torch.Generator().manual_seed(0))
    assert set(index[0].tolist()) == {3, 7} and counts.tolist() == [2, 0]


def test_lr_schedule():
    config = train.TrainConfig(data=None, sources=(), out=None)
    assert train.lr_factor(0, config) == pytest.approx(0.1)
    assert train.lr_factor(2, config) == pytest.approx(1.0)
    assert train.lr_factor(40, config) == pytest.approx(0.05)


def test_component_flags():
    _, model_config = train.parse_args(["--data", "d", "--sources", "a", "b", "--out", "o", "--no-guidance"])
    assert not model_config.guidance and model_config.joint_attention


def write_dataset(root, task, classes, n=4, size=40):
    """80 m crops: labels and RGB at 2 m, AlphaEarth at 10 m, DINOv3 at 16 m."""
    info = {
        "task": task,
        "classes": classes,
        "pixel_m": 2.0,
        "batch_size": 2,
        "tune_threshold": task == "segmentation" and classes == 2,
    }
    (root / "dataset.json").write_text(json.dumps(info))
    rng = np.random.default_rng(0)
    for split in ("train", "val", "test"):
        folder = root / split
        folder.mkdir()
        np.save(folder / "rgb.npy", rng.integers(0, 255, (n, 3, size, size), dtype=np.uint8))
        if task == "regression":
            label = rng.uniform(0, 20, (n, size, size)).astype(np.float32)
            label[:, 0] = np.nan
        elif task == "multilabel":
            label = rng.integers(0, 2, (n, classes, size, size)).astype(np.uint8)
        else:
            label = rng.integers(0, classes, (n, size, size)).astype(np.uint8)
            label[:, 0] = 255
        np.save(folder / "label.npy", label)
        np.save(folder / "alphaearth.npy", rng.standard_normal((n, 64, 8, 8)).astype(np.float16))
        np.save(folder / "dinov3.npy", rng.standard_normal((n, 1024, 5, 5)).astype(np.float16))
    np.save(root / "train" / "weights.npy", np.ones(n))
    np.save(root / "test" / "eval_mask.npy", rng.random((n, size, size)) < 0.5)


@pytest.mark.parametrize(
    "task,classes", [("segmentation", 3), ("segmentation", 2), ("regression", 1), ("multilabel", 4), ("damage", 3)]
)
def test_train_resume_and_evaluate(tmp_path, task, classes):
    write_dataset(tmp_path, task, classes)
    run = tmp_path / "run"
    args = [
        "--data",
        str(tmp_path),
        "--sources",
        "alphaearth",
        "dinov3",
        "--out",
        str(run),
        "--workers",
        "0",
        "--train-points",
        "64",
        "--val-points",
        "128",
    ]
    train.main([*args, "--epochs", "1"])
    train.main([*args, "--epochs", "2"])  # resumes from last.pt
    history = json.loads((run / "summary.json").read_text())["history"]
    assert [h["epoch"] for h in history] == [1, 2]
    evaluate.main([str(run), "--workers", "0"])
    evaluate.main([str(run), "--workers", "0", "--all-pixels"])
    masked = json.loads((run / "test_metrics.json").read_text())
    every = json.loads((run / "test_metrics_all_pixels.json").read_text())
    key = "mae" if task == "regression" else "miou"
    assert masked["eval_mask"] and not every["eval_mask"]
    assert masked[key] != every[key]


def test_eval_mask_selects_the_scored_pixels(tmp_path):
    """Masked dense evaluation equals all-pixel evaluation of a dataset whose labels outside the mask are removed."""
    write_dataset(tmp_path, "regression", 1)
    dataset = evaluate.CropDataset(tmp_path, "test", ["alphaearth", "dinov3"])
    model = evaluate.PinMix(dataset.source_channels, 1)
    task = evaluate.build_task(dataset.info)
    loader = torch.utils.data.DataLoader(dataset, batch_size=2)
    masked = evaluate.evaluate_dense(model, loader, task, dataset.extent)
    label = np.where(dataset.eval_mask, dataset.label, np.nan).astype(np.float32)
    np.save(tmp_path / "test" / "label.npy", label)
    np.save(tmp_path / "test" / "eval_mask.npy", np.ones_like(dataset.eval_mask))
    dataset = evaluate.CropDataset(tmp_path, "test", ["alphaearth", "dinov3"])
    loader = torch.utils.data.DataLoader(dataset, batch_size=2)
    every = evaluate.evaluate_dense(model, loader, task, dataset.extent, protocol=False)
    assert masked["mae"] == pytest.approx(every["mae"]) and masked["rmse"] == pytest.approx(every["rmse"])
