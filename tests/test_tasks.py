import pytest
import torch

from pinmix.data import DatasetInfo
from pinmix.tasks import DamageMetric, SegmentationMetric, ThresholdSweep, build_task, label_boundary


def test_segmentation_miou_skips_absent_classes():
    metric = SegmentationMetric(classes=3, ignore_index=255)
    target = torch.tensor([[0, 0, 1, 1, 255]])
    logits = torch.nn.functional.one_hot(torch.tensor([[0, 1, 1, 1, 2]]), 3).float().transpose(1, 2)
    metric.update(logits, target, band=None)
    out = metric.compute()
    assert out["iou_0"] == pytest.approx(0.5) and out["iou_1"] == pytest.approx(2 / 3)
    assert out["miou"] == pytest.approx((0.5 + 2 / 3) / 2)  # class 2 absent from the targets


def test_threshold_sweep_finds_separating_margin():
    sweep = ThresholdSweep()
    sweep.update(torch.tensor([-3.0, 1.0, 2.0, 4.0]), torch.tensor([0, 0, 1, 1]))
    out = sweep.compute()
    assert out["pos_iou_tuned"] == 1.0 and 0.99 < out["threshold"] < 2.0


def test_damage_decision_and_scores():
    logits = torch.tensor([[[-1.0, 2.0], [0.5, 0.0], [0.1, 1.0]]])  # (B, 3, P)
    metric = DamageMetric(ignore_index=255)
    assert metric.decide(logits).tolist() == [[1, 0]]
    metric.update(logits, torch.tensor([[1, 2]]), band=None)
    out = metric.compute()
    assert out["f1_loc"] == pytest.approx(2 / 3)
    assert out["f1_comp"] == pytest.approx(0.3 * out["f1_loc"] + 0.7 * out["f1_dmg"])


def test_label_boundary_band():
    label = torch.zeros(1, 8, 8, dtype=torch.long)
    label[:, :, 4:] = 1
    band = label_boundary(label, width=2)
    assert band[0, 0].tolist() == [False, False, True, True, True, True, False, False]


@pytest.mark.parametrize("task", ["segmentation", "regression", "multilabel", "damage"])
def test_loss_counts_only_labelled_positions(task):
    info = DatasetInfo(task=task, classes=1 if task == "regression" else 3, pixel_m=1.0)
    t = build_task(info)
    if task == "regression":
        target = torch.tensor([[1.0, float("nan")]])
    elif task == "multilabel":
        target = torch.tensor([[[1, 255], [0, 255], [1, 255]]], dtype=torch.uint8)
    else:
        target = torch.tensor([[1, 255]])
    loss, counted = t.loss(torch.randn(1, info.classes, 2), target)
    assert counted.flatten(1).any(1).all() and loss[~counted].eq(0).all()
    assert t.labelled(target).tolist() == [[True, False]]


def test_regression_evaluation_protocol():
    """Open-Canopy: scored = eval mask & 0 <= y < 60 m; predictions rounded to 0.1 m, clamped to [0, 500] m."""
    info = DatasetInfo("regression", 1, 1.5, target_range=(0, 60), prediction_range=(0, 500), prediction_decimals=1)
    task = build_task(info)
    target = torch.tensor([[1.0, 70.0, -1.0, 5.0, float("nan")]])
    scored = torch.tensor([[True, True, True, False, True]])
    assert task.restrict(target, scored).isfinite().tolist() == [[True, False, False, False, False]]
    assert task.postprocess(torch.tensor([-0.3, 1.26, 600.0])).tolist() == pytest.approx([0.0, 1.3, 500.0])


@pytest.mark.parametrize("task", ["segmentation", "multilabel"])
def test_restrict_unlabels_outside_the_mask(task):
    info = DatasetInfo(task, 3, 1.0)
    target = torch.ones(1, 3, 4, dtype=torch.long) if task == "multilabel" else torch.ones(1, 4, dtype=torch.long)
    restricted = build_task(info).restrict(target, torch.tensor([[True, False, True, False]]))
    assert build_task(info).labelled(restricted).tolist() == [[True, False, True, False]]
