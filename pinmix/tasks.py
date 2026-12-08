"""Task losses, decision rules and metrics.

Every task sees predictions and targets with the spatial axes flattened to P positions (pixels of
a map or sampled query points):

    logits  (B, C, P)
    target  (B, P), or (B, K, P) for multi-label
    band    (B, P) boundary mask, or None

Boundary bands are computed on full label maps (`Task.boundary`) and flattened or gathered with
the targets. Metrics: mIoU over the classes present in the targets, IoU of class 1 for binary
tasks, MAE / RMSE / R^2 for regression, and the same scores restricted to a 2-pixel band around
label edges (boundary mIoU, boundary MAE).
"""

import abc
import statistics

import torch
import torch.nn.functional as F

from .data import DatasetInfo

BOUNDARY_PX = 2


def label_boundary(label: torch.Tensor, width: int = BOUNDARY_PX) -> torch.Tensor:
    """Pixels of a (B, H, W) class map within `width` px of a change of label."""
    edge = torch.zeros_like(label, dtype=torch.bool)
    dy = label[:, 1:] != label[:, :-1]
    dx = label[:, :, 1:] != label[:, :, :-1]
    edge[:, 1:] |= dy
    edge[:, :-1] |= dy
    edge[:, :, 1:] |= dx
    edge[:, :, :-1] |= dx
    return F.max_pool2d(edge.unsqueeze(1).float(), 2 * width - 1, 1, width - 1).squeeze(1) > 0


def level_boundary(target: torch.Tensor, level: float, width: int = BOUNDARY_PX) -> torch.Tensor:
    """Pixels of a (B, H, W) regression map within `width` px of the edge of target >= level."""
    above = (target >= level).float().unsqueeze(1)
    k = 2 * width + 1
    band = F.max_pool2d(above, k, 1, width) + F.max_pool2d(-above, k, 1, width)  # dilate - erode
    return (band.squeeze(1) > 0) & target.isfinite()


def _iou(confusion: torch.Tensor) -> tuple[torch.Tensor, float]:
    """Per-class IoU and their mean over the classes present in the targets (rows)."""
    confusion = confusion.double()
    tp = confusion.diag()
    union = confusion.sum(0) + confusion.sum(1) - tp
    iou = tp / union.clamp_min(1)
    present = confusion.sum(1) > 0
    return iou, iou[present].mean().item() if present.any() else 0.0


def _f1(tp: float, fp: float, fn: float) -> float:
    return 2 * tp / (2 * tp + fp + fn) if tp + fp + fn else 0.0


# --------------------------------------------------------------------------------------------
# Metric accumulators


class SegmentationMetric:
    """Confusion matrices on all labelled positions and on the boundary band.

    Binary tasks predict class 1 iff logit_1 - logit_0 > `threshold`; with `sweep`, the IoU of
    class 1 is also tracked for every threshold, and the best one is reported.
    """

    def __init__(self, classes: int, ignore_index: int, threshold: float = 0.0, sweep: bool = False):
        self.classes, self.ignore_index, self.threshold = classes, ignore_index, threshold
        self.confusion = torch.zeros(classes, classes, dtype=torch.long)
        self.band_confusion = torch.zeros_like(self.confusion)
        self.sweep = ThresholdSweep() if sweep else None

    def decide(self, logits: torch.Tensor) -> torch.Tensor:
        if self.classes == 2:
            return (logits[:, 1] - logits[:, 0] > self.threshold).long()
        return logits.argmax(1)

    def update(self, logits: torch.Tensor, target: torch.Tensor, band: torch.Tensor | None) -> None:
        pred, valid = self.decide(logits), target != self.ignore_index
        self.confusion += self._count(pred[valid], target[valid])
        if band is not None:
            self.band_confusion += self._count(pred[valid & band], target[valid & band])
        if self.sweep is not None:
            self.sweep.update((logits[:, 1] - logits[:, 0])[valid], target[valid])

    def _count(self, pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        index = target * self.classes + pred
        return torch.bincount(index, minlength=self.classes**2).view(self.classes, self.classes).cpu()

    def compute(self) -> dict[str, float]:
        iou, miou = _iou(self.confusion)
        out = {"miou": miou, **{f"iou_{c}": v for c, v in enumerate(iou.tolist())}}
        if self.classes == 2:
            out["pos_iou"] = iou[1].item()
        if self.band_confusion.sum():
            out["boundary_miou"] = _iou(self.band_confusion)[1]
        if self.sweep is not None:
            out.update(self.sweep.compute())
        return out


class ThresholdSweep:
    """IoU of class 1 at every threshold on logit_1 - logit_0, from binned margins."""

    def __init__(self, low: float = -12.0, high: float = 12.0, bins: int = 4800):
        self.edges = torch.linspace(low, high, bins + 1)
        self.positives = torch.zeros(bins + 2, dtype=torch.float64)
        self.negatives = torch.zeros(bins + 2, dtype=torch.float64)

    def update(self, margin: torch.Tensor, target: torch.Tensor) -> None:
        index, target = torch.bucketize(margin.float().cpu(), self.edges), target.cpu()
        self.positives += torch.bincount(index[target == 1], minlength=len(self.positives))
        self.negatives += torch.bincount(index[target == 0], minlength=len(self.negatives))

    def compute(self) -> dict[str, float]:
        tp = self.positives.flip(0).cumsum(0).flip(0)[1:]  # margins above each edge
        fp = self.negatives.flip(0).cumsum(0).flip(0)[1:]
        iou = tp / (tp + fp + (self.positives.sum() - tp)).clamp_min(1)
        best = int(iou.argmax())
        return {"threshold": self.edges[best].item(), "pos_iou_tuned": iou[best].item()}


class DamageMetric(SegmentationMetric):
    """xBD-S12 protocol (Dietrich et al., 2025): 0 background, 1 intact, 2 damaged.

    Decision: building iff the background logit is negative; its class is 1 + argmax of the two
    building logits. F1_loc scores building vs background. F1_dmg is the harmonic mean of the
    intact and damaged F1 over ground-truth buildings, from the building logits alone.
    F1_comp = 0.3 F1_loc + 0.7 F1_dmg.
    """

    def __init__(self, ignore_index: int):
        super().__init__(3, ignore_index)
        self.localisation = torch.zeros(3, dtype=torch.long)  # tp, fp, fn
        self.damage = torch.zeros(2, 2, dtype=torch.long)  # true x predicted (intact, damaged)

    def decide(self, logits: torch.Tensor) -> torch.Tensor:
        building = logits[:, 1:].argmax(1) + 1
        return torch.where(logits[:, 0] < 0, building, torch.zeros_like(building))

    def update(self, logits: torch.Tensor, target: torch.Tensor, band: torch.Tensor | None) -> None:
        super().update(logits, target, band)
        valid = target != self.ignore_index
        true, pred = (target > 0) & valid, (self.decide(logits) > 0) & valid
        self.localisation += torch.stack([(pred & true).sum(), (pred & ~true).sum(), (~pred & true).sum()]).cpu()
        index = (target[true] - 1) * 2 + logits[:, 1:].argmax(1)[true]
        self.damage += torch.bincount(index, minlength=4).view(2, 2).cpu()

    def compute(self) -> dict[str, float]:
        d = self.damage.tolist()
        per_class = [_f1(d[k][k], d[1 - k][k], d[k][1 - k]) for k in (0, 1)]
        localisation = _f1(*self.localisation.tolist())
        damage = statistics.harmonic_mean(per_class) if all(per_class) else 0.0
        return {
            **super().compute(),
            "f1_loc": localisation,
            "f1_intact": per_class[0],
            "f1_damaged": per_class[1],
            "f1_dmg": damage,
            "f1_comp": 0.3 * localisation + 0.7 * damage,
        }


class RegressionMetric:
    def __init__(self):
        self.stats = torch.zeros(5, dtype=torch.float64)  # n, sum|e|, sum e^2, sum y, sum y^2
        self.band_stats = torch.zeros(2, dtype=torch.float64)  # n, sum|e|

    def update(self, logits: torch.Tensor, target: torch.Tensor, band: torch.Tensor | None) -> None:
        valid = target.isfinite()
        error = (logits[:, 0] - target).double()
        e, y = error[valid], target[valid].double()
        self.stats += torch.stack(
            [y.new_tensor(e.numel()), e.abs().sum(), e.square().sum(), y.sum(), y.square().sum()]
        ).cpu()
        if band is not None:
            e = error[valid & band]
            self.band_stats += torch.stack([e.new_tensor(e.numel()), e.abs().sum()]).cpu()

    def compute(self) -> dict[str, float]:
        n, abs_error, sq_error, total, sq_total = self.stats.tolist()
        n = max(n, 1.0)
        variance = sq_total - total**2 / n
        out = {
            "mae": abs_error / n,
            "rmse": (sq_error / n) ** 0.5,
            "r2": 1 - sq_error / variance if variance > 0 else float("nan"),
        }
        if self.band_stats[0]:
            out["boundary_mae"] = (self.band_stats[1] / self.band_stats[0]).item()
        return out


class MultilabelMetric:
    """Per-category IoU over known positions; a category is predicted iff its logit > 0."""

    def __init__(self, classes: int, ignore_index: int):
        self.ignore_index = ignore_index
        self.counts = torch.zeros(classes, 3, dtype=torch.long)  # tp, fp, fn

    def update(self, logits: torch.Tensor, target: torch.Tensor, band: torch.Tensor | None) -> None:
        known = target != self.ignore_index
        pred, true = (logits > 0) & known, (target == 1) & known
        dims = (0, 2)
        self.counts += torch.stack(
            [(pred & true).sum(dims), (pred & ~true).sum(dims), (~pred & true).sum(dims)], -1
        ).cpu()

    def compute(self) -> dict[str, float]:
        tp, fp, fn = self.counts.double().unbind(1)
        iou = tp / (tp + fp + fn).clamp_min(1)
        return {"miou": iou.mean().item(), **{f"iou_{c}": v for c, v in enumerate(iou.tolist())}}


Metric = SegmentationMetric | RegressionMetric | MultilabelMetric


# --------------------------------------------------------------------------------------------
# Tasks


class Task(abc.ABC):
    """What a dataset asks for: supervision mask, loss, boundary band, metrics, model selection."""

    selection: str  # validation metric that selects the checkpoint
    maximize: bool = True

    def __init__(self, info: DatasetInfo):
        self.info = info

    def flatten(self, label: torch.Tensor) -> torch.Tensor:
        """Label maps -> (B, P), or (B, K, P) for multi-label."""
        return label.flatten(1)

    def gather(self, target: torch.Tensor, index: torch.Tensor) -> torch.Tensor:
        """Flat targets at positions `index` (B, N)."""
        return target.gather(-1, index)

    def labelled(self, target: torch.Tensor) -> torch.Tensor:
        """(B, P) mask of positions that carry supervision."""
        return target != self.info.ignore_index

    @abc.abstractmethod
    def loss(self, logits: torch.Tensor, target: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Per-position loss and the mask of positions it counts, both shaped like `target`."""

    def boundary(self, label: torch.Tensor) -> torch.Tensor | None:
        """Boundary band of label maps, (B, H, W), or None."""
        return label_boundary(label)

    def restrict(self, target: torch.Tensor, scored: torch.Tensor) -> torch.Tensor:
        """Flat targets with every position outside the (B, P) evaluation mask unlabelled."""
        return target.masked_fill(~scored, self.info.ignore_index)

    def postprocess(self, logits: torch.Tensor) -> torch.Tensor:
        """Predictions as the dataset's evaluation protocol scores them."""
        return logits

    @abc.abstractmethod
    def metric(self, threshold: float | None = None, sweep: bool = False) -> Metric: ...


class Segmentation(Task):
    def __init__(self, info: DatasetInfo):
        super().__init__(info)
        binary = info.classes == 2
        self.selection = ("pos_iou_tuned" if info.tune_threshold else "pos_iou") if binary else "miou"

    def loss(self, logits, target):
        ce = F.cross_entropy(logits, target, ignore_index=self.info.ignore_index, reduction="none")
        return ce, self.labelled(target)

    def metric(self, threshold=None, sweep=False):
        return SegmentationMetric(
            self.info.classes, self.info.ignore_index, threshold or 0.0, sweep and self.info.tune_threshold
        )


class Damage(Segmentation):
    selection = "f1_comp"

    def __init__(self, info: DatasetInfo):
        Task.__init__(self, info)

    def metric(self, threshold=None, sweep=False):
        return DamageMetric(self.info.ignore_index)


class Regression(Task):
    selection, maximize = "mae", False

    def labelled(self, target):
        return target.isfinite()

    def loss(self, logits, target):
        valid = target.isfinite()
        return (logits[:, 0] - target.nan_to_num()).abs() * valid, valid

    def boundary(self, label):
        return level_boundary(label, self.info.boundary_threshold)

    def restrict(self, target, scored):
        if self.info.target_range is not None:
            low, high = self.info.target_range
            scored = scored & (target >= low) & (target < high)
        return target.where(scored, torch.nan)

    def postprocess(self, logits):
        if self.info.prediction_decimals is not None:
            logits = logits.round(decimals=self.info.prediction_decimals)
        if self.info.prediction_range is not None:
            logits = logits.clamp(*self.info.prediction_range)
        return logits

    def metric(self, threshold=None, sweep=False):
        return RegressionMetric()


class Multilabel(Task):
    selection = "miou"

    def flatten(self, label):
        return label.flatten(2)

    def gather(self, target, index):
        return target.gather(-1, index.unsqueeze(1).expand(-1, target.shape[1], -1))

    def restrict(self, target, scored):
        return target.masked_fill(~scored.unsqueeze(1), self.info.ignore_index)

    def labelled(self, target):
        return (target != self.info.ignore_index).any(dim=1)

    def loss(self, logits, target):
        known = target != self.info.ignore_index
        bce = F.binary_cross_entropy_with_logits(logits, target.float().clamp(0, 1), reduction="none")
        return bce * known, known

    def boundary(self, label):
        return None

    def metric(self, threshold=None, sweep=False):
        return MultilabelMetric(self.info.classes, self.info.ignore_index)


def build_task(info: DatasetInfo) -> Task:
    tasks = {"segmentation": Segmentation, "damage": Damage, "regression": Regression, "multilabel": Multilabel}
    return tasks[info.task](info)
