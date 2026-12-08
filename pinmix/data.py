"""Dataset format.

    <root>/dataset.json           DatasetInfo fields
    <root>/<split>/rgb.npy        (N, 3, H, W)     uint8     high-resolution image
    <root>/<split>/label.npy      (N, H, W)        uint8     class ids, `ignore_index` = unlabelled
                                  (N, H, W)        float32   regression targets, NaN = unlabelled
                                  (N, K, H, W)     uint8     multi-label 0 / 1, `ignore_index` = unknown
    <root>/<split>/<source>.npy   (N, C, h, w)     float16   one frozen representation per file
    <root>/<split>/weights.npy    (N,)             float     optional training-crop sampling weights
    <root>/<split>/eval_mask.npy  (N, H, W)        bool      optional evaluation mask: only nonzero pixels
                                                             are scored by dense evaluation (test)

All crops of a dataset have the same size. The label grid defines the crop: H * pixel_m by
W * pixel_m metres, and every source grid covers exactly that extent.
"""

import dataclasses
import json
from collections.abc import Sequence
from pathlib import Path
from typing import Literal, NamedTuple

import numpy as np
import torch

TaskName = Literal["segmentation", "regression", "multilabel", "damage"]


@dataclasses.dataclass(frozen=True)
class DatasetInfo:
    task: TaskName
    classes: int  # output channels; 1 for regression
    pixel_m: float  # label pixel size
    ignore_index: int = 255
    batch_size: int = 8
    boundary_threshold: float = 5.0  # regression: target level whose edge defines the boundary band
    tune_threshold: bool = False  # binary segmentation: pick the decision threshold on validation
    # Regression evaluation protocol (dense evaluation only; Open-Canopy: [0, 60], [0, 500], 1).
    target_range: tuple[float, float] | None = None  # score only targets in [low, high)
    prediction_range: tuple[float, float] | None = None  # clamp predictions before scoring
    prediction_decimals: int | None = None  # round predictions before scoring

    @classmethod
    def load(cls, root: Path) -> "DatasetInfo":
        return cls(**json.loads((Path(root) / "dataset.json").read_text()))


class Crop(NamedTuple):
    sources: list[torch.Tensor]  # (B, C_s, h_s, w_s) each
    rgb: torch.Tensor  # (B, 3, H, W) in [0, 1]
    label: torch.Tensor  # (B, H, W), or (B, K, H, W) for multi-label
    scored: torch.Tensor  # (B, H, W) bool: the evaluation mask, all True without eval_mask.npy

    def to(self, device: torch.device | str) -> "Crop":
        return Crop(
            [s.to(device, non_blocking=True) for s in self.sources],
            *(t.to(device, non_blocking=True) for t in (self.rgb, self.label, self.scored)),
        )


class CropDataset(torch.utils.data.Dataset):
    """Memory-mapped crops of one split; items collate with the default collate function."""

    def __init__(self, root: Path, split: str, sources: Sequence[str]):
        root = Path(root)
        self.info = DatasetInfo.load(root)
        folder = root / split
        self.rgb = np.load(folder / "rgb.npy", mmap_mode="r")
        self.label = np.load(folder / "label.npy", mmap_mode="r")
        self.sources = [np.load(folder / f"{name}.npy", mmap_mode="r") for name in sources]
        weights = folder / "weights.npy"
        self.weights = np.load(weights) if weights.exists() else None
        eval_mask = folder / "eval_mask.npy"
        self.eval_mask = np.load(eval_mask, mmap_mode="r") if eval_mask.exists() else None
        if any(len(a) != len(self.rgb) for a in (self.label, *self.sources)):
            raise ValueError(f"{folder}: arrays disagree on the number of crops")

    @property
    def label_size(self) -> tuple[int, int]:
        return tuple(self.label.shape[-2:])

    @property
    def extent(self) -> tuple[float, float]:
        return tuple(n * self.info.pixel_m for n in self.label_size)

    @property
    def source_channels(self) -> list[int]:
        return [a.shape[1] for a in self.sources]

    def __len__(self) -> int:
        return len(self.rgb)

    def __getitem__(self, i: int) -> Crop:
        label = np.array(self.label[i])
        if label.dtype == np.uint8 and self.info.task != "multilabel":
            label = label.astype(np.int64)
        return Crop(
            sources=[torch.from_numpy(np.array(a[i], dtype=np.float32)) for a in self.sources],
            rgb=torch.from_numpy(np.array(self.rgb[i])).float() / 255,
            label=torch.from_numpy(label),
            scored=(
                torch.ones(self.label_size, dtype=torch.bool)
                if self.eval_mask is None
                else torch.from_numpy(np.asarray(self.eval_mask[i]) != 0)
            ),
        )
