"""Evaluation: dense on the label grid (test), or at a fixed sample of label coordinates (validation).

    python -m pinmix.evaluate RUN_DIR [--split test]

Loads RUN_DIR/config.json and RUN_DIR/best.pt, predicts every label pixel of the split, and writes
RUN_DIR/<split>_metrics.json. The dataset's evaluation protocol applies by default: only pixels of
<split>/eval_mask.npy are scored and, for regression, only targets in `target_range`, with
predictions rounded and clamped as `prediction_decimals` / `prediction_range` say (Open-Canopy:
vegetation and forest mask, heights in [0, 60) m). `--all-pixels` scores every labelled pixel with
raw predictions instead. Binary tasks with `tune_threshold` use the threshold chosen on validation.
Validation (checkpoint selection) always scores all labelled pixels.
"""

import argparse
import json
import logging
from pathlib import Path

import torch
from torch.utils.data import DataLoader

from .data import Crop, CropDataset
from .model import PinMix, PinMixConfig, pixel_centres
from .tasks import Task, build_task

log = logging.getLogger(__name__)


@torch.no_grad()
def evaluate_dense(
    model: PinMix,
    loader: DataLoader,
    task: Task,
    extent: tuple[float, float],
    threshold: float | None = None,
    *,
    protocol: bool = True,
) -> dict[str, float]:
    """Scores predictions at every label pixel; `protocol` applies the dataset's evaluation mask,
    target range and prediction post-processing."""
    model.eval()
    device = next(model.parameters()).device
    metric = task.metric(threshold)
    for batch in loader:
        crop: Crop = batch.to(device)
        logits = model.predict_dense(crop.sources, crop.rgb, extent, tuple(crop.label.shape[-2:])).flatten(2)
        target, band = task.flatten(crop.label), task.boundary(crop.label)
        if protocol:
            logits, target = task.postprocess(logits), task.restrict(target, crop.scored.flatten(1))
        metric.update(logits, target, None if band is None else band.flatten(1))
    return metric.compute()


@torch.no_grad()
def evaluate_points(
    model: PinMix,
    loader: DataLoader,
    task: Task,
    *,
    extent: tuple[float, float],
    points_per_crop: int,
    seed: int,
) -> dict[str, float]:
    """Scores a fixed random sample of labelled pixels: points_per_crop x labelled fraction per crop.

    The loader must yield one crop per batch. The sample depends only on `seed`, so every
    validation of a run sees the same coordinates.
    """
    model.eval()
    device = next(model.parameters()).device
    generator = torch.Generator(device).manual_seed(seed)
    metric = task.metric(sweep=True)
    for batch in loader:
        crop: Crop = batch.to(device)
        target, band = task.flatten(crop.label), task.boundary(crop.label)
        candidates = task.labelled(target)[0].nonzero().squeeze(1)
        count = min(len(candidates), round(points_per_crop * len(candidates) / target.shape[-1]))
        if count == 0:
            continue
        index = candidates[torch.randperm(len(candidates), device=device, generator=generator)[:count]][None]
        points = pixel_centres(index, tuple(crop.label.shape[-2:]), extent)
        logits = model(crop.sources, crop.rgb, extent, points).transpose(1, 2)
        metric.update(logits, task.gather(target, index), None if band is None else band.flatten(1).gather(1, index))
    return metric.compute()


def load_run(run: Path, split: str) -> tuple[PinMix, Task, CropDataset, dict]:
    """Rebuilds a trained run's model (best checkpoint), task and dataset split."""
    config = json.loads((run / "config.json").read_text())
    dataset = CropDataset(Path(config["train"]["data"]), split, config["train"]["sources"])
    model = PinMix(dataset.source_channels, dataset.info.classes, PinMixConfig(**config["model"]))
    checkpoint = torch.load(run / "best.pt", map_location="cpu")
    model.load_state_dict(checkpoint["model"])
    return model, build_task(dataset.info), dataset, checkpoint


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("run", type=Path)
    parser.add_argument("--split", default="test")
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--all-pixels", action="store_true", help="score every labelled pixel with raw predictions")
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")

    model, task, dataset, checkpoint = load_run(args.run, args.split)
    model.to("cuda" if torch.cuda.is_available() else "cpu")
    threshold = checkpoint["validation"].get("threshold") if dataset.info.tune_threshold else None
    loader = DataLoader(dataset, batch_size=1, num_workers=args.workers)
    metrics = evaluate_dense(model, loader, task, dataset.extent, threshold, protocol=not args.all_pixels)
    metrics |= {
        "epoch": checkpoint["epoch"],
        "threshold": threshold,
        "eval_mask": dataset.eval_mask is not None and not args.all_pixels,
    }
    name = f"{args.split}_metrics{'_all_pixels' if args.all_pixels else ''}.json"
    (args.run / name).write_text(json.dumps(metrics, indent=1))
    log.info("%s: %s", args.split, json.dumps(metrics))


if __name__ == "__main__":
    main()
