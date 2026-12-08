"""Query-wise training.

    python -m pinmix.train --data DATA --sources alphaearth dinov3 --out RUN
    python -m pinmix.evaluate RUN

Every crop is supervised at `train_points` labelled pixel centres, sampled with replacement; crop
losses are weighted by their number of labelled pixels. AdamW, weight decay on weight matrices
only; linear warm-up from 10 % of the learning rate, cosine decay to 5 %; gradient clipping.
After every epoch the head's BatchNorm statistics are recomputed on training crops (the mean over
batches of each batch's statistics) and the model is validated on a fixed sample of labelled
pixels. The best validation checkpoint is kept; early stopping starts at `min_epochs`. A run
resumes from RUN/last.pt.
"""

import argparse
import dataclasses
import json
import logging
import math
import types
import typing
from functools import partial
from pathlib import Path

import torch
from torch.utils.data import DataLoader, RandomSampler, Subset, WeightedRandomSampler

from .data import Crop, CropDataset
from .evaluate import evaluate_points
from .model import Extent, PinMix, PinMixConfig, pixel_centres
from .tasks import Task, build_task

log = logging.getLogger(__name__)


def _help(text: str) -> dict:
    return {"help": text}


@dataclasses.dataclass(frozen=True)
class TrainConfig:
    data: Path = dataclasses.field(metadata=_help("dataset root (see pinmix/data.py)"))
    sources: tuple[str, ...] = dataclasses.field(metadata=_help("source arrays, e.g. alphaearth dinov3"))
    out: Path = dataclasses.field(metadata=_help("run directory"))
    seed: int = 42
    epochs: int = 40
    min_epochs: int = dataclasses.field(default=30, metadata=_help("no early stopping before this epoch"))
    patience: int = dataclasses.field(default=10, metadata=_help("validations without improvement"))
    lr: float = 1e-3
    weight_decay: float = 0.01
    warmup_epochs: float = 2.0
    grad_clip: float = 5.0
    batch_size: int | None = dataclasses.field(default=None, metadata=_help("default: dataset.json"))
    train_points: int = dataclasses.field(default=8192, metadata=_help("supervised points per crop"))
    val_points: int = dataclasses.field(default=16384, metadata=_help("validation points per crop"))
    bn_crops: int = dataclasses.field(default=200, metadata=_help("training crops for BatchNorm statistics"))
    workers: int = 4


@dataclasses.dataclass
class TrainState:
    epoch: int = 0  # epochs completed
    best: float | None = None
    best_epoch: int = 0
    stale: int = 0  # validations since the last improvement
    history: list[dict] = dataclasses.field(default_factory=list)


def lr_factor(epoch: float, config: TrainConfig) -> float:
    """Learning-rate multiplier at a fractional epoch."""
    if epoch < config.warmup_epochs:
        return 0.1 + 0.9 * epoch / config.warmup_epochs
    progress = (epoch - config.warmup_epochs) / max(config.epochs - config.warmup_epochs, 1)
    return 0.05 + 0.95 * 0.5 * (1 + math.cos(math.pi * progress))


def sample_labelled(mask: torch.Tensor, count: int, generator: torch.Generator) -> tuple[torch.Tensor, torch.Tensor]:
    """`count` positions per row of a (B, P) mask, uniformly among its True entries, with replacement.

    Returns the positions (B, count) and the number of True entries per row (B,). A row without
    any True entry gets arbitrary positions; its count of zero removes it from the loss.
    """
    weights = mask.float()
    weights[~mask.any(dim=1)] = 1.0
    return torch.multinomial(weights, count, replacement=True, generator=generator), mask.sum(dim=1)


def training_loss(
    model: PinMix, crop: Crop, task: Task, *, extent: Extent, points_per_crop: int, generator: torch.Generator
) -> tuple[torch.Tensor, float]:
    """Loss of one batch of crops, and its weight (supervised pixels)."""
    target = task.flatten(crop.label)
    index, labelled = sample_labelled(task.labelled(target), points_per_crop, generator)
    points = pixel_centres(index, tuple(crop.label.shape[-2:]), extent)
    logits = model(crop.sources, crop.rgb, extent, points).transpose(1, 2)  # (B, C, N)
    loss, counted = task.loss(logits, task.gather(target, index))
    per_crop = loss.flatten(1).sum(1) / counted.flatten(1).sum(1).clamp_min(1)
    labelled = labelled.float()
    return (per_crop * labelled).sum() / labelled.sum().clamp_min(1), labelled.sum().item()


@torch.no_grad()
def recalibrate_head_norm(
    model: PinMix, loader: DataLoader, *, extent: Extent, points_per_crop: int, generator: torch.Generator
) -> None:
    """Sets the head's BatchNorm running statistics to the mean of per-batch statistics."""
    model.eval()
    device = next(model.parameters()).device
    means, variances = [], []
    for batch in loader:
        crop = batch.to(device)
        points = torch.rand(len(crop.rgb), points_per_crop, 2, device=device, generator=generator)
        points = points * points.new_tensor(extent)
        fused = model.fuse(model.encode(crop.sources, crop.rgb, extent), points).flatten(0, 1).double()
        means.append(fused.mean(0))
        variances.append(fused.var(0))
    model.head_norm.running_mean.copy_(torch.stack(means).mean(0))
    model.head_norm.running_var.copy_(torch.stack(variances).mean(0))


def build_optimizer(model: torch.nn.Module, config: TrainConfig) -> torch.optim.Optimizer:
    params = [p for p in model.parameters() if p.requires_grad]
    groups = [
        {"params": [p for p in params if p.ndim > 1], "weight_decay": config.weight_decay},
        {"params": [p for p in params if p.ndim <= 1], "weight_decay": 0.0},
    ]
    return torch.optim.AdamW(groups, lr=config.lr)


def build_loaders(
    train_set: CropDataset, val_set: CropDataset, config: TrainConfig, pin_memory: bool
) -> tuple[DataLoader, DataLoader, DataLoader]:
    """Training (shuffled, optionally weighted), validation and BatchNorm-statistics loaders."""
    loader = partial(DataLoader, num_workers=config.workers, pin_memory=pin_memory)
    batch_size = config.batch_size or train_set.info.batch_size
    shuffle = torch.Generator().manual_seed(config.seed)
    sampler = (
        WeightedRandomSampler(torch.as_tensor(train_set.weights), len(train_set), generator=shuffle)
        if train_set.weights is not None
        else RandomSampler(train_set, generator=shuffle)
    )
    count = min(config.bn_crops, len(train_set))
    evenly_spaced = [round(i * (len(train_set) - 1) / max(count - 1, 1)) for i in range(count)]
    return (
        loader(train_set, batch_size=batch_size, sampler=sampler),
        loader(val_set, batch_size=1),  # validation samples a different number of points per crop
        loader(Subset(train_set, evenly_spaced), batch_size=batch_size),
    )


def train(config: TrainConfig, model_config: PinMixConfig) -> TrainState:
    torch.manual_seed(config.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    config.out.mkdir(parents=True, exist_ok=True)

    train_set = CropDataset(config.data, "train", config.sources)
    val_set = CropDataset(config.data, "val", config.sources)
    info, extent = train_set.info, train_set.extent
    task = build_task(info)
    model = PinMix(train_set.source_channels, info.classes, model_config).to(device)

    train_loader, val_loader, bn_loader = build_loaders(train_set, val_set, config, pin_memory=device.type == "cuda")
    optimizer = build_optimizer(model, config)
    steps = len(train_loader)
    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lambda step: lr_factor(step / steps, config))
    point_sampler = torch.Generator(device).manual_seed(config.seed + 1)

    state = TrainState()
    if (config.out / "last.pt").exists():
        saved = torch.load(config.out / "last.pt", map_location="cpu")
        model.load_state_dict(saved["model"])
        optimizer.load_state_dict(saved["optimizer"])
        scheduler.load_state_dict(saved["scheduler"])
        state = TrainState(**saved["state"])
        log.info("resuming after epoch %d", state.epoch)
    (config.out / "config.json").write_text(json.dumps(config_dict(config, model_config), indent=1))
    log.info("%d trainable parameters", sum(p.numel() for p in model.parameters() if p.requires_grad))

    for epoch in range(state.epoch + 1, config.epochs + 1):
        if epoch > config.min_epochs and state.stale >= config.patience:
            break
        model.train()
        total, weight = 0.0, 0.0
        for batch in train_loader:
            loss, n = training_loss(
                model,
                batch.to(device),
                task,
                extent=extent,
                points_per_crop=config.train_points,
                generator=point_sampler,
            )
            if not loss.isfinite():
                raise FloatingPointError(f"non-finite training loss in epoch {epoch}")
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), config.grad_clip)
            optimizer.step()
            scheduler.step()
            total, weight = total + loss.item() * n, weight + n

        recalibrate_head_norm(
            model,
            bn_loader,
            extent=extent,
            points_per_crop=config.train_points,
            generator=torch.Generator(device).manual_seed(config.seed + 2),
        )
        metrics = evaluate_points(
            model, val_loader, task, extent=extent, points_per_crop=config.val_points, seed=config.seed + 3
        )
        score = metrics[task.selection]
        improved = state.best is None or (score > state.best if task.maximize else score < state.best)
        if improved:
            state.best, state.best_epoch = score, epoch
            torch.save({"model": model.state_dict(), "epoch": epoch, "validation": metrics}, config.out / "best.pt")
        state.stale = 0 if improved else state.stale + 1
        state.epoch = epoch
        state.history.append({"epoch": epoch, "train_loss": total / max(weight, 1), "validation": metrics})
        torch.save(
            {
                "model": model.state_dict(),
                "optimizer": optimizer.state_dict(),
                "scheduler": scheduler.state_dict(),
                "state": dataclasses.asdict(state),
            },
            config.out / "last.pt",
        )
        log.info("epoch %d  loss %.4f  val %s %.4f", epoch, total / max(weight, 1), task.selection, score)

    summary = {"selection": task.selection, "best": state.best, "best_epoch": state.best_epoch}
    (config.out / "summary.json").write_text(json.dumps(summary | {"history": state.history}, indent=1))
    return state


# --------------------------------------------------------------------------------------------
# Command line: one flag per field of TrainConfig and PinMixConfig.


def config_dict(config: TrainConfig, model_config: PinMixConfig) -> dict:
    train = {k: str(v) if isinstance(v, Path) else v for k, v in dataclasses.asdict(config).items()}
    return {"train": train, "model": dataclasses.asdict(model_config)}


def _add_arguments(parser: argparse.ArgumentParser, cls: type) -> None:
    hints = typing.get_type_hints(cls)
    for field in dataclasses.fields(cls):
        kind, origin = hints[field.name], typing.get_origin(hints[field.name])
        kwargs = {"help": field.metadata.get("help")}
        if field.default is dataclasses.MISSING:
            kwargs["required"] = True
        else:
            kwargs["default"] = field.default
        if kind is bool:
            kwargs["action"] = argparse.BooleanOptionalAction
        elif origin is typing.Literal:
            kwargs["choices"] = typing.get_args(kind)
        elif origin is tuple:
            kwargs |= {"nargs": "+", "type": typing.get_args(kind)[0]}
        elif origin is types.UnionType:  # X | None
            kwargs["type"] = next(t for t in typing.get_args(kind) if t is not type(None))
        else:
            kwargs["type"] = kind
        parser.add_argument("--" + field.name.replace("_", "-"), **kwargs)


def parse_args(argv: list[str] | None = None) -> tuple[TrainConfig, PinMixConfig]:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    _add_arguments(parser.add_argument_group("training"), TrainConfig)
    _add_arguments(parser.add_argument_group("model (disable a component: --no-<switch>)"), PinMixConfig)
    args = vars(parser.parse_args(argv))
    pick = lambda cls: cls(**{f.name: args[f.name] for f in dataclasses.fields(cls)})  # noqa: E731
    config = pick(TrainConfig)
    return dataclasses.replace(config, sources=tuple(config.sources)), pick(PinMixConfig)


def main(argv: list[str] | None = None) -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    train(*parse_args(argv))


if __name__ == "__main__":
    main()
