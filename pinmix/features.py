"""Frozen DINOv3 SAT-493M ViT-L/16 features for every crop of a dataset.

    python -m pinmix.features --data DATA [--splits train val test]

Writes <split>/dinov3.npy, (N, 1024, H/16, W/16) float16. Each crop is one input image,
normalised with the model's statistics; the class and register tokens are dropped.
"""

import argparse
import logging
import os
from pathlib import Path

import numpy as np
import torch

from .model import RGB_MEAN, RGB_STD

MODEL_ID = "facebook/dinov3-vitl16-pretrain-sat493m"

log = logging.getLogger(__name__)


@torch.inference_mode()
def extract(root: Path, splits: list[str], batch_size: int = 8) -> None:
    from transformers import AutoModel  # noqa: PLC0415 (optional dependency)

    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = AutoModel.from_pretrained(MODEL_ID).eval().to(device)
    patch = model.config.patch_size
    mean = torch.tensor(RGB_MEAN, device=device).view(1, 3, 1, 1)
    std = torch.tensor(RGB_STD, device=device).view(1, 3, 1, 1)
    for split in splits:
        rgb = np.load(root / split / "rgb.npy", mmap_mode="r")
        h, w = rgb.shape[2] // patch, rgb.shape[3] // patch
        final = root / split / "dinov3.npy"
        tmp = final.with_name("dinov3.npy.tmp")  # a killed job must not leave a valid-looking, zero-padded file
        out = np.lib.format.open_memmap(
            tmp, mode="w+", dtype=np.float16, shape=(len(rgb), model.config.hidden_size, h, w)
        )
        for start in range(0, len(rgb), batch_size):
            x = torch.from_numpy(np.array(rgb[start : start + batch_size])).to(device).float() / 255
            with torch.autocast(device, dtype=torch.bfloat16, enabled=device == "cuda"):
                tokens = model(pixel_values=(x - mean) / std).last_hidden_state[:, -h * w :]
            out[start : start + len(x)] = tokens.float().unflatten(1, (h, w)).permute(0, 3, 1, 2).cpu().numpy()
        out.flush()
        log.info("%s: %s", split, out.shape)
        del out
        os.replace(tmp, final)


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--splits", nargs="+", default=["train", "val", "test"])
    parser.add_argument("--batch-size", type=int, default=8)
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    extract(args.data, args.splits, args.batch_size)


if __name__ == "__main__":
    main()
