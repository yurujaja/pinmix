"""PinMix: image-guided coordinate-based fusion of frozen geospatial representations.

For a query location x (metres on the crop) and frozen sources s, each on its own grid:

    q_x     = psi_I(i_x) + psi_q([psi_s(f_s(x))]_s)                     query
    k_{s,t} = psi_s(f_{s,t}) + psi_{I,s}(i_{s,t})                        keys
    a_{s,t} = softmax_{s,t}(q_x . k_{s,t} / sqrt(d_h) - log |T_s(x)|)    joint attention
    r_x     = sum_{s,t} a_{s,t} v_{s,t}                                  fused read
    f_fuse  = r_x + FFN(r_x),   prediction = head(BatchNorm(f_fuse))

T_s(x) is the window of source s's cells around x that spans `window_m` metres.

Coordinates: a crop covers `extent = (height_m, width_m)`; points are (y, x) in metres from its
top-left corner. Every grid (labels, image, each source) covers the whole crop, so cell (i, j)
of an h x w grid is centred at ((i + 0.5) * height_m / h, (j + 0.5) * width_m / w).
"""

import dataclasses
import math
from collections.abc import Sequence
from typing import Literal

import torch
import torch.nn.functional as F
from torch import nn
from torch.utils.checkpoint import checkpoint

Extent = tuple[float, float]

# DINOv3 SAT-493M image statistics; they normalise the guidance image on every dataset.
RGB_MEAN = (0.430, 0.411, 0.296)
RGB_STD = (0.213, 0.156, 0.143)


@dataclasses.dataclass(frozen=True)
class PinMixConfig:
    """Architecture. Each boolean switch turns one component off when False."""

    width: int = 128  # d
    heads: int = 4
    window_m: float = 70.0
    low_rank: int = 64  # sources wider than `low_rank_above` map through this rank
    low_rank_above: int = 256
    value_hidden: int = 64
    ffn_hidden: int = 128
    dropout: float = 0.1
    head: Literal["linear", "mlp"] = "linear"
    guidance: bool = True  # image terms in queries and keys
    joint_attention: bool = True  # False: one query and softmax per source, outputs concatenated
    token_correction: bool = True  # the -log|T_s(x)| term
    value_refinement: bool = True  # False: v = psi_s(f)
    checkpoint_chunk: int = 1024  # training queries per recomputed chunk (0: no checkpointing)


# --------------------------------------------------------------------------------------------
# Coordinates


def pixel_centres(index: torch.Tensor, size: tuple[int, int], extent: Extent) -> torch.Tensor:
    """Centres in metres of flat cell indices of an h x w grid: (...) -> (..., 2)."""
    rows, cols = index.div(size[1], rounding_mode="floor"), index.remainder(size[1])
    return torch.stack(((rows + 0.5) * (extent[0] / size[0]), (cols + 0.5) * (extent[1] / size[1])), dim=-1)


def sample_bilinear(grid: torch.Tensor, points: torch.Tensor, extent: Extent) -> torch.Tensor:
    """Reads a (B, C, h, w) grid at points (B, N, 2) -> (B, N, C)."""
    coords = (points / points.new_tensor(extent) * 2 - 1).flip(-1)  # grid_sample wants (x, y)
    values = F.grid_sample(grid, coords.unsqueeze(1), mode="bilinear", padding_mode="border", align_corners=False)
    return values.squeeze(2).transpose(1, 2)


def window_size(window_m: float, cell_m: float) -> int:
    """Smallest odd number of cells spanning `window_m` (70 m: 7 cells at 10 m, 5 at 16 m)."""
    cells = max(1, math.ceil(window_m / cell_m - 1e-6))
    return cells if cells % 2 else cells + 1


def window_indices(
    points: torch.Tensor, size: tuple[int, int], extent: Extent, window: int
) -> tuple[torch.Tensor, torch.Tensor]:
    """T_s(x): the window x window cells centred on the cell containing each point.

    Returns flat cell indices (B, N, window**2), clamped into the grid, and a mask of the same
    shape that is False for cells outside the crop.
    """
    upper = torch.tensor(size, device=points.device)
    centre = torch.floor(points / (points.new_tensor(extent) / upper)).long()
    steps = torch.arange(window, device=points.device) - window // 2
    offsets = torch.stack(torch.meshgrid(steps, steps, indexing="ij"), dim=-1).reshape(-1, 2)
    cells = centre.unsqueeze(2) + offsets  # (B, N, K, 2)
    valid = ((cells >= 0) & (cells < upper)).all(dim=-1)
    cells = cells.clamp_min(0).minimum(upper - 1)
    return cells[..., 0] * size[1] + cells[..., 1], valid


# --------------------------------------------------------------------------------------------
# Modules


class GuideBlock(nn.Module):
    """ConvNeXt-style residual block, initialised as the identity."""

    def __init__(self, width: int, kernel: int = 5, expansion: int = 2):
        super().__init__()
        self.block = nn.Sequential(
            nn.Conv2d(width, width, kernel, padding=kernel // 2, groups=width),
            nn.GroupNorm(8, width),
            nn.Conv2d(width, expansion * width, 1),
            nn.GELU(),
            nn.Conv2d(expansion * width, width, 1),
        )
        nn.init.zeros_(self.block[-1].weight)
        nn.init.zeros_(self.block[-1].bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x + self.block(x)


class GuideEncoder(nn.Module):
    """psi_I: RGB in [0, 1], (B, 3, H, W) -> (B, 64, H/2, W/2)."""

    channels = 64

    def __init__(self, stem: int = 32, blocks: int = 2):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(3, stem, 3, padding=1),
            nn.GroupNorm(8, stem),
            nn.GELU(),
            nn.Conv2d(stem, self.channels, 2, stride=2),
            nn.GroupNorm(8, self.channels),
            *(GuideBlock(self.channels) for _ in range(blocks)),
        )
        self.register_buffer("mean", torch.tensor(RGB_MEAN).view(1, 3, 1, 1), persistent=False)
        self.register_buffer("std", torch.tensor(RGB_STD).view(1, 3, 1, 1), persistent=False)

    def forward(self, rgb: torch.Tensor) -> torch.Tensor:
        return self.net((rgb - self.mean) / self.std)


class SourceMapper(nn.Module):
    """psi_s: LayerNorm and a linear map, factorised through `rank` channels if given."""

    def __init__(self, in_channels: int, width: int, rank: int | None = None):
        super().__init__()
        self.norm = nn.LayerNorm(in_channels)
        if rank:
            self.linear = nn.Sequential(nn.Linear(in_channels, rank, bias=False), nn.Linear(rank, width))
            nn.init.orthogonal_(self.linear[0].weight)
        else:
            self.linear = nn.Linear(in_channels, width)

    def forward(self, tokens: torch.Tensor) -> torch.Tensor:
        return self.linear(self.norm(tokens))


class ValueRefiner(nn.Module):
    """v = e + MLP(DWConv3x3(LN(e))) on the source grid; initialised as v = e."""

    def __init__(self, width: int, hidden: int):
        super().__init__()
        self.norm = nn.LayerNorm(width)
        self.spatial = nn.Conv2d(width, width, 3, padding=1, groups=width)
        self.mlp = nn.Sequential(nn.Linear(width, hidden), nn.GELU(), nn.Linear(hidden, width))
        nn.init.zeros_(self.mlp[-1].weight)
        nn.init.zeros_(self.mlp[-1].bias)

    def forward(self, tokens: torch.Tensor, size: tuple[int, int]) -> torch.Tensor:
        grid = self.norm(tokens).transpose(1, 2).unflatten(2, size)
        return tokens + self.mlp(self.spatial(grid).flatten(2).transpose(1, 2))


@dataclasses.dataclass
class EncodedSource:
    """One source after psi_s, kept on its own grid."""

    grid: torch.Tensor  # (B, d, h, w), psi_s(f), read bilinearly for the query
    keys: torch.Tensor  # (B, h * w, d)
    values: torch.Tensor  # (B, h * w, d)
    window: int  # side of T_s(x) in cells


@dataclasses.dataclass
class EncodedCrop:
    """Everything that does not depend on the query points, computed once per crop."""

    extent: Extent
    sources: list[EncodedSource]
    image_query: torch.Tensor | None  # (B, d, H/2, W/2), psi_I


def joint_window_attention(
    query: torch.Tensor,
    sources: Sequence[EncodedSource],
    points: torch.Tensor,
    extent: Extent,
    *,
    heads: int,
    token_correction: bool,
) -> torch.Tensor:
    """One softmax over the windows of all `sources`, then the weighted read. (B, N, d) -> (B, N, d)."""
    q = query.unflatten(-1, (heads, -1))  # (B, N, h, d_h)
    batch = torch.arange(query.shape[0], device=query.device)[:, None, None]
    scores, values = [], []
    for source in sources:
        ids, valid = window_indices(points, source.grid.shape[-2:], extent, source.window)
        k = source.keys[batch, ids].unflatten(-1, (heads, -1))  # (B, N, K, h, d_h)
        score = torch.einsum("bnhc,bnkhc->bnkh", q, k) * q.shape[-1] ** -0.5
        if token_correction:
            score = score - valid.sum(-1, keepdim=True).clamp_min(1).log().unsqueeze(-1)
        scores.append(score.masked_fill(~valid.unsqueeze(-1), float("-inf")))
        values.append(source.values[batch, ids].unflatten(-1, (heads, -1)))
    weights = torch.cat(scores, dim=2).softmax(dim=2)
    return torch.einsum("bnkh,bnkhc->bnhc", weights, torch.cat(values, dim=2)).flatten(2)


class PinMix(nn.Module):
    """Fuses frozen sources at arbitrary query points.

    Args:
      source_channels: channels of each frozen source, in the order they are passed.
      num_outputs: classes (segmentation, multi-label) or 1 (regression).
      config: architecture and component switches.
    """

    def __init__(self, source_channels: Sequence[int], num_outputs: int, config: PinMixConfig = PinMixConfig()):
        super().__init__()
        self.config = config
        width, n = config.width, len(source_channels)
        self.mappers = nn.ModuleList(
            SourceMapper(c, width, config.low_rank if c > config.low_rank_above else None) for c in source_channels
        )
        self.query_mixer = nn.Sequential(nn.LayerNorm(n * width), nn.Linear(n * width, width))  # psi_q
        self.guide = GuideEncoder() if config.guidance else None
        if config.guidance:
            self.guide_query = nn.Conv2d(GuideEncoder.channels, width, 1)
            self.guide_keys = nn.ModuleList(nn.Conv2d(GuideEncoder.channels, width, 1) for _ in range(n))
        self.value_refiners = (
            nn.ModuleList(ValueRefiner(width, config.value_hidden) for _ in range(n))
            if config.value_refinement
            else None
        )
        self.ffn = nn.Sequential(
            nn.LayerNorm(width), nn.Linear(width, config.ffn_hidden), nn.GELU(), nn.Linear(config.ffn_hidden, width)
        )
        self.dropout = nn.Dropout(config.dropout)
        fused = width if config.joint_attention else n * width
        self.head_norm = nn.BatchNorm1d(fused)
        self.head = (
            nn.Linear(fused, num_outputs)
            if config.head == "linear"
            else nn.Sequential(nn.Linear(fused, width), nn.GELU(), nn.Linear(width, num_outputs))
        )

    def encode(self, sources: Sequence[torch.Tensor], rgb: torch.Tensor, extent: Extent) -> EncodedCrop:
        """Maps every source on its own grid and builds its keys and values.

        Args:
          sources: one (B, C_s, h_s, w_s) tensor per source, each covering the crop.
          rgb: (B, 3, H, W) guidance image in [0, 1].
          extent: crop extent in metres.
        """
        image = self.guide(rgb) if self.guide is not None else None
        encoded = []
        for s, features in enumerate(sources):
            size = tuple(features.shape[-2:])
            cell_m = extent[0] / size[0]
            if not math.isclose(cell_m, extent[1] / size[1], rel_tol=1e-6):
                raise ValueError(f"source {s} has non-square cells: grid {size}, extent {extent}")
            mapped = self.mappers[s](features.flatten(2).transpose(1, 2))
            keys = mapped
            if image is not None:  # image evidence pooled over each token's footprint
                pooled = self.guide_keys[s](F.adaptive_avg_pool2d(image, size))
                keys = mapped + pooled.flatten(2).transpose(1, 2)
            values = self.value_refiners[s](mapped, size) if self.value_refiners is not None else mapped
            encoded.append(
                EncodedSource(
                    grid=mapped.transpose(1, 2).unflatten(2, size),
                    keys=keys,
                    values=values,
                    window=window_size(self.config.window_m, cell_m),
                )
            )
        image_query = self.guide_query(image) if image is not None else None
        return EncodedCrop(tuple(extent), encoded, image_query)

    def query(self, crop: EncodedCrop, points: torch.Tensor, only: int | None = None) -> torch.Tensor:
        """Query at `points`. `only` keeps a single source's descriptor (used without joint attention)."""
        descriptors = [sample_bilinear(s.grid, points, crop.extent) for s in crop.sources]
        if only is not None:
            descriptors = [d if s == only else torch.zeros_like(d) for s, d in enumerate(descriptors)]
        q = self.query_mixer(torch.cat(descriptors, dim=-1))
        if crop.image_query is not None:
            q = q + sample_bilinear(crop.image_query, points, crop.extent)
        return q

    def fuse(self, crop: EncodedCrop, points: torch.Tensor) -> torch.Tensor:
        """f_fuse at points (B, N, 2) -> (B, N, d), or (B, N, n_sources * d) without joint attention.

        In training, chunks of points are recomputed in the backward pass to bound memory.
        """
        chunk = self.config.checkpoint_chunk
        if self.training and torch.is_grad_enabled() and chunk:
            return torch.cat(
                [checkpoint(self._fuse, crop, part, use_reentrant=False) for part in points.split(chunk, dim=1)],
                dim=1,
            )
        return self._fuse(crop, points)

    def _fuse(self, crop: EncodedCrop, points: torch.Tensor) -> torch.Tensor:
        n = len(crop.sources)
        groups = [list(range(n))] if self.config.joint_attention else [[s] for s in range(n)]
        outputs = []
        for group in groups:
            only = None if self.config.joint_attention else group[0]
            r = joint_window_attention(
                self.query(crop, points, only),
                [crop.sources[s] for s in group],
                points,
                crop.extent,
                heads=self.config.heads,
                token_correction=self.config.token_correction,
            )
            outputs.append(r + self.dropout(self.ffn(r)))
        return torch.cat(outputs, dim=-1)

    def predict(self, fused: torch.Tensor) -> torch.Tensor:
        """Task head: (B, N, d) -> (B, N, num_outputs); BatchNorm runs over all points."""
        return self.head(self.head_norm(fused.flatten(0, 1)).view_as(fused))

    def forward(
        self, sources: Sequence[torch.Tensor], rgb: torch.Tensor, extent: Extent, points: torch.Tensor
    ) -> torch.Tensor:
        """Logits at points (B, N, 2) -> (B, N, num_outputs)."""
        return self.predict(self.fuse(self.encode(sources, rgb, extent), points))

    @torch.no_grad()
    def predict_dense(
        self,
        sources: Sequence[torch.Tensor],
        rgb: torch.Tensor,
        extent: Extent,
        size: tuple[int, int],
        chunk: int = 32768,
    ) -> torch.Tensor:
        """Logits at every pixel centre of an (H, W) output grid -> (B, num_outputs, H, W)."""
        crop = self.encode(sources, rgb, extent)
        points = pixel_centres(torch.arange(size[0] * size[1], device=rgb.device), size, extent)
        points = points.expand(rgb.shape[0], -1, -1)
        logits = torch.cat([self.predict(self.fuse(crop, part)) for part in points.split(chunk, dim=1)], dim=1)
        return logits.transpose(1, 2).unflatten(2, size)
