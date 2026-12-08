import pytest
import torch

from pinmix.model import (
    EncodedSource,
    PinMix,
    PinMixConfig,
    joint_window_attention,
    pixel_centres,
    window_indices,
    window_size,
)

EXTENT = (120.0, 120.0)


def inputs(batch=2):
    torch.manual_seed(0)
    sources = [torch.randn(batch, 64, 12, 12), torch.randn(batch, 1024, 8, 8)]  # 10 m, 15 m cells
    return sources, torch.rand(batch, 3, 96, 96)


def test_window_size():
    assert window_size(70, 10) == 7  # AlphaEarth
    assert window_size(70, 16) == 5  # DINOv3 on 1 m imagery
    assert window_size(70, 24) == 3  # DINOv3 on 1.5 m imagery


def test_window_is_centred_and_clipped():
    points = torch.tensor([[[5.0, 5.0], [55.0, 35.0]]])
    ids, valid = window_indices(points, (10, 10), (100.0, 100.0), 3)
    assert valid[0, 0].sum() == 4  # corner cell: 2 x 2 of the window inside the crop
    assert ids[0, 1, 4] == 5 * 10 + 3  # window centre = cell (5, 3)


def test_token_correction_balances_sources():
    """With uninformative scores, each source receives half the attention, whatever its window."""

    def source(value, cells):
        tokens = torch.full((1, cells * cells, 8), float(value))
        grid = tokens.transpose(1, 2).unflatten(2, (cells, cells))
        return EncodedSource(grid, torch.zeros_like(tokens), tokens, window_size(70, EXTENT[0] / cells))

    small, large = source(0.0, 4), source(1.0, 24)  # 30 m cells: 3 x 3 window; 5 m cells: 15 x 15
    query, points = torch.zeros(1, 1, 8), torch.tensor([[[60.0, 60.0]]])
    balanced = joint_window_attention(query, [small, large], points, EXTENT, heads=2, token_correction=True)
    assert torch.allclose(balanced, torch.full_like(balanced, 0.5))
    raw = joint_window_attention(query, [small, large], points, EXTENT, heads=2, token_correction=False)
    assert torch.allclose(raw, torch.full_like(raw, 15**2 / (15**2 + 3**2)))


@pytest.mark.parametrize(
    "switch",
    [
        {},
        {"guidance": False},
        {"joint_attention": False},
        {"token_correction": False},
        {"value_refinement": False},
        {"head": "mlp"},
    ],
)
def test_component_switches_run(switch):
    sources, rgb = inputs()
    model = PinMix([64, 1024], 5, PinMixConfig(**switch)).eval()
    assert model(sources, rgb, EXTENT, torch.rand(2, 50, 2) * 120).shape == (2, 50, 5)
    assert model.predict_dense(sources, rgb, EXTENT, (24, 24)).shape == (2, 5, 24, 24)


def test_single_source():
    sources, rgb = inputs()
    assert PinMix([64], 3).eval()(sources[:1], rgb, EXTENT, torch.rand(2, 10, 2) * 120).shape == (2, 10, 3)


def test_dense_equals_queries_at_pixel_centres():
    sources, rgb = inputs(batch=1)
    model = PinMix([64, 1024], 3).eval()
    dense = model.predict_dense(sources, rgb, EXTENT, (24, 24), chunk=100)
    index = torch.tensor([[0, 37, 575]])
    queried = model(sources, rgb, EXTENT, pixel_centres(index, (24, 24), EXTENT))
    assert torch.allclose(dense.flatten(2)[0, :, index[0]].T, queried[0], atol=1e-5)


def test_checkpointed_chunks_match_one_pass():
    sources, rgb = inputs()
    points = torch.rand(2, 30, 2) * 120
    outputs, grads = [], []
    for chunk in (7, 0):
        torch.manual_seed(1)
        model = PinMix([64, 1024], 3, PinMixConfig(dropout=0.0, checkpoint_chunk=chunk)).train()
        out = model.fuse(model.encode(sources, rgb, EXTENT), points)
        out.square().sum().backward()
        outputs.append(out)
        grads.append(model.mappers[1].linear[1].weight.grad)
    assert torch.allclose(*outputs, atol=1e-6)
    assert torch.allclose(*grads, atol=1e-5)
