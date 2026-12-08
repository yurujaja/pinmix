# PinMix: Image-Guided Coordinate-based Fusion of Geospatial Foundation Representations

PinMix combines frozen geospatial embeddings from different sources for high-resolution dense prediction tasks. It uses a high-resolution RGB image to guide which nearby embeddings to read at each query location, while keeping each source on its native grid. This repository provides the PinMix implementation, training and evaluation scripts.

## Setup

PinMix requires Python 3.10 or later.

```bash
git clone https://github.com/yurujaja/pinmix.git
cd pinmix
pip install -e .
```

## Data

The curated datasets and split assignments will be released soon.

To use PinMix with your own data, prepare a dataset directory with a `dataset.json` file and one subdirectory per split. Each split contains `rgb.npy`, `label.npy`, and one array per embedding source. The RGB image, labels, and source grids for a crop must cover the same geographic extent. See [the dataset loader](pinmix/data.py) for array shapes and metadata fields.

### Optional: Extract DINOv3 features

Install the feature extraction dependencies and use an authenticated Hugging Face account with access to the [DINOv3 SAT-493M weights](https://huggingface.co/facebook/dinov3-vitl16-pretrain-sat493m).

```bash
pip install -e ".[features]"
python -m pinmix.features --data /path/to/dataset
```

This writes `dinov3.npy` for each split. Provide arrays for any other sources you plan to use separately.

## Train and evaluate

With `alphaearth.npy` and `dinov3.npy` available in each split, run:

```bash
python -m pinmix.train --data /path/to/dataset --sources alphaearth dinov3 --out runs/pinmix
python -m pinmix.evaluate runs/pinmix
```

Evaluation loads the best checkpoint, runs dense prediction on the test split, and writes `test_metrics.json` to the run directory. It applies the split's `eval_mask.npy` and the scoring settings in `dataset.json` when provided. Run either command with `--help` for available options.

## Tests

```bash
pip install -e ".[test]"
pytest
```

## License

The code is released under the [Apache License 2.0](LICENSE). The DINOv3 weights are distributed under their own license.
