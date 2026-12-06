# TailTap-CD

**Efficient formal robustness verification for dense bi-temporal change detection.**

TailTap-CD is a PyTorch toolkit for training compact, verifier-friendly change detectors and bounding their pixelwise decisions under bounded input perturbations. It implements the Tail-Tap principle: propagate interval bounds through the upstream network, then apply a backward affine relaxation only to the downstream computation. Use it with RGB imagery or preprocessed multispectral image pairs.

## Features

- Compact encoder–decoder with strided convolutions, nearest-neighbor upsampling and additive skips.
- Native PyTorch interval bound propagation (IBP), encoder-tap and head-tap verification, and full-network CROWN-style relaxation.
- Pixelwise lower and upper logit bounds, certified change/no-change masks and explicit unknown masks.
- Differentiable certification-aware training, convolutional L1 norm projection and layerwise interval-width diagnostics.
- Clean F1, certified-mask diagnostics and Pareto selection under parameter budgets.
- Python API, command-line tools, a dataset-free example, and an RGB checkpoint.

## Installation

Python 3.10+ and PyTorch 2.2+ are required. Install a PyTorch build suited to your hardware, then from this repository's root:

```bash
python -m pip install -e .
python examples/quickstart.py
```

The demo uses synthetic inputs and writes output masks and bounds to `outputs/demo/`. No dataset, Google Drive account or external verifier installation is required. On a CUDA-enabled PyTorch installation use `--device cuda`.

## Certify your own images

```bash
tailtap-cd certify --weights models/rgb_base16.pt \
  --time1 before.png --time2 after.png \
  --epsilon 0.0001 --method tailtap --crop 32 \
  --output outputs/certification
```

Remove `--crop` to certify the full image. Use `--positive-only` to evaluate only nominal change predictions, and `--chunk-size 2` to reduce the memory used by backward relaxation. RGB inputs are scaled to [0,1]; both images must be spatially aligned and have dimensions divisible by 4 (depth 2) or 8 (depth 3). `--clip 0 1` optionally restricts perturbations to that input range; the default is an unclipped box. Choose epsilon for your normalization and application.

`bounds.npz` contains logits, lower/upper bounds and the evaluated, certified-change, certified-no-change and unknown masks. PNG masks and `summary.json` are also written. Unevaluated pixels are distinct from evaluated pixels that could not be certified. A certified prediction is stable under the stated perturbation set; it is not necessarily correct against ground truth.

For clean inference only:

```bash
tailtap-cd predict --weights models/rgb_base16.pt \
  --time1 before.png --time2 after.png --output outputs/prediction
```

## Python API

```python
import torch
from tailtap_cd import load_model, Verifier
from tailtap_cd.data import read_image

model = load_model('models/rgb_base16.pt')
x1 = read_image('before.png').unsqueeze(0)
x2 = read_image('after.png').unsqueeze(0)
verifier = Verifier(model)
result = verifier.certify(x1, x2, epsilon=1e-4,
                          method='tailtap', coordinates=[(12, 12), (20, 20)])
print(result.lower[12, 12], result.certified_change[12, 12])
```

Omit `coordinates` for a dense mask. The coordinates are `(row, column)`, relative to the supplied image or crop. A `Verifier` snapshots the current model weights in evaluation mode; recreate it after training or changing weights.

## Train and adapt

Organize co-registered training samples with matching filename stems:

```text
my_data/
  time1/  sample_001.png
  time2/  sample_001.png
  label/  sample_001.png
```

Binary labels use 0/1 or 0/255. Train an RGB model:

```bash
tailtap-cd train --data my_data --channels 3 --base 16 --depth 2 \
  --crop 128 --epochs 10 --epsilon 0.00005 --weight 0.001 \
  --tau 3 --ibp-every 20 --output outputs/training
```

For multispectral data, use aligned `.npy` files with shape `(C,H,W)` and choose `--channels 13 --depth 3` (or other appropriate channel count and supported depth). Set `--scale` to the input divisor used in your pipeline, and `--layout hwc` if necessary. Use identical band order, normalization and spatial preprocessing at training and verification. Raw Sentinel-2 band alignment and geospatial resampling are outside the toolkit.

Training saves best and last weights, validation global F1 history and the deterministic file split. For scene-level remote sensing validation, prepare geographically disjoint splits externally rather than randomly splitting overlapping patches.

## Verification modes

| Mode | Upstream abstraction | Downstream computation |
|---|---|---|
| `ibp` | Intervals throughout | None |
| `tailtap` | Intervals to all encoder skip features | Backward affine relaxation over decoder and head |
| `head` | Intervals to final decoder feature | Exact affine head bound over that box |
| `crown` | Intervals for activation envelopes | Backward affine relaxation through the full network |

The bundled backend is a standalone CROWN-style implementation using fixed ReLU relaxations and interval bounds, not an interface to alpha/beta-CROWN or auto-LiRPA. It supports the included `CertTinyCDNet` architecture only. It computes sound bounds in real arithmetic; floating-point computations are not directed-rounded proofs. Use the default float64 verification, positive decision tolerance, and independent validation before safety-critical use. Verification failures raise exceptions rather than reporting zero coverage.

## Diagnostics and model selection

```bash
tailtap-cd diagnose --weights models/rgb_base16.pt \
  --time1 before.png --time2 after.png --epsilon 0.01 \
  --output outputs/diagnostics
```

For model selection, train candidates using different widths and regularization settings, then use `examples/select_candidates.py` on a held-out dataset to compute clean F1, sampled certified-change coverage and parameter count, obtain the nondominated frontier, and choose a model subject to a parameter budget.

See [Usage guide](docs/USAGE.md) for the full interface, normalization, metrics and tuning guidance, and [Design notes](docs/DESIGN.md) for the implementation and mathematics.

## Citation

The toolkit is based on:

Swarnava Dey, Pallab Dasgupta, and Partha P. Chakrabarti, “Tail-Tap Verification and Architecture-Verifier Co-Design for Certifiable Change Detection,” *IEEE Access*, 2026.

```bibtex
@article{dey2026tailtap,
  author={Dey, Swarnava and Dasgupta, Pallab and Chakrabarti, Partha P.},
  journal={IEEE Access}, 
  title={Tail-Tap Verification and Architecture-Verifier Co-Design for Certifiable Change Detection}, 
  year={2026},
  volume={},
  number={},
  pages={1-1},
  keywords={Modeling;Architecture;Certification;Computer architecture;Tail;Signal detection;Pixel;Cleaning;Training;Uncertainty;Certified robustness;change detection;formal verification;remote sensing},
  doi={10.1109/ACCESS.2026.3759332}
}
```

## Development

```bash
python -m pip install -e '.[dev]'
pytest -q
```

The repository contains no satellite datasets. Obtain SYSU-CD, OSCD or other imagery from the original providers under their respective terms.
