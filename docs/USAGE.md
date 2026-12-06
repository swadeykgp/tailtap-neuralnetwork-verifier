# Usage and tuning

## Input contract

The model accepts `x1, x2` with shape `(N,C,H,W)`, float values in the same units used during training, and identical spatial alignment. Depth 2 requires height/width divisible by 4; depth 3 by 8. Ordinary image files are loaded as RGB /255. Use `.npy` arrays for multispectral or calibrated floating-point imagery; set the input scale and layout explicitly. Masks are 2D binary arrays. Neither automatic image registration nor band resampling is performed. To process large scenes, split into tiles with an application-specific context/overlap strategy; certificates concern the actual tile inputs and the tile model output, not a hypothetical full-scene evaluation.

## CLI

Run `tailtap-cd --help` and `tailtap-cd <command> --help` for all options. If the console script is not available, use `python -m tailtap_cd` instead.

- `predict`: nominal mask and logits.
- `certify`: lower/upper bounds and masks. `--positive-only` limits the evaluated coordinates; all other pixels are marked unevaluated. Add `--ground-truth mask.png` for ground-truth diagnostics.
- `diagnose`: JSON list of true interval widths by graph node.
- `train`: fit a compact architecture using BCE and a positive-change IBP margin penalty; save validation-selected and final checkpoints.

For custom data pipelines use `CertTinyCDNet`, `train_epoch`, `certified_loss`, `project_conv_l1`, and `Verifier` directly. The `PairedDataset` and `split_dataset` helpers are optional. For training on GPU, move the model to the same device as `train_epoch`. `save_model` writes a tensor-only state dictionary with architecture configuration; `load_model` also accepts compatible legacy checkpoints with a `model_state_dict` field and optional `core.` prefix. Only load files from trusted sources.

## Certification contract

For each scalar of both acquisitions, the independent perturbation is bounded by epsilon in the normalized input representation. The optional `clip=(lo,hi)` intersects that box with the declared data range. It requires nominal values to be within the range. Registration errors, geometric transformations, distribution shifts, temporal label uncertainty and unknown calibration are not certified by this property.

The model emits one logit per pixel. Lower bound > tolerance with positive nominal logit indicates a certified change; upper bound < -tolerance with negative nominal logit indicates certified no-change. Every other evaluated coordinate is unknown. Unevaluated positions have NaN bounds. A bound crossing zero is inconclusive, not evidence of an adversarial example. Ground-truth accuracy is a separate question. Computations are float64 by default; tolerance is a decision buffer, not a formal guarantee against floating-point error.

A dense backward pass has cost proportional to the number of output specifications. Start with a small crop or sparse coordinates, then scale the chunk size with available memory. `ibp` propagates all pixel bounds together and can be used for inexpensive screening. On GPU choose `Verifier(model, device='cuda')`. Errors such as OOM or nonfinite bounds abort the operation; reduce the chunk size or crop, rather than interpreting failures as uncertified predictions.

## Training controls

| Setting | Meaning |
|---|---|
| `base` | Initial channel width; larger models may fit better but can increase bound growth. |
| `depth` | 2 or 3 downsampling stages; controls resolution and receptive field. |
| `epsilon` (training) | Radius for differentiable IBP regularization, independent of evaluation radius. |
| `weight` | Weight of positive-label lower-margin hinge penalty; zero gives BCE-only training. |
| `ibp_every` | Apply bound penalty every k batches; 1 evaluates every batch. |
| `tau` | Per-filter convolutional L1 projection radius; constrains weight magnitudes. |
| `lr`, `epochs`, `batch-size` | Standard optimization controls. |

Use validation data for candidate selection and a distinct test set for final evaluation. Use scene-level splits for geographically overlapping data. For a strict validation workflow use your own loaders and the Python API.

## Model selection

After training candidate checkpoints, execute:

```bash
python examples/select_candidates.py --data heldout_data \
  --weights outputs/a/best.pt outputs/b/best.pt --epsilon 0.0001 \
  --max-params 250000 --crop 32 --probe 16
```

The script samples up to `--probe` nominal positive pixels per image independently for each model with the same seed, calculates their certified fraction, and selects the highest clean global F1 on the feasible Pareto frontier, with coverage as a tie-breaker. This is a screening measure, not a matched-property verifier comparison. For strict comparisons use the same fixed coordinates, images, epsilon, preprocessing and weights. If a candidate has no nominal positive predictions, coverage is undefined and it is excluded from selection. The Python `evaluate_dataset` function accepts `pixels_per_image=None` to evaluate all nominal positive pixels. Its `coverage` denominator is evaluated nominal-positive pixels.

## Mask diagnostics

`mask_metrics` reports the certified-change count, its fraction of all image pixels, overlap relative to the nominal change set, minimum 4-connected component size and component count. With a ground-truth mask it adds the fraction of certified-change pixels outside ground-truth change and nominal F1. Empty-set ratios use denominator max(1, count); interpret them with counts. These diagnostics characterize the already-certified mask and do not strengthen the formal guarantee. For sparse evaluation the all-pixel fraction reflects only the evaluated subset, not a dense coverage estimate.
