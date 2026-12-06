# Design and extension points

## Network

`model.py` implements the additive-skip encoder–decoder. Two observations are concatenated across channels, followed by a two-convolution stem, stride-2 convolutional downsampling and two-convolution encoder blocks. The decoder upsamples with nearest-neighbor interpolation, convolves, adds the corresponding skip feature and refines with two convolutions. A 1×1 convolution emits a signed change logit. Each convolutional feature block uses ReLU; no pooling, normalization or concatenated decoder skip is required.

The depth-2 RGB architecture matches the recovered V05 network, including module names and 164,929 parameters for width 16. The supplied `models/rgb_base16.pt` contains the trained weights, with optimizer state removed. A depth-3 variant supports wider multispectral pipelines. This package uses a native PyTorch backend rather than the original experimental auto-LiRPA wrappers, and the training and inference interfaces have been consolidated for independent use.

## Bound graph

`bounds.py` explicitly mirrors the supported model graph. Each node retains lower/upper interval tensors. For an affine convolution with weights W and bias b, split weights into positive and negative parts:

```
lower = W+ * lower_in + W- * upper_in + b
upper = W+ * upper_in + W- * lower_in + b
```

Here `*` denotes convolution. ReLU and nearest-neighbor interpolation preserve coordinate order; addition sums the interval endpoints. A skip add is represented as a node with two parents.

The Tail-Tap frontier consists of **all encoder features consumed by the decoder**, including skip features; the deepest feature alone would be an incomplete interface. Each tap coordinate is bounded independently, which discards upstream correlations but encloses every attainable activation. The head-only frontier is the last decoder feature map.

For a requested pixel specification, the verifier propagates affine coefficients backwards through the downstream graph. Convolutions use their linear adjoints, nearest-neighbor upsampling uses a block sum, and additive skips distribute coefficients to both parents. For an unstable ReLU with interval l < 0 < u, the upper line has slope u/(u-l) and intercept -l*u/(u-l); the lower line is either 0 or identity, chosen by interval geometry. Stable ReLUs are exact. For a lower bound, positive coefficients use the lower line, negative coefficients the upper line. At the frontier, minimize the resulting affine expression over the product of intervals using the sign of each coefficient. For an upper bound, apply the same method to the negated output. The resulting interval is intersected with the full IBP interval.

In exact arithmetic, each affine relaxation and box minimization is conservative, so any strictly positive lower bound implies the change prediction remains positive over the entire specified input set. The analogous negative upper bound guarantees no-change. The implementation does not certify numerical rounding error. It performs nominal-containment and finite-value checks and defaults to double precision.

## Training

`training.py` applies BCE with logits plus the weighted mean positive-label hinge penalty `max(0, -lower)`. IBP is differentiable and uses the same live model parameters as nominal inference, allowing the penalty to backpropagate. Every optimizer step may be followed by per-output-filter L1 rescaling. No copied verifier graph is needed during training. Certification at evaluation time is independent of the training radius.

## Adaptation

- Change channel count, base width and depth using `CertTinyCDNet`.
- Adjust training settings through `certified_loss` or `train_epoch`.
- Compare `ibp`, `tailtap`, `head`, and `crown` to choose an operating point.
- Use `diagnostics` to examine where actual interval widths grow, rather than nominal feature ranges.
- Use `pareto_front` and `select_model` to select among evaluated candidates.

The native verifier is intentionally restricted to the provided architecture. To add new graph operations, implement both their forward interval transfer and a sound backward relaxation/adjoint, then add correctness tests. Merely adding a layer to the forward network without changing the bound graph would invalidate its certificates. The generic Tail-Tap principle applies to other architectures only when the upstream enclosure and downstream relaxation are independently sound and the tap includes all information required downstream.
