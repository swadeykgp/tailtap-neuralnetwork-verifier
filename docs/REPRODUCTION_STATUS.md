# Reproduction status — internal author review

## Priority 1: matched verifier radius discrepancy

The exact V05 checkpoint SHA-256 matches all three protocol JSONs. Safe CPU loading (`weights_only=True`) confirms 164,929 state parameters, epoch 8, clean validation global F1 = 0.6376627153, training epsilon = 5e-5, IBP weight = 0.002, and L1 projection tau = 3.0. The T4 and CPU v2 property coordinates agree, and all GPU method rows match the original GPU property keys. The archive reproduces the manuscript's reported 0/27/26 counts and 26-certificate subset, 6.36694 s versus 4.24658 s, and 148.2627 versus 101.8076 MB. However:

| Archive | Protocol / manifest radius | Full IBP row radius | CROWN-IBP / Tail-Tap row radius | Completed-method certificates |
|---|---|---|---|---|
| GPU | 0.02 | 0.02 | 0.0001 | 0 / 27 / 26 |
| CPU v2 | 0.02 | 0.02 | 0.0001 | 0 / 27 / 26 |
| CPU v1 (first 100 method rows only) | 0.002 (whole archive) | 0.02 | 0.02 | 0 / 0 / 0 |

The first 100 method rows in v1 have the same property IDs, filenames and crop coordinates as the GPU run. The overall v1 manifest differs from those rows; all 400 manifest rows specify 0.002, whereas the method CSVs contain a mixture of 0.02 (100) and 0.00002 (300). v1's completion percentage is also inconsistent with its declared 400-property protocol. Do not aggregate v1 or treat it as a clean reference experiment. The median lower bounds for the first 100 v1 CROWN-IBP/Tail-Tap rows are approximately -374.46/-377.93, versus -0.723/-0.907 in the GPU archive. CPU v2 and GPU tight-method lower bounds agree to within about 5.1e-6. This makes a stale field plausible but also makes a changed actual perturbation radius plausible. The recovered original notebook uses the global `EPS` for the bound calculation and copies property-row fields into its CSV, so CSV metadata alone cannot establish the actual executed radius. Do not relabel these records or change the paper's claims based solely on archive inference. Run the guarded replay at both radii; if the paper's stated matched protocol is not reproduced, discuss the appropriate correction with all authors and IEEE.

Failed Full CROWN/alpha-CROWN attempts returned errors; their certificate counts are unavailable. The single-input Marabou parser status records an unsupported Slice operation. The two-input ONNX is present, but no final solver result log was supplied.

## Recovered artifacts and remaining work

| Experiment | Recovered | Still required |
|---|---|---|
| Matched SYSU-CD | Original notebook, exact V05 checkpoint, all three raw archives, 100-property manifest, protocol, new audit replay | Execute radius audit on original dataset; record dependency versions and resolve discrepancy |
| Architecture selection | Seven best variant checkpoints, historical training/search notebook, search progress archive | Confirm exact final search run provenance and any later executed notebooks |
| SYSU-CD full benchmark | Historical code, selected weights, other candidate SYSU weights in author-only folder | Final benchmark/three-seed and fixed-crop analysis scripts, output logs and exact metric denominator |
| OSCD | Four candidate 13-band checkpoints in author-only folder; separate candidate architecture source | Original final OSCD notebook, baseline checkpoint, evaluation logs and exact preprocessing; candidate 200-epoch checkpoint contains 684,481 state tensor elements, not the paper's approximately 628k certifiable variant; must reconcile model identity |
| Synthetic proof of concept | Several toy/EncDec candidate weights in author-only folder | Actual notebook, matched verifier identities, timing and memory logs |
| Marabou | Both notebooks, two ONNX exports, single-input parser status | Two-input final solver log and environment versions |

The manuscript describes a fixed validation-index-0 central 128 × 128 crop and overlap ≥ 0.70, false-positive fraction ≤ 0.05, minimum 4-connected component size ≥ 4. Historical code includes related functions, but its exact final invocation and outputs remain unconfirmed.

## Provenance and limitations

The original October notebooks are preserved unchanged. The historical notebook was reconstructed from the original HTML export; all 45 source code cells retained in order, with a standalone `@title` corrected to a comment. The replay notebook is newly adapted and statically checked, not an original executed result. Original raw result and checkpoint bytes have not been modified. `ARCHIVE_AUDIT.json` is derived solely from CSV and JSON files. No new certification results have been generated. No complete end-to-end reproduction or exact dependency lockfile is available. Author/institutional release approval and licensing remain outstanding. The pickle archives should only be opened in a trusted environment. The author-only directory contains candidate/older weights and original recovery files, and is not intended for public upload.
