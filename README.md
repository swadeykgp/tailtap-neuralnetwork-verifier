# Tail-Tap: Certifiable Satellite Change Detection

Research code accompanying **Tail-Tap Verification and Architecture-Verifier Co-Design for Certifiable Change Detection**, by Swarnava Dey, Pallab Dasgupta, and Partha P. Chakrabarti, accepted in IEEE Access (2026).

## Overview

Dense bi-temporal change detection predicts where two co-registered satellite images differ. Under a specified bounded perturbation of both inputs, a formal certificate proves that a selected change prediction remains positive for every admissible perturbation. Tail-Tap propagates interval bounds through the network body and applies tighter linear relaxation only to the downstream computation. A sound upstream enclosure and a sound downstream lower bound preserve the validity of the certificate.

The architecture-verifier co-design component mitigates bound amplification: the studied certification-aware family uses strided convolutions and additive skip connections instead of max pooling and concatenated skips. Model selection considers accuracy, certified coverage, and parameter count. The selected SYSU-CD checkpoint has 164,929 parameters.

## Paper-reported results

At a normalized-input perturbation radius of ε = 0.02:

| Dataset | Certified pixels | Certified images |
| --- | ---: | ---: |
| SYSU-CD | 29.6% | 58.0% |
| OSCD | 57.9% | 86.7% |

Tail-Tap retained 26 of the 27 full CROWN-IBP certificates, with 33.3% less total verification time and 31.3% less peak compute memory on the matched Tesla T4 setup. Full CROWN, optimized CROWN (alpha-CROWN), and Marabou did not complete under the tested software/graph configuration. Their results are unavailable, not zero certificates.

## Repository layout
- `notebooks/tailtap_verifier_comparison_SYSU_revision.ipynb`: original October 2026 matched comparison notebook, preserved unchanged.
- `notebooks/replay_matched_SYSU_radius_audit.ipynb`: new guarded replay adaptation for auditing the perturbation radius using the exact same coordinates and checkpoint.
- `notebooks/historical/`: May 2026 training, architecture, certification and search development code (45 source cells; selective execution required).
- `notebooks/exploratory/`: original Marabou compatibility attempts, not successful benchmark baselines.
- `models/variant_runs/`: original best checkpoints from the seven variant runs, including the exact V05 checkpoint. 
- `results/raw/`: untouched original CPU v1/v2, GPU and Marabou archives, including frozen manifests, JSON protocols, method CSVs and ONNX exports. The older runs are retained for provenance.
- `results/architecture_search/`: original search artifacts, including pickle files and existing plots. Only load pickle files in a trusted environment; their contents were not executed during this audit.
- `scripts/audit_archived_results.py`: dependency-free, read-only integrity and metadata check.
- `docs/ARCHIVE_AUDIT.json`: generated audit of the archived result files.
- `docs/REPRODUCTION_STATUS.md`: detailed limitations and release gates.

## First priority: resolve the matched-comparison radius

1. Obtain SYSU-CD from its original provider under applicable data terms. The notebook expects a ZIP containing `train/time1`, `train/time2`, and `train/label` beneath the dataset root. An existing extracted dataset can be specified using `SYSU_ROOT`.
2. Extract this repository, choose a compatible PyTorch/auto-LiRPA environment, and open `notebooks/replay_matched_SYSU_radius_audit.ipynb`. The original protocol records PyTorch 2.6.0+cu124 and Tesla T4; the exact auto-LiRPA version is not recorded. `requirements-reference.txt` is a dependency guide, not a lockfile.
3. Set `TAILTAP_REPO` to the extracted `TailTap-CD` directory and `SYSU_ZIP` to the dataset archive, using the environment or editing the configuration cell. Start with `TAILTAP_EPS=0.02`. The notebook checks the checkpoint hash, original property coordinates, dataset identity and nominal logits. It records the configured perturbation radius in each result row and uses a separate fresh output directory.
4. Run the successful methods (Full IBP, Full CROWN-IBP, Tail-Tap). The one-property smoke test is isolated from timing. The non-completing methods are optional. Run again in a fresh kernel with `TAILTAP_EPS=0.0001` only for diagnosis. Do not overwrite raw files.
5. Compare the new bound vectors to the archived ones, not just the certificate counts. Retain the outputs, installed versions and GPU details. No live verification run has been performed during this recovery.

To audit the archived CSVs without a GPU or dataset:

```bash
python scripts/audit_archived_results.py
```

## Datasets and models

SYSU-CD (RGB) and Onera Satellite Change Detection (OSCD, multispectral) should be obtained from their original providers. No satellite dataset is redistributed. The exact V05 checkpoint hash is `bddf405212e44cbc2f834a8399f19a3dc6e23129e97bef440fbca9ad4b8aada9`. 

## Citation

If you use this work, please cite:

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
