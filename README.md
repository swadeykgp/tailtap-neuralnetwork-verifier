# Tail-Tap: Certifiable Satellite Change Detection

Research code accompanying **Tail-Tap Verification and Architecture-Verifier Co-Design for Certifiable Change Detection**, by Swarnava Dey, Pallab Dasgupta, and Partha P. Chakrabarti, accepted in IEEE Access (2026).

> **Author-review candidate — not ready for public release.** The exact selected SYSU-CD checkpoint, frozen 100-property manifest and archived result logs have been recovered. The radius metadata of the archived matched comparison is internally inconsistent; see [archive audit](docs/REPRODUCTION_STATUS.md) before interpreting or releasing these results. Full end-to-end experiment coverage remains incomplete.

## Overview

Dense bi-temporal change detection predicts where two co-registered satellite images differ. Under a specified bounded perturbation of both inputs, a formal certificate proves that a selected change prediction remains positive for every admissible perturbation. Tail-Tap propagates interval bounds through the network body and applies tighter linear relaxation only to the downstream computation. A sound upstream enclosure and a sound downstream lower bound preserve the validity of the certificate.

The architecture-verifier co-design component mitigates bound amplification: the studied certification-aware family uses strided convolutions and additive skip connections instead of max pooling and concatenated skips. Model selection considers accuracy, certified coverage, and parameter count. The selected SYSU-CD checkpoint has 164,929 parameters.

## Paper-reported results

At a normalized-input perturbation radius of ε = 0.02:

| Dataset | Certified pixels | Certified images |
| --- | ---: | ---: |
| SYSU-CD | 29.6% | 58.0% |
| OSCD | 57.9% | 86.7% |

These are the manuscript's benchmark metrics; they are not the fraction of the 100 selected clean-positive properties. Consult the article for the exact sampling and aggregation protocol.

The paper reports a matched verifier study with a single SYSU-CD checkpoint, 100 clean-positive pixel properties, a 128 × 128 center crop, and ε = 0.02. The recovered GPU archive reproduces the published counts and resource summaries, but its per-property epsilon fields are inconsistent with the protocol. The following table is a transcription of the paper-reported aggregate, not independent validation at that radius.

| Method | Certified properties | Time (s) | Peak compute memory (MB) |
| --- | ---: | ---: | ---: |
| Full IBP | 0/100 | 2.81 | 47.44 |
| Full CROWN-IBP | 27/100 | 6.37 | 148.26 |
| Tail-Tap | 26/100 | 4.25 | 101.81 |

Tail-Tap retained 26 of the 27 full CROWN-IBP certificates, with 33.3% less total verification time and 31.3% less peak compute memory on the matched Tesla T4 setup. Full CROWN, optimized CROWN (alpha-CROWN), and Marabou did not complete under the tested software/graph configuration. Their results are unavailable, not zero certificates.

**Audit caution:** The T4 archive protocol and property manifest specify 0.02. The Full IBP rows specify 0.02, whereas the Full CROWN-IBP and Tail-Tap rows specify 0.0001. The same inconsistency occurs in the CPU v2 archive. An older run’s corresponding first 100 properties, labeled 0.02, yield zero certificates for all three completing methods. A fresh matched run is required to determine whether this is stale CSV metadata or a genuine radius/configuration mismatch. No archived value has been changed.

## Repository layout

- `notebooks/tailtap_verifier_comparison_SYSU_revision.ipynb`: original October 2026 matched comparison notebook, preserved unchanged.
- `notebooks/replay_matched_SYSU_radius_audit.ipynb`: new guarded replay adaptation for auditing the perturbation radius using the exact same coordinates and checkpoint.
- `notebooks/historical/`: recovered May 2026 training, architecture, certification and search development code (45 source cells; selective execution required).
- `notebooks/exploratory/`: original Marabou compatibility attempts, not successful benchmark baselines.
- `models/variant_runs/`: original best checkpoints from the seven variant runs, including the exact V05 checkpoint. These are provided for author review, subject to release approval.
- `results/raw/`: untouched original CPU v1/v2, GPU and Marabou archives, including frozen manifests, JSON protocols, method CSVs and ONNX exports. The older runs are retained for provenance, not pooled with the paper-reported comparison.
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

SYSU-CD (RGB) and Onera Satellite Change Detection (OSCD, multispectral) should be obtained from their original providers. No satellite dataset is redistributed. The exact V05 checkpoint hash is `bddf405212e44cbc2f834a8399f19a3dc6e23129e97bef440fbca9ad4b8aada9`. The full author-review bundle contains additional candidate weights separately; these are not yet mapped to the paper's final OSCD and synthetic experiments. Do not upload the sibling `author_only` directory to a public repository. A final source/weight license is pending author and institutional approval.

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

The DOI, volume and article/page details should be added from the final IEEE Xplore record once confirmed.

## License

Code release license is pending author/institutional approval. No open-source license has been assumed. Third-party code, datasets and dependencies retain their respective terms.
