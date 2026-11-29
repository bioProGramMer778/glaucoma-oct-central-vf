# Localizing Central 24-2 Visual Field Defects from Circumpapillary and Wide-Field OCT RNFL

[![Journal Target](https://img.shields.io/badge/Target%20Journal-TVST%20(ARVO)-0A4A7A)](#)
[![Compliance](https://img.shields.io/badge/Reporting-TRIPOD%2BAI%20(27%2F27)-1B7F5C)](docs/TRIPOD_AI_CHECKLIST.md)
[![License: MIT](https://img.shields.io/badge/License-MIT-slate.svg)](LICENSE)

Official reproducible research codebase accompanying the manuscript:

> **Localizing Central 24-2 Visual Field Defects from Circumpapillary and Wide-Field OCT RNFL: Evaluation Pitfalls and Spatial Deep Learning**

This repository evaluates whether peripapillary and wide-field optical coherence tomography (OCT) retinal nerve fiber layer (RNFL) thickness maps localize focal **central 24-2 visual field (VF) defects (<=12 deg)** across **1,888 quality-controlled glaucoma eyes** from three independent public multi-center cohorts (`Harvard-GDP`, `Harvard-GF`, and `Indiana University NFL Perimetry`), audited for cross-release duplication and evaluated strictly under controlled central false-positive (FP) burden.

---

## Key Empirical Findings

| Analysis Stage | Cohort (`N` eyes) | Primary Result & Control | Takeaway |
| :--- | :--- | :--- | :--- |
| **Stage 1: Severity-Matched Pilot** | Harvard-GDP (`165` holdout; `58` pairs) | 8-sector ridge `79.3%` (`46/58`) vs +32 local ring residuals `72.4%` (`-6.9 pp`, `95% CI -19.0 to +5.2`) vs MD template `44.8%` | Coarse 8-sector RNFL carries real spatial signal masked by pointwise MAE (`5.86` vs `4.78 dB`) |
| **Stage 2: Anatomical Projection** | Harvard-GF `test` (`440` eyes) | Jansonius bundle `34.69%` vs straight geometry `34.50%` (`+0.18 pp`, `95% CI -1.19 to +1.48`); central-only discordant `1/49` | Equal-capacity population nerve-fiber projection does not improve single-eye localization |
| **Stage 3: Locked Central & FP Trap** | Harvard-GF `training` (`997` eyes, `1,166` cPos) | At `0.10` cFP/eye: `calibrated_direct 9.78%` vs `raw_td 13.12%` (`-3.34 pp`). At `0.50` whole-field FP/eye: `+17.50 pp` via central FP `+0.220/eye` & peripheral `-21.28 pp` | Whole-field FP budgets invite central FP migration; true evaluation requires fixed central FP burden |
| **Stage 4 & 2B: Ring Granularity** | Harvard (`997`) & Indiana Spectralis (`40`) | Harvard 40-dim `13.55%` vs `13.12%` (`+0.43 pp`); Indiana `8` vs `16` sectors `46.67%` vs `46.67%` (`0.00 pp`) | Circumpapillary circle/ring angular resolution is not the limiting factor across devices |
| **Stage 5 & 2A: Wide-Field 2D CNN** | Harvard-GF `training` (`997`) | `FullMapRNFLNet` 3-seed ensemble **`17.07%`** (`+3.95 pp`, `95% CI +1.31 to +7.70`), `cAUC 0.706` vs `0.627`, mild `MD>=-6` AUC `0.616` vs `0.538`, UN alert share `97.6% -> 47.7%` | Full `2x32x32` spatial coverage recovers inner-rim arcuate signal (`mask_only cAUC 0.512`), plateauing near `62%` within-eye ranking without macular GCIPL |

---

## Repository Layout

```text
glaucoma-oct-central-vf/
├── configs/
│   └── study_config.yaml               # Locked thresholds, QC criteria, seeds, CNN hyperparameters
├── data/
│   └── README.md                       # Public dataset download links & directory layout (data files git-ignored)
├── docs/
│   ├── STUDY_PROTOCOL.md               # Staged hypotheses, primary endpoints, and statistical protocol
│   ├── PUBLIC_DATASET_AUDIT.md         # Cross-release duplicate screening & external dataset eligibility
│   └── TRIPOD_AI_CHECKLIST.md          # Complete 27-item TRIPOD+AI reporting checklist
├── experiments/
│   ├── 01_prepare_indiana.py           # Parse Heidelberg 768-pt Spectralis OCT & 24-2 VFs + laterality audit
│   ├── 02_stage1_pilot_pairs.py        # Severity-matched within-dataset pairing pilot (Harvard-GDP)
│   ├── 03_stage2_anatomical_mapping.py # Jansonius vs straight-line geometry + discordant quadrant test
│   ├── 04_stage3_central_localization.py # Locked central 0.10 cFP/eye, FP trap, MD strata & Indiana transfer
│   ├── 05_stage4_ring_granularity.py   # Narrow-ring angular/radial refinement (8 vs 40 ring features)
│   ├── 06_stage5_widefield_cnn.py      # FullMapRNFLNet 2D CNN training, 72-dim polar & coverage analysis
│   ├── 07_stage5_mechanistic_ablations.py # Mask-only, global-stats, hemifield-scrambled & occlusion probes
│   ├── 08_stage6_robustness_cross_device.py # Multi-seed CNN stability, OOF Platt scaling & 16-sector transfer
│   └── 09_audit_all_stages.py          # End-to-end consistency verification against master audit summary
├── figures/                            # Publication-ready 300 DPI figures (Figures 1-4)
├── results/
│   ├── vf_24_2_grid.csv                # 52-point Humphrey 24-2 anatomical region & eccentricity table
│   ├── master_audit_summary.json       # Verified quantitative summary across Stages 1-6
│   ├── robustness_cross_device.json    # Multi-seed CNN, OOF Platt & Indiana 16-sector summary
│   └── representative_cases.json       # Case selection metrics & sliding 5x5 occlusion statistics
├── scripts/
│   ├── download_harvard_gf.py          # Download Harvard-GF splits with ZIP CRC integrity verification
│   ├── generate_figures.py             # Generate Figures 1-3 from verified JSON/CSV results
│   ├── generate_case_occlusion_figure.py # Compute sliding 5x5 occlusion maps & generate Figure 4
│   └── build_tvst_package.py           # Export TVST submission manuscript, tables, & 300-DPI TIFF figures
└── src/
    └── octvf/
        ├── paths.py                    # Canonical repository path resolver
        ├── vf_geometry.py              # 52-pt 24-2 grid, 8-region partition, hemifield cluster labeling
        ├── anatomy.py                  # Jansonius bundle trajectories, sector extractors & masking
        ├── datasets.py                 # Harvard-GDP/GF/Indiana loaders, QC filters & overlap audit
        ├── evaluation.py               # FROC recall@FP/eye, fixed-threshold transfer, 4000-rep bootstrap
        └── models.py                   # Ridge/logistic baselines & FullMapRNFLNet architecture
```

---

## Setup & Installation

Python `>=3.10` (verified on Python `3.11`) with PyTorch, NumPy, SciPy, Matplotlib, Pillow, NetworkX, Requests, and openpyxl is required:

```bash
pip install -r requirements.txt
pip install -e .
```

Alternatively, set `PYTHONPATH=src` when executing scripts directly from the repository root.

---

## Data Preparation

Raw public datasets are not redistributed in this repository; see [`data/README.md`](data/README.md) and [`docs/PUBLIC_DATASET_AUDIT.md`](docs/PUBLIC_DATASET_AUDIT.md) for source instructions and SHA/duplication audit criteria.

1. Place **Harvard-GDP** NPZ files under `data/Harvard-GDP/`.
2. Download and verify **Harvard-GF** (`test` and `training` splits; `validation` permanently withheld due to cross-release duplication with GDP):
   ```bash
   python scripts/download_harvard_gf.py --splits test training
   ```
3. Place **Indiana University NFL Perimetry** files under `data/Indiana/` and verify Spectralis 768-point laterality & QC alignment:
   ```bash
   python experiments/01_prepare_indiana.py --verify-only
   ```

---

## Reproducing the Staged Pipeline

Execute all locked and exploratory analyses sequentially:

```bash
python experiments/02_stage1_pilot_pairs.py
python experiments/03_stage2_anatomical_mapping.py
python experiments/04_stage3_central_localization.py
python experiments/05_stage4_ring_granularity.py
python experiments/06_stage5_widefield_cnn.py
python experiments/07_stage5_mechanistic_ablations.py
python experiments/08_stage6_robustness_cross_device.py
```

Verify quantitative consistency across all stages against the curated audit manifest (`results/master_audit_summary.json`):

```bash
python experiments/09_audit_all_stages.py
```

Regenerate publication figures and representative single-eye occlusion heatmaps:

```bash
MPLBACKEND=Agg python scripts/generate_figures.py
MPLBACKEND=Agg python scripts/generate_case_occlusion_figure.py
```

---

## Citation & License

Released under the [MIT License](LICENSE). If you build upon the central false-positive burden benchmark, cross-release anti-leakage audit, or `FullMapRNFLNet` codebase, please cite the accompanying *TVST* manuscript and original public data releases (`Harvard-GDP`, `Harvard-GF`, and `Indiana University NFL Perimetry`).
