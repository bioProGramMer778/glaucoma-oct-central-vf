# Study Protocol & Statistical Analysis Plan

## 1. Study Design and Confirmatory-vs-Exploratory Governance

This multi-center retrospective secondary-data investigation was structured into **locked confirmatory stages (Stages 1–3)** and **exploratory mechanistic/robustness extensions (Stages 4–6)**:

| Stage | Scientific Question | Cohort Role (`n` QC eyes) | Primary Analysis Mode |
| :--- | :--- | :--- | :--- |
| **Stage 1** | Does coarse circumpapillary RNFL localize regional VF asymmetry within severity-matched eye pairs? | Harvard-GDP (`245` dev / `165` holdout; `58` pairs) | Confirmatory pilot |
| **Stage 2** | Does equal-capacity Jansonius nerve-fiber bundle projection outperform straight-line geometry? | Harvard-GDP (`411`) -> Harvard-GF `test` (`440`) | Confirmatory contrast |
| **Stage 3** | Can circumpapillary OCT detect central 24-2 defects (`<=12 deg`) at a locked central false-positive (FP) budget of `0.10` central FP/eye, and why do whole-field budgets mislead? | Combined 5-fold dev (`851` eyes) -> Untouched Harvard-GF `training` (`997` eyes) & Indiana Spectralis (`40` eyes) | **Locked Primary Endpoint** |
| **Stage 4** | Is circumpapillary angular/radial ring granularity (`8` vs `40` ring features) the bottleneck? | Combined dev (`851`) -> Held-out GF `training` (`997`) | Exploratory reanalysis |
| **Stage 5** | Does 100% wide-field 2D spatial deep learning (`FullMapRNFLNet`, `2x32x32`) surpass circumpapillary rings, and via which anatomical regions? | Combined dev (`851`) -> Held-out GF `training` (`997`) | Exploratory + Mechanistic ablations |
| **Stage 6** | Are 2D CNN gains reproducible across seeds & leak-free OOF Platt scaling, and does `16`-sector Spectralis transfer alter Indiana performance? | Harvard-GF `training` (`997`) & Indiana (`40`) | Robustness & cross-device check |

---

## 2. Structural Quality Control (QC) Criteria

Every candidate eye from `Harvard-GDP`, `Harvard-GF`, and `Indiana University` was screened deterministically before modeling (`src/octvf/datasets.py`):

1. **Optic Disc Localization**: Centroid of central valid-mask boundary or missing-thickness core (`disc_center_max_offset_px <= 36.0` px from image center).
2. **Peripapillary Ring Coverage**: Standard peripapillary annulus (`55.0 <= r < 85.0` px) partitioned into 32 subsectors (8 angular sectors x 4 radial bands); eyes with `< 50%` valid non-zero RNFL pixels in any subsector were excluded.
3. **Indiana Cross-Device QC (`experiments/01_prepare_indiana.py`)**:
   - Adult primary glaucoma or glaucoma suspect (`PWG`), OCT-VF test interval `<= 90` days (primary set: `40` eyes, `18` same-day, median gap `5` days), one eye per participant, vendor image quality `>= 20`.
   - OD/OS right-left reflection verified directly against Heidelberg Spectralis 6-sector summary thickness (blinded to all VF values; median residual difference `0.25 um` OD / `0.23 um` OS).

---

## 3. Functional Outcome Definition (`src/octvf/vf_geometry.py`)

Excluding the 2 physiological blind spots `(15, +3)` and `(15, -3)`, the remaining 52 Humphrey 24-2 test locations (referenced to fixation; temporal `+x`, superior `+y`) are mapped into **8 mutually exclusive regions**:

- **4 Central Zones (`eccentricity <= 12 deg`, 3 points/zone)**: `upper_nasal_central`, `upper_temporal_central`, `lower_nasal_central`, `lower_temporal_central`.
- **4 Peripheral Zones (`eccentricity > 12 deg`, 10 points/zone)**: `upper_nasal_peripheral`, `upper_temporal_peripheral`, `lower_nasal_peripheral`, `lower_temporal_peripheral`.

**Cluster-Verified Regional Positivity**:
1. Pointwise defect threshold: `TD <= -6.0 dB` (and identically evaluated using Pattern Deviation `PD <= -6.0 dB` in Indiana verification).
2. Within the superior and inferior hemifields independently, construct 6-degree horizontal/vertical adjacency graphs (`dx == 6 & dy == 0` or `dx == 0 & dy == 6`).
3. Retain connected components of size `>= 3` points.
4. A region is labeled **positive** if it contains `>= 2` adjacent points belonging to a qualifying hemifield cluster.

---

## 4. Primary Endpoint, Baselines, and Statistical Inference

- **Primary Endpoint**: Central regional detection rate (sensitivity across `1,166` central positive zones in `n = 997` held-out eyes) interpolated at **0.10 central FP regions per eye** (`src/octvf/evaluation.py`), corroborated by:
  - Discrete operating-point enumeration (`FROC`),
  - Unrefitted fixed development-threshold transfer (`fixed_threshold_central_recall` / `FP/eye`),
  - Whole-field FP burden sweep (`0.25`, `0.50`, `1.00` FP/eye),
  - Within-eye discordant quadrant tests (central-only vs peripheral-only within-hemifield discordance) & within-eye central 4-quadrant ranking concordance,
  - Mean Deviation (`MD`) strata: mild (`MD >= -6 dB`), moderate (`-12 <= MD < -6 dB`), and severe (`MD < -12 dB`).
- **Statistical Inference**: Eye-clustered paired nonparametric bootstrap (`4,000` replicates in Stages 3–6; `2,000` replicates in Stage 2) resampling whole eyes with replacement to preserve intra-eye inter-region correlation and compute percentile `95%` confidence intervals.
- **Anti-Leakage Separation**: All feature standardization, L2 penalties (`alpha = 100` for pointwise ridge, `C = 1.0` for logistic heads), percentile empirical negative references, Platt logistic scalers, and `FullMapRNFLNet` early-stopping weights were computed strictly inside the `5`-fold development splits (`SEED = 20261129`).
