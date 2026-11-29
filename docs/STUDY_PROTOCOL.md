# Study Protocol, Lock Chronology, & Statistical Analysis Plan

## 1. Chronology, Confirmatory Lock-In, and Exploratory Scope

This multi-center secondary-data study followed a strict sequential chronology separating **locked confirmatory evaluation (Stages 1–3)** from **descriptive follow-up and exploratory mechanistic reanalyses (Stages 4–6)**:

| Stage | Scientific Question | Cohort Role (`n` QC eyes) | Status & Freeze Boundary |
| :--- | :--- | :--- | :--- |
| **Stage 1** | Does coarse 8-sector RNFL localize regional VF asymmetry within severity-matched eye pairs? | Harvard-GDP (`245` dev + `165` holdout = `410` after `data_0762` technical check excl.; `58` pairs) | Confirmatory pilot (`20,000` pair resamples) |
| **Stage 2** | Does equal-capacity Jansonius fiber-bundle projection outperform straight-line geometry? | Harvard-GDP (`411`) -> Harvard-GF `test` (`440`) | Confirmatory contrast (`2,000` eye resamples) |
| **Stage 3 (Primary)** | Can circumpapillary OCT detect central 24-2 defects (`r <= 12 deg`) at a locked central FP budget of `0.10` cFP/eye? | Release-stratified dev (`851` eyes, `973` cPos/`420` eyes) -> Untouched GF `training` (`997` eyes, `1,166` cPos/`492` eyes) & Indiana (`40` eyes, `15` cPos/`9` eyes) | **Locked Nov 29, 2026** before opening `997` eyes (`2,000` eye resamples) |
| **Stage 3 (Follow-up)** | How do whole-field FP budgets (`0.25`, `0.50`, `1.00` FP/eye) redistribute central vs peripheral FP burden? | Held-out GF `training` (`997` eyes) | **Descriptive follow-up** after initial evaluation (`4,000` resamples) |
| **Stages 4–6** | Does ring density (`16`/`40`) or wide-field 2D CNN (`FullMapRNFLNet`, 3 seeds, OOF Platt) improve discrimination or within-eye ranking? | Same `851` dev -> Same `997` held-out eyes (+ Indiana `16`-sector 1D transfer `n = 40`) | **Exploratory reanalyses** without multiplicity adjustment (`4,000` resamples); 3 seeds measure training variability |

---

## 2. Structural Quality Control (QC) Criteria (`src/octvf/datasets.py`)

1. **Optic Disc Localization**: Centroid of central valid-mask boundary or missing-thickness core (`disc_center_max_offset_px <= 36.0` px from image center).
2. **Peripapillary Ring Coverage**: Annulus `55.0 <= r < 85.0` px partitioned into 32 subsectors (8 angular sectors x 4 radial bands); eyes with `< 50%` valid non-zero RNFL pixels in any subsector were excluded.
3. **Indiana External Spectralis QC (`experiments/01_prepare_indiana.py`)**: Adult `PWG`, OCT-VF gap `<= 90` days (`40` eyes, `18` same-day, median `5` days), one eye per participant, vendor image quality `>= 20`, and OD/OS laterality verified blind to VF outcomes against vendor 6-sector RNFL averages (`0.25 um` OD / `0.23 um` OS median disagreement).

---

## 3. Radial Functional Outcome Definition (`src/octvf/vf_geometry.py`)

Excluding the 2 physiological blind spots `(15, +3)` and `(15, -3)`, the remaining 52 Humphrey 24-2 locations (referenced to fixation; temporal `+x`, superior `+y`) are mapped radially into **8 regions**:
- **4 Central Zones (`r <= 12 deg`, 3 points/zone)**: `(+-3, +-3)`, `(+-3, +-9)`, `(+-9, +-3)` deg (explicitly excluding `(+-9, +-9)` deg at `r = 12.73 deg`): `upper_nasal_central`, `upper_temporal_central`, `lower_nasal_central`, `lower_temporal_central`.
- **4 Peripheral Zones (`r > 12 deg`, 10 points/zone)**: corresponding peripheral quadrants.

**Cluster-Verified Positivity**: Pointwise `TD <= -6.0 dB` (plus `PD <= -6.0 dB` check in Indiana), 6-degree hemifield 4-connected components of size `>= 3`, requiring `>= 2` adjacent cluster points inside a region.

---

## 4. Operating Points, Inputs, and Uncertainty Quantification

- **Model Inputs**: Measured `MD`, `TD`, and `PD` were strictly excluded from all OCT models; only Stage 1's empirical comparator `md_reference` explicitly used measured `MD` as a non-spatial reference.
- **Operating-Point Separation (`src/octvf/evaluation.py`)**:
  - *Evaluation-derived empirical operating point*: FROC interpolation setting `0.10` central FP regions per eye using evaluation negative-region scores.
  - *Transferred development cutoff*: Fixed cutoffs targeting `0.10` cFP/eye fitted strictly on the `851`-eye development cohort and applied unchanged without test-label tuning.
- **Primary & Same-Model Contrasts**: Both `calibrated_direct - raw_td` (`-3.34 pp`) and same-model `calibrated_direct - direct_region` (`-4.63 pp` at `0.10` cFP/eye vs `+28.56 pp` at `0.50` whole-field FP/eye) are reported alongside `FullMapRNFLNet` contrasts against both `ring8_pointwise` (`+3.95 pp` ensemble) and `ring8_direct` (`+1.97 pp` seed 0) and within-eye central 4-quadrant ranking contrasts (`356` mixed eyes, `1,202` pairs).
