# Public Dataset Eligibility & Cross-Release Match Audit

## 1. Cross-Release Match Screening Rationale and Scope

Following published evidence showing 22 exact 52-point Total Deviation (`TD`) and Mean Deviation (`MD`) matches between `Harvard-GDP` and `Harvard-GF validation` (Endo et al., *JAMA Ophthalmol.* 2026), all candidate datasets and splits underwent automated screening (`audit_overlap` in [`src/octvf/datasets.py`](../src/octvf/datasets.py)) prior to model training or held-out evaluation.

Screening checks executed across every eye pair between releases:
1. **Exact 52-Point VF Matrix Match**: Exact equality of the 52 non-blind-spot `TD` vectors (within numerical tolerance `1e-6 dB`).
2. **Demographic & Structural/VF Near-Match Screen**: Within candidates sharing identical sex and race and differing by `<= 1.0` year in age, flag either near-matching visual fields (`|dMD| <= 0.5 dB`, `mean|dTD| <= 1.0 dB`, Pearson `r >= 0.97`) or similar `24x24` downsampled RNFL thickness fingerprints (`>= 320` overlapping valid pixels, `mean|diff| <= 6.0 um`, Pearson `r >= 0.985`).

> **Important Scope Boundary**: Within `Harvard-GF`, official release documentation specifies one-eye-per-subject sampling. Because cross-release participant identifiers are absent across `Harvard-GDP` and `Harvard-GF` archives, zero flags (`0/489` GF `test`, `0/1,083` GF `training`) under our exact TD/near-match rules cannot definitively rule out cross-visit same-patient or fellow-eye overlap between `Harvard-GDP` and `Harvard-GF`.

---

## 2. Dataset & Split Disposition Matrix

| Public Source | Released Modalities | Total Pool | Automated Match Screen | QC Exclusions | Analyzed `N` | Study Role |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| **Harvard-GDP** | `225x225` RNFL map; 24-2 52-pt TD, MD | `1,000` (`443` glaucoma) | Reference match pool (`1,000` records) | `32` (`14` disc, `18` ring); `+1` technical-check excl. in Stage 1 (`data_0762`) | **`411`** (`410` S1) | Stage 1 pilot (`410`: `245`/`165`); Stages 2–6 dev (`411`) |
| **Harvard-GF (`validation`)** | `200x200` RNFL map; 24-2 52-pt TD, MD | `200` | `22` published exact 52-pt TD/MD matches with GDP | — | **`0`** | **Permanently withheld** |
| **Harvard-GF (`test`)** | `200x200` RNFL map; 24-2 52-pt TD, MD | `489` glaucoma | `0/489` flagged by TD/near-match screen vs `1,000` GDP | `49` (`17` disc, `32` ring) | **`440`** | Stage 2 eval; merged into `851`-eye release-stratified dev |
| **Harvard-GF (`training`)** | `200x200` RNFL map; 24-2 52-pt TD, MD | `1,083` glaucoma | `0/1,083` flagged by TD/near-match screen vs `1,489` earlier records | `86` (`23` disc, `63` ring) | **`997`** | **Retrospective held-out Stage 3** (reused in expl. Stages 4–6) |
| **Indiana NFL Perimetry** | Spectralis `768`-pt circle scan; 24-2 TD, PD, longitudinal VFs | External clinic cohort | Independent center (Indiana Univ.) | Gap `>90d`, non-PWG, qual `<20`, fellow-eye dup | **`40`** | External 1D Spectralis transfer (`15` positive central regions / `9` eyes) & repeat-VF check |

---

## 3. Screened & Excluded External Public Databases

| Dataset | Reason for Formal Exclusion |
| :--- | :--- |
| **GRAPE (ZJU-2)** | Releases only 5 Cirrus summary means + Octopus G1 perimeter (no `8`/`16`/2D RNFL maps and no HFA 24-2 grid). |
| **UWHVF** | Provides 28,943 HFA 24-2 visual fields without paired OCT RNFL scans. |
| **HYGD / REFUGE / PAPILA / OCTID** | Fundus photography or categorical OCT classification datasets lacking paired 52-point Humphrey 24-2 TD/PD matrices. |
