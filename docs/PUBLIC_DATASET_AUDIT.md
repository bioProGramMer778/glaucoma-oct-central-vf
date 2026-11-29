# Public Dataset Eligibility & Cross-Release Match Audit

## 1. Cross-Release Match Screening Rationale and Scope

Following published evidence showing 22 exact 52-point Total Deviation (`TD`) and Mean Deviation (`MD`) matches between `Harvard-GDP` and `Harvard-GF validation` (Endo et al., *JAMA Ophthalmol.* 2026), Harvard candidate splits underwent automated cross-release and within-split match screening (`audit_overlap` and `similarly_aligned` in [`src/octvf/datasets.py`](../src/octvf/datasets.py)) prior to model training or held-out evaluation. Specifically, `Harvard-GF test` (`489` glaucoma records) was screened against the `Harvard-GDP` reference pool (`1,000` records), and `Harvard-GF training` (`1,083` glaucoma records) was screened against the combined earlier Harvard reference pool (`1,489` records).

Screening checks executed in `audit_overlap`:
1. **Exact 52-Point Serialized VF Vector Equality**: Byte-exact equality of serialized 52-point non-blind-spot `TD` vectors (`eye.td.tobytes()`) checked against both the Harvard reference pool and previously inspected records within the candidate `Harvard-GF` split.
2. **Demographic-Gated Structural/VF Near-Match Screen Against Reference Pool**: Within reference-pool candidates sharing identical sex and race and differing by `<= 1.0` year in age, flag either near-matching visual fields (`|dMD| <= 0.5 dB`, `mean|dTD| <= 1.0 dB`, Pearson `r >= 0.97`) or similar `24x24` downsampled RNFL thickness fingerprints **up to horizontal reflection** (`>= 320` overlapping valid pixels, `mean|diff| <= 6.0 um`, Pearson `r >= 0.985`).

> **Important Scope Boundary**: Within `Harvard-GF`, official release documentation specifies one-eye-per-subject sampling. Because cross-release participant identifiers are absent across `Harvard-GDP` and `Harvard-GF` archives, zero flags (`0/489` GF `test`, `0/1,083` GF `training`) under our exact TD/near-match rules cannot definitively rule out cross-visit same-patient or fellow-eye overlap between `Harvard-GDP` and `Harvard-GF`. External `Indiana University NFL Perimetry` (`77` adult `PWG` subjects -> `40` paired eyes; `40/40` complete index `PD`) is an independent clinical center and underwent separate Spectralis `768`-pt circle-scan QC without Harvard match screening.

---

## 2. Dataset & Split Disposition Matrix

| Public Source | Released Modalities | Total Pool | Automated Match Screen | QC Exclusions | Analyzed `N` | Study Role |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| **Harvard-GDP** | `225x225` RNFL map; 24-2 52-pt TD, MD | `1,000` (`443` glaucoma) | Reference match pool (`1,000` records) | `32` (`14` disc, `18` ring); `+1` technical-check excl. in Stage 1 (`data_0762`) | **`411`** (`410` S1) | Stage 1 pilot (`410`: `245`/`165`); Stages 2–6 dev (`411`) |
| **Harvard-GF (`validation`)** | `200x200` RNFL map; 24-2 52-pt TD, MD | `300` (`176` glaucoma) | `22` published exact 52-pt TD/MD matches with GDP | — | **`0`** | **Permanently withheld** |
| **Harvard-GF (`test`)** | `200x200` RNFL map; 24-2 52-pt TD, MD | `489` glaucoma (`900` total) | `0/489` flagged by TD/near-match screen vs `1,000` GDP | `49` (`17` disc, `32` ring) | **`440`** | Stage 2 eval; merged into `851`-eye release-stratified dev |
| **Harvard-GF (`training`)** | `200x200` RNFL map; 24-2 52-pt TD, MD | `1,083` glaucoma (`2,100` total) | `0/1,083` flagged by TD/near-match screen vs `1,489` earlier records | `86` (`23` disc, `63` ring) | **`997`** | **Retrospective held-out Stage 3** (reused in expl. Stages 4–6) |
| **Indiana NFL Perimetry** | Spectralis `768`-pt circle scan; 24-2 TD, PD, longitudinal VFs | `77` adult `PWG` (`57` OCT, `77` VF) | External independent center (Indiana Univ.; separate circle-scan QC) | `37` (`<=90d`, qual `>=20`, `3.3-3.7 mm`, SS 24-2, 1 eye/subj) | **`40`** | External 1D Spectralis transfer (`40/40` complete PD; `15` cPos/`9` eyes) & repeat-VF check |

---

## 3. Screened & Excluded External Public Databases

| Dataset | Reason for Formal Exclusion |
| :--- | :--- |
| **GRAPE (ZJU-2)** | Releases only 5 Cirrus summary means + Octopus G1 perimeter (no `8`/`16`/2D RNFL maps and no HFA 24-2 grid). |
| **UWHVF** | Provides 28,943 HFA 24-2 visual fields without paired OCT RNFL scans. |
| **HYGD / REFUGE / PAPILA / OCTID** | Fundus photography or categorical OCT classification datasets lacking paired 52-point Humphrey 24-2 TD/PD matrices. |
