# Public Dataset Eligibility & Cross-Release Anti-Leakage Audit

## 1. Anti-Leakage Screening Rationale

Following published evidence of cross-release sample duplication across public Harvard glaucoma repositories (Endo et al., *JAMA Ophthalmol.* 2026), all candidate datasets and official splits underwent systematic exact and near-duplicate screening before model development or held-out evaluation.

Screening checks executed across every eye pair between releases:
1. **Exact 52-Point VF Matrix Match**: Exact equality of the 52 non-blind-spot Total Deviation (`TD`) vectors (to numerical tolerance `1e-6 dB`).
2. **Demographic & Structural Summary Match**: Joint cross-check of age/MD/mean RNFL thickness profiles across source archive identifiers.

---

## 2. Dataset & Split Disposition Matrix

| Public Source | Released Modalities | Total Pool | Overlap Findings | QC Exclusions | Analyzed `N` | Study Role |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| **Harvard-GDP** | `225x225` peripapillary RNFL map; 24-2 52-pt TD, MD | `1,000` (`443` glaucoma) | Reference overlap pool (`1,000` records) | `32` (`14` disc, `18` ring) | **`411`** | Stage 1 pilot (`245`/`165`); Stage 2 & Stage 3–6 dev |
| **Harvard-GF (`validation`)** | `200x200` RNFL map; 24-2 52-pt TD, MD | `200` | `22` published cross-release duplicates with GDP | — | **`0`** | **Permanently withheld** |
| **Harvard-GF (`test`)** | `200x200` RNFL map; 24-2 52-pt TD, MD | `489` glaucoma | `0` duplicates vs `1,000` Harvard-GDP | `49` (`17` disc, `32` ring) | **`440`** | Stage 2 eval; merged into `851`-eye 5-fold dev |
| **Harvard-GF (`training`)** | `200x200` RNFL map; 24-2 52-pt TD, MD | `1,083` glaucoma | `0` duplicates vs `1,489` (GDP + GF `test`) | `86` (`23` disc, `63` ring) | **`997`** | **Untouched held-out validation** (Stages 3–6) |
| **Indiana NFL Perimetry** | Spectralis `768`-pt circle scan; 24-2 TD, PD, longitudinal VFs | External clinic cohort | Independent center (Indiana Univ.) | Gap `>90d`, non-PWG, fellow-eye dup | **`40`** | External Spectralis cross-device transfer (`15` cTD+) & repeat-VF check |

---

## 3. Screened & Excluded External Public Databases

Additional public glaucoma or retinal datasets were systematically evaluated during protocol screening and excluded for explicit modality incompatibilities:

| Dataset | Reason for Formal Exclusion |
| :--- | :--- |
| **GRAPE (ZJU-2)** | Releases only 5 Cirrus summary means + Octopus G1 perimeter (no `8`/`16`/2D RNFL maps and no HFA 24-2 grid). |
| **UWHVF** | Provides 28,943 HFA 24-2 visual fields without paired OCT RNFL scans. |
| **HYGD / REFUGE / PAPILA / OCTID** | Fundus photography or categorical OCT classification datasets lacking paired 52-point Humphrey 24-2 TD/PD matrices. |
