# Official 27-Item TRIPOD+AI (BMJ 2024) Reporting Checklist

Reference: Collins GS, Moons KGM, Dhiman P, et al. *TRIPOD+AI statement: updated guidance for reporting clinical prediction models that use regression or machine learning methods.* BMJ. 2024;385:e078378.

| Item | Official Section / Topic | Exact Manuscript & Repository Implementation |
| :--- | :--- | :--- |
| **1** | Title | Title identifies prediction model development and validation predicting central 24-2 VF defects from OCT RNFL (`136` chars `<= 150`). |
| **2** | Abstract | Five-part structured *TVST* abstract (`233` words `< 250`) defining `AUC` and including `Translational Relevance`. |
| **3** | Background | Introduction reviews central 24-2 undersampling, RGC trajectory asymmetry, global severity confounding, and FP-redistribution pitfalls. |
| **4** | Objectives | Introduction explicitly separates locked confirmatory validation (Stages 1–3) from exploratory mechanistic reanalyses (Stages 4–6). |
| **5** | Data sources | `Harvard-GDP`, `Harvard-GF test/training`, and `Indiana University NFL Perimetry` Spectralis cohort (`18` same-day, median gap `5d`). |
| **6** | Participants | Adult glaucoma/suspect cohorts; official one-eye-per-subject sampling within `Harvard-GF` and `Indiana`; `1,888` QC-passed eyes total. |
| **7** | Data preparation | Deterministic optic disc-center (`<=36 px`) & 32-subsector ring (`>=50%`) QC; ZIP CRC verification; Indiana 6-sector OD/OS check (`0.25/0.23 um`). |
| **8** | Outcome | Radial 8-zone 24-2 partition (`4` zones `r <= 12 deg`, `4` zones `r > 12 deg`); `>=2` adjacent points from `>=3`-pt hemifield `TD <= -6 dB` cluster (`src/octvf/vf_geometry.py`). |
| **9** | Predictors | OCT features extracted blinded to VF; measured `MD`, `TD`, `PD` excluded from all OCT models (`md_reference` in Stage 1 disclosed as measured-MD template). |
| **10** | Sample size | Dev `851` eyes (`973` cPos/`420` eyes); Held-out `997` eyes (`1,166` cPos/`492` eyes); Indiana `40` eyes (`15` cPos/`9` eyes, wide CIs documented). |
| **11** | Missing data | Excluded failed disc/ring QC deterministically (`Table 1`, `Figure 1`); channel-1 mask preserved missing scanner corners without imputation. |
| **12** | Analytical methods | Ridge (`alpha = 100`), L2 logistic, regional percentile & OOF Platt calibration, `FullMapRNFLNet` (`src/octvf/models.py`, `SEED = 20261129`), FROC, `2k`/`4k`/`20k` bootstrap. |
| **13** | Class imbalance | Locked fixed central FP/eye budget (`0.10`/eye) alongside within-eye discordant balanced accuracy (`50.3%`–`55.7%`). |
| **14** | Fairness | Evaluated alert concentration in `upper_nasal_central` (`97.6% -> 44.5%`), MD severity strata, and missing OD/OS/FoBMO attributes. |
| **15** | Model output | Distinguished evaluation-label FROC operating points (`0.10` cFP/eye) from transferred fixed dev cutoffs (`Tables 2` & `4`) and OOF Platt probabilities. |
| **16** | Training vs evaluation data | All scaling/penalties/cutoffs/early stopping fitted OOF in `851` dev eyes; GF `validation` withheld; `0` exact TD/summary matches vs `997` (absence of cross-release IDs disclosed). |
| **17** | Ethical approval | Secondary analysis of fully de-identified public releases approved under original IRB protocols (Declaration of Helsinki). |
| **18a** | Open science: Funding | Title Page & Acknowledgments contain dedicated Funding / Grant Support disclosure placeholder to be finalized before submission. |
| **18b** | Open science: Conflicts | Title Page & Acknowledgments contain individual author ARVO Commercial Relationships Disclosures placeholder. |
| **18c** | Open science: Protocol | Stage 3 lock parameters and frozen Nov 29, 2026 protocol documented in `configs/study_config.yaml` & `docs/STUDY_PROTOCOL.md`. |
| **18d** | Open science: Registration | Disclosed as retrospective secondary analysis without clinical trial registry pre-registration; lock chronology reported explicitly. |
| **18e** | Open science: Data sharing | Public cohort instructions in `data/README.md`, download script `scripts/download_harvard_gf.py`, and audit manifest `docs/PUBLIC_DATASET_AUDIT.md`. |
| **18f** | Open science: Code sharing | MIT-licensed full codebase and executable audit `experiments/09_audit_all_stages.py` archived on GitHub. |
| **19** | Patient & public involvement | Explicitly disclosed: None (retrospective secondary analysis of existing public cohorts without patient or public involvement). |
| **20** | Participants (Results) | Complete cohort attrition (`410`/`411` GDP, `440` GF test, `997` GF training, `40` Indiana) and event counts across `Figure 1`, `Table 1`, `Tables S1–S2`. |
| **21** | Model development | Same-model calibration contrast (`14.41% -> 9.78%`), 3-seed CNN training variability (`16.38%–18.44%`), and ablation arms reported in `Results 3.2–3.4` & `Tables 2–4`. |
| **22** | Model specification | Exact CNN layers (`2->16->32->32`, `AdaptiveAvgPool2d(4,4)`, `Dropout(0.35)`, `Linear(512,8)`), seed `20261129`, and hyper-parameters in `src/octvf/models.py`. |
| **23** | Model performance | Primary locked, descriptive redistribution, same-model, stronger-comparator (`+1.97 pp`), within-eye ranking (`62.17%`), and Indiana transfer CIs in `Tables 2–4`. |
| **24** | Model updating | Negative regional percentile calibration (`-4.63 pp` at `0.10` cFP/eye; `+28.56 pp` under `0.50` whole-field) & OOF Platt scaling reported (`Tables 2` & `4`). |
| **25** | Interpretation | Centers validated FP redistribution artifact separately from modest exploratory 2D CNN spatial gains and within-eye ranking ceiling (`Discussion` P1–P5). |
| **26** | Limitations | Missing cross-release participant linkage, OD/OS/FoBMO alignment, Indiana 1D circle-scan limit & wide CIs, exploratory multiplicity, absent GCIPL/10-2 (`Discussion` P6). |
| **27** | Usability of model in context | Clarifies RNFL alone achieves low central sensitivity and cannot replace perimetry or support validated clinical triage without paired GCIPL/10-2 data. |
