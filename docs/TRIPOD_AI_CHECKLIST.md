# TRIPOD+AI 27-Item Compliance Checklist

Reference: Collins GS, Moons KGM, Dhiman P, et al. *TRIPOD+AI statement: updated guidance for reporting clinical prediction models that use regression or machine learning methods.* BMJ. 2024;385:e078378.

| Item | Topic | Verification & Exact Repository / Manuscript Implementation |
| :--- | :--- | :--- |
| **1** | Title | Title identifies study design, modality (circumpapillary & wide-field OCT RNFL), outcome (central 24-2 VF defects), and evaluation pitfalls (`136` chars `<= 150` TVST limit). |
| **2** | Abstract | Five-part structured TVST abstract (`Purpose`, `Methods`, `Results`, `Conclusions`, `Translational Relevance`), `247` words (`< 250`). |
| **3a–3b** | Background & Objectives | Separates locked confirmatory validation (Stages 1–3) from exploratory mechanistic reanalyses (Stages 4–6). |
| **4a–4b** | Data Sources & Timing | Multi-center public cohorts (`Harvard-GDP`, `Harvard-GF`, `Indiana Spectralis`); Indiana cross-modality gap constrained `<= 90` days (`18` same-day, median `5` days) verified in `experiments/01_prepare_indiana.py`. |
| **5a–5b** | Eligibility & Anti-Leakage | Cross-release overlap audit documented (`docs/PUBLIC_DATASET_AUDIT.md`): `Harvard-GF validation` permanently excluded; `0` matches detected between dev (`851`) and held-out (`997`). |
| **6** | Treatments | Discloses public cross-sectional absence of IOP-lowering treatment records; predicts concurrent visual field defect status. |
| **7** | Outcome Definition | Exact 8-zone 24-2 partition and cluster-verified `TD <= -6 dB` (`>=3` connected hemifield pts, `>=2` adjacent pts in zone) defined in `src/octvf/vf_geometry.py`. |
| **8** | Predictors & Alignment | OCT predictors extracted strictly blinded to VF outcomes; Indiana OD/OS laterality audited against vendor 6-sector averages (`0.25 / 0.23 um` median error). |
| **9** | Missingness & Mask Handling | Unscanned peripheral corners masked cleanly in binary mask channel 1; `fullmap_cnn_mask_only` ablation confirmed near-chance `cAUC = 0.512`. |
| **10** | Sample Size & Events | Development `851` eyes (`973` central positives from `420` eyes); Held-out `997` eyes (`1,166` central positives from `492` eyes); Indiana `40` eyes (`15` central positives, descriptive power). |
| **11** | Missing Data Handling | Deterministic QC exclusions reported with exact attrition (`Table 1` & `Figure 1`); zero synthetic imputation of missing RNFL scans. |
| **12a** | Model Architecture & Training | Pointwise ridge (`alpha = 100`), logistic heads, and `FullMapRNFLNet` (`src/octvf/models.py`, `2x32x32` input, 3 Conv-BN-ReLU blocks, `AdaptiveAvgPool2d((4,4))`, `Dropout(0.35)`, `Linear(512,8)`, `SEED = 20261129`). |
| **12b** | Fairness, Bias & Subgroups | Alert skew documented (`upper_nasal_central` alert share `97.6% -> 44.5%`–`47.7%`); `MD`-stratified evaluation (mild/moderate/severe) reported; OD/OS & FoBMO limits disclosed. |
| **12c–12d** | Calibration & Uncertainty | Out-of-fold per-zone Platt scaling fitted strictly in 5-fold dev; unrefitted dev-threshold transfer verified; `4,000`-replicate eye-clustered bootstrap `95%` CIs (`src/octvf/evaluation.py`). |
| **13–15** | Data, Code & Ethics Sharing | Secondary analysis of de-identified public cohorts; full MIT-licensed codebase and automated audit suite (`experiments/09_audit_all_stages.py`) openly archived. |
| **16–24** | Participant Flow & Metrics | Full STARD cohort diagram (`Figure 1`), locked & exploratory metrics with CIs (`Tables 1–4`, `Tables S1–S3`), and FROC / whole-field redistribution curves (`Figure 2`). |
| **25** | Model Interpretability | Concentric ring, hemifield (`-0.292` opposing UN AUC drop), and sliding `5x5` patch occlusion heatmaps (`experiments/07_stage5_mechanistic_ablations.py`, `Figure 3B`, `Figure 4`). |
| **26–27** | Limitations & Clinical Implications | Transparently reports `~62%` within-eye ranking ceiling, absence of macular GCIPL & 10-2 testing, and benchmark FP-control requirements. |
