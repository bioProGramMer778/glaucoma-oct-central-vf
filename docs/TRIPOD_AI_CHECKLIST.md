# Official BMJ 2024 TRIPOD+AI Subitem-Level Reporting Checklist

Reference: Collins GS, Moons KGM, Dhiman P, et al. *TRIPOD+AI statement: updated guidance for reporting clinical prediction models that use regression or machine learning methods.* BMJ. 2024;385:e078378.

| Subitem | Official Topic | Exact Manuscript & Repository Reporting Status |
| :--- | :--- | :--- |
| **1** | Title | Title Page: Identifies development and evaluation of OCT RNFL prediction of central 24-2 VF defects (`136` chars `<= 150`). |
| **2** | Abstract | Page 2: 5-part structured *TVST* abstract (`< 250` words), defines `AUC`, distinguishes models & operating points, includes `Translational Relevance`. |
| **3a** | Background: Rationale & context | Introduction P1–P3: Reviews 24-2 `6-deg` undersampling, RGC macular trajectory asymmetry, global severity confounding, and FP redistribution. |
| **3b** | Background: Target population & purpose | Introduction P1–P4: Glaucoma suspects/patients receiving OCT & 24-2 perimetry; research evaluation only, not screening or triage deployment. |
| **3c** | Background: Sociodemographic inequalities | Methods 2.1 & Discussion P6: Harvard demographics released; Indiana lacks demographics; subgroup fairness differences not modeled (limitation). |
| **4** | Objectives | Introduction P4: Separates Stage 1 bundle test, Stage 2 calibration test, retrospective Stage 3 localization, Indiana transfer, & Stages 4–6. |
| **5a** | Data sources & representativeness | Methods 2.1, Table 1, Table S1: `Harvard-GDP`, `Harvard-GF test/training`, `Indiana` Spectralis; excluded external public datasets with reasons. |
| **5b** | Data sources: Dates of accrual | Methods 2.1: Calendar recruitment and follow-up dates are unavailable in all three public releases (Indiana provides inter-test day intervals only). |
| **6a** | Participants: Setting & centers | Methods 2.1: Tertiary ophthalmic clinics (Mass Eye and Ear `Harvard-GDP/GF`; Indiana University School of Optometry cohort). |
| **6b** | Participants: Eligibility criteria | Methods 2.1, Fig 1, Table 1: Glaucoma subsets, Indiana `<= 90d` pairing, disc/ring QC rules, & permanent GF validation exclusion (`22` TD/MD matches). |
| **6c** | Participants: Treatments received | Methods 2.1: Routine clinical glaucoma care cohorts; IOP-lowering medication, laser, or surgical treatment histories are absent from public source releases. |
| **7** | Data preparation | Methods 2.1–2.2: Deterministic disc-center (`<= 36 px`) & ring (`>= 50%`) QC, `8`/`40` sectors, OOF `2x32x32` CNN scaling, Indiana OD/OS check (`0.25/0.23 um`); demographic QC parity not stratified (limitation). |
| **8a** | Outcome: Definition & timing | Methods 2.2: 8 zones (4 `r <= 12 deg` [3/quadrant, 4 paracentral `(+-3,+-3)`], 4 `r > 12 deg` [11 nasal, 9 temporal/hemifield]); `>= 2` adj. `TD <= -6 dB`. |
| **8b** | Outcome: Assessor qualifications | **Not applicable**: HFA 24-2 / Indiana perimetric TD-PD matrices are automated instrument outputs without subjective manual grading (`Methods 2.2`). |
| **8c** | Outcome: Blinding of assessment | Methods 2.2: OCT features extracted deterministically blind to VF outcomes; measured `MD`, `TD`, and `PD` excluded from all OCT models. |
| **9a** | Predictors: Choice & pre-selection | Methods 2.2: Literature-guided circumpapillary `8`/`16`/`40` sectors + 2D RNFL maps; `md_reference` in Stage 1 disclosed as measured-MD reference. |
| **9b** | Predictors: Definitions, timing & blinding | Methods 2.2: Cirrus `225x225`/`200x200` RNFL & Spectralis `768`-pt RNFL (`<= 90d` Indiana pairing), computed algorithmically blinded to VF labels. |
| **9c** | Predictors: Assessor qualifications | **Not applicable**: Automated OCT RNFL segmentation maps and Python extraction without manual grader interpretation (`Methods 2.2`). |
| **10** | Sample size | Methods 2.1, Table 1: Dev `851` (`973` cPos/`420`), Stage 3 `997` (`1,166` cPos/`492`), Indiana `40` (`15` cPos/`9`); no a priori sample size calculation. |
| **11** | Missing data | Methods 2.1, Table 1: Failed disc/ring QC excluded deterministically; 1 Indiana eye lacks `PD`; CNN channel-1 mask preserves corners without imputation. |
| **12a** | Analytical methods: Partitioning & CV | Methods 2.1 & 2.3, Fig 1: Dev `n=851` (5-fold OOF CV stratified by release/central label), retrospective held-out Stage 3 `n=997`, Indiana `n=40`. |
| **12b** | Analytical methods: Predictor handling | Methods 2.2: OOF z-score scaling for linear sectors; OOF normalization + binary valid-mask channel for 2D CNN; no spline transforms used. |
| **12c** | Analytical methods: Model building & tuning | Methods 2.2–2.3: Ridge (`alpha=100`), L2 logistic (`C=0.25`), `FullMapRNFLNet` seeds `20261129–20261131` with OOF early stopping & AdamW optimization. |
| **12d** | Analytical methods: Cluster heterogeneity | Methods 2.1 & 2.3: 1 eye/subject within GF & Indiana; cross-device transfer checked on Indiana 1D; mixed-effects random intercepts not fitted. |
| **12e** | Analytical methods: Performance metrics | Methods 2.3: `cAUC`, `macroAUC`, recall at empirical `0.10` cFP/eye, transferred dev cutoffs, descriptive `0.50` wFP/eye, concordance, `20k`/`2k`/`4k` boots. |
| **12f** | Analytical methods: Model updating | Methods 2.3, Results 3.2 & 3.4: Regional percentile calibration & OOF Platt logistic recalibration evaluated specifically for central FP shift. |
| **12g** | Analytical methods: Prediction calculation | Methods 2.2 & [`src/octvf/models.py`](../src/octvf/models.py): Zone probabilities generated directly via fitted sklearn pipelines and PyTorch sigmoid logits. |
| **13** | Class imbalance methods | Methods 2.3: No SMOTE, oversampling, or loss reweighting used; managed via fixed `0.10` cFP/eye operating points + discordant balanced accuracy. |
| **14** | Fairness approaches | Methods 2.3, Results 3.4 & Discussion: Evaluated `upper_nasal_central` skew (`97.6%->44.5%/47.7%`) & MD strata; fairness reweighting not applied. |
| **15** | Model output | Methods 2.3 & Tables 2–4: Continuous scores, OOF Platt probabilities, fixed dev cutoffs, & empirical `0.10` cFP/eye thresholds kept distinct; no triage rule. |
| **16** | Development vs evaluation data differences | Methods 2.1, Table 1: Dev (`GDP 225x225 + GF test 200x200`, `49.4%` cPos) vs Stage 3 (`GF train 200x200`, `49.3%` cPos) vs Indiana (Spectralis 1D, `22.5%` cPos). |
| **17** | Ethical approval | Methods 2.1: Secondary analysis of de-identified public releases approved under original institutional protocols (Declaration of Helsinki). |
| **18a** | Open science: Funding | Title Page & Acknowledgments: Dedicated Funding / Grant Support disclosure placeholder to be completed prior to journal submission. |
| **18b** | Open science: Conflicts of interest | Title Page & Acknowledgments: Individual author ARVO Commercial Relationships Disclosures placeholder to be completed prior to submission. |
| **18c** | Open science: Protocol | Methods 2.3 & [`docs/STUDY_PROTOCOL.md`](STUDY_PROTOCOL.md): Protocol documented retrospectively; no external pre-evaluation timestamped freeze record exists. |
| **18d** | Open science: Registration | Methods 2.3: Explicitly disclosed as unregistered retrospective secondary analysis (not registered on ClinicalTrials.gov, OSF, etc.). |
| **18e** | Open science: Data sharing | Title Page & [`data/README.md`](../data/README.md): Public dataset retrieval instructions/scripts and cross-release match-screening audit archived on GitHub. |
| **18f** | Open science: Code sharing | Title Page & Methods 2.3: Complete MIT-licensed codebase and reproducible audit (`experiments/09_audit_all_stages.py`) on GitHub. |
| **19** | Patient & public involvement | Methods 2.1: Explicitly reported as **None** (retrospective secondary analysis without patient or public involvement in design or reporting). |
| **20a** | Participants (Results): Flow diagram | Results 3.1–3.3, Fig 1, Table 1: Complete screening & QC flow (`410/411` GDP, `440` GF test, `997` GF train, `40` Indiana) with exclusion reasons. |
| **20b** | Participants (Results): Characteristics | Table 1, Table S1, Results 3.2–3.5: Cohort sample sizes, event counts, Stage 3 MD severity breakdown (`466/315/216`), Indiana gaps & missing `PD`. |
| **20c** | Participants (Results): Dev vs eval compare | Table 1 & Methods 2.1: Side-by-side event prevalence (`49.4%` vs `49.3%` vs `22.5%`), OCT geometry (`225x225` vs `200x200` vs `768`-pt), & OD/OS limits. |
| **21** | Model development (Results) | Results 3.2 & 3.4, Tables 2–4: Same-model calibration contrast, `8` vs `40` ring features, CNN seed `0–2` variability (`16.38%–18.44%`), & ablations. |
| **22** | Model specification | Methods 2.2 & [`src/octvf/models.py`](../src/octvf/models.py): Exact CNN architecture (`2->16->32->32`, `AdaptiveAvgPool(4,4)`, `Dropout 0.35`, `Linear(512,8)`) & seed `20261129`. |
| **23a** | Model performance: Estimates & CIs | Results 3.1–3.5, Tables 2–4, Tables S2–S3: Full empirical & cutoff performance, MD strata, within-eye concordance (`62.17%–63.55%`), & bootstrap CIs. |
| **23b** | Model performance: Site/device heterogeneity | Results 3.5 & Table 4: External 1D Spectralis transfer (`Indiana n=40`, wide CI `-7.14 to +29.41`); external 2D CNN device transfer not performed. |
| **24** | Model updating (Results) | Results 3.2 & 3.4, Tables 2 & 4: Regional percentile calibration (`-4.63 pp` same-model at `0.10` cFP/eye; `+28.56 pp` at `0.50` wFP/eye) & OOF Platt. |
| **25** | Interpretation | Discussion P1–P5: Separates validated whole-field FP-redistribution artifact from modest exploratory 2D CNN spatial gains & ~`62%` concordance. |
| **26** | Limitations | Discussion P4 & P6: Unresolved cross-release linkage, no external freeze log, missing OD/OS/FoBMO, 1D Indiana limit, `997`-eye reuse, no GCIPL/10-2. |
| **27a** | Usability: Poor/missing inputs in care | Methods 2.1 & Discussion P6: Automated QC rejects degraded disc/ring scans; valid-mask tracks missing corners; clinical edge failures untested. |
| **27b** | Usability: User expertise & interaction | Discussion P5–P6: Feature extraction is automated, but outputs require clinician perimetric confirmation and are unsuitable for autonomous triage. |
| **27c** | Usability: Next research steps | Conclusions & Discussion P6: Requires paired macular GCIPL + 10-2 VF acquisition, explicit OD/OS/FoBMO alignment, & external pre-registered validation. |
