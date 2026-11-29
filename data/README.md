# Public Dataset Acquisition Instructions

Raw multimodal imaging and perimetry archives are not redistributed in this repository. Download the datasets directly from their official custodians under their respective data use agreements and place them under `data/`:

## 1. Harvard-GDP
- **Portal**: https://huggingface.co/datasets/harvardairobotics/Harvard-GDP
- **Official Code**: https://github.com/Harvard-Ophthalmology-AI-Lab/Harvard-GDP
- **Required Files**:
  - `data/rnflt.zip` (1,000 RNFL thickness `.npz` records)
  - `data/data_summary.csv`

## 2. Harvard-GF
- **Portal**: https://huggingface.co/datasets/harvardairobotics/Harvard-GF
- **Official Overlap Note**: The `validation` split contains documented cross-release duplicates with Harvard-GDP and is permanently excluded from all analyses.
- **Required Files** (can be extracted with CRC verification via `python scripts/download_harvard_gf.py --split test` and `--split training`):
  - `data/harvard_gf_summary.csv`
  - `data/HarvardGF_test/` (489 glaucoma records)
  - `data/HarvardGF_training/` (1,083 glaucoma records)

## 3. Indiana University NFL Perimetry
- **Portal**: https://nflperim.iu.edu/s/nflperimetrydata/page/dataoverview
- **Required Files** under `data/Indiana/`:
  - `Master_Subject_List.xlsx`
  - `Circumpapillary.xlsx`
  - `Visual_Fields.xlsx`
- **Preprocessing**: Run `PYTHONPATH=src python experiments/01_prepare_indiana.py` to generate outcome-blinded `data/Indiana/aligned.npz` and 16-angular-sector `results/stages/stage6_robustness/indiana_16sectors.npz`.
