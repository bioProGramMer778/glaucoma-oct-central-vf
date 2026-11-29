"""Centralized repository path definitions for data, results, figures, and scripts."""

from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = PROJECT_ROOT / "data"
RESULTS_DIR = PROJECT_ROOT / "results"
STAGES_DIR = RESULTS_DIR / "stages"
FIGURES_DIR = PROJECT_ROOT / "figures"
CONFIGS_DIR = PROJECT_ROOT / "configs"
LOCAL_DELIVERABLES_DIR = PROJECT_ROOT / "local_deliverables"
TVST_DIR = LOCAL_DELIVERABLES_DIR / "tvst_submission"
VF_GRID_CSV = RESULTS_DIR / "vf_24_2_grid.csv"
MASTER_AUDIT_JSON = RESULTS_DIR / "master_audit_summary.json"
ROBUSTNESS_JSON = RESULTS_DIR / "robustness_cross_device.json"
REPRESENTATIVE_CASES_JSON = RESULTS_DIR / "representative_cases.json"
