"""Stage 9: Master cross-stage numerical & anchor integrity audit -> results/master_audit_summary.json."""

import json

import numpy as np

from octvf.datasets import read_csv
from octvf.evaluation import bootstrap_central_010, direct_recall
from octvf.paths import MASTER_AUDIT_JSON, ROBUSTNESS_JSON, STAGES_DIR


def load_stage_json(rel_path):
    return json.loads((STAGES_DIR / rel_path).read_text(encoding="utf-8"))


def verify_stage2_csv(stage2_json):
    rows = read_csv(STAGES_DIR / "stage2_anatomy" / "eval_440_scores.csv")
    assert len(rows) == 440 * 8
    labels = np.array([int(r["target"]) for r in rows], dtype=bool).reshape(440, 8)
    assert int(labels.sum()) == 1626 and int(labels[:, ::2].sum()) == 522
    verified = {}
    for m in ("sector", "all_fine", "geometry", "anatomy", "wrong_map"):
        sc = np.array([float(r[m]) for r in rows], dtype=float).reshape(440, 8)
        rec = direct_recall(labels, sc, 0.50)
        assert np.isclose(rec, stage2_json["primary"]["models"][m]["recall_at_0.50_false_areas_per_eye"]), m
        verified[m] = rec
    return {"rows": len(rows), "eyes": 440, "positive_regions": 1626, "central_positives": 522, "verified_0.50": verified}


def load_997_csv(rel_path, expected_ref=None):
    rows = read_csv(STAGES_DIR / rel_path)
    assert len(rows) == 997 * 8
    seen = {}
    for r in rows:
        seen.setdefault(r["case_id"], set()).add(r["zone"])
    assert len(seen) == 997 and all(len(z) == 8 for z in seen.values()), rel_path
    labels = np.array([r["label"] == "1" for r in rows], dtype=bool).reshape(997, 8)
    assert int(labels[:, ::2].sum()) == 1166 and int(labels[:, ::2].any(axis=1).sum()) == 492 and int(labels[:, 1::2].sum()) == 2589
    if expected_ref is not None:
        for r, rr in zip(rows, expected_ref):
            assert r["case_id"] == rr["case_id"] and r["zone"] == rr["zone"] and r["label"] == rr["label"]
    return rows, labels


def verify_997_csv_against_json(rows, labels, json_models, model_names):
    out = {}
    for m in model_names:
        sc = np.array([float(r[m]) for r in rows], dtype=float).reshape(997, 8)
        c_rec = direct_recall(labels[:, ::2], sc[:, ::2], 0.10)
        a_rec = direct_recall(labels, sc, 0.50)
        assert np.isclose(c_rec, json_models[m]["central_recall_at_0.10_central_false_areas_per_eye"]), m
        assert np.isclose(a_rec, json_models[m]["all_recall_at_0.50_false_areas_per_eye"]), m
        out[m] = {"central_0.10": c_rec, "all_0.50": a_rec}
    return out


def main():
    s1 = load_stage_json("stage1_pilot/stage1_results.json")
    s2 = load_stage_json("stage2_anatomy/stage2_results.json")
    s3 = load_stage_json("stage3_central/stage3_results.json")
    s3_fp = load_stage_json("stage3_central/fp_redistribution.json")
    s3_md = load_stage_json("stage3_central/md_strata.json")
    s3_iu = load_stage_json("stage3_central/indiana_transfer.json")
    s3_rep = load_stage_json("stage3_central/indiana_repeat_vf.json")
    s4 = load_stage_json("stage4_granularity/stage4_results.json")
    s5a = load_stage_json("stage5_widefield/stage5_widefield_results.json")
    s5b = load_stage_json("stage5_mechanism/stage5_mechanism_results.json")
    s6 = json.loads(ROBUSTNESS_JSON.read_text(encoding="utf-8"))

    r2a_m = s6["part2a_cnn_robustness_and_platt"]["evaluation_997"]["models"]
    r2b_iu_m = s6["part2b_16sector_cross_device"]["indiana_40"]["models"]
    assert np.isclose(r2a_m["ring8_pointwise"]["central_recall_at_0.10_central_false_areas_per_eye"], s3["models"]["raw_td"]["central_recall_at_0.10_central_false_areas_per_eye"], atol=1e-6)
    assert np.isclose(r2a_m["cnn_seed0"]["central_recall_at_0.10_central_false_areas_per_eye"], s5b["evaluation_997"]["models"]["fullmap_cnn_direct"]["central_recall_at_0.10_central_false_areas_per_eye"], atol=1e-4)
    assert np.isclose(r2b_iu_m["sector8_pointwise"]["central_recall_at_0.10_central_false_areas_per_eye"], s3_iu["models"]["raw_td"]["central_recall_at_0.10_central_false_areas_per_eye"], atol=1e-6)
    same_fp = s3_fp["same_model_calibrated_minus_direct"]["0.50"]["central_recall"]
    assert np.isclose(same_fp["difference"], 0.2855917667238422, atol=1e-6)
    assert np.allclose(same_fp["difference_ci95"], [0.24383598229237306, 0.32842764681933994], atol=1e-6)

    s2_check = verify_stage2_csv(s2)
    rows_s3, labels_997 = load_997_csv("stage3_central/eval_997_scores.csv")
    rows_s4, _ = load_997_csv("stage4_granularity/eval_997_scores.csv", expected_ref=rows_s3)
    rows_s5a, _ = load_997_csv("stage5_widefield/eval_997_scores.csv", expected_ref=rows_s3)
    rows_s5b, _ = load_997_csv("stage5_mechanism/eval_997_scores.csv", expected_ref=rows_s3)

    s3_check = verify_997_csv_against_json(rows_s3, labels_997, s3["models"], ("raw_td", "calibrated_td", "direct_region", "calibrated_direct", "position_only"))
    s4_check = verify_997_csv_against_json(rows_s4, labels_997, s4["evaluation_997"]["models"], ("all_fine", "sector", "hemifield_mismatched_fine", "global_oct", "position_only"))
    s5a_check = verify_997_csv_against_json(rows_s5a, labels_997, s5a["evaluation_997"]["models"], ("ring8_pointwise", "ring8_direct", "ring40_direct", "fullmap_polar_direct", "fullmap_polar_hemifield_permuted", "fullmap_cnn_direct"))
    s5b_check = verify_997_csv_against_json(rows_s5b, labels_997, s5b["evaluation_997"]["models"], ("ring8_pointwise", "ring8_direct", "fullmap_global_stats_direct", "fullmap_cnn_mask_only", "fullmap_cnn_hemifield_scrambled", "fullmap_cnn_direct"))

    def col(rows, key):
        return np.array([float(r[key]) for r in rows], dtype=float)

    assert np.allclose(col(rows_s3, "raw_td"), col(rows_s4, "sector"), atol=1e-10)
    assert np.allclose(col(rows_s3, "raw_td"), col(rows_s5a, "ring8_pointwise"), atol=1e-10)
    assert np.allclose(col(rows_s3, "raw_td"), col(rows_s5b, "ring8_pointwise"), atol=1e-10)
    assert np.allclose(col(rows_s3, "direct_region"), col(rows_s5a, "ring8_direct"), atol=1e-5)
    assert np.allclose(col(rows_s3, "direct_region"), col(rows_s5b, "ring8_direct"), atol=1e-5)
    assert np.allclose(col(rows_s5a, "fullmap_cnn_direct"), col(rows_s5b, "fullmap_cnn_direct"), atol=1e-5)

    cal_sc = np.array([float(r["calibrated_direct"]) for r in rows_s3], dtype=float).reshape(997, 8)
    cal_pt, cal_ci = bootstrap_central_010(labels_997[:, ::2], cal_sc[:, ::2])
    assert np.isclose(cal_pt, s3["models"]["calibrated_direct"]["central_recall_at_0.10_central_false_areas_per_eye"])

    summary = {
        "audit_status": {"all_checks_passed": True, "stage2_csv_check": s2_check, "stage3_csv_check": s3_check, "stage4_csv_check": s4_check, "stage5a_csv_check": s5a_check, "stage5b_csv_check": s5b_check, "cross_stage_anchors_verified": True},
        "stage1_pilot": {"dev_eyes": s1["development_nested_cv"]["eyes"], "holdout_eyes": s1["holdout"]["eyes"], "pairs_all": s1["holdout"]["pairs"]["all"], "pairs_opposite": s1["holdout"]["pairs"]["opposite_hemifields"], "pairs_same_side": s1["holdout"]["pairs"]["same_hemifield_different_radius"], "per_eye_holdout": s1["holdout"]["per_eye"]},
        "stage2_anatomy": {"development_qc": s2["development_qc"], "gf_qc_after_overlap_exclusion": s2["gf_qc_after_overlap_exclusion"], "primary": s2["primary"]},
        "stage3_central": {"eyes": s3["eyes"], "central_positives": s3["central_positives"], "central_positive_eyes": s3["central_positive_eyes"], "peripheral_positives": s3["peripheral_positives"], "development": s3["development"], "qc_after_overlap_check": s3["qc_after_overlap_check"], "models": s3["models"], "primary_metric_contrasts": s3["primary_metric_contrasts"], "within_eye_central_vs_peripheral": s3["within_eye_central_vs_peripheral"]},
        "stage3_fp_redistribution": s3_fp,
        "stage3_md_strata": s3_md["groups"],
        "stage3_indiana": s3_iu,
        "stage3_indiana_repeat": s3_rep,
        "stage4_granularity": s4["evaluation_997"],
        "stage4_dev": s4["development_cohort"],
        "stage5_fullmap": s5a["evaluation_997"],
        "stage5_spatial_coverage": s5a["spatial_coverage"],
        "stage5_mechanistic": s5b["evaluation_997"],
        "stage5_occlusion": s5b["cnn_spatial_occlusion_997"],
        "stage6_robustness": s6,
        "stage3_calibrated_direct_boot4000": {"calibrated_direct_0.10": cal_pt, "calibrated_direct_0.10_ci95": cal_ci},
    }
    MASTER_AUDIT_JSON.write_text(json.dumps(summary, indent=2, allow_nan=False) + "\n")
    print(f"Master audit passed! Summary written to {MASTER_AUDIT_JSON}")


if __name__ == "__main__":
    main()
