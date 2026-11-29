"""Stage 5b (Exploratory): 2D CNN mechanistic controls (mask-only, global stats, hemifield scramble), occlusion & MD reconciliation."""

import json

import numpy as np

from octvf.datasets import load_all_full_cohorts, write_csv
from octvf.evaluation import (
    FreeResponse,
    bootstrap_mean_central_auc,
    central_false_budget,
    direct_recall,
    roc_auc,
    within_eye_central_ranking,
)
from octvf.models import (
    extract_global_stats,
    fit_direct_logistic,
    fold_indices,
    make_hemifield_scrambled_maps,
    make_mask_only_maps,
    predict_direct_logistic,
    ridge_predict,
    run_occlusion_sensitivity,
    train_eval_cnn,
    tune_direct_logistic,
    tune_ridge,
)
from octvf.paths import STAGES_DIR
from octvf.vf_geometry import load_vf_grid, regional_scores, regional_targets, zones

SEED = 20261129
BOOTSTRAPS = 4000
MODELS = (
    "ring8_pointwise",
    "ring8_direct",
    "fullmap_global_stats_direct",
    "fullmap_cnn_mask_only",
    "fullmap_cnn_hemifield_scrambled",
    "fullmap_cnn_direct",
)
CONTRASTS = (
    ("fullmap_cnn_direct", "fullmap_cnn_hemifield_scrambled"),
    ("fullmap_cnn_direct", "fullmap_global_stats_direct"),
    ("fullmap_cnn_direct", "fullmap_cnn_mask_only"),
    ("fullmap_cnn_hemifield_scrambled", "ring8_pointwise"),
    ("fullmap_global_stats_direct", "ring8_pointwise"),
    ("fullmap_cnn_direct", "ring8_pointwise"),
    ("fullmap_cnn_direct", "ring8_direct"),
    ("fullmap_cnn_hemifield_scrambled", "fullmap_cnn_mask_only"),
)


def main():
    out_dir = STAGES_DIR / "stage5_mechanism"
    out_dir.mkdir(parents=True, exist_ok=True)
    points, positions = load_vf_grid()
    regions = zones(positions)
    central_names = [name for name, _ in regions[::2]]

    dev_eyes, eval_eyes, _, _, _ = load_all_full_cohorts(points)
    dev_x40 = np.stack([e.features for e in dev_eyes])
    dev_maps = np.stack([e.cnn_map for e in dev_eyes])
    dev_y = np.stack([e.td for e in dev_eyes])
    dev_labels = regional_targets(dev_y, positions, regions, -6)
    dev_folds = fold_indices(np.array([e.key.split(":")[0] for e in dev_eyes]), seed=SEED)

    eval_x40 = np.stack([e.features for e in eval_eyes])
    eval_maps = np.stack([e.cnn_map for e in eval_eyes])
    eval_y = np.stack([e.td for e in eval_eyes])
    eval_labels = regional_targets(eval_y, positions, regions, -6)
    eval_md = np.array([e.md for e in eval_eyes], dtype=float)

    dev_scores, eval_scores, dev_settings = {}, {}, {}

    best_pt, _ = tune_ridge(dev_x40[:, :8], dev_y, dev_labels, regions, dev_folds, False)
    dev_scores["ring8_pointwise"] = best_pt["oof_scores"]
    eval_scores["ring8_pointwise"] = regional_scores(ridge_predict(dev_x40[:, :8], dev_y, eval_x40[:, :8], best_pt["alpha"]), regions)
    dev_settings["ring8_pointwise"] = {k: v for k, v in best_pt.items() if not isinstance(v, np.ndarray)}

    best_r8, _ = tune_direct_logistic(dev_x40[:, :8], dev_labels, dev_folds, False)
    dev_scores["ring8_direct"] = best_r8["oof_scores"]
    eval_scores["ring8_direct"] = predict_direct_logistic(eval_x40[:, :8], fit_direct_logistic(dev_x40[:, :8], dev_labels, best_r8["alpha"], best_r8["local_penalty"]))
    dev_settings["ring8_direct"] = {k: v for k, v in best_r8.items() if not isinstance(v, np.ndarray)}

    dev_stats22, eval_stats22 = extract_global_stats(dev_maps), extract_global_stats(eval_maps)
    best_g22, _ = tune_direct_logistic(dev_stats22, dev_labels, dev_folds, False)
    dev_scores["fullmap_global_stats_direct"] = best_g22["oof_scores"]
    eval_scores["fullmap_global_stats_direct"] = predict_direct_logistic(eval_stats22, fit_direct_logistic(dev_stats22, dev_labels, best_g22["alpha"], 1.0))
    dev_settings["fullmap_global_stats_direct"] = {k: v for k, v in best_g22.items() if not isinstance(v, np.ndarray)}

    oof_mask, eval_mask, _ = train_eval_cnn(dev_eyes, make_mask_only_maps(dev_maps), dev_labels, dev_folds, make_mask_only_maps(eval_maps), seed=SEED, mask_only=True)
    dev_scores["fullmap_cnn_mask_only"], eval_scores["fullmap_cnn_mask_only"] = oof_mask, eval_mask

    oof_scr, eval_scr, _ = train_eval_cnn(dev_eyes, make_hemifield_scrambled_maps(dev_eyes, dev_maps, seed=SEED), dev_labels, dev_folds, make_hemifield_scrambled_maps(eval_eyes, eval_maps, seed=SEED), seed=SEED)
    dev_scores["fullmap_cnn_hemifield_scrambled"], eval_scores["fullmap_cnn_hemifield_scrambled"] = oof_scr, eval_scr

    oof_cnn, eval_cnn, _, fold_models = train_eval_cnn(dev_eyes, dev_maps, dev_labels, dev_folds, eval_maps, seed=SEED, return_models=True)
    dev_scores["fullmap_cnn_direct"], eval_scores["fullmap_cnn_direct"] = oof_cnn, eval_cnn

    occlusion = run_occlusion_sensitivity(fold_models, eval_maps, eval_labels, eval_cnn, central_names)

    n = len(eval_labels)
    per_eye = np.ones(n, dtype=int)
    ref_pe = np.ones(len(dev_labels), dtype=int)
    central_labels = eval_labels[:, ::2]
    center_mask = np.broadcast_to(np.arange(8) % 2 == 0, eval_labels.shape)
    draws = np.random.default_rng(SEED).multinomial(n, np.full(n, 1.0 / n), size=BOOTSTRAPS)

    models_out, sampled_010, sampled_auc = {}, {}, {}
    for m in MODELS:
        sc = eval_scores[m]
        cc = FreeResponse.from_scores(central_labels, sc[:, ::2])
        fc = FreeResponse.from_scores(eval_labels, sc)
        sampled_010[m] = np.array([cc.recall_at(c, 0.10) for c in draws])
        sampled_auc[m] = bootstrap_mean_central_auc(central_labels, sc[:, ::2], draws)
        emp_cut = cc.operating_threshold(per_eye, 0.10)
        flagged = sc[:, ::2] >= emp_cut
        per_q = {}
        for j, zn in enumerate(central_names):
            tp = int((flagged[:, j] & central_labels[:, j]).sum())
            fp = int((flagged[:, j] & ~central_labels[:, j]).sum())
            pos = int(central_labels[:, j].sum())
            per_q[zn] = {"tp": tp, "fp": fp, "alerts": tp + fp, "recall": float(tp / pos), "auc": roc_auc(central_labels[:, j], sc[:, 2 * j])}
        c_aucs = [per_q[zn]["auc"] for zn in central_names]
        models_out[m] = {
            "central_recall_at_0.10_central_false_areas_per_eye": cc.recall_at(per_eye, 0.10),
            "central_recall_at_0.10_ci95": np.nanpercentile(sampled_010[m], [2.5, 97.5]).tolist(),
            "mean_central_per_zone_auc": float(np.mean(c_aucs)),
            "mean_central_per_zone_auc_ci95": np.nanpercentile(sampled_auc[m], [2.5, 97.5]).tolist(),
            "all_recall_at_0.50_false_areas_per_eye": fc.recall_at(per_eye, 0.50),
            "central_recall_at_0.50_false_areas_per_eye": fc.recall_subset_at(per_eye, 0.50, center_mask),
            "peripheral_recall_at_0.50_false_areas_per_eye": fc.recall_subset_at(per_eye, 0.50, ~center_mask),
            "central_fp_at_0.50_false_areas_per_eye": central_false_budget(fc, eval_labels, 0.50),
            "quadrant_breakdown_at_emp_0.10": {"upper_nasal_share_of_central_alerts": float(per_q["upper_nasal_central"]["alerts"] / max(1, int(flagged.sum()))), "quadrants": per_q},
        }

    contrasts = {
        f"{a}_minus_{b}": {
            "central_recall_0.10_diff": float(models_out[a]["central_recall_at_0.10_central_false_areas_per_eye"] - models_out[b]["central_recall_at_0.10_central_false_areas_per_eye"]),
            "central_recall_0.10_ci95": np.nanpercentile(sampled_010[a] - sampled_010[b], [2.5, 97.5]).tolist(),
            "mean_central_auc_diff": float(models_out[a]["mean_central_per_zone_auc"] - models_out[b]["mean_central_per_zone_auc"]),
            "mean_central_auc_ci95": np.nanpercentile(sampled_auc[a] - sampled_auc[b], [2.5, 97.5]).tolist(),
        }
        for a, b in CONTRASTS
    }
    ranking, _, _ = within_eye_central_ranking(central_labels, eval_scores, draws)

    md_rec = {}
    for sname, mask in (("MD >= -6 dB", eval_md >= -6), ("-12 <= MD < -6 dB", (eval_md >= -12) & (eval_md < -6)), ("MD < -12 dB", eval_md < -12)):
        c_lbl = central_labels[mask]
        sn = int(mask.sum())
        pe = np.ones(sn, dtype=int)
        sd = np.random.default_rng(SEED).multinomial(sn, np.full(sn, 1.0 / sn), size=BOOTSTRAPS)
        s_mod, s_auc = {}, {}
        for m in MODELS:
            sc = eval_scores[m][mask, ::2]
            sa = bootstrap_mean_central_auc(c_lbl, sc, sd)
            s_auc[m] = sa
            s_mod[m] = {"mean_central_auc": float(np.mean([roc_auc(c_lbl[:, j], sc[:, j]) for j in range(4)])), "mean_central_auc_ci95": np.nanpercentile(sa, [2.5, 97.5]).tolist(), "central_recall_at_0.10_per_eye": FreeResponse.from_scores(c_lbl, sc).recall_at(pe, 0.10)}
        md_rec[sname] = {
            "eyes": sn,
            "central_positive_regions": int(c_lbl.sum()),
            "models": s_mod,
            "contrasts": {"fullmap_cnn_direct_minus_ring8_pointwise": {"mean_central_auc_diff": float(s_mod["fullmap_cnn_direct"]["mean_central_auc"] - s_mod["ring8_pointwise"]["mean_central_auc"]), "mean_central_auc_diff_ci95": np.nanpercentile(s_auc["fullmap_cnn_direct"] - s_auc["ring8_pointwise"], [2.5, 97.5]).tolist()}},
        }

    rows = []
    for i, eye in enumerate(eval_eyes):
        for j, (zn, _) in enumerate(regions):
            rows.append({"case_id": eye.key, "zone": zn, "label": int(eval_labels[i, j]), **{m: float(eval_scores[m][i, j]) for m in MODELS}})
    write_csv(out_dir / "eval_997_scores.csv", rows)
    for m in MODELS:
        assert np.isclose(direct_recall(central_labels, eval_scores[m][:, ::2], 0.10), models_out[m]["central_recall_at_0.10_central_false_areas_per_eye"])

    payload = {
        "analysis_status": {"exploratory_reanalysis": True, "eyes": n, "seed": SEED, "bootstraps": BOOTSTRAPS},
        "development_cohort": {"eyes": len(dev_eyes), "models": dev_settings},
        "evaluation_997": {"eyes": n, "central_positives": int(central_labels.sum()), "central_positive_eyes": int(central_labels.any(axis=1).sum()), "models": models_out, "ablation_contrasts": contrasts, "within_eye_central_ranking": ranking, "md_stratum_reconciliation": md_rec},
        "cnn_spatial_occlusion_997": occlusion,
    }
    (out_dir / "stage5_mechanism_results.json").write_text(json.dumps(payload, indent=2) + "\n")
    print("Stage 5b ablation contrasts:", contrasts["fullmap_cnn_direct_minus_fullmap_cnn_hemifield_scrambled"])


if __name__ == "__main__":
    main()
