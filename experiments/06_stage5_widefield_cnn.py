"""Stage 5a (Exploratory): Wide-field 72-dim polar RNFL features and FullMapRNFLNet 2D spatial CNN (n = 997)."""

import json

import numpy as np

from octvf.datasets import load_all_full_cohorts, write_csv
from octvf.evaluation import (
    FreeResponse,
    bootstrap_mean_central_auc,
    direct_recall,
    roc_auc,
    within_eye_central_ranking,
)
from octvf.models import (
    fit_direct_logistic,
    fold_indices,
    make_polar_hemifield_permuted,
    predict_direct_logistic,
    ridge_predict,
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
    "ring40_direct",
    "fullmap_polar_direct",
    "fullmap_polar_hemifield_permuted",
    "fullmap_cnn_direct",
)
CONTRASTS = (
    ("fullmap_polar_direct", "ring8_direct"),
    ("fullmap_cnn_direct", "ring8_direct"),
    ("fullmap_polar_direct", "ring8_pointwise"),
    ("fullmap_cnn_direct", "ring8_pointwise"),
    ("ring40_direct", "ring8_direct"),
    ("fullmap_polar_direct", "fullmap_polar_hemifield_permuted"),
    ("ring8_direct", "ring8_pointwise"),
)


def quadrant_breakdown(central_labels, central_scores, central_zone_names, emp_cut):
    flagged = central_scores >= emp_cut
    total_tp = int((flagged & central_labels).sum())
    total_fp = int((flagged & ~central_labels).sum())
    total_alerts = max(1, int(flagged.sum()))
    per_quad = {}
    for j, zn in enumerate(central_zone_names):
        tp = int((flagged[:, j] & central_labels[:, j]).sum())
        fp = int((flagged[:, j] & ~central_labels[:, j]).sum())
        pos = int(central_labels[:, j].sum())
        per_quad[zn] = {
            "positive_regions": pos,
            "tp": tp,
            "fp": fp,
            "alerts": tp + fp,
            "recall": float(tp / pos) if pos else float("nan"),
            "auc": roc_auc(central_labels[:, j], central_scores[:, j]),
        }
    un = per_quad["upper_nasal_central"]
    return {
        "empirical_threshold_0.10": float(emp_cut),
        "total_tp": total_tp,
        "total_fp": total_fp,
        "achieved_central_fp_per_eye": float(total_fp / len(central_labels)),
        "upper_nasal_share_of_central_alerts": float(un["alerts"] / total_alerts),
        "upper_nasal_share_of_central_fp": float(un["fp"] / max(1, total_fp)),
        "quadrants": per_quad,
    }


def main():
    out_dir = STAGES_DIR / "stage5_widefield"
    out_dir.mkdir(parents=True, exist_ok=True)
    points, positions = load_vf_grid()
    regions = zones(positions)
    central_names = [name for name, _ in regions[::2]]

    dev_eyes, eval_eyes, _, _, _ = load_all_full_cohorts(points)
    dev_x40 = np.stack([e.features for e in dev_eyes])
    dev_p72 = np.stack([e.polar72 for e in dev_eyes])
    dev_maps = np.stack([e.cnn_map for e in dev_eyes])
    dev_y = np.stack([e.td for e in dev_eyes])
    dev_labels = regional_targets(dev_y, positions, regions, -6)
    dev_folds = fold_indices(np.array([e.key.split(":")[0] for e in dev_eyes]), seed=SEED)

    eval_x40 = np.stack([e.features for e in eval_eyes])
    eval_p72 = np.stack([e.polar72 for e in eval_eyes])
    eval_maps = np.stack([e.cnn_map for e in eval_eyes])
    eval_y = np.stack([e.td for e in eval_eyes])
    eval_labels = regional_targets(eval_y, positions, regions, -6)

    dev_scores, eval_scores, dev_settings = {}, {}, {}

    # 1. Anchor: ring8_pointwise
    best_pt, _ = tune_ridge(dev_x40[:, :8], dev_y, dev_labels, regions, dev_folds, False)
    dev_scores["ring8_pointwise"] = best_pt["oof_scores"]
    eval_scores["ring8_pointwise"] = regional_scores(ridge_predict(dev_x40[:, :8], dev_y, eval_x40[:, :8], best_pt["alpha"]), regions)
    dev_settings["ring8_pointwise"] = {k: v for k, v in best_pt.items() if not isinstance(v, np.ndarray)}

    # 2. Direct logistic baselines & widefield polar
    views = {
        "ring8_direct": (dev_x40[:, :8], eval_x40[:, :8], False),
        "ring40_direct": (dev_x40, eval_x40, True),
        "fullmap_polar_direct": (dev_p72, eval_p72, True),
        "fullmap_polar_hemifield_permuted": (
            make_polar_hemifield_permuted(dev_eyes, dev_p72, seed=SEED),
            make_polar_hemifield_permuted(eval_eyes, eval_p72, seed=SEED),
            True,
        ),
    }
    for m, (dx, ex, lp) in views.items():
        best_l, _ = tune_direct_logistic(dx, dev_labels, dev_folds, lp)
        dev_scores[m] = best_l["oof_scores"]
        dev_settings[m] = {k: v for k, v in best_l.items() if not isinstance(v, np.ndarray)}
        eval_scores[m] = predict_direct_logistic(ex, fit_direct_logistic(dx, dev_labels, best_l["alpha"], best_l["local_penalty"]))

    # 3. 2D FullMapRNFLNet CNN
    oof_cnn, eval_cnn, cnn_logs = train_eval_cnn(dev_eyes, dev_maps, dev_labels, dev_folds, eval_maps, seed=SEED)
    dev_scores["fullmap_cnn_direct"] = oof_cnn
    eval_scores["fullmap_cnn_direct"] = eval_cnn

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
        dev_cut = FreeResponse.from_scores(dev_labels[:, ::2], dev_scores[m][:, ::2]).operating_threshold(ref_pe, 0.10)
        flag_dev = sc[:, ::2] >= dev_cut
        c_aucs = [roc_auc(central_labels[:, j], sc[:, 2 * j]) for j in range(4)]
        models_out[m] = {
            "central_recall_at_0.10_central_false_areas_per_eye": cc.recall_at(per_eye, 0.10),
            "central_recall_at_0.10_ci95": np.nanpercentile(sampled_010[m], [2.5, 97.5]).tolist(),
            "mean_central_per_zone_auc": float(np.mean(c_aucs)),
            "mean_central_per_zone_auc_ci95": np.nanpercentile(sampled_auc[m], [2.5, 97.5]).tolist(),
            "all_recall_at_0.50_false_areas_per_eye": fc.recall_at(per_eye, 0.50),
            "central_recall_at_0.50_false_areas_per_eye": fc.recall_subset_at(per_eye, 0.50, center_mask),
            "peripheral_recall_at_0.50_false_areas_per_eye": fc.recall_subset_at(per_eye, 0.50, ~center_mask),
            "central_fp_at_0.50_false_areas_per_eye": float(
                np.interp(0.50, fc.curve(per_eye)[0], np.r_[0, np.cumsum(((fc.order % 8) % 2 == 0) & ~fc.positive)[fc.ends]] / n)
            ),
            "quadrant_breakdown_at_emp_0.10": quadrant_breakdown(central_labels, sc[:, ::2], central_names, emp_cut),
            "fixed_threshold_central_tp_regions": int((flag_dev & central_labels).sum()),
            "fixed_threshold_central_recall": float((flag_dev & central_labels).sum() / central_labels.sum()),
            "fixed_threshold_central_fp_regions": int((flag_dev & ~central_labels).sum()),
            "fixed_threshold_central_fp_per_eye": float((flag_dev & ~central_labels).sum() / n),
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

    rows = []
    for i, eye in enumerate(eval_eyes):
        for j, (zn, _) in enumerate(regions):
            rows.append({"case_id": eye.key, "zone": zn, "label": int(eval_labels[i, j]), **{m: float(eval_scores[m][i, j]) for m in MODELS}})
    write_csv(out_dir / "eval_997_scores.csv", rows)
    for m in MODELS:
        assert np.isclose(direct_recall(central_labels, eval_scores[m][:, ::2], 0.10), models_out[m]["central_recall_at_0.10_central_false_areas_per_eye"])

    payload = {
        "analysis_status": {"exploratory_reanalysis": True, "eyes": n, "seed": SEED},
        "spatial_coverage": {
            "dev_mean_ring_valid_share": float(np.mean([e.ring_valid_share for e in dev_eyes])),
            "dev_mean_fullpolar_valid_share": float(np.mean([e.fullpolar_valid_share for e in dev_eyes])),
            "eval_mean_ring_valid_share": float(np.mean([e.ring_valid_share for e in eval_eyes])),
            "eval_mean_fullpolar_valid_share": float(np.mean([e.fullpolar_valid_share for e in eval_eyes])),
        },
        "development_cohort": {"eyes": len(dev_eyes), "models": dev_settings, "cnn_folds": cnn_logs},
        "evaluation_997": {"eyes": n, "central_positives": int(central_labels.sum()), "models": models_out, "primary_metric_contrasts_at_0.10_central_fp": contrasts, "within_eye_central_ranking": ranking},
    }
    (out_dir / "stage5_widefield_results.json").write_text(json.dumps(payload, indent=2) + "\n")
    print("Stage 5a CNN - ring8_pointwise:", contrasts["fullmap_cnn_direct_minus_ring8_pointwise"])


if __name__ == "__main__":
    main()
