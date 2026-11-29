"""Stage 4 (Exploratory): Circumpapillary ring feature granularity (8 vs 40 features) on n = 997 eyes."""

import json

import numpy as np

from octvf.datasets import load_all_full_cohorts, write_csv
from octvf.evaluation import FreeResponse, direct_recall, rank_vectors, roc_auc, within_eye_central_ranking
from octvf.models import fold_indices, make_hemifield_mismatched, ridge_predict, tune_ridge
from octvf.paths import STAGES_DIR
from octvf.vf_geometry import load_vf_grid, regional_scores, regional_targets, zones

SEED = 20261129
BOOTSTRAPS = 4000
MODELS = ("all_fine", "sector", "hemifield_mismatched_fine", "global_oct", "position_only")
CONTRASTS = (
    ("all_fine", "sector"),
    ("all_fine", "hemifield_mismatched_fine"),
    ("hemifield_mismatched_fine", "sector"),
    ("all_fine", "global_oct"),
    ("sector", "global_oct"),
    ("all_fine", "position_only"),
    ("sector", "position_only"),
)


def main():
    out_dir = STAGES_DIR / "stage4_granularity"
    out_dir.mkdir(parents=True, exist_ok=True)
    points, positions = load_vf_grid()
    regions = zones(positions)

    dev_eyes, eval_eyes, audit, n_src, untouched = load_all_full_cohorts(points)
    dev_x40 = np.stack([e.features for e in dev_eyes])
    dev_y = np.stack([e.td for e in dev_eyes])
    dev_labels = regional_targets(dev_y, positions, regions, -6)
    dev_folds = fold_indices(np.array([e.key.split(":")[0] for e in dev_eyes]), seed=SEED)

    eval_x40 = np.stack([e.features for e in eval_eyes])
    eval_y = np.stack([e.td for e in eval_eyes])
    eval_labels = regional_targets(eval_y, positions, regions, -6)

    dev_views = {
        "all_fine": dev_x40,
        "sector": dev_x40[:, :8],
        "hemifield_mismatched_fine": make_hemifield_mismatched(dev_eyes, dev_x40, seed=SEED),
        "global_oct": dev_x40[:, :8].mean(axis=1, keepdims=True),
    }
    eval_views = {
        "all_fine": eval_x40,
        "sector": eval_x40[:, :8],
        "hemifield_mismatched_fine": make_hemifield_mismatched(eval_eyes, eval_x40, seed=SEED),
        "global_oct": eval_x40[:, :8].mean(axis=1, keepdims=True),
    }

    dev_scores, eval_scores, eval_td_preds, dev_settings = {}, {}, {}, {}
    for m in ("all_fine", "sector", "hemifield_mismatched_fine", "global_oct"):
        best, _ = tune_ridge(dev_views[m], dev_y, dev_labels, regions, dev_folds, tune_local_penalty=(m in ("all_fine", "hemifield_mismatched_fine")))
        dev_scores[m] = best["oof_scores"]
        dev_settings[m] = {k: v for k, v in best.items() if not isinstance(v, np.ndarray)}
        td_pred = ridge_predict(dev_views[m], dev_y, eval_views[m], best["alpha"], best["local_penalty"])
        eval_td_preds[m] = td_pred
        eval_scores[m] = regional_scores(td_pred, regions)

    priors = dev_labels.mean(axis=0)
    dev_scores["position_only"] = np.broadcast_to(priors, dev_labels.shape)
    eval_scores["position_only"] = np.broadcast_to(priors, eval_labels.shape)

    n = len(eval_labels)
    per_eye = np.ones(n, dtype=int)
    ref_pe = np.ones(len(dev_labels), dtype=int)
    central_labels = eval_labels[:, ::2]
    center_mask = np.broadcast_to(np.arange(8) % 2 == 0, eval_labels.shape)
    draws = np.random.default_rng(SEED).multinomial(n, np.full(n, 1.0 / n), size=BOOTSTRAPS)
    sampled_010 = {m: np.array([FreeResponse.from_scores(central_labels, eval_scores[m][:, ::2]).recall_at(c, 0.10) for c in draws]) for m in MODELS}

    models_out = {}
    truth_ranks = rank_vectors(eval_y)
    for m in MODELS:
        cc = FreeResponse.from_scores(central_labels, eval_scores[m][:, ::2])
        fc = FreeResponse.from_scores(eval_labels, eval_scores[m])
        dev_cut = FreeResponse.from_scores(dev_labels[:, ::2], dev_scores[m][:, ::2]).operating_threshold(ref_pe, 0.10)
        flag_dev = eval_scores[m][:, ::2] >= dev_cut
        aucs = [roc_auc(central_labels[:, j], eval_scores[m][:, 2 * j]) for j in range(4)]
        mae_db = float(np.abs(eval_td_preds[m] - eval_y).mean()) if m in eval_td_preds else None
        sp = float(np.sum(truth_ranks * rank_vectors(eval_td_preds[m]), axis=1).mean()) if m in eval_td_preds else None
        models_out[m] = {
            "central_recall_at_0.10_central_false_areas_per_eye": cc.recall_at(per_eye, 0.10),
            "central_recall_at_0.10_ci95": np.nanpercentile(sampled_010[m], [2.5, 97.5]).tolist(),
            "all_recall_at_0.50_false_areas_per_eye": fc.recall_at(per_eye, 0.50),
            "central_recall_at_0.50_false_areas_per_eye": fc.recall_subset_at(per_eye, 0.50, center_mask),
            "peripheral_recall_at_0.50_false_areas_per_eye": fc.recall_subset_at(per_eye, 0.50, ~center_mask),
            "mean_central_per_zone_auc": float(np.mean(aucs)),
            "fixed_threshold_central_tp_regions": int((flag_dev & central_labels).sum()),
            "fixed_threshold_central_recall": float((flag_dev & central_labels).sum() / central_labels.sum()),
            "fixed_threshold_central_fp_regions": int((flag_dev & ~central_labels).sum()),
            "fixed_threshold_central_fp_per_eye": float((flag_dev & ~central_labels).sum() / n),
            "mae_dB": mae_db,
            "mean_point_spearman": sp,
        }

    contrasts = {
        f"{a}_minus_{b}": {
            "estimate": float(models_out[a]["central_recall_at_0.10_central_false_areas_per_eye"] - models_out[b]["central_recall_at_0.10_central_false_areas_per_eye"]),
            "ci95": np.nanpercentile(sampled_010[a] - sampled_010[b], [2.5, 97.5]).tolist(),
        }
        for a, b in CONTRASTS
    }
    ranking, _, _ = within_eye_central_ranking(central_labels, eval_scores, draws)

    rows = []
    for i, eye in enumerate(eval_eyes):
        for j, (zname, _) in enumerate(regions):
            rows.append({"case_id": eye.key, "zone": zname, "label": int(eval_labels[i, j]), **{m: float(eval_scores[m][i, j]) for m in MODELS}})
    write_csv(out_dir / "eval_997_scores.csv", rows)
    for m in MODELS:
        assert np.isclose(direct_recall(central_labels, eval_scores[m][:, ::2], 0.10), models_out[m]["central_recall_at_0.10_central_false_areas_per_eye"])

    payload = {
        "analysis_status": {"exploratory_reanalysis": True, "eyes": n, "seed": SEED, "bootstraps": BOOTSTRAPS},
        "development_cohort": {"eyes": len(dev_eyes), "models": dev_settings},
        "evaluation_997": {
            "eyes": n,
            "central_positives": int(central_labels.sum()),
            "models": models_out,
            "primary_metric_contrasts_at_0.10_central_fp": contrasts,
            "within_eye_central_ranking": ranking,
        },
    }
    (out_dir / "stage4_results.json").write_text(json.dumps(payload, indent=2) + "\n")
    print("Stage 4 all_fine - sector:", contrasts["all_fine_minus_sector"])


if __name__ == "__main__":
    main()
