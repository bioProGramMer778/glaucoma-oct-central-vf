"""Stage 3: Held-out central 24-2 localization (n = 997), Indiana transfer (n = 40), FP redistribution, and repeat VF."""

import argparse
from collections import Counter
from dataclasses import replace
import json

import numpy as np

from octvf.datasets import audit_overlap, load_gdp, load_gf, matrix_from_ring_eyes, read_csv, write_csv
from octvf.evaluation import FreeResponse, central_false_budget, direct_recall, roc_auc, validate_rank_order
from octvf.models import NegativeReference, fit_direct_logistic, fold_indices, predict_direct_logistic, ridge_predict
from octvf.paths import DATA_DIR, STAGES_DIR
from octvf.vf_geometry import load_vf_grid, low_pair_masks, regional_scores, regional_targets, zones

MODELS = ("raw_td", "calibrated_td", "direct_region", "calibrated_direct", "position_only")
PRIMARY = "calibrated_direct"
BASELINE = "raw_td"
ALPHAS = (0.1, 1.0, 10.0, 100.0)
SEED = 20261129
SAMPLES = 2000


def train_stage3(eyes, x, y, labels, regions):
    folds = fold_indices(np.array([eye.key.split(":")[0] for eye in eyes]), seed=SEED)
    indices = np.arange(len(x))
    raw = np.empty_like(labels, dtype=float)
    all_direct = {alpha: np.empty_like(raw) for alpha in ALPHAS}
    for val in folds:
        tr = np.setdiff1d(indices, val)
        raw[val] = regional_scores(ridge_predict(x[tr], y[tr], x[val], 100), regions)
        for alpha in ALPHAS:
            all_direct[alpha][val] = predict_direct_logistic(x[val], fit_direct_logistic(x[tr], labels[tr], alpha))
    auc = {alpha: float(np.mean([roc_auc(labels[:, k], score[:, k]) for k in range(8)])) for alpha, score in all_direct.items()}
    alpha = max(auc, key=auc.get)
    direct = all_direct[alpha]
    references = NegativeReference(labels, raw), NegativeReference(labels, direct)
    priors = labels.mean(axis=0)
    return {
        "raw_td": raw,
        "calibrated_td": references[0].transform(raw),
        "direct_region": direct,
        "calibrated_direct": references[1].transform(direct),
        "position_only": np.broadcast_to(priors, raw.shape),
    }, references, priors, alpha, auc


def predict_all(train_x, train_y, train_labels, test_x, regions, alpha, references, priors):
    raw = regional_scores(ridge_predict(train_x, train_y, test_x, 100), regions)
    direct = predict_direct_logistic(test_x, fit_direct_logistic(train_x, train_labels, alpha))
    return {
        "raw_td": raw,
        "calibrated_td": references[0].transform(raw),
        "direct_region": direct,
        "calibrated_direct": references[1].transform(direct),
        "position_only": np.broadcast_to(priors, raw.shape),
    }


def compute_metrics(labels, scores, ref_labels, ref_scores):
    center = np.broadcast_to(np.arange(labels.shape[1]) % 2 == 0, labels.shape)
    central_labels = labels[:, ::2]
    per_eye = np.ones(len(labels), dtype=int)
    ref_per_eye = np.ones(len(ref_labels), dtype=int)
    curves_full = {name: FreeResponse.from_scores(labels, score) for name, score in scores.items()}
    curves_center = {name: FreeResponse.from_scores(central_labels, score[:, ::2]) for name, score in scores.items()}

    result = {}
    for model, curve in curves_center.items():
        cutoff = FreeResponse.from_scores(ref_labels[:, ::2], ref_scores[model][:, ::2]).operating_threshold(ref_per_eye, 0.10)
        positive = scores[model][:, ::2] >= cutoff
        full = curves_full[model]
        aucs = np.array([roc_auc(central_labels[:, j], scores[model][:, 2 * j]) for j in range(4)])
        est_aucs = aucs[np.isfinite(aucs)]
        result[model] = {
            "central_recall_at_0.10_central_false_areas_per_eye": curve.recall_at(per_eye, 0.10),
            "all_recall_at_0.50_false_areas_per_eye": full.recall_at(per_eye, 0.50),
            "central_recall_at_0.50_false_areas_per_eye": full.recall_subset_at(per_eye, 0.50, center),
            "peripheral_recall_at_0.50_false_areas_per_eye": full.recall_subset_at(per_eye, 0.50, ~center),
            "central_fp_at_0.50_false_areas_per_eye": central_false_budget(full, labels, 0.50),
            "development_fixed_threshold": cutoff if np.isfinite(cutoff) else None,
            "fixed_threshold_central_fp_per_eye": float((positive & ~central_labels).sum() / len(labels)),
            "fixed_threshold_central_recall": float((positive & central_labels).sum() / central_labels.sum()),
            "mean_central_per_zone_auc": float(est_aucs.mean()) if est_aucs.size else None,
            "central_zones_with_estimable_auc": int(est_aucs.size),
        }

    draws = np.random.default_rng(SEED).multinomial(len(labels), np.ones(len(labels)) / len(labels), size=SAMPLES)
    sampled = {name: np.array([curve.recall_at(cnt, 0.10) for cnt in draws]) for name, curve in curves_center.items()}
    main_key = "central_recall_at_0.10_central_false_areas_per_eye"
    contrasts = {}
    for new, comp in ((PRIMARY, BASELINE), ("calibrated_td", BASELINE), ("direct_region", BASELINE), (PRIMARY, "direct_region"), (PRIMARY, "calibrated_td")):
        contrasts[f"{new}_minus_{comp}"] = {
            "estimate": float(result[new][main_key] - result[comp][main_key]),
            "ci95": np.nanpercentile(sampled[new] - sampled[comp], [2.5, 97.5]).tolist(),
        }
    return {
        "eyes": len(labels),
        "central_positives": int(central_labels.sum()),
        "central_positive_eyes": int(central_labels.any(axis=1).sum()),
        "peripheral_positives": int(labels[:, 1::2].sum()),
        "models": result,
        "primary_metric_contrasts": contrasts,
        "within_eye_central_vs_peripheral": validate_rank_order(labels, scores, draws, primary=PRIMARY, baseline=BASELINE),
    }


def fp_redistribution_check(rows, primary_json, out_dir):
    id_col = "case_id" if "case_id" in rows[0] else next(k for k in rows[0] if k.endswith("case_id"))
    ids = {name: i for i, name in enumerate(sorted({r[id_col] for r in rows}))}
    n = len(ids)
    budgets = (0.25, 0.50, 1.00)
    metrics = ("all_recall", "central_recall", "peripheral_recall", "central_fp_per_eye")

    def _ordered(model):
        sc = np.array([float(r[model]) for r in rows])
        order = np.argsort(-sc, kind="stable")
        last = np.r_[np.flatnonzero(np.diff(sc[order]) != 0), len(sc) - 1]
        pos = np.array([str(r["label"]) == "1" for r in rows])[order]
        cen = np.array([r["zone"].endswith("_central") for r in rows])[order]
        eyes = np.array([ids[r[id_col]] for r in rows])[order]
        events = np.stack((~pos, pos, pos & cen, pos & ~cen, ~pos & cen)).astype(float)
        return eyes, events, last

    def _eval(cohort, counts):
        eyes, events, last = cohort
        se = events * counts[eyes]
        cum = np.c_[np.zeros(5), np.cumsum(se, axis=1)[:, last]]
        num = counts.sum()
        x = cum[0] / num
        outs = cum[1:] / np.r_[se[1:4].sum(axis=1), num][:, None]
        return np.array([np.interp(budgets, x, row) for row in outs]).T

    base, dir_ord, alt = _ordered("raw_td"), _ordered("direct_region"), _ordered("calibrated_direct")
    obs = np.ones(n, dtype=int)
    b_res, d_res, a_res = _eval(base, obs), _eval(dir_ord, obs), _eval(alt, obs)
    draws = np.random.default_rng(20261128).multinomial(n, np.full(n, 1 / n), size=4000)
    boot = np.array([_eval(alt, cnt) - _eval(base, cnt) for cnt in draws])
    boot_same = np.array([_eval(alt, cnt) - _eval(dir_ord, cnt) for cnt in draws])
    ci = np.percentile(boot, (2.5, 97.5), axis=0)
    ci_same = np.percentile(boot_same, (2.5, 97.5), axis=0)
    res = {"eyes": n, "paired_resamples": 4000, "descriptive_after_initial_evaluation": True}
    for bi, bval in enumerate(budgets):
        res[f"{bval:.2f}"] = {
            m: {"raw_td": float(b_res[bi, mi]), "calibrated_direct": float(a_res[bi, mi]), "difference": float(a_res[bi, mi] - b_res[bi, mi]), "difference_ci95": ci[:, bi, mi].tolist()}
            for mi, m in enumerate(metrics)
        }
    res["same_model_calibrated_minus_direct"] = {
        f"{bval:.2f}": {
            m: {"direct_region": float(d_res[bi, mi]), "calibrated_direct": float(a_res[bi, mi]), "difference": float(a_res[bi, mi] - d_res[bi, mi]), "difference_ci95": ci_same[:, bi, mi].tolist()}
            for mi, m in enumerate(metrics)
        }
        for bi, bval in enumerate(budgets)
    }
    for m in ("raw_td", "direct_region", "calibrated_direct"):
        src = res["same_model_calibrated_minus_direct"]["0.50"] if m == "direct_region" else res["0.50"]
        assert np.isclose(src["central_recall"][m], primary_json["models"][m]["central_recall_at_0.50_false_areas_per_eye"])
        assert np.isclose(src["central_fp_per_eye"][m], primary_json["models"][m]["central_fp_at_0.50_false_areas_per_eye"])
    (out_dir / "fp_redistribution.json").write_text(json.dumps(res, indent=2) + "\n")


def repeat_vf_check(positions, regions, out_dir):
    with np.load(DATA_DIR / "Indiana" / "aligned.npz", allow_pickle=False) as data:
        res = {"index_eyes": len(data["ids"]), "results": {}}
        for limit in (90, 180):
            by_m = {}
            for measure in ("td", "pd"):
                orig, rep = data[measure], data[f"repeat_{measure}_{limit}"]
                avail = np.isfinite(orig).all(axis=1) & np.isfinite(rep).all(axis=1)
                orig_p = low_pair_masks(orig, positions, regions)
                fol_p = low_pair_masks(rep[avail], positions, regions)
                pos = np.column_stack([pairs[avail].any(axis=1) for pairs in orig_p])
                repro = np.column_stack([(a[avail] & b).any(axis=1) for a, b in zip(orig_p, fol_p)])
                by_m[measure] = {
                    "index_eyes_with_central_low_region": int(pos[:, ::2].any(axis=1).sum()),
                    "evaluable_central_low_regions": int(pos[:, ::2].sum()),
                    "central_regions_with_same_adjacent_points": int(repro[:, ::2].sum()),
                    "evaluable_low_regions": int(pos.sum()),
                    "regions_with_same_adjacent_points": int(repro.sum()),
                    "complete_index_and_repeat": int(avail.sum()),
                    "all_index_eyes_with_central_low_region": int(np.column_stack([pairs.any(axis=1) for pairs in orig_p])[:, ::2].any(axis=1).sum()),
                }
            res["results"][f"7_to_{limit}_days"] = by_m
    (out_dir / "indiana_repeat_vf.json").write_text(json.dumps(res, indent=2) + "\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--validate", action="store_true")
    parser.add_argument("--indiana", action="store_true")
    parser.add_argument("--redistribution-only", action="store_true", help="Recompute fp_redistribution.json from saved eval_997_scores.csv and stage3_results.json.")
    args = parser.parse_args()

    out_dir = STAGES_DIR / "stage3_central"
    out_dir.mkdir(parents=True, exist_ok=True)
    if args.redistribution_only:
        rows = read_csv(out_dir / "eval_997_scores.csv")
        primary_json = json.loads((out_dir / "stage3_results.json").read_text(encoding="utf-8"))
        fp_redistribution_check(rows, primary_json, out_dir)
        print(f"Updated {out_dir / 'fp_redistribution.json'} with vs-ridge and same-model contrasts.")
        return
    points, positions = load_vf_grid()
    regions = zones(positions)
    all_gdp, gdp = load_gdp(points)
    gf_prev = load_gf("test")
    gf_prev_f, _ = audit_overlap(all_gdp, gf_prev)
    dev = [replace(e, key="GDP:" + e.key) for e in gdp] + [replace(e, key="GF-test:" + e.key) for e in gf_prev_f]
    eyes, raw_x, y = matrix_from_ring_eyes(dev)
    x = raw_x[:, :8]
    labels = regional_targets(y, positions, regions, -6)
    dev_scores, refs, priors, alpha, auc = train_stage3(eyes, x, y, labels, regions)
    dev_res = {"model_eyes_by_release": dict(Counter(e.key.split(":")[0] for e in eyes)), "central_positive_regions": int(labels[:, ::2].sum()), "region_alpha": alpha, "region_oof_auc_by_alpha": auc}

    if args.indiana:
        with np.load(DATA_DIR / "Indiana" / "aligned.npz", allow_pickle=False) as d:
            td, pd = d["td"], d["pd"]
            sc = predict_all(x, y, labels, d["x"], regions, alpha, refs, priors)
        t_lbl = regional_targets(td, positions, regions, -6)
        iu_res = compute_metrics(t_lbl, sc, labels, dev_scores)
        comp = np.isfinite(pd).all(axis=1)
        if comp.any():
            p_lbl = regional_targets(pd[comp], positions, regions, -6)
            td_sub = t_lbl[comp]
            iu_res["TD_PD_regional_agreement"] = {
                "eyes": int(comp.sum()), "positive_TD_regions": int(td_sub.sum()), "positive_PD_regions": int(p_lbl.sum()),
                "TD_PD_joint_regions": int((td_sub & p_lbl).sum()), "positive_TD_central_regions": int(td_sub[:, ::2].sum()),
                "positive_PD_central_regions": int(p_lbl[:, ::2].sum()), "TD_PD_joint_central_regions": int((td_sub[:, ::2] & p_lbl[:, ::2]).sum()),
            }
        (out_dir / "indiana_transfer.json").write_text(json.dumps(iu_res, indent=2, allow_nan=False) + "\n")
        repeat_vf_check(positions, regions, out_dir)

    if not args.validate:
        (out_dir / "dev_results.json").write_text(json.dumps(dev_res, indent=2, allow_nan=False) + "\n")
        return

    new_rel = load_gf("training")
    earlier = [replace(e, key="GDP:" + e.key) for e in all_gdp] + [replace(e, key="GF-test:" + e.key) for e in gf_prev]
    untouched, audit = audit_overlap(earlier, new_rel)
    write_csv(out_dir / "gf_training_overlap_qc.csv", audit)
    t_eyes, raw_tx, ty = matrix_from_ring_eyes(untouched)
    t_lbl = regional_targets(ty, positions, regions, -6)
    scores = predict_all(x, y, labels, raw_tx[:, :8], regions, alpha, refs, priors)
    results = compute_metrics(t_lbl, scores, labels, dev_scores)

    rows = []
    for i, eye in enumerate(t_eyes):
        for j, (zone, _) in enumerate(regions):
            rows.append({"case_id": eye.key, "zone": zone, "label": int(t_lbl[i, j]), **{m: s[i, j] for m, s in scores.items()}})
    write_csv(out_dir / "eval_997_scores.csv", rows)
    results.update({"release_source_eyes": len(new_rel), "overlap_flags": dict(Counter(r["overlap_status"] for r in audit)), "qc_after_overlap_check": dict(Counter(e.status for e in untouched)), "development": dev_res})
    (out_dir / "stage3_results.json").write_text(json.dumps(results, indent=2, allow_nan=False) + "\n")
    fp_redistribution_check(rows, results, out_dir)
    print("Stage 3 primary contrast:", results["primary_metric_contrasts"][f"{PRIMARY}_minus_{BASELINE}"])


if __name__ == "__main__":
    main()
