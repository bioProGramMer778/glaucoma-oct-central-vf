"""Stage 6 (Part 2A & 2B): Multi-seed CNN + leak-free Platt calibration (n = 997) and 16-sector cross-device transfer (Indiana n = 40)."""

import json

import numpy as np

from octvf.datasets import load_all_full_cohorts
from octvf.evaluation import FreeResponse, bootstrap_mean_central_auc, central_false_budget, roc_auc
from octvf.models import (
    apply_platt,
    fit_direct_logistic,
    fit_platt_per_zone,
    fold_indices,
    predict_direct_logistic,
    ridge_predict,
    train_eval_cnn,
    tune_direct_logistic,
    tune_ridge,
)
from octvf.paths import ROBUSTNESS_JSON, STAGES_DIR
from octvf.vf_geometry import load_vf_grid, regional_scores, regional_targets, zones

SEED = 20261129
CNN_SEEDS = (20261129, 20261130, 20261201)
BOOTSTRAPS = 4000


def eval_models_block(labels, scores_dict, ref_labels, ref_scores, model_list, md=None, compare_against="ring8_pointwise"):
    n = len(labels)
    per_eye = np.ones(n, dtype=int)
    ref_pe = np.ones(len(ref_labels), dtype=int)
    central_labels = labels[:, ::2]
    draws = np.random.default_rng(SEED).multinomial(n, np.full(n, 1.0 / n), size=BOOTSTRAPS)
    center_mask = np.broadcast_to(np.arange(labels.shape[1]) % 2 == 0, labels.shape)

    sampled_010, sampled_auc, models_out = {}, {}, {}
    for m in model_list:
        sc = scores_dict[m]
        cc = FreeResponse.from_scores(central_labels, sc[:, ::2])
        fc = FreeResponse.from_scores(labels, sc)
        sampled_010[m] = np.array([cc.recall_at(c, 0.10) for c in draws])
        sampled_auc[m] = bootstrap_mean_central_auc(central_labels, sc[:, ::2], draws)

        dev_cut = FreeResponse.from_scores(ref_labels[:, ::2], ref_scores[m][:, ::2]).operating_threshold(ref_pe, 0.10)
        flag_dev = sc[:, ::2] >= dev_cut
        emp_cut = cc.operating_threshold(per_eye, 0.10)
        flag_emp = sc[:, ::2] >= emp_cut
        c_aucs = [roc_auc(central_labels[:, j], sc[:, 2 * j]) for j in range(4)]
        est = [v for v in c_aucs if np.isfinite(v)]
        models_out[m] = {
            "central_recall_at_0.10_central_false_areas_per_eye": cc.recall_at(per_eye, 0.10),
            "central_recall_at_0.10_ci95": np.nanpercentile(sampled_010[m], [2.5, 97.5]).tolist(),
            "mean_central_per_zone_auc": float(np.mean(est)) if est else None,
            "mean_central_per_zone_auc_ci95": np.nanpercentile(sampled_auc[m], [2.5, 97.5]).tolist(),
            "central_zones_with_estimable_auc": int(len(est)),
            "all_recall_at_0.50_false_areas_per_eye": fc.recall_at(per_eye, 0.50),
            "central_recall_at_0.50_false_areas_per_eye": fc.recall_subset_at(per_eye, 0.50, center_mask),
            "peripheral_recall_at_0.50_false_areas_per_eye": fc.recall_subset_at(per_eye, 0.50, ~center_mask),
            "central_fp_at_0.50_false_areas_per_eye": central_false_budget(fc, labels, 0.50),
            "upper_nasal_share_of_central_alerts": float(int(flag_emp[:, 1].sum()) / max(1, int(flag_emp.sum()))),
            "fixed_threshold_central_tp_regions": int((flag_dev & central_labels).sum()),
            "fixed_threshold_central_recall": float((flag_dev & central_labels).sum() / central_labels.sum()),
            "fixed_threshold_central_fp_regions": int((flag_dev & ~central_labels).sum()),
            "fixed_threshold_central_fp_per_eye": float((flag_dev & ~central_labels).sum() / n),
        }

    contrasts = {
        f"{m}_minus_{compare_against}": {
            "central_recall_0.10_diff": float(models_out[m]["central_recall_at_0.10_central_false_areas_per_eye"] - models_out[compare_against]["central_recall_at_0.10_central_false_areas_per_eye"]),
            "central_recall_0.10_ci95": np.nanpercentile(sampled_010[m] - sampled_010[compare_against], [2.5, 97.5]).tolist(),
            "mean_central_auc_diff": float(models_out[m]["mean_central_per_zone_auc"] - models_out[compare_against]["mean_central_per_zone_auc"]),
            "mean_central_auc_ci95": np.nanpercentile(sampled_auc[m] - sampled_auc[compare_against], [2.5, 97.5]).tolist(),
        }
        for m in model_list if m != compare_against
    }
    out = {"eyes": n, "central_positives": int(central_labels.sum()), "models": models_out, "contrasts": contrasts}

    if md is not None:
        md_out = {}
        for sname, mask in (("MD >= -6 dB", md >= -6), ("-12 <= MD < -6 dB", (md >= -12) & (md < -6)), ("MD < -12 dB", md < -12)):
            c_lbl = labels[mask, ::2]
            sn = int(mask.sum())
            pe = np.ones(sn, dtype=int)
            neg_pe = float((~c_lbl).sum() / sn)
            s_res = {}
            for m in ("ring8_pointwise", "cnn_seed0", "cnn_seed0_platt", "cnn_ens3", "cnn_ens3_platt"):
                if m in scores_dict:
                    sc = scores_dict[m][mask, ::2]
                    cv = FreeResponse.from_scores(c_lbl, sc)
                    s_res[m] = {"central_recall_at_0.10_per_eye": cv.recall_at(pe, 0.10), "central_recall_at_0.035_neg_fpr": cv.recall_at(pe, 0.035 * neg_pe), "mean_central_auc": float(np.mean([roc_auc(c_lbl[:, j], sc[:, j]) for j in range(4)]))}
            md_out[sname] = {"eyes": sn, "central_positives": int(c_lbl.sum()), "models": s_res}
        out["md_strata"] = md_out
    return out


def main():
    out_dir = STAGES_DIR / "stage6_robustness"
    out_dir.mkdir(parents=True, exist_ok=True)
    points, positions = load_vf_grid()
    regions = zones(positions)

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

    best_pt, _ = tune_ridge(dev_x40[:, :8], dev_y, dev_labels, regions, dev_folds, False)
    oof_r8_pt = best_pt["oof_scores"]
    eval_r8_pt = regional_scores(ridge_predict(dev_x40[:, :8], dev_y, eval_x40[:, :8], best_pt["alpha"]), regions)

    dev_2a = {"ring8_pointwise": oof_r8_pt}
    eval_2a = {"ring8_pointwise": eval_r8_pt}
    seed_logs = {}
    for idx, rseed in enumerate(CNN_SEEDS):
        oof_l, eval_l, flogs = train_eval_cnn(dev_eyes, dev_maps, dev_labels, dev_folds, eval_maps, seed=rseed)
        dev_2a[f"cnn_seed{idx}"] = oof_l
        eval_2a[f"cnn_seed{idx}"] = eval_l
        seed_logs[f"seed{idx}_{rseed}"] = flogs

    dev_2a["cnn_ens3"] = np.mean([dev_2a[f"cnn_seed{i}"] for i in range(3)], axis=0)
    eval_2a["cnn_ens3"] = np.mean([eval_2a[f"cnn_seed{i}"] for i in range(3)], axis=0)
    platt_s0 = fit_platt_per_zone(dev_2a["cnn_seed0"], dev_labels)
    platt_ens = fit_platt_per_zone(dev_2a["cnn_ens3"], dev_labels)
    dev_2a["cnn_seed0_platt"] = apply_platt(dev_2a["cnn_seed0"], platt_s0)
    eval_2a["cnn_seed0_platt"] = apply_platt(eval_2a["cnn_seed0"], platt_s0)
    dev_2a["cnn_ens3_platt"] = apply_platt(dev_2a["cnn_ens3"], platt_ens)
    eval_2a["cnn_ens3_platt"] = apply_platt(eval_2a["cnn_ens3"], platt_ens)

    part2a_eval = eval_models_block(eval_labels, eval_2a, dev_labels, dev_2a, ("ring8_pointwise", "cnn_seed0", "cnn_seed1", "cnn_seed2", "cnn_ens3", "cnn_seed0_platt", "cnn_ens3_platt"), md=eval_md)

    # Part 2B: 16-angular-sector cross-device check (8 coarse + 16 angular residuals = 24 dims)
    dev_x8 = dev_x40[:, :8]
    dev_a16 = 0.5 * (dev_x40[:, 8::2] + dev_x40[:, 9::2])
    dev_x24 = np.concatenate([dev_x8, dev_a16], axis=1)
    eval_x8 = eval_x40[:, :8]
    eval_a16 = 0.5 * (eval_x40[:, 8::2] + eval_x40[:, 9::2])
    eval_x24 = np.concatenate([eval_x8, eval_a16], axis=1)

    with np.load(out_dir / "indiana_16sectors.npz", allow_pickle=False) as iu:
        iu_x8, iu_x24, iu_td = iu["x8"], iu["x24"], iu["td"]
    iu_labels = regional_targets(iu_td, positions, regions, -6)

    best_s24_pt, _ = tune_ridge(dev_x24, dev_y, dev_labels, regions, dev_folds, True)
    best_s8_lg, _ = tune_direct_logistic(dev_x8, dev_labels, dev_folds, False)
    best_s24_lg, _ = tune_direct_logistic(dev_x24, dev_labels, dev_folds, True)

    dev_2b = {"sector8_pointwise": oof_r8_pt, "sector24_pointwise": best_s24_pt["oof_scores"], "sector8_direct": best_s8_lg["oof_scores"], "sector24_direct": best_s24_lg["oof_scores"]}
    hv_2b = {
        "sector8_pointwise": eval_r8_pt,
        "sector24_pointwise": regional_scores(ridge_predict(dev_x24, dev_y, eval_x24, best_s24_pt["alpha"], best_s24_pt["local_penalty"]), regions),
        "sector8_direct": predict_direct_logistic(eval_x8, fit_direct_logistic(dev_x8, dev_labels, best_s8_lg["alpha"], 1.0)),
        "sector24_direct": predict_direct_logistic(eval_x24, fit_direct_logistic(dev_x24, dev_labels, best_s24_lg["alpha"], best_s24_lg["local_penalty"])),
    }
    iu_2b = {
        "sector8_pointwise": regional_scores(ridge_predict(dev_x8, dev_y, iu_x8, best_pt["alpha"], 1.0), regions),
        "sector24_pointwise": regional_scores(ridge_predict(dev_x24, dev_y, iu_x24, best_s24_pt["alpha"], best_s24_pt["local_penalty"]), regions),
        "sector8_direct": predict_direct_logistic(iu_x8, fit_direct_logistic(dev_x8, dev_labels, best_s8_lg["alpha"], 1.0)),
        "sector24_direct": predict_direct_logistic(iu_x24, fit_direct_logistic(dev_x24, dev_labels, best_s24_lg["alpha"], best_s24_lg["local_penalty"])),
    }
    hv_eval_2b = eval_models_block(eval_labels, hv_2b, dev_labels, dev_2b, ("sector8_pointwise", "sector24_pointwise", "sector8_direct", "sector24_direct"), compare_against="sector8_pointwise")
    iu_eval_2b = eval_models_block(iu_labels, iu_2b, dev_labels, dev_2b, ("sector8_pointwise", "sector24_pointwise", "sector8_direct", "sector24_direct"), compare_against="sector8_pointwise")

    payload = {
        "part2a_cnn_robustness_and_platt": {"seed_logs": seed_logs, "platt_params_seed0": platt_s0, "platt_params_ens3": platt_ens, "evaluation_997": part2a_eval},
        "part2b_16sector_cross_device": {"harvard_997": hv_eval_2b, "indiana_40": iu_eval_2b},
    }
    raw_txt = json.dumps(payload, indent=2, allow_nan=False) + "\n"
    (out_dir / "stage6_robustness.json").write_text(raw_txt)
    ROBUSTNESS_JSON.write_text(raw_txt)
    print("Stage 6 CNN ens3:", part2a_eval["contrasts"]["cnn_ens3_minus_ring8_pointwise"])


if __name__ == "__main__":
    main()
