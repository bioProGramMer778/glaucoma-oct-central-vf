"""Stage 2: Equal-capacity Jansonius fiber-bundle vs straight-line anatomical mapping (Harvard-GF test, n = 440 eyes)."""

import argparse
from collections import Counter
import json

import numpy as np

from octvf.anatomy import (
    anatomical_angles,
    selected_subregions,
    straight_angles,
    within_hemifield_permutation,
)
from octvf.datasets import audit_overlap, load_gdp, load_gf, matrix_from_ring_eyes, write_csv
from octvf.evaluation import direct_recall, rank_vectors, region_evaluation
from octvf.paths import STAGES_DIR
from octvf.vf_geometry import load_vf_grid, regional_scores, regional_targets, zones

SEED = 20261128
SAMPLES = 2000
MODELS = ("sector", "all_fine", "geometry", "anatomy", "wrong_map")
ORIENTATIONS = ("temporal_left", "temporal_right")
ALPHAS = (0.1, 1, 10, 100, 1000, 10000)
FINE_PENALTIES = (1, 16)


def feature_columns(model, geo, mapped, permuted, orientation):
    if model == "sector":
        return np.arange(8)
    if model == "all_fine":
        return np.arange(40)
    angles = {"geometry": geo, "anatomy": mapped, "wrong_map": permuted}[model]
    local = 8 + selected_subregions(angles, orientation)
    return np.concatenate([np.tile(np.arange(8), (len(local), 1)), local], axis=1)


def predict_mapped_ridge(train_x, train_y, val_x, columns, alpha, local_penalty):
    center = train_x.mean(axis=0)
    scale = np.where(train_x.std(axis=0) > 0, train_x.std(axis=0), 1.0)
    x = (train_x - center) / scale
    validate = (val_x - center) / scale
    y_mean = train_y.mean(axis=0)
    y = train_y - y_mean
    penalties = np.ones(columns.shape[-1])
    penalties[8:] = local_penalty
    ridge = np.diag(penalties) * alpha
    if columns.ndim == 1:
        coef = np.linalg.solve(x[:, columns].T @ x[:, columns] + ridge, x[:, columns].T @ y)
        return validate[:, columns] @ coef + y_mean
    xm = np.transpose(x[:, columns], (1, 0, 2))
    xt = xm.transpose(0, 2, 1)
    coef = np.linalg.solve(xt @ xm + ridge, xt @ y.T[:, :, None]).squeeze(axis=2)
    return np.einsum("mpk,pk->mp", validate[:, columns], coef) + y_mean


def tune_mapped_ridge(x, y, columns, folds):
    best = None
    truth = rank_vectors(y)
    ids = np.arange(len(x))
    for alpha in ALPHAS:
        for lp in ((1,) if columns.shape[-1] == 8 else FINE_PENALTIES):
            est = np.empty_like(y)
            for val in folds:
                tr = np.setdiff1d(ids, val)
                est[val] = predict_mapped_ridge(x[tr], y[tr], x[val], columns, alpha, lp)
            score = float(np.sum(truth * rank_vectors(est), axis=1).mean())
            if best is None or score > best["cv_mean_spearman"]:
                best = {"alpha": alpha, "local_penalty": lp, "cv_mean_spearman": score, "cv_predictions": est}
    return best


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--validate", action="store_true", help="Run locked Stage 2 Harvard-GF test validation.")
    args = parser.parse_args()

    out_dir = STAGES_DIR / "stage2_anatomy"
    out_dir.mkdir(parents=True, exist_ok=True)
    points, positions = load_vf_grid()
    geo = straight_angles(positions)
    mapped = anatomical_angles(positions)
    permuted = within_hemifield_permutation(positions, mapped)
    regions = zones(positions)

    all_gdp, development = load_gdp(points)
    _, train_x, train_y = matrix_from_ring_eyes(development)
    folds = np.array_split(np.random.default_rng(SEED).permutation(len(train_y)), 5)

    settings, col_options = {}, {}
    for direction in ORIENTATIONS:
        for model in MODELS:
            cols = feature_columns(model, geo, mapped, permuted, direction)
            key = (direction, model)
            if model in ("sector", "all_fine") and direction != ORIENTATIONS[0]:
                settings[key] = settings[(ORIENTATIONS[0], model)]
            else:
                settings[key] = tune_mapped_ridge(train_x, train_y, cols, folds)
            col_options[key] = cols

    orientation = max(
        ORIENTATIONS,
        key=lambda d: np.mean([settings[d, m]["cv_mean_spearman"] for m in ("anatomy", "geometry")]),
    )
    write_csv(
        out_dir / "vf_peripapillary_angles.csv",
        [{**row, "straight_deg": round(geo[i], 3), "jansonius_deg": round(mapped[i], 3), "permutation_deg": round(permuted[i], 3)} for i, row in enumerate(points)],
    )
    result = {
        "development_qc": dict(Counter(e.status for e in development)),
        "orientation": orientation,
        "development_settings": {f"{d}:{m}": {k: v for k, v in s.items() if k != "cv_predictions"} for (d, m), s in settings.items()},
    }
    if not args.validate:
        (out_dir / "dev_results.json").write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
        return

    gf = load_gf("test")
    filtered, audit = audit_overlap(all_gdp, gf)
    write_csv(out_dir / "gf_test_overlap_qc.csv", audit)
    test_eyes, test_x, test_y = matrix_from_ring_eyes(filtered)
    result.update(
        {
            "gf_source_eyes": len(gf),
            "gf_overlap": dict(Counter(r["overlap_status"] for r in audit)),
            "gf_qc_after_overlap_exclusion": dict(Counter(e.status for e in filtered)),
        }
    )

    for direction in ORIENTATIONS:
        dev_pred, test_pred = {}, {}
        for m in MODELS:
            s = settings[direction, m]
            dev_pred[m] = s["cv_predictions"]
            test_pred[m] = predict_mapped_ridge(train_x, train_y, test_x, col_options[direction, m], s["alpha"], s["local_penalty"])
        evaluated, labels, raw_scores, _ = region_evaluation(test_y, test_pred, train_y, dev_pred, positions, regions, seed=SEED, samples=SAMPLES)
        if direction == orientation:
            result["primary"] = evaluated
            rows = []
            for i, eye in enumerate(test_eyes):
                for j, (region, _) in enumerate(regions):
                    rows.append({"case_id": eye.key, "region": region, "target": int(labels[i, j]), "md": eye.md, **{m: raw_scores[m][i, j] for m in MODELS}})
            write_csv(out_dir / "eval_440_scores.csv", rows)
            for m in MODELS:
                sc = np.array([float(r[m]) for r in rows], dtype=float).reshape(len(test_eyes), 8)
                assert np.isclose(direct_recall(labels, sc, 0.50), evaluated["models"][m]["recall_at_0.50_false_areas_per_eye"])
        else:
            result["sensitivity_horizontal_flip"] = evaluated

    (out_dir / "stage2_results.json").write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
    print("Stage 2 main contrast:", result["primary"]["differences"]["anatomy_minus_geometry"])


if __name__ == "__main__":
    main()
