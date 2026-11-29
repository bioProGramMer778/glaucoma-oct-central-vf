"""Stage 1: Harvard-GDP severity-matched pair pilot (n = 58 holdout pairs)."""

import argparse
from collections import Counter
from dataclasses import dataclass
import io
import json
from zipfile import ZipFile

import numpy as np

from octvf.datasets import extract_pilot_ring_features
from octvf.evaluation import rank_vectors
from octvf.models import ridge_predict
from octvf.paths import DATA_DIR, STAGES_DIR
from octvf.vf_geometry import OPPOSITE_HEMIFIELDS, build_pair_graph, load_vf_grid, max_weight_matching, select_cluster

SEED = 1128
BOOTSTRAPS = 20000
EARLY_CHECKS = {"data_0762", "data_0780", "data_0833"}
ALPHAS = (0.01, 0.1, 1.0, 10.0, 100.0, 1000.0, 10000.0)
FEATURE_MODELS = ("sector", "local", "shuffled_local")
MODELS = (*FEATURE_MODELS, "regularized_local", "md_reference")


@dataclass
class PilotEye:
    case: object
    sector: np.ndarray
    local: np.ndarray
    shuffled_local: np.ndarray


def load_split(split, positions, points):
    import csv

    eyes, qc_rows = {}, []
    with (DATA_DIR / "data_summary.csv").open(newline="") as stream:
        rows = sorted(
            (r for r in csv.DictReader(stream) if r["glaucoma_detection_use"] == split and r["glaucoma"] == "1"),
            key=lambda r: r["filename"],
        )
    with ZipFile(DATA_DIR / "rnflt.zip") as archive:
        for row in rows:
            name = row["filename"]
            qc = {"case_id": name, "split": split, "status": "", "main_cluster": ""}
            qc_rows.append(qc)
            if name in EARLY_CHECKS:
                qc["status"] = "previous_technical_check"
                continue
            with np.load(io.BytesIO(archive.read(f"RNFLT/{name}.npz")), allow_pickle=False) as data:
                td = np.array([float(row[point["td"]]) for point in points])
                rnfl = data["rnflt"]
                if rnfl.shape != (225, 225) or not np.array_equal(td, data["tds"]):
                    raise ValueError(f"Release mismatch for {name}")
                rng = np.random.default_rng([SEED, int(name[-4:])])
                features, coverage = extract_pilot_ring_features(rnfl, rng)
            qc.update(coverage)
            if isinstance(features, str):
                qc["status"] = features
                continue
            case = select_cluster(name, float(row["md"]), dict(zip(positions, td)), -6)
            eyes[name] = PilotEye(case, *features)
            qc["status"] = "passed"
            qc["main_cluster"] = int(case.main_cluster is not None)
    return eyes, qc_rows


def get_pairs(eyes):
    cases = {name: eye.case for name, eye in eyes.items() if eye.case.main_cluster is not None}
    return max_weight_matching(build_pair_graph(cases, 6.0), prefer_same=True)


def matrix_from_pilot(eyes):
    ids = list(eyes)
    y = np.array([list(eye.case.td.values()) for eye in eyes.values()])
    md = np.array([eye.case.md for eye in eyes.values()])
    features = {m: np.array([getattr(eye, m) for eye in eyes.values()]) for m in FEATURE_MODELS}
    features["regularized_local"] = features["local"]
    return ids, y, md, features


def tune_pilot(x, y, ids, pairs, seed, explore=False):
    multipliers = (1.0, 4.0, 16.0, 64.0, 256.0) if explore else (1.0,)
    settings = [(a, lp) for a in ALPHAS for lp in multipliers]
    scores = np.zeros(len(settings))
    order = rank_vectors(y)
    index = {name: i for i, name in enumerate(ids)}
    grouped = [(index[a], index[b]) for a, b, _ in pairs if a in index and b in index]
    existing = {i for g in grouped for i in g}
    grouped.extend((i,) for i in range(len(ids)) if i not in existing)
    buckets = [[] for _ in range(4)]
    for idx in np.random.default_rng(seed).permutation(len(grouped)):
        min(buckets, key=len).extend(grouped[idx])
    folds = [np.array(sorted(b)) for b in buckets]
    all_idx = np.arange(len(ids))
    for val in folds:
        tr = np.setdiff1d(all_idx, val)
        for i, setting in enumerate(settings):
            pred = ridge_predict(x[tr], y[tr], x[val], *setting)
            scores[i] += np.sum(rank_vectors(pred) * order[val])
    return settings[int(scores.argmax())]


def md_reference(train_md, train_y, test_md):
    picked = np.argsort(abs(test_md[:, None] - train_md), axis=1, kind="stable")[:, :25]
    return train_y[picked].mean(axis=1)


def score_pairs(cases, ids, predictions, pairs):
    index = {cid: i for i, cid in enumerate(ids)}
    hits = {m: [] for m in MODELS}
    for a, b, _ in pairs:
        ca, cb = cases[a].main_cluster, cases[b].main_cluster
        pts_a = [list(cases[a].td).index(p) for p in ca]
        pts_b = [list(cases[b].td).index(p) for p in cb]
        for m, pred in predictions.items():
            da = pred[index[a], pts_a].mean() - pred[index[a], pts_b].mean()
            db = pred[index[b], pts_b].mean() - pred[index[b], pts_a].mean()
            hits[m].append(1.0 if (da + db) < 0 else (0.5 if (da + db) == 0 else 0.0))
    return hits


def evaluate_pairs(hits, tag):
    arr = {m: np.asarray(v, dtype=float) for m, v in hits.items()}
    rng = np.random.default_rng(SEED)
    draws = rng.multinomial(len(next(iter(arr.values()))), np.full(len(next(iter(arr.values()))), 1.0 / len(next(iter(arr.values())))), size=BOOTSTRAPS)
    diff = ((arr["local"] - arr["sector"]) @ draws.T) / len(arr["sector"])
    return {
        "subset": tag,
        "n": len(arr["sector"]),
        "sector": {"wins": int(arr["sector"].sum()), "accuracy": float(arr["sector"].mean())},
        "local": {"wins": int(arr["local"].sum()), "accuracy": float(arr["local"].mean())},
        "shuffled_local": {"wins": int(arr["shuffled_local"].sum()), "accuracy": float(arr["shuffled_local"].mean())},
        "md_reference": {"wins": int(arr["md_reference"].sum()), "accuracy": float(arr["md_reference"].mean())},
        "local_minus_sector": {
            "estimate": float(arr["local"].mean() - arr["sector"].mean()),
            "ci95": np.percentile(diff, [2.5, 97.5]).tolist(),
        },
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--holdout", action="store_true", help="Evaluate locked Stage 1 Harvard-GDP holdout pairs.")
    args = parser.parse_args()

    out_dir = STAGES_DIR / "stage1_pilot"
    out_dir.mkdir(parents=True, exist_ok=True)
    points, positions = load_vf_grid()
    dev_eyes, _ = load_split("training", positions, points)
    dev_pairs = get_pairs(dev_eyes)
    dev_data = matrix_from_pilot(dev_eyes)

    if not args.holdout:
        print(f"Stage 1 dev eyes: {len(dev_eyes)}, pairs: {len(dev_pairs)}")
        return

    hold_eyes, _ = load_split("test", positions, points)
    hold_pairs = get_pairs(hold_eyes)
    hold_data = matrix_from_pilot(hold_eyes)

    ids_d, y_d, md_d, feat_d = dev_data
    ids_h, y_h, md_h, feat_h = hold_data
    preds, settings = {}, {}
    for m, x_d in feat_d.items():
        setting = tune_pilot(x_d, y_d, ids_d, dev_pairs, SEED + 10, explore=(m == "regularized_local"))
        settings[m] = {"alpha": setting[0], "local_penalty": setting[1]}
        preds[m] = ridge_predict(x_d, y_d, feat_h[m], *setting)
    preds["md_reference"] = md_reference(md_d, y_d, md_h)

    hold_cases = {cid: e.case for cid, e in hold_eyes.items()}
    hits = score_pairs(hold_cases, ids_h, preds, hold_pairs)
    opp_mask = np.array([k == OPPOSITE_HEMIFIELDS for _, _, k in hold_pairs])

    per_eye = {
        m: {"mae_dB": float(np.abs(preds[m] - y_h).mean()), "mean_spearman": float(np.sum(rank_vectors(preds[m]) * rank_vectors(y_h), axis=1).mean())}
        for m in MODELS
    }
    res = {
        "development": {"eyes": len(dev_eyes), "pairs": len(dev_pairs)},
        "holdout": {
            "eyes": len(hold_eyes),
            "per_eye": per_eye,
            "pairs": {
                "all": evaluate_pairs(hits, "all"),
                "opposite_hemifields": evaluate_pairs({m: np.array(v)[opp_mask] for m, v in hits.items()}, "opposite"),
                "same_hemifield_different_radius": evaluate_pairs({m: np.array(v)[~opp_mask] for m, v in hits.items()}, "same_side"),
            },
        },
        "settings": settings,
    }
    (out_dir / "stage1_results.json").write_text(json.dumps(res, indent=2) + "\n")
    print("Stage 1 holdout pairs:", res["holdout"]["pairs"]["all"])


if __name__ == "__main__":
    main()
