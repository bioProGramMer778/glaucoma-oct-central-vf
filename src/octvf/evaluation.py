"""Free-response ROC curves, eye-clustered bootstrap, within-eye concordance, and threshold verification."""

from dataclasses import dataclass

import numpy as np
from scipy.stats import rankdata

from .vf_geometry import regional_scores, regional_targets


def rank_vectors(values):
    """Row-wise centered and L2-normalized rank vectors for fast Spearman evaluation."""
    ranks = rankdata(values, axis=1)
    ranks -= ranks.mean(axis=1, keepdims=True)
    norms = np.linalg.norm(ranks, axis=1, keepdims=True)
    return ranks / np.where(norms == 0, 1, norms)


def roc_auc(label, score):
    """Exact rank-based binary ROC-AUC."""
    n = int(label.sum())
    m = len(label) - n
    return float((rankdata(score)[label].sum() - n * (n + 1) / 2) / (n * m)) if n and m else float("nan")


def weighted_roc_auc_matrix(y, score, weights):
    """Vectorized eye-weighted ROC-AUC across bootstrap replicates of shape (B, N)."""
    order = np.argsort(score, kind="mergesort")
    s = score[order]
    y_s = y[order]
    w_s = weights[:, order]
    ends = np.r_[np.flatnonzero(np.diff(s) != 0), len(s) - 1]
    pos_cum = np.cumsum(w_s * y_s, axis=1)[:, ends]
    neg_cum = np.cumsum(w_s * (~y_s), axis=1)[:, ends]
    zeros = np.zeros((len(weights), 1), dtype=float)
    pos_grp = np.diff(np.c_[zeros, pos_cum], axis=1)
    neg_grp = np.diff(np.c_[zeros, neg_cum], axis=1)
    neg_before = neg_cum - neg_grp
    concordant = np.sum(pos_grp * (neg_before + 0.5 * neg_grp), axis=1)
    denom = pos_cum[:, -1] * neg_cum[:, -1]
    return np.where(denom > 0, concordant / np.maximum(denom, 1e-12), np.nan)


def bootstrap_mean_central_auc(central_labels, central_scores, draws):
    """Compute bootstrap replicates of mean 4-zone central ROC-AUC."""
    aucs = [weighted_roc_auc_matrix(central_labels[:, j], central_scores[:, j], draws) for j in range(4)]
    return np.nanmean(np.stack(aucs, axis=0), axis=0)


def direct_recall(labels, scores, target_fp):
    """Independent discrete-threshold enumeration FROC recall check."""
    fp_counts, recalls = [0], [0.0]
    for threshold in np.unique(scores)[::-1]:
        positive = scores >= threshold
        fp_counts.append(int((positive & ~labels).sum()))
        recalls.append((positive & labels).sum() / labels.sum())
    return float(np.interp(target_fp, np.array(fp_counts) / len(labels), recalls))


@dataclass
class FreeResponse:
    """Eye-weighted Free-Response ROC curve across regional predictions."""

    order: np.ndarray
    ends: np.ndarray
    eyes: np.ndarray
    positive: np.ndarray
    thresholds: np.ndarray

    @classmethod
    def from_scores(cls, labels, scores):
        order = np.argsort(-scores.ravel(), kind="stable")
        s = scores.ravel()[order]
        ends = np.r_[np.flatnonzero(np.diff(s) != 0), len(s) - 1]
        return cls(order, ends, order // labels.shape[1], labels.ravel()[order], s[ends])

    def curve(self, counts):
        weights = counts[self.eyes]
        tp = weights * self.positive
        positive_count = tp.sum()
        if not positive_count:
            return np.zeros(len(self.ends) + 1), np.full(len(self.ends) + 1, np.nan)
        x = np.r_[0, np.cumsum(weights - tp)[self.ends]] / counts.sum()
        y = np.r_[0, np.cumsum(tp)[self.ends]] / positive_count
        return x, y

    def recall_at(self, counts, fp):
        x, y = self.curve(counts)
        return float(np.interp(fp, x, y))

    def operating_threshold(self, counts, fp):
        x, _ = self.curve(counts)
        index = np.flatnonzero(x <= fp)[-1]
        return float(self.thresholds[index - 1]) if index else float("inf")

    def recall_subset_at(self, counts, fp, subset):
        x, _ = self.curve(counts)
        positives = counts[self.eyes] * self.positive * subset.ravel()[self.order]
        if not positives.sum():
            return float("nan")
        y = np.r_[0, np.cumsum(positives)[self.ends]] / positives.sum()
        return float(np.interp(fp, x, y))


def bootstrap_central_010(central_labels, central_scores, seed=20261129, bootstraps=4000):
    """Consistent eye-clustered bootstrap 95% CI for central recall at 0.10 central FP/eye."""
    curve = FreeResponse.from_scores(central_labels, central_scores)
    draws = np.random.default_rng(seed).multinomial(
        len(central_labels), np.full(len(central_labels), 1.0 / len(central_labels)), size=bootstraps
    )
    vals = np.array([curve.recall_at(cnt, 0.10) for cnt in draws])
    point = curve.recall_at(np.ones(len(central_labels), dtype=int), 0.10)
    return point, np.nanpercentile(vals, [2.5, 97.5]).tolist()


def central_false_budget(curve, labels, budget):
    """Compute central false positives per eye used at a pooled whole-field FP budget."""
    counts = np.ones(len(labels), dtype=int)
    x, _ = curve.curve(counts)
    central_false = ((curve.order % labels.shape[1]) % 2 == 0) & ~curve.positive
    cx = np.r_[0, np.cumsum(central_false)[curve.ends]] / counts.sum()
    return float(np.interp(budget, x, cx))


def within_eye_ordering(labels, regional, sample_counts):
    """Stage-2 comparison of central vs peripheral zones in discordant within-eye quadrants."""
    central_positive = labels[:, ::2]
    peripheral_positive = labels[:, 1::2]
    discordant = central_positive != peripheral_positive
    number = int(discordant.sum())
    counts = discordant.sum(axis=1)
    successes = {}
    for model, scores in regional.items():
        delta = (scores[:, ::2] - scores[:, 1::2]) * (2 * central_positive.astype(int) - 1)
        successes[model] = np.sum(discordant * ((delta > 0) + 0.5 * (delta == 0)), axis=1)
    n = sample_counts @ counts
    difference = (sample_counts @ (successes["anatomy"] - successes["geometry"])) / np.maximum(n, 1)
    return {
        "contrasts": number,
        "eyes": int(np.count_nonzero(counts)),
        "accuracy": {model: float(v.sum() / number) for model, v in successes.items()},
        "anatomy_minus_geometry_ci95": np.percentile(difference[n > 0], [2.5, 97.5]).tolist(),
    }


def validate_rank_order(labels, scores, draws, primary="calibrated_direct", baseline="raw_td"):
    """Class-balanced discordant quadrant accuracy across eyes (central-only vs peripheral-only)."""
    central, peripheral = labels[:, ::2], labels[:, 1::2]
    central_only = central & ~peripheral
    peripheral_only = peripheral & ~central
    c_count, p_count = central_only.sum(axis=1), peripheral_only.sum(axis=1)
    counts = {"central_only": int(c_count.sum()), "peripheral_only": int(p_count.sum())}
    if not all(counts.values()):
        return {"counts": counts, "models": None, "difference_ci95": None}
    results, resamples = {}, {}
    boot_c, boot_p = draws @ c_count, draws @ p_count
    present = (boot_c > 0) & (boot_p > 0)
    for model, score in scores.items():
        delta = score[:, ::2] - score[:, 1::2]
        success_c = (central_only * ((delta > 0) + 0.5 * (delta == 0))).sum(axis=1)
        success_p = (peripheral_only * ((delta < 0) + 0.5 * (delta == 0))).sum(axis=1)
        accuracy_c = success_c.sum() / c_count.sum()
        accuracy_p = success_p.sum() / p_count.sum()
        resamples[model] = 0.5 * (
            (draws[present] @ success_c) / boot_c[present] + (draws[present] @ success_p) / boot_p[present]
        )
        results[model] = {
            "central_only_accuracy": float(accuracy_c),
            "central_only_correct": float(success_c.sum()),
            "peripheral_only_accuracy": float(accuracy_p),
            "peripheral_only_correct": float(success_p.sum()),
            "balanced_accuracy": float((accuracy_c + accuracy_p) / 2),
            "ordinary_accuracy": float((success_c.sum() + success_p.sum()) / (c_count + p_count).sum()),
        }
    return {
        "counts": counts,
        "models": results,
        "always_peripheral_accuracy": counts["peripheral_only"] / sum(counts.values()),
        "difference_ci95": np.percentile(resamples[primary] - resamples[baseline], [2.5, 97.5]).tolist(),
    }


def within_eye_central_ranking(central_labels, scores, draws):
    """Evaluate within-eye ranking concordance among comparable central quadrants."""
    pos_count = central_labels.sum(axis=1)
    neg_count = (~central_labels).sum(axis=1)
    comparable = (pos_count > 0) & (neg_count > 0)
    pair_totals = (pos_count * neg_count).astype(float)

    by_pos_count = {str(k): int((pos_count == k).sum()) for k in range(5)}
    models_out, boot_eye, boot_pair = {}, {}, {}
    boot_comp_eyes = draws @ comparable.astype(float)
    boot_pair_totals = draws @ pair_totals
    valid_eyes_boot = boot_comp_eyes > 0
    valid_pairs_boot = boot_pair_totals > 0

    for model, full_score in scores.items():
        c_score = full_score[:, ::2]
        pair_wins = np.zeros(len(central_labels), dtype=float)
        tie_counts = np.zeros(len(central_labels), dtype=float)
        eye_concordance = np.zeros(len(central_labels), dtype=float)
        for i in np.flatnonzero(comparable):
            diff = c_score[i, :, None] - c_score[i, None, :]
            mask = central_labels[i, :, None] & (~central_labels[i, None, :])
            pair_wins[i] = float(((diff > 0) + 0.5 * (diff == 0))[mask].sum())
            tie_counts[i] = float((diff == 0)[mask].sum())
            eye_concordance[i] = pair_wins[i] / pair_totals[i]

        mean_eye_conc = float(eye_concordance[comparable].mean()) if comparable.any() else None
        pooled_pair_conc = float(pair_wins.sum() / pair_totals.sum()) if pair_totals.sum() else None
        tie_frac = float(tie_counts.sum() / pair_totals.sum()) if pair_totals.sum() else None

        b_eye = np.full(len(draws), np.nan)
        b_eye[valid_eyes_boot] = (draws[valid_eyes_boot] @ eye_concordance) / boot_comp_eyes[valid_eyes_boot]
        b_pair = np.full(len(draws), np.nan)
        b_pair[valid_pairs_boot] = (draws[valid_pairs_boot] @ pair_wins) / boot_pair_totals[valid_pairs_boot]

        boot_eye[model] = b_eye
        boot_pair[model] = b_pair
        models_out[model] = {
            "mean_eye_concordance": mean_eye_conc,
            "mean_eye_concordance_ci95": np.nanpercentile(b_eye, [2.5, 97.5]).tolist(),
            "pooled_pair_concordance": pooled_pair_conc,
            "pooled_pair_concordance_ci95": np.nanpercentile(b_pair, [2.5, 97.5]).tolist(),
            "tie_fraction": tie_frac,
        }

    return {
        "comparable_eyes": int(comparable.sum()),
        "total_comparable_pairs": int(pair_totals.sum()),
        "eye_distribution_by_central_positive_count": by_pos_count,
        "models": models_out,
    }, boot_eye, boot_pair


def region_evaluation(y, predictions, dev_y, dev_pred, positions, regions, cutoff=-6, seed=20261128, samples=2000):
    """Stage-2 whole-field 0.50 FP/eye regional evaluation and paired contrasts."""
    labels = regional_targets(y, positions, regions, cutoff)
    dev_labels = regional_targets(dev_y, positions, regions, cutoff)
    raw = {model: regional_scores(p, regions) for model, p in predictions.items()}
    dev_raw = {model: regional_scores(p, regions) for model, p in dev_pred.items()}
    local = np.ones(len(y), dtype=int)
    nominal = np.ones(len(dev_y), dtype=int)
    grid = (0.25, 0.50, 1.00)
    models = {}
    curves = {model: FreeResponse.from_scores(labels, scores) for model, scores in raw.items()}
    center_cols = [i for i, (name, _) in enumerate(regions) if name.endswith("_central")]
    central_mask = np.broadcast_to(np.isin(np.arange(labels.shape[1]), center_cols), labels.shape)
    for model, curve in curves.items():
        threshold = FreeResponse.from_scores(dev_labels, dev_raw[model]).operating_threshold(nominal, 0.5)
        positive = raw[model] >= threshold
        fixed_central = (positive & labels)[:, center_cols].sum() / max(1, labels[:, center_cols].sum())
        models[model] = {
            **{f"recall_at_{fp:.2f}_false_areas_per_eye": curve.recall_at(local, fp) for fp in grid},
            "gdp_threshold_score": threshold,
            "gf_recall_at_gdp_threshold": float((positive & labels).sum() / labels.sum()),
            "gf_fp_eye_at_gdp_threshold": float((positive & ~labels).sum() / len(y)),
            "gf_central_recall_at_gdp_threshold": float(fixed_central),
            "central_recall_at_0.50_false_areas_per_eye": curve.recall_subset_at(local, 0.5, central_mask),
            "mae_dB": float(abs(predictions[model] - y).mean()),
            "mean_point_spearman": float(np.sum(rank_vectors(predictions[model]) * rank_vectors(y), axis=1).mean()),
        }
    rng = np.random.default_rng(seed)
    sample_counts = rng.multinomial(len(y), np.ones(len(y)) / len(y), size=samples)
    scores_sampled = {model: np.array([curve.recall_at(c, 0.5) for c in sample_counts]) for model, curve in curves.items()}
    differences = {}
    for model in ("geometry", "sector", "all_fine", "wrong_map"):
        difference = scores_sampled["anatomy"] - scores_sampled[model]
        differences[f"anatomy_minus_{model}"] = {
            "delta": models["anatomy"]["recall_at_0.50_false_areas_per_eye"]
            - models[model]["recall_at_0.50_false_areas_per_eye"],
            "ci95": np.nanpercentile(difference, [2.5, 97.5]).tolist(),
        }
    return (
        {
            "eyes": len(y),
            "eyes_with_any_region": int(labels.any(axis=1).sum()),
            "positive_regions": int(labels.sum()),
            "negative_regions": int((~labels).sum()),
            "central_positive_regions": int(labels[:, center_cols].sum()),
            "models": models,
            "differences": differences,
            "within_eye_central_vs_peripheral": within_eye_ordering(labels, raw, sample_counts),
        },
        labels,
        raw,
        curves,
    )
