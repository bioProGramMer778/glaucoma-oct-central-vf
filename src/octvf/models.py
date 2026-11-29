"""Statistical regression, regional percentile calibration, OOF Platt scaling, FullMapRNFLNet CNN, and perturbations."""

import hashlib

import numpy as np
from scipy.linalg import solve
from scipy.optimize import minimize
from scipy.special import expit

from .evaluation import FreeResponse, bootstrap_mean_central_auc, rank_vectors, roc_auc
from .vf_geometry import regional_scores

RIDGE_ALPHAS = (0.1, 1.0, 10.0, 100.0, 1000.0, 10000.0)
LOGIT_ALPHAS = (0.1, 1.0, 10.0, 100.0, 1000.0)
FINE_PENALTIES = (1.0, 4.0, 16.0, 64.0, 256.0)
POLAR_OCCLUSION_RADII = ((0.0, 40.0), (40.0, 55.0), (55.0, 85.0), (85.0, 999.0))


def ridge_predict(train_x, train_y, test_x, alpha, local_penalty=1.0, coarse_dims=8):
    """Multi-output ridge regression with optional differential regularization on residual columns."""
    center = train_x.mean(axis=0)
    scale = train_x.std(axis=0)
    scale = np.where(scale > 0, scale, 1.0)
    x = (train_x - center) / scale
    y_center = train_y.mean(axis=0)
    penalty = np.ones(x.shape[1], dtype=float)
    if x.shape[1] > coarse_dims:
        penalty[coarse_dims:] = float(local_penalty)
    weights = solve(x.T @ x + float(alpha) * np.diag(penalty), x.T @ (train_y - y_center), assume_a="pos")
    return (test_x - center) / scale @ weights + y_center


def tune_ridge(x, y, labels, zones, folds, tune_local_penalty):
    """Select ridge hyperparameters via 5-fold OOF mean per-eye 52-point Spearman rank correlation."""
    truth_ranks = rank_vectors(y)
    ids = np.arange(len(x))
    per_eye = np.ones(len(y), dtype=int)
    multipliers = FINE_PENALTIES if tune_local_penalty else (1.0,)
    best, grid_summary = None, []

    for alpha in RIDGE_ALPHAS:
        for lp in multipliers:
            oof_td = np.empty_like(y, dtype=float)
            for val in folds:
                tr = np.setdiff1d(ids, val)
                oof_td[val] = ridge_predict(x[tr], y[tr], x[val], alpha, lp)
            oof_scores = regional_scores(oof_td, zones)
            spearman = float(np.sum(truth_ranks * rank_vectors(oof_td), axis=1).mean())
            mae = float(np.abs(oof_td - y).mean())
            c_rec = FreeResponse.from_scores(labels[:, ::2], oof_scores[:, ::2]).recall_at(per_eye, 0.10)
            c_aucs = [roc_auc(labels[:, 2 * k], oof_scores[:, 2 * k]) for k in range(4)]
            rec = {
                "alpha": float(alpha),
                "local_penalty": float(lp),
                "cv_mean_spearman": spearman,
                "cv_mae_dB": mae,
                "cv_mean_central_auc": float(np.mean(c_aucs)),
                "cv_central_recall_at_0.10": c_rec,
            }
            grid_summary.append(rec)
            if best is None or spearman > best["cv_mean_spearman"]:
                best = {**rec, "oof_td": oof_td, "oof_scores": oof_scores}
    return best, grid_summary


def fit_direct_logistic(x, targets, alpha, local_penalty=1.0):
    """Fit independent L2-penalized logistic regression models across the 8 anatomical-functional regions."""
    mean = x.mean(axis=0)
    scale = x.std(axis=0)
    scale = np.where(scale > 0, scale, 1.0)
    features = np.c_[np.ones(len(x)), (x - mean) / scale]
    d = x.shape[1]
    penalty = np.zeros(d + 1, dtype=float)
    if d >= 8:
        penalty[1:9] = float(alpha)
        if d > 8:
            penalty[9:] = float(alpha) * float(local_penalty)
    else:
        penalty[1:] = float(alpha)

    weights = []
    for label in targets.T.astype(float):
        def objective(coef):
            logits = features @ coef
            loss = np.logaddexp(0, logits).sum() - label @ logits + 0.5 * (penalty * coef) @ coef
            grad = features.T @ (expit(logits) - label) + penalty * coef
            return loss, grad

        prev = float(np.clip(label.mean(), 0.001, 0.999))
        initial = np.r_[np.log(prev / (1.0 - prev)), np.zeros(d)]
        fitted = minimize(objective, initial, jac=True, method="L-BFGS-B", options={"gtol": 1e-6, "maxiter": 500})
        if not fitted.success:
            raise RuntimeError(f"Direct logistic failed: {fitted.message}")
        weights.append(fitted.x)
    return mean, scale, np.array(weights).T


def predict_direct_logistic(x, fitted):
    mean, scale, weights = fitted
    return np.c_[np.ones(len(x)), (x - mean) / scale] @ weights


def tune_direct_logistic(x, labels, folds, tune_local_penalty):
    """Select direct logistic regularization by 5-fold OOF mean 8-zone ROC-AUC."""
    ids = np.arange(len(x))
    per_eye = np.ones(len(x), dtype=int)
    multipliers = FINE_PENALTIES if tune_local_penalty else (1.0,)
    best, grid_summary = None, []

    for alpha in LOGIT_ALPHAS:
        for lp in multipliers:
            oof = np.empty(labels.shape, dtype=float)
            for val in folds:
                tr = np.setdiff1d(ids, val)
                oof[val] = predict_direct_logistic(x[val], fit_direct_logistic(x[tr], labels[tr], alpha, lp))
            all_auc = float(np.mean([roc_auc(labels[:, k], oof[:, k]) for k in range(8)]))
            central_auc = float(np.mean([roc_auc(labels[:, 2 * k], oof[:, 2 * k]) for k in range(4)]))
            c_rec = FreeResponse.from_scores(labels[:, ::2], oof[:, ::2]).recall_at(per_eye, 0.10)
            rec = {
                "alpha": float(alpha),
                "local_penalty": float(lp),
                "cv_mean_all_auc": all_auc,
                "cv_mean_central_auc": central_auc,
                "cv_central_recall_at_0.10": c_rec,
            }
            grid_summary.append(rec)
            if best is None or all_auc > best["cv_mean_all_auc"]:
                best = {**rec, "oof_scores": oof}
    return best, grid_summary


class NegativeReference:
    """Empirical percentile mapping normalized against negative regions per anatomical zone."""

    def __init__(self, labels, scores):
        self.distributions = []
        for y, score in zip(labels.T, scores.T):
            background = score[~y]
            values, counts = np.unique(background, return_counts=True)
            if len(values) < 2:
                raise ValueError("Calibration requires non-constant negative scores")
            quantiles = (np.cumsum(counts) - counts / 2) / counts.sum()
            self.distributions.append((values, quantiles, max(float(background.std()), 1e-8)))

    def transform(self, scores):
        converted = np.empty_like(scores, dtype=float)
        for column, (value, percentile, scale) in enumerate(self.distributions):
            x = scores[:, column]
            out = np.interp(x, value, percentile)
            below = x < value[0]
            above = x > value[-1]
            out[below] = percentile[0] * np.exp((x[below] - value[0]) / scale)
            out[above] = 1 - (1 - percentile[-1]) * np.exp((value[-1] - x[above]) / scale)
            converted[:, column] = out
        return converted


def fold_indices(groups, seed=20261129):
    """Source-stratified 5-fold CV split."""
    rng = np.random.default_rng(seed)
    buckets = [np.array_split(rng.permutation(np.flatnonzero(groups == site)), 5) for site in np.unique(groups)]
    return [np.concatenate([bucket[k] for bucket in buckets]) for k in range(5)]


def stratified_inner_split(sites, rng):
    """85%/15% source-stratified inner train/validation split inside an outer training fold."""
    inner_tr, inner_val = [], []
    for site in np.unique(sites):
        idx = np.flatnonzero(sites == site)
        perm = rng.permutation(idx)
        n_val = max(1, int(round(0.15 * len(idx))))
        inner_val.append(perm[:n_val])
        inner_tr.append(perm[n_val:])
    return np.concatenate(inner_tr), np.concatenate(inner_val)


def fit_platt_per_zone(oof_logits, labels):
    """Fit positive-slope Platt calibration parameters strictly on development OOF logits."""
    params = []
    for k in range(labels.shape[1]):
        z = oof_logits[:, k]
        y = labels[:, k].astype(float)

        def objective(ab):
            a, b = ab
            s = a * z + b
            loss = np.logaddexp(0.0, s).sum() - y @ s + 1e-4 * ((a - 1.0) ** 2 + b ** 2)
            diff = expit(s) - y
            ga = float(diff @ z + 2e-4 * (a - 1.0))
            gb = float(diff.sum() + 2e-4 * b)
            return float(loss), np.array([ga, gb])

        res = minimize(objective, np.array([1.0, 0.0]), jac=True, method="L-BFGS-B", bounds=[(0.05, 20.0), (-10.0, 10.0)])
        assert res.success, res.message
        params.append((float(res.x[0]), float(res.x[1])))
    return params


def apply_platt(logits, params):
    out = np.empty_like(logits, dtype=float)
    for k, (a, b) in enumerate(params):
        out[:, k] = a * logits[:, k] + b
    return out


# --- Wide-Field 2D CNN & Mechanistic Perturbations ---

def normalize_cnn_inputs(maps, mean, std):
    """Z-score valid channel-0 thickness pixels while preserving binary valid mask in channel 1."""
    out = maps.copy()
    mask = out[:, 1] > 0.5
    out[:, 0] = np.where(mask, (out[:, 0] - mean) / std, 0.0)
    return out


def extract_global_stats(maps):
    """Extract 22 non-spatial full-map and hemifield RNFL summary features from 2x32x32 maps."""
    feats = []
    qs = (10, 25, 50, 75, 90)
    for m in maps:
        ch0, ch1 = m[0], m[1] > 0.5
        full_vals = ch0[ch1]
        assert full_vals.size >= 10
        full_stats = [float(full_vals.mean()), float(full_vals.std()), *np.percentile(full_vals, qs).tolist()]
        hemi_stats = []
        for rs in (slice(0, 16), slice(16, 32)):
            vals = ch0[rs][ch1[rs]]
            if vals.size < 5:
                vals = full_vals
            hemi_stats.extend([float(vals.mean()), float(vals.std()), *np.percentile(vals, qs).tolist()])
        feats.append([*full_stats, *hemi_stats, float(ch1.mean())])
    out = np.asarray(feats, dtype=float)
    assert out.shape == (len(maps), 22)
    return out


def make_mask_only_maps(maps):
    """Zero out thickness channel 0 while preserving valid mask geometry in channel 1."""
    out = maps.copy()
    out[:, 0] = 0.0
    return out


def make_hemifield_scrambled_maps(eyes, maps, seed=20261129):
    """Independently permute valid RNFL pixels within superior (0..15) and inferior (16..31) halves."""
    out = maps.copy()
    for i, eye in enumerate(eyes):
        digest = hashlib.sha256(f"cnn_hemifield_scramble:{seed}:{eye.key}".encode("utf-8")).digest()
        rng = np.random.default_rng(int.from_bytes(digest[:8], "little"))
        for rs in (slice(0, 16), slice(16, 32)):
            coords = np.argwhere(out[i, 1, rs] > 0.5)
            vals = rng.permutation(out[i, 0, rs][coords[:, 0], coords[:, 1]].copy())
            out[i, 0, rs][coords[:, 0], coords[:, 1]] = vals
    return out


def make_polar_hemifield_permuted(eyes, x72, seed=20261129):
    """Permute 32 superior (8..39) and 32 inferior (40..71) multi-ring polar residuals per eye."""
    out = x72.copy()
    for i, eye in enumerate(eyes):
        digest = hashlib.sha256(f"polar_hemifield_perm:{seed}:{eye.key}".encode("utf-8")).digest()
        rng = np.random.default_rng(int.from_bytes(digest[:8], "little"))
        out[i, 8:40] = rng.permutation(out[i, 8:40])
        out[i, 40:72] = rng.permutation(out[i, 40:72])
    return out


def make_hemifield_mismatched(eyes, x, seed=20261129):
    """Permute the 32 fine ring residuals within each hemiretina (cols 8..23 and 24..39)."""
    out = x.copy()
    for i, eye in enumerate(eyes):
        digest = hashlib.sha256(f"hemifield_mismatch:{seed}:{eye.key}".encode("utf-8")).digest()
        rng = np.random.default_rng(int.from_bytes(digest[:8], "little"))
        out[i, 8:24] = rng.permutation(out[i, 8:24])
        out[i, 24:40] = rng.permutation(out[i, 24:40])
    return out


def build_fullmap_cnn():
    """Instantiate spatial-preserving FullMapRNFLNet (2x32x32 -> 8 region logits)."""
    import torch.nn as nn

    class FullMapRNFLNet(nn.Module):
        def __init__(self):
            super().__init__()
            self.features = nn.Sequential(
                nn.Conv2d(2, 16, kernel_size=3, padding=1),
                nn.BatchNorm2d(16),
                nn.ReLU(inplace=True),
                nn.MaxPool2d(2),
                nn.Conv2d(16, 32, kernel_size=3, padding=1),
                nn.BatchNorm2d(32),
                nn.ReLU(inplace=True),
                nn.MaxPool2d(2),
                nn.Conv2d(32, 32, kernel_size=3, padding=1),
                nn.BatchNorm2d(32),
                nn.ReLU(inplace=True),
                nn.AdaptiveAvgPool2d((4, 4)),
            )
            self.classifier = nn.Sequential(
                nn.Flatten(),
                nn.Dropout(0.35),
                nn.Linear(32 * 4 * 4, 8),
            )

        def forward(self, x):
            return self.classifier(self.features(x))

    return FullMapRNFLNet()


def train_eval_cnn(dev_eyes, dev_maps, dev_labels, dev_folds, eval_maps, seed=20261129, mask_only=False, return_models=False):
    """Train 5 outer-fold FullMapRNFLNet models with leak-free inner-validation early stopping."""
    import torch
    import torch.nn as nn
    from torch.utils.data import DataLoader, TensorDataset

    torch.set_num_threads(4)
    sites = np.array([e.key.split(":")[0] for e in dev_eyes])
    ids = np.arange(len(dev_eyes))
    oof_logits = np.empty(dev_labels.shape, dtype=float)
    eval_logits_folds, fold_logs, fold_models = [], [], []

    for fold_idx, val_idx in enumerate(dev_folds):
        tr_idx = np.setdiff1d(ids, val_idx)
        inner_rng = np.random.default_rng(seed + 100 + fold_idx)
        rel_tr, rel_val = stratified_inner_split(sites[tr_idx], inner_rng)
        itr_idx, ival_idx = tr_idx[rel_tr], tr_idx[rel_val]

        if mask_only:
            mean, std = 0.0, 1.0
            x_itr = torch.from_numpy(dev_maps[itr_idx].copy())
            x_ival = torch.from_numpy(dev_maps[ival_idx].copy())
            x_oval = torch.from_numpy(dev_maps[val_idx].copy())
            x_eval = torch.from_numpy(eval_maps.copy())
        else:
            valid_vals = dev_maps[itr_idx, 0][dev_maps[itr_idx, 1] > 0.5]
            mean = float(valid_vals.mean())
            std = max(float(valid_vals.std()), 1e-6)
            x_itr = torch.from_numpy(normalize_cnn_inputs(dev_maps[itr_idx], mean, std))
            x_ival = torch.from_numpy(normalize_cnn_inputs(dev_maps[ival_idx], mean, std))
            x_oval = torch.from_numpy(normalize_cnn_inputs(dev_maps[val_idx], mean, std))
            x_eval = torch.from_numpy(normalize_cnn_inputs(eval_maps, mean, std))

        y_itr = torch.from_numpy(dev_labels[itr_idx].astype(np.float32))
        y_ival_np = dev_labels[ival_idx]

        torch.manual_seed(seed + fold_idx)
        gen = torch.Generator().manual_seed(seed + fold_idx)
        loader = DataLoader(TensorDataset(x_itr, y_itr), batch_size=32, shuffle=True, generator=gen)

        model = build_fullmap_cnn()
        optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=2e-2)
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=45)
        criterion = nn.BCEWithLogitsLoss()

        best_auc, best_epoch, best_state, patience = -1.0, 0, None, 0
        for epoch in range(1, 46):
            model.train()
            for bx, by in loader:
                optimizer.zero_grad()
                loss = criterion(model(bx), by)
                loss.backward()
                optimizer.step()
            scheduler.step()

            model.eval()
            with torch.no_grad():
                val_logits = model(x_ival).numpy()
            val_auc = float(np.mean([roc_auc(y_ival_np[:, k], val_logits[:, k]) for k in range(8)]))
            if val_auc > best_auc + 1e-5:
                best_auc = val_auc
                best_epoch = epoch
                best_state = {k: v.clone() for k, v in model.state_dict().items()}
                patience = 0
            else:
                patience += 1
                if patience >= 10:
                    break

        model.load_state_dict(best_state)
        model.eval()
        with torch.no_grad():
            oof_logits[val_idx] = model(x_oval).numpy()
            eval_logits_folds.append(model(x_eval).numpy())

        if return_models:
            fold_models.append((model, mean, std))
        fold_logs.append(
            {
                "fold": fold_idx,
                "inner_train_n": int(len(itr_idx)),
                "inner_val_n": int(len(ival_idx)),
                "outer_val_n": int(len(val_idx)),
                "norm_mean": mean,
                "norm_std": std,
                "best_epoch": best_epoch,
                "best_inner_val_auc": best_auc,
            }
        )

    eval_logits = np.mean(eval_logits_folds, axis=0)
    if return_models:
        return oof_logits, eval_logits, fold_logs, fold_models
    return oof_logits, eval_logits, fold_logs


def run_occlusion_sensitivity(fold_models, eval_maps, eval_labels, baseline_logits, central_zone_names):
    """Evaluate central AUC and 0.10-FP recall drops under concentric annular and hemifield occlusions."""
    import torch

    coords = np.linspace(-108.0, 108.0, 32)
    gy, gx = np.meshgrid(coords, coords, indexing="ij")
    rr = np.hypot(gy, gx)
    row_idx, col_idx = np.indices((32, 32))

    regions = {
        "r_lt_40": rr < 40.0,
        "r_40_55": (rr >= 40.0) & (rr < 55.0),
        "r_55_85": (rr >= 55.0) & (rr < 85.0),
        "r_ge_85": rr >= 85.0,
        "upper_half": row_idx < 16,
        "lower_half": row_idx >= 16,
        "upper_left": (row_idx < 16) & (col_idx < 16),
        "upper_right": (row_idx < 16) & (col_idx >= 16),
        "lower_left": (row_idx >= 16) & (col_idx < 16),
        "lower_right": (row_idx >= 16) & (col_idx >= 16),
    }

    central_labels = eval_labels[:, ::2]
    per_eye = np.ones(len(eval_labels), dtype=int)
    base_aucs = [roc_auc(central_labels[:, j], baseline_logits[:, 2 * j]) for j in range(4)]
    base_mean_auc = float(np.mean(base_aucs))
    base_rec_010 = FreeResponse.from_scores(central_labels, baseline_logits[:, ::2]).recall_at(per_eye, 0.10)

    out = {
        "baseline": {
            "mean_central_auc": base_mean_auc,
            "central_per_zone_auc": dict(zip(central_zone_names, base_aucs)),
            "central_recall_at_0.10": base_rec_010,
        },
        "occlusions": {},
    }

    for rname, occ_mask in regions.items():
        fold_preds = []
        for model, mean, std in fold_models:
            normed = normalize_cnn_inputs(eval_maps, mean, std)
            normed[:, 0, occ_mask] = 0.0
            with torch.no_grad():
                fold_preds.append(model(torch.from_numpy(normed)).numpy())
        occ_logits = np.mean(fold_preds, axis=0)
        occ_aucs = [roc_auc(central_labels[:, j], occ_logits[:, 2 * j]) for j in range(4)]
        occ_mean_auc = float(np.mean(occ_aucs))
        occ_rec_010 = FreeResponse.from_scores(central_labels, occ_logits[:, ::2]).recall_at(per_eye, 0.10)
        out["occlusions"][rname] = {
            "n_pixels": int(occ_mask.sum()),
            "mean_central_auc": occ_mean_auc,
            "delta_mean_central_auc": occ_mean_auc - base_mean_auc,
            "delta_per_zone_auc": {zn: float(oa - ba) for zn, oa, ba in zip(central_zone_names, occ_aucs, base_aucs)},
            "central_recall_at_0.10": occ_rec_010,
            "delta_central_recall_at_0.10": occ_rec_010 - base_rec_010,
        }
    return out
