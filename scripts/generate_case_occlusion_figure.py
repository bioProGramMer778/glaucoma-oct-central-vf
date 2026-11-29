"""Generate Figure 4: Representative central VF cases with 2D RNFL maps, 5-fold CNN occlusion heatmaps, and 24-2 TD."""

import json

import matplotlib.pyplot as plt
from matplotlib.patches import Circle
import numpy as np
import torch

from octvf.datasets import load_all_full_cohorts, read_csv
from octvf.models import fold_indices, normalize_cnn_inputs, train_eval_cnn
from octvf.paths import FIGURES_DIR, REPRESENTATIVE_CASES_JSON, STAGES_DIR
from octvf.vf_geometry import load_vf_grid, regional_targets, zones

SEED = 20261129


def empirical_010_threshold(central_labels, central_scores):
    neg = np.sort(central_scores[~central_labels])[::-1]
    budget = 0.10 * len(central_labels)
    k_lo, k_hi = int(np.floor(budget)), int(np.ceil(budget))
    s_lo, s_hi = float(neg[k_lo - 1]), float(neg[k_hi - 1])
    return s_lo + (budget - k_lo) * (s_hi - s_lo)


def sliding_occlusion_map(fold_models, eye_map, target_zone_csv_idx, half_win=2):
    h, w = 32, 32
    attr = np.zeros((h, w), dtype=float)
    fold_intact, norm_inputs = [], []
    for model, mean, std in fold_models:
        model.eval()
        normed = normalize_cnn_inputs(eye_map[None, ...], mean, std)
        norm_inputs.append(normed)
        with torch.no_grad():
            fold_intact.append(float(model(torch.from_numpy(normed))[0, target_zone_csv_idx]))

    for r in range(h):
        r0, r1 = max(0, r - half_win), min(h, r + half_win + 1)
        batch_by_fold = [[] for _ in range(len(fold_models))]
        for c in range(w):
            c0, c1 = max(0, c - half_win), min(w, c + half_win + 1)
            for f_idx, normed in enumerate(norm_inputs):
                occ = normed[0].copy()
                occ[0, r0:r1, c0:c1] = 0.0
                batch_by_fold[f_idx].append(occ)
        fold_preds = []
        for f_idx, (model, _, _) in enumerate(fold_models):
            bx = torch.from_numpy(np.stack(batch_by_fold[f_idx], axis=0))
            with torch.no_grad():
                fold_preds.append(fold_intact[f_idx] - model(bx)[:, target_zone_csv_idx].numpy())
        attr[r, :] = np.mean(np.stack(fold_preds, axis=0), axis=0)
    return attr


def main():
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    points, positions = load_vf_grid()
    regions = zones(positions)

    dev_eyes, eval_eyes, _, _, _ = load_all_full_cohorts(points)
    dev_maps = np.stack([e.cnn_map for e in dev_eyes])
    dev_labels = regional_targets(np.stack([e.td for e in dev_eyes]), positions, regions, -6)
    dev_folds = fold_indices(np.array([e.key.split(":")[0] for e in dev_eyes]), seed=SEED)
    eval_maps = np.stack([e.cnn_map for e in eval_eyes])

    _, eval_logits, _, fold_models = train_eval_cnn(dev_eyes, dev_maps, dev_labels, dev_folds, eval_maps, seed=SEED, return_models=True)

    rows = read_csv(STAGES_DIR / "stage5_mechanism" / "eval_997_scores.csv")
    cnn_csv = np.array([float(r["fullmap_cnn_direct"]) for r in rows], dtype=float).reshape(997, 8)
    assert np.allclose(eval_logits, cnn_csv, atol=1e-4)

    ring8_csv = np.array([float(r["ring8_pointwise"]) for r in rows], dtype=float).reshape(997, 8)
    labels_csv = np.array([r["label"] == "1" for r in rows], dtype=bool).reshape(997, 8)
    zone_names_8 = [rows[k]["zone"] for k in range(8)]

    c_labels, c_ring8, c_cnn = labels_csv[:, ::2], ring8_csv[:, ::2], cnn_csv[:, ::2]
    thr_ring8 = empirical_010_threshold(c_labels, c_ring8)
    thr_cnn = empirical_010_threshold(c_labels, c_cnn)
    pct_r8 = (np.argsort(np.argsort(c_ring8.ravel())) / float(c_ring8.size - 1)).reshape(997, 4)
    pct_cnn = (np.argsort(np.argsort(c_cnn.ravel())) / float(c_cnn.size - 1)).reshape(997, 4)

    cand_a, cand_b, cand_c = [], [], []
    for i, eye in enumerate(eval_eyes):
        for j in range(4):
            if not c_labels[i, j]:
                continue
            zn = zone_names_8[2 * j]
            cnn_hit, r8_hit = c_cnn[i, j] >= thr_cnn, c_ring8[i, j] >= thr_ring8
            vshare = float((eye.cnn_map[1] > 0.5).mean())
            margin = float(pct_cnn[i, j] - pct_r8[i, j])
            rec = (i, j, zn, margin, vshare)
            if eye.md >= -6.0 and cnn_hit and not r8_hit:
                cand_a.append(rec)
            if zn != "upper_nasal_central" and cnn_hit and not r8_hit:
                cand_b.append(rec)
            if eye.md >= -12.0 and (not cnn_hit) and (not r8_hit):
                cand_c.append(rec)

    pick_a = sorted(cand_a, key=lambda x: (x[4] >= 0.70, x[3]), reverse=True)[0]
    pick_b = sorted(cand_b, key=lambda x: (x[0] != pick_a[0], x[2] == "lower_nasal_central", x[4] >= 0.70, x[3]), reverse=True)[0]
    miss_mds = np.median([eval_eyes[x[0]].md for x in cand_c])
    pick_c = sorted(cand_c, key=lambda x: (x[0] in (pick_a[0], pick_b[0]), -(x[4] >= 0.75), abs(eval_eyes[x[0]].md - miss_mds)))[0]

    picks = [
        ("Case A: Mild glaucoma (MD >= -6 dB)\n2D CNN detected, Ring-8 missed", pick_a),
        ("Case B: Non-upper-nasal defect\n2D CNN detected, Ring-8 missed", pick_b),
        ("Case C: Shared miss (illustrative)\nMissed by both 2D CNN and Ring-8", pick_c),
    ]

    fig, axes = plt.subplots(3, 3, figsize=(13.2, 11.6), constrained_layout=True)
    summary_records = []
    coords_pos = np.array(positions, dtype=float)

    for row_idx, (row_title, (i_eye, j_c, zn, _, vshare)) in enumerate(picks):
        eye = eval_eyes[i_eye]
        z_csv_idx = 2 * j_c
        attr = sliding_occlusion_map(fold_models, eye.cnn_map, z_csv_idx, half_win=2)
        summary_records.append(
            {
                "role": row_title.replace("\n", " | "),
                "case_id": eye.key,
                "md_dB": float(eye.md),
                "target_central_zone": zn,
                "valid_map_share": float(vshare),
                "cnn_logit": float(c_cnn[i_eye, j_c]),
                "cnn_thr_010": float(thr_cnn),
                "cnn_percentile": float(pct_cnn[i_eye, j_c]),
                "ring8_pred_td_severity": float(c_ring8[i_eye, j_c]),
                "ring8_thr_010": float(thr_ring8),
                "ring8_percentile": float(pct_r8[i_eye, j_c]),
                "occlusion_max_drop": float(attr.max()),
                "occlusion_min_drop": float(attr.min()),
            }
        )

        ax1 = axes[row_idx, 0]
        thick = np.ma.masked_where(eye.cnn_map[1] < 0.5, eye.cnn_map[0])
        cmap_rnfl = plt.cm.viridis.copy()
        cmap_rnfl.set_bad(color="#e2e8f0")
        im1 = ax1.imshow(thick, origin="upper", extent=(-108, 108, -108, 108), cmap=cmap_rnfl, vmin=0, vmax=160)
        for rad, ls in ((40, "--"), (55, ":"), (85, ":")):
            ax1.add_patch(Circle((0, 0), rad, fill=False, edgecolor="white", lw=1.1, linestyle=ls, alpha=0.9))
        ax1.axhline(0, color="white", lw=0.7, alpha=0.6)
        ax1.axvline(0, color="white", lw=0.7, alpha=0.6)
        ax1.set(xlim=(-108, 108), ylim=(-108, 108), aspect="equal")
        ax1.set_ylabel(f"{row_title}\n(Superior + / Inferior - px)", fontsize=9.2, fontweight="bold")
        if row_idx == 0:
            ax1.set_title("A. Disc-centered RNFL thickness (um)", fontsize=10.5, fontweight="bold", pad=8)
        if row_idx == 2:
            ax1.set_xlabel("Horizontal offset from disc center (px)", fontsize=9)
        ax1.text(-102, 92, f"ID: {eye.key} | MD {eye.md:.2f} dB", fontsize=8.2, color="white", bbox=dict(boxstyle="round,pad=0.22", facecolor="#0f172a", alpha=0.75, edgecolor="none"))
        fig.colorbar(im1, ax=ax1, fraction=0.044, pad=0.02).ax.tick_params(labelsize=7.5)

        ax2 = axes[row_idx, 1]
        vmax = max(float(np.abs(attr).max()), 0.05)
        im2 = ax2.imshow(attr, origin="upper", extent=(-108, 108, -108, 108), cmap="RdBu_r", vmin=-vmax, vmax=vmax)
        ax2.contour(np.linspace(-108, 108, 32), np.linspace(108, -108, 32), eye.cnn_map[0], levels=[40, 80, 120], colors="#334155", linewidths=0.5, alpha=0.55)
        for rad, ls in ((40, "--"), (55, ":"), (85, ":")):
            ax2.add_patch(Circle((0, 0), rad, fill=False, edgecolor="#0f172a", lw=0.9, linestyle=ls, alpha=0.7))
        ax2.axhline(0, color="#475569", lw=0.7, alpha=0.6)
        ax2.set(xlim=(-108, 108), ylim=(-108, 108), aspect="equal")
        if row_idx == 0:
            ax2.set_title("B. 2D CNN occlusion sensitivity (delta logit)", fontsize=10.5, fontweight="bold", pad=8)
        if row_idx == 2:
            ax2.set_xlabel("Horizontal offset from disc center (px)", fontsize=9)
        ax2.text(-102, 92, f"Target: {zn}", fontsize=8.0, color="#0f172a", bbox=dict(boxstyle="round,pad=0.22", facecolor="white", alpha=0.85, edgecolor="#cbd5e1"))
        fig.colorbar(im2, ax=ax2, fraction=0.044, pad=0.02).ax.tick_params(labelsize=7.5)

        ax3 = axes[row_idx, 2]
        td_vals = eye.td
        sc = ax3.scatter(coords_pos[:, 0], coords_pos[:, 1], c=td_vals, cmap="RdYlBu", vmin=-25, vmax=5, s=220, edgecolors="#334155", linewidths=0.7, zorder=3)
        for k_pt, (px, py) in enumerate(coords_pos):
            val = td_vals[k_pt]
            ax3.text(px, py, f"{val:.0f}", ha="center", va="center", fontsize=6.8, color="white" if val <= -15 else "#0f172a", fontweight="bold", zorder=4)
            pt_zn = f"{'upper' if py > 0 else 'lower'}_{'temporal' if px > 0 else 'nasal'}_{'central' if (px * px + py * py) <= 144 else 'peripheral'}"
            if pt_zn == zn:
                ax3.scatter([px], [py], s=295, facecolors="none", edgecolors="#d66c40", linewidths=2.0, zorder=5)
        ax3.add_patch(Circle((0, 0), 12.0, fill=False, edgecolor="#146e9c", lw=1.6, linestyle="--", zorder=2))
        ax3.axhline(0, color="#64748b", lw=0.8, alpha=0.7)
        ax3.axvline(0, color="#64748b", lw=0.8, alpha=0.7)
        ax3.set(xlim=(-30.5, 25.5), ylim=(-29.0, 25.0), aspect="equal")
        if row_idx == 0:
            ax3.set_title("C. Measured 24-2 TD (dB; dashed circle r <= 12 deg)", fontsize=10.5, fontweight="bold", pad=8)
        if row_idx == 2:
            ax3.set_xlabel("VF coordinate (deg, temporal +)", fontsize=9)
        status_str = f"CNN score pct={pct_cnn[i_eye, j_c] * 100:.1f}% ({'HIT' if c_cnn[i_eye, j_c] >= thr_cnn else 'MISS'}) | Ring8 score pct={pct_r8[i_eye, j_c] * 100:.1f}% ({'HIT' if c_ring8[i_eye, j_c] >= thr_ring8 else 'MISS'})"
        ax3.text(-2.0, -27.4, status_str, ha="center", va="bottom", fontsize=7.6, color="#0f172a", bbox=dict(boxstyle="round,pad=0.24", facecolor="#f8fafc", alpha=0.95, edgecolor="#cbd5e1"))
        fig.colorbar(sc, ax=ax3, fraction=0.044, pad=0.02).ax.tick_params(labelsize=7.5)

    out_png = FIGURES_DIR / "Figure4_Representative_Cases_Occlusion.png"
    fig.savefig(out_png, dpi=300)
    plt.close(fig)

    REPRESENTATIVE_CASES_JSON.write_text(
        json.dumps(
            {
                "thresholds_010_central_fp_per_eye": {"ring8_pointwise": thr_ring8, "fullmap_cnn_direct": thr_cnn},
                "candidate_counts": {"case_a_mild_gain": len(cand_a), "case_b_non_un_gain": len(cand_b), "case_c_shared_miss": len(cand_c)},
                "selected_cases": summary_records,
            },
            indent=2,
        )
        + "\n"
    )
    print(f"Saved {out_png} and {REPRESENTATIVE_CASES_JSON}")


if __name__ == "__main__":
    main()
