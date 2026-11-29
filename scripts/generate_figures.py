"""Generate pure-English 300 DPI publication Figures 1-3 from results/master_audit_summary.json."""

import json

import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch
import numpy as np

from octvf.paths import FIGURES_DIR, MASTER_AUDIT_JSON


def make_figure1_cohort_flow(m, out_path):
    """Figure 1: STARD / TRIPOD+AI public cohort selection & overlap audit flowchart."""
    s1 = m["stage1_pilot"]
    s2_qc = m["stage2_anatomy"]["gf_qc_after_overlap_exclusion"]
    s3 = m["stage3_central"]
    s3_qc = s3["qc_after_overlap_check"]
    s3_iu = m["stage3_indiana"]
    s3_rep = m["stage3_indiana_repeat"]["results"]

    fig, ax = plt.subplots(figsize=(14.4, 8.6))
    ax.set_xlim(0, 100)
    ax.set_ylim(0, 100)
    ax.axis("off")

    def box(x, y, w, h, title, lines, fc="#f8fafc", ec="#1e3a5f", title_col="#0f172a", lw=1.4, title_fs=9.1, body_fs=7.9):
        patch = FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.55,rounding_size=1.1", facecolor=fc, edgecolor=ec, linewidth=lw)
        ax.add_patch(patch)
        ax.text(x + w / 2, y + h - 2.1, title, ha="center", va="top", fontsize=title_fs, fontweight="bold", color=title_col)
        ax.text(x + w / 2, y + h - 5.2, "\n".join(lines), ha="center", va="top", fontsize=body_fs, color="#334155", linespacing=1.35)

    def arrow(x0, y0, x1, y1, col="#475569", lw=1.4):
        ax.add_patch(FancyArrowPatch((x0, y0), (x1, y1), arrowstyle="-|>", mutation_scale=13, linewidth=lw, color=col))

    ax.text(50, 97.4, "Figure 1. Multi-Center Public Cohort Selection, Cross-Release Overlap Audit, and Stage Allocation (N = 1,888 QC-Passed Eyes)", ha="center", va="top", fontsize=11.4, fontweight="bold", color="#0f172a")

    s2_total = s2_qc["passed"] + s2_qc["center_unresolved"] + s2_qc["insufficient_ring_coverage"]
    s3_total = s3_qc["passed"] + s3_qc["center_unresolved"] + s3_qc["insufficient_ring_coverage"]

    box(2.5, 73, 21.5, 18, "Harvard-GDP (Source)", ["1,000 public records (225x225)", "443 glaucoma-positive records", "All 1,000 in match screen"], fc="#eff6ff", ec="#146e9c")
    box(26.5, 73, 21.5, 18, "Harvard-GF test (Source)", [f"{s2_total} glaucoma records (200x200)", "Strict CRC ZIP extraction", f"0/{s2_total} flagged by TD/near-match screen"], fc="#eff6ff", ec="#146e9c")
    box(51.5, 73, 22.0, 18, "Harvard-GF training (Source)", [f"{s3_total} glaucoma records (200x200)", "Held-out GF training split", f"0/{s3_total} flagged by TD/near-match screen"], fc="#fff7ed", ec="#d66c40")
    box(76.0, 73, 21.5, 18, "Indiana NFL Perimetry", ["Spectralis 768-pt circle scan", "Adult PWG, same eye, gap <=90d", "Vendor 6-sector OD/OS check"], fc="#f0fdf4", ec="#15803d")

    box(2.5, 49, 21.5, 17, "GDP QC-Passed (n = 411)", ["Excl. 32 (18 ring, 14 disc)", "Stage 1: 245+165=410 (1 tech-excl.)", "All 411 -> Stage 2 & Stage 3 Dev"], fc="#f8fafc", ec="#38445c")
    box(26.5, 49, 21.5, 17, f"GF test QC-Passed (n = {s2_qc['passed']})", [f"Excl. {s2_qc['insufficient_ring_coverage']} ring + {s2_qc['center_unresolved']} disc", "1,626 pos regions (522 central)", "Stage 2 Eval -> Stage 3 Dev"], fc="#f8fafc", ec="#38445c")
    box(51.5, 49, 22.0, 17, f"GF training Held-Out (n = {s3['eyes']})", [f"Excl. {s3_qc['insufficient_ring_coverage']} ring + {s3_qc['center_unresolved']} disc", f"{s3['central_positives']} pos central regions ({s3['central_positive_eyes']} eyes)", f"{s3['peripheral_positives']} pos peripheral regions"], fc="#fff7ed", ec="#d66c40", lw=1.8)
    box(76.0, 49, 21.5, 17, f"Indiana External (n = {s3_iu['eyes']})", ["18 same-day; median gap 5d", f"{s3_iu['central_positives']} pos central regions (9 eyes; 14/15 PD)", f"Repeat VF: {s3_rep['7_to_90_days']['td']['complete_index_and_repeat']} (<=90d), {s3_rep['7_to_180_days']['td']['complete_index_and_repeat']} (<=180d)"], fc="#f0fdf4", ec="#15803d", lw=1.6)

    for cx in (13.25, 37.25, 62.5, 86.75):
        arrow(cx, 73, cx, 66.5)

    box(2.5, 25, 45.5, 17, "Development Cohort (n = 851; 973 pos central regions / 420 eyes)", ["Release-stratified 5-fold CV (fixed SEED = 20261129)", "Fold-train scaling & L2 tuning; CNN inner-train norm/val stop; OOF Platt", "Measured MD, TD, and PD excluded from all OCT model inputs"], fc="#f1f5f9", ec="#0f172a", lw=1.6, title_fs=8.8, body_fs=7.4)
    box(51.5, 25, 46.0, 17, "Evaluation & Exploratory Analysis Hierarchy", ["Stage 3 Held-Out Eval: 997 eyes (0.10 central FP/eye); 0.25-1.00 whole-field descriptive", "Cross-Device External: 40 Indiana eyes (8 vs 16 sectors, blinded to VF)", "Exploratory Reanalyses (same 997 eyes): Stages 4-5 & Part 2A (3 seeds/Platt)"], fc="#fffbeb", ec="#b45309", lw=1.5, title_fs=8.8, body_fs=7.4)

    arrow(13.25, 49, 19.5, 42.5)
    arrow(37.25, 49, 31.0, 42.5)
    arrow(48.5, 33.5, 51.0, 33.5, col="#0f172a", lw=1.8)
    arrow(62.5, 49, 62.5, 42.5, col="#d66c40")
    arrow(86.75, 49, 86.75, 42.5, col="#15803d")

    box(2.5, 4, 95.0, 15, "Excluded External Public Datasets After Formal Eligibility & Match Audit (See Supplementary Table S1)", [
        "- Harvard-GF validation: permanently withheld (published audit found 22 exact 52-pt TD/MD matches with GDP)",
        "- GRAPE (ZJU-2): Cirrus 5 global summaries (Mean/S/N/I/T) + Octopus G1 (61 pts) -- lacks 8/16/2D OCT & HFA 24-2 grid",
        "- UWHVF (28,943 VFs, no OCT) | HYGD (fundus photo only) | REFUGE / PAPILA / OCTID (no paired 24-2 pointwise TD)",
    ], fc="#fef2f2", ec="#b91c1c", title_col="#991b1b", lw=1.2, title_fs=9.1, body_fs=7.8)

    fig.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close(fig)


def make_figure2_synthesis(m, out_path):
    """Figure 2: 2x2 FP redistribution trap, matched 0.10 progression, quadrant balance, and multi-seed/Indiana transfer."""
    s3_same = m["stage3_fp_redistribution"]["same_model_calibrated_minus_direct"]
    s3_c = m["stage3_central"]["primary_metric_contrasts"]["calibrated_direct_minus_direct_region"]
    s3_m = m["stage3_central"]["models"]
    s4m = m["stage4_granularity"]["models"]
    s5m = m["stage5_mechanistic"]["models"]
    r2a = m["stage6_robustness"]["part2a_cnn_robustness_and_platt"]["evaluation_997"]
    r2b_iu = m["stage6_robustness"]["part2b_16sector_cross_device"]["indiana_40"]

    fig, axes = plt.subplots(2, 2, figsize=(13.6, 9.6), constrained_layout=True)

    ax = axes[0, 0]
    budgets = ("0.25", "0.50", "1.00")
    x = np.array([0.0, 1.0, 2.0])
    w = 0.34
    c_diffs = np.array([s3_same[b]["central_recall"]["difference"] * 100 for b in budgets])
    c_cis = np.array([s3_same[b]["central_recall"]["difference_ci95"] for b in budgets]) * 100
    p_diffs = np.array([s3_same[b]["peripheral_recall"]["difference"] * 100 for b in budgets])
    p_cis = np.array([s3_same[b]["peripheral_recall"]["difference_ci95"] for b in budgets]) * 100
    fp_shifts = [s3_same[b]["central_fp_per_eye"]["difference"] for b in budgets]
    c_match_diff = s3_c["estimate"] * 100
    c_match_ci = np.array(s3_c["ci95"]) * 100

    ax.axvspan(2.65, 3.65, color="#f1f5f9", zorder=0)
    ax.axvline(2.60, color="#475569", linestyle="--", lw=1.0)
    ax.axhline(0.0, color="#64748b", lw=0.9)
    ax.bar(x - w / 2, c_diffs, width=w, color="#146e9c", label="Central recall shift (pp)", yerr=[c_diffs - c_cis[:, 0], c_cis[:, 1] - c_diffs], capsize=3.5, error_kw={"ecolor": "#1e293b", "lw": 1.1})
    ax.bar(x + w / 2, p_diffs, width=w, color="#d66c40", label="Peripheral recall shift (pp)", yerr=[p_diffs - p_cis[:, 0], p_cis[:, 1] - p_diffs], capsize=3.5, error_kw={"ecolor": "#1e293b", "lw": 1.1})
    ax.bar([3.15], [c_match_diff], width=0.38, color="#b91c1c", label="Central shift @ matched cFP", yerr=[[c_match_diff - c_match_ci[0]], [c_match_ci[1] - c_match_diff]], capsize=3.5, error_kw={"ecolor": "#1e293b", "lw": 1.1})

    c_labels = [
        f"+{c_diffs[0]:.1f} pp\n(+{fp_shifts[0]:.2f} cFP)",
        f"+{c_diffs[1]:.1f} pp\n({s3_m['direct_region']['central_recall_at_0.50_false_areas_per_eye']*100:.1f}->{s3_m['calibrated_direct']['central_recall_at_0.50_false_areas_per_eye']*100:.1f}%; +{fp_shifts[1]:.2f} cFP)",
        f"+{c_diffs[2]:.1f} pp\n(+{fp_shifts[2]:.2f} cFP)",
    ]
    for i in range(3):
        ax.text(x[i] - w / 2, c_cis[i, 1] + 1.5, c_labels[i], ha="center", va="bottom", fontsize=7.3, color="#0f4c6c")
        ax.text(x[i] + w / 2, p_cis[i, 0] - 1.5, f"{p_diffs[i]:.1f} pp", ha="center", va="top", fontsize=7.6, color="#9a3412")
    ax.text(3.15, c_match_ci[0] - 1.5, f"{c_match_diff:.1f} pp\n({s3_m['direct_region']['central_recall_at_0.10_central_false_areas_per_eye']*100:.1f}->{s3_m['calibrated_direct']['central_recall_at_0.10_central_false_areas_per_eye']*100:.1f}%)", ha="center", va="top", fontsize=7.5, fontweight="bold", color="#991b1b")
    ax.text(3.15, 36.0, "Fixed\n0.10 cFP/eye", ha="center", va="center", fontsize=7.6, color="#475569")
    ax.set_xticks([0.0, 1.0, 2.0, 3.15])
    ax.set_xticklabels(["Whole 0.25\nFP/eye", "Whole 0.50\nFP/eye", "Whole 1.00\nFP/eye", "Matched 0.10\ncFP/eye"], fontsize=8.5)
    ax.set_xlim(-0.55, 3.68)
    ax.set_ylim(-50, 54)
    ax.set_ylabel("Same-model calibration shift (pp)", fontsize=9.2)
    ax.set_title("A. Stage 3: Same-model calibration reversal (997 eyes)", loc="left", fontweight="bold", fontsize=10.5)
    ax.legend(frameon=False, loc="upper left", fontsize=7.8)
    ax.spines[["top", "right"]].set_visible(False)

    ax = axes[0, 1]
    cal_pt = m["stage3_calibrated_direct_boot4000"]["calibrated_direct_0.10"]
    cal_ci = m["stage3_calibrated_direct_boot4000"]["calibrated_direct_0.10_ci95"]
    entries = [
        ("Location only (no OCT) [Stage 3]", s4m["position_only"]["central_recall_at_0.10_central_false_areas_per_eye"], s4m["position_only"]["central_recall_at_0.10_ci95"], "#93909a", True),
        ("2D CNN mask-only [Expl.]", s5m["fullmap_cnn_mask_only"]["central_recall_at_0.10_central_false_areas_per_eye"], s5m["fullmap_cnn_mask_only"]["central_recall_at_0.10_ci95"], "#b09e80", False),
        ("Direct + calibration [Stage 3]", cal_pt, cal_ci, "#93909a", True),
        ("Global mean RNFL [Expl.]", s4m["global_oct"]["central_recall_at_0.10_central_false_areas_per_eye"], s4m["global_oct"]["central_recall_at_0.10_ci95"], "#7d8898", False),
        ("Ring-8 pointwise TD [Stage 3]", s5m["ring8_pointwise"]["central_recall_at_0.10_central_false_areas_per_eye"], s5m["ring8_pointwise"]["central_recall_at_0.10_ci95"], "#38445c", True),
        ("Ring-40 fine pointwise TD [Expl.]", s4m["all_fine"]["central_recall_at_0.10_central_false_areas_per_eye"], s4m["all_fine"]["central_recall_at_0.10_ci95"], "#38445c", False),
        ("2D CNN hemifield-scrambled [Expl.]", s5m["fullmap_cnn_hemifield_scrambled"]["central_recall_at_0.10_central_false_areas_per_eye"], s5m["fullmap_cnn_hemifield_scrambled"]["central_recall_at_0.10_ci95"], "#146e9c", False),
        ("Ring-8 direct logit [Stage 3]", s5m["ring8_direct"]["central_recall_at_0.10_central_false_areas_per_eye"], s5m["ring8_direct"]["central_recall_at_0.10_ci95"], "#64937d", True),
        ("2D CNN full-map (seed 0) [Expl.]", s5m["fullmap_cnn_direct"]["central_recall_at_0.10_central_false_areas_per_eye"], s5m["fullmap_cnn_direct"]["central_recall_at_0.10_ci95"], "#d66c40", False),
        ("2D CNN 3-seed ensemble [Expl.]", r2a["models"]["cnn_ens3"]["central_recall_at_0.10_central_false_areas_per_eye"], r2a["models"]["cnn_ens3"]["central_recall_at_0.10_ci95"], "#b91c1c", False),
    ]
    yp = np.arange(len(entries))
    ax.axvline(s5m["ring8_pointwise"]["central_recall_at_0.10_central_false_areas_per_eye"] * 100, color="#94a3b8", linestyle="--", lw=1.0)
    for idx, (_, val, ci, col, is_locked) in enumerate(entries):
        v, lo, hi = val * 100, ci[0] * 100, ci[1] * 100
        ax.errorbar(v, idx, xerr=[[v - lo], [hi - v]], fmt="s" if is_locked else "o", color=col, mfc=col, capsize=3.0, lw=1.6, markersize=5.5)
        ax.text(hi + 0.45, idx, f"{v:.2f}%", va="center", ha="left", fontsize=7.9, color="#1e293b")
    ax.set_yticks(yp)
    ax.set_yticklabels([e[0] for e in entries], fontsize=8.1)
    ax.set_xlim(0, 25.5)
    ax.set_xlabel("Central recall at 0.10 central FP/eye (%)", fontsize=9.2)
    ax.set_title("B. Matched 0.10 central FP/eye progression (997 eyes)", loc="left", fontweight="bold", fontsize=10.5)
    ax.spines[["top", "right"]].set_visible(False)

    ax = axes[1, 0]
    q_keys = ("upper_nasal_central", "upper_temporal_central", "lower_nasal_central", "lower_temporal_central")
    q_labels = ("Upper Nasal", "Upper Temporal", "Lower Nasal", "Lower Temporal")
    q_models = (("ring8_pointwise", "Ring-8 pointwise TD (97.6% UN share)", "#38445c"), ("ring8_direct", "Ring-8 direct logit (70.0% UN share)", "#64937d"), ("fullmap_cnn_direct", "2D CNN full-map seed 0 (44.5% UN share)", "#d66c40"))
    qx = np.arange(len(q_keys))
    qw = 0.25
    for idx, (mkey, mlabel, mcol) in enumerate(q_models):
        qdata = s5m[mkey]["quadrant_breakdown_at_emp_0.10"]["quadrants"]
        ax.bar(qx + (idx - 1) * qw, [qdata[qk]["recall"] * 100 for qk in q_keys], width=qw, color=mcol, label=mlabel)
    ax.set_xticks(qx)
    ax.set_xticklabels(q_labels, fontsize=8.8)
    ax.set_ylim(0, 56)
    ax.set_ylabel("Quadrant recall at 0.10 central FP/eye (%)", fontsize=9.2)
    ax.set_title("C. Central quadrant alert balance (997 eyes)", loc="left", fontweight="bold", fontsize=10.5)
    ax.legend(frameon=False, loc="upper right", fontsize=8.2)
    ax.spines[["top", "right"]].set_visible(False)

    ax = axes[1, 1]
    sub_items = [
        ("CNN seed 0 (Harvard 997)", r2a["models"]["cnn_seed0"]["central_recall_at_0.10_central_false_areas_per_eye"], r2a["models"]["cnn_seed0"]["central_recall_at_0.10_ci95"], "#d66c40"),
        ("CNN seed 1 (Harvard 997)", r2a["models"]["cnn_seed1"]["central_recall_at_0.10_central_false_areas_per_eye"], r2a["models"]["cnn_seed1"]["central_recall_at_0.10_ci95"], "#d66c40"),
        ("CNN seed 2 (Harvard 997)", r2a["models"]["cnn_seed2"]["central_recall_at_0.10_central_false_areas_per_eye"], r2a["models"]["cnn_seed2"]["central_recall_at_0.10_ci95"], "#d66c40"),
        ("CNN 3-seed ens. (Harvard 997)", r2a["models"]["cnn_ens3"]["central_recall_at_0.10_central_false_areas_per_eye"], r2a["models"]["cnn_ens3"]["central_recall_at_0.10_ci95"], "#b91c1c"),
        ("CNN 3-seed + Platt (Harvard)", r2a["models"]["cnn_ens3_platt"]["central_recall_at_0.10_central_false_areas_per_eye"], r2a["models"]["cnn_ens3_platt"]["central_recall_at_0.10_ci95"], "#146e9c"),
        ("Indiana 8-sector direct (n=40)", r2b_iu["models"]["sector8_direct"]["central_recall_at_0.10_central_false_areas_per_eye"], r2b_iu["models"]["sector8_direct"]["central_recall_at_0.10_ci95"], "#64937d"),
        ("Indiana 16-sector direct (n=40)", r2b_iu["models"]["sector24_direct"]["central_recall_at_0.10_central_false_areas_per_eye"], r2b_iu["models"]["sector24_direct"]["central_recall_at_0.10_ci95"], "#64937d"),
        ("Indiana 8-sector pointwise (n=40)", r2b_iu["models"]["sector8_pointwise"]["central_recall_at_0.10_central_false_areas_per_eye"], r2b_iu["models"]["sector8_pointwise"]["central_recall_at_0.10_ci95"], "#38445c"),
        ("Indiana 16-sector pointwise (n=40)", r2b_iu["models"]["sector24_pointwise"]["central_recall_at_0.10_central_false_areas_per_eye"], r2b_iu["models"]["sector24_pointwise"]["central_recall_at_0.10_ci95"], "#38445c"),
    ][::-1]
    sy = np.arange(len(sub_items))
    ax.axhline(3.5, color="#cbd5e1", linestyle=":", lw=1.2)
    for idx, (_, val, ci, col) in enumerate(sub_items):
        v, lo, hi = val * 100, ci[0] * 100, ci[1] * 100
        ax.errorbar(v, idx, xerr=[[v - lo], [hi - v]], fmt="o", color=col, mfc=col, capsize=3.0, lw=1.6, markersize=5.5)
        ax.text(hi + 1.2, idx, f"{v:.2f}%", va="center", ha="left", fontsize=7.9, color="#1e293b")
    ax.set_yticks(sy)
    ax.set_yticklabels([x[0] for x in sub_items], fontsize=8.0)
    ax.set_xlim(0, 86)
    ax.set_xlabel("Central recall at 0.10 central FP/eye (%)", fontsize=9.2)
    ax.set_title("D. Multi-seed stability & Indiana 16-sector transfer", loc="left", fontweight="bold", fontsize=10.5)
    ax.spines[["top", "right"]].set_visible(False)

    fig.savefig(out_path, dpi=300)
    plt.close(fig)


def make_figure3_mechanism(m, out_path):
    """Figure 3: 1x3 CNN mechanistic ablation AUC, spatial occlusion attribution, and within-MD discrimination."""
    s5m = m["stage5_mechanistic"]
    occ = m["stage5_occlusion"]["occlusions"]
    r2a = m["stage6_robustness"]["part2a_cnn_robustness_and_platt"]["evaluation_997"]
    md_rec = s5m["md_stratum_reconciliation"]

    fig, axes = plt.subplots(1, 3, figsize=(15.0, 5.2), constrained_layout=True)

    ax = axes[0]
    auc_items = [
        ("CNN mask-only", s5m["models"]["fullmap_cnn_mask_only"]["mean_central_per_zone_auc"], s5m["models"]["fullmap_cnn_mask_only"]["mean_central_per_zone_auc_ci95"], "#b09e80"),
        ("Ring-8 pointwise TD", s5m["models"]["ring8_pointwise"]["mean_central_per_zone_auc"], s5m["models"]["ring8_pointwise"]["mean_central_per_zone_auc_ci95"], "#38445c"),
        ("Global 22 non-spatial stats", s5m["models"]["fullmap_global_stats_direct"]["mean_central_per_zone_auc"], s5m["models"]["fullmap_global_stats_direct"]["mean_central_per_zone_auc_ci95"], "#7d8898"),
        ("Ring-8 direct logit", s5m["models"]["ring8_direct"]["mean_central_per_zone_auc"], s5m["models"]["ring8_direct"]["mean_central_per_zone_auc_ci95"], "#64937d"),
        ("CNN hemifield-scrambled", s5m["models"]["fullmap_cnn_hemifield_scrambled"]["mean_central_per_zone_auc"], s5m["models"]["fullmap_cnn_hemifield_scrambled"]["mean_central_per_zone_auc_ci95"], "#146e9c"),
        ("2D CNN intact (seed 0)", s5m["models"]["fullmap_cnn_direct"]["mean_central_per_zone_auc"], s5m["models"]["fullmap_cnn_direct"]["mean_central_per_zone_auc_ci95"], "#d66c40"),
        ("2D CNN 3-seed ensemble", r2a["models"]["cnn_ens3"]["mean_central_per_zone_auc"], r2a["models"]["cnn_ens3"]["mean_central_per_zone_auc_ci95"], "#b91c1c"),
    ]
    ay = np.arange(len(auc_items))
    ax.axvline(0.50, color="#cbd5e1", linestyle=":", lw=1.0)
    for idx, (_, val, ci, col) in enumerate(auc_items):
        ax.errorbar(val, idx, xerr=[[val - ci[0]], [ci[1] - val]], fmt="o", color=col, mfc=col, capsize=3.2, lw=1.6, markersize=5.8)
        ax.text(ci[1] + 0.008, idx, f"{val:.3f}", va="center", ha="left", fontsize=8.0, color="#1e293b")
    ax.set_yticks(ay)
    ax.set_yticklabels([x[0] for x in auc_items], fontsize=8.5)
    ax.set_xlim(0.44, 0.80)
    ax.set_xlabel("Mean central 4-zone ROC-AUC (95% CI)", fontsize=9.2)
    ax.set_title("A. Mechanistic ablation discrimination", loc="left", fontweight="bold", fontsize=10.3)
    ax.spines[["top", "right"]].set_visible(False)

    ax = axes[1]
    occ_items = [
        ("Disc margin r < 40 (112 px)", -occ["r_lt_40"]["delta_mean_central_auc"] * 100, "#146e9c"),
        ("Outer r >= 85 (556 px)", -occ["r_ge_85"]["delta_mean_central_auc"] * 100, "#146e9c"),
        ("Inner rim 40 <= r < 55 (80 px)", -occ["r_40_55"]["delta_mean_central_auc"] * 100, "#0284c7"),
        ("Std ring 55 <= r < 85 (276 px)", -occ["r_55_85"]["delta_mean_central_auc"] * 100, "#0284c7"),
        ("Upper half (sup. retina)", -occ["upper_half"]["delta_mean_central_auc"] * 100, "#d66c40"),
        ("Lower half (inf. retina)", -occ["lower_half"]["delta_mean_central_auc"] * 100, "#d66c40"),
    ]
    oy = np.arange(len(occ_items))
    ax.barh(oy, [x[1] for x in occ_items], color=[x[2] for x in occ_items], height=0.58)
    for idx, (_, val, _) in enumerate(occ_items):
        ax.text(val + 0.18, idx, f"-{val:.2f}", va="center", ha="left", fontsize=8.2, color="#1e293b")
    ax.set_yticks(oy)
    ax.set_yticklabels([x[0] for x in occ_items], fontsize=8.3)
    ax.set_xlim(0, 12.2)
    ax.set_xlabel("Mean central AUC drop when occluded (x100)", fontsize=9.2)
    ax.set_title("B. Spatial occlusion perturbation", loc="left", fontweight="bold", fontsize=10.3)
    un_drop = -occ["lower_half"]["delta_per_zone_auc"]["upper_nasal_central"] * 100
    ax.text(5.2, 0.35, f"Opposite-hemifield drop:\nlower_half -> UN_central: -{un_drop:.1f}", fontsize=7.8, color="#7c2d12", bbox=dict(boxstyle="round,pad=0.3", facecolor="#fff7ed", edgecolor="#fdba74"))
    ax.spines[["top", "right"]].set_visible(False)

    ax = axes[2]
    strata = ("MD >= -6 dB", "-12 <= MD < -6 dB", "MD < -12 dB")
    s_labels = (
        f"Mild (MD >= -6)\nn={md_rec['MD >= -6 dB']['eyes']}, {md_rec['MD >= -6 dB']['central_positive_regions']} pos",
        f"Moderate (-12..-6)\nn={md_rec['-12 <= MD < -6 dB']['eyes']}, {md_rec['-12 <= MD < -6 dB']['central_positive_regions']} pos",
        f"Severe (MD < -12)\nn={md_rec['MD < -12 dB']['eyes']}, {md_rec['MD < -12 dB']['central_positive_regions']} pos",
    )
    sx = np.arange(len(strata))
    sw = 0.32
    r8_aucs = [md_rec[s]["models"]["ring8_pointwise"]["mean_central_auc"] for s in strata]
    r8_lo = [r8_aucs[i] - md_rec[strata[i]]["models"]["ring8_pointwise"]["mean_central_auc_ci95"][0] for i in range(3)]
    r8_hi = [md_rec[strata[i]]["models"]["ring8_pointwise"]["mean_central_auc_ci95"][1] - r8_aucs[i] for i in range(3)]
    cn_aucs = [md_rec[s]["models"]["fullmap_cnn_direct"]["mean_central_auc"] for s in strata]
    cn_lo = [cn_aucs[i] - md_rec[strata[i]]["models"]["fullmap_cnn_direct"]["mean_central_auc_ci95"][0] for i in range(3)]
    cn_hi = [md_rec[strata[i]]["models"]["fullmap_cnn_direct"]["mean_central_auc_ci95"][1] - cn_aucs[i] for i in range(3)]

    ax.axhline(0.50, color="#cbd5e1", linestyle=":", lw=1.0)
    ax.bar(sx - sw / 2, r8_aucs, width=sw, color="#38445c", label="Ring-8 pointwise TD", yerr=[r8_lo, r8_hi], capsize=3.2, error_kw={"ecolor": "#0f172a", "lw": 1.1})
    ax.bar(sx + sw / 2, cn_aucs, width=sw, color="#d66c40", label="2D CNN full-map (seed 0)", yerr=[cn_lo, cn_hi], capsize=3.2, error_kw={"ecolor": "#0f172a", "lw": 1.1})
    for i, s in enumerate(strata):
        diff = md_rec[s]["contrasts"]["fullmap_cnn_direct_minus_ring8_pointwise"]["mean_central_auc_diff"]
        top_y = max(r8_aucs[i] + r8_hi[i], cn_aucs[i] + cn_hi[i]) + 0.015
        ax.text(sx[i], top_y, f"dAUC {diff:+.3f}", ha="center", va="bottom", fontsize=8.1, fontweight="bold", color="#9a3412" if i < 2 else "#475569")
    ax.set_xticks(sx)
    ax.set_xticklabels(s_labels, fontsize=8.2)
    ax.set_ylim(0.40, 0.77)
    ax.set_ylabel("Mean central 4-zone ROC-AUC (95% CI)", fontsize=9.2)
    ax.set_title("C. Within-severity (MD) stratum gain", loc="left", fontweight="bold", fontsize=10.3)
    ax.legend(frameon=False, loc="upper left", fontsize=8.3)
    ax.spines[["top", "right"]].set_visible(False)

    fig.savefig(out_path, dpi=300)
    plt.close(fig)


def main():
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    m = json.loads(MASTER_AUDIT_JSON.read_text(encoding="utf-8"))
    make_figure1_cohort_flow(m, FIGURES_DIR / "Figure1_Cohort_Flow_STARD.png")
    make_figure2_synthesis(m, FIGURES_DIR / "Figure2_FP_Redistribution_and_Progression.png")
    make_figure3_mechanism(m, FIGURES_DIR / "Figure3_CNN_Mechanism_and_MD_Strata.png")
    print("Generated 300 DPI Figures 1-3 in", FIGURES_DIR)


if __name__ == "__main__":
    main()
