"""Stage 0/Cross-device: Extract or verify blinded Indiana Spectralis 8-sector and 16-angular-sector features."""

import argparse
from collections import Counter, defaultdict
import json

import numpy as np

from octvf.paths import DATA_DIR, RESULTS_DIR, STAGES_DIR


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--verify-only", action="store_true", help="Verify existing aligned.npz and indiana_16sectors.npz without rewriting Excel exports.")
    args = parser.parse_args()

    indiana_dir = DATA_DIR / "Indiana"
    aligned_npz = indiana_dir / "aligned.npz"
    sec16_npz = STAGES_DIR / "stage6_robustness" / "indiana_16sectors.npz"

    if args.verify_only:
        with np.load(aligned_npz, allow_pickle=False) as ref, np.load(sec16_npz, allow_pickle=False) as ext:
            n_eyes = len(ref["ids"])
            assert list(ref["ids"]) == list(ext["ids"]), "Patient ID mismatch between 8-sector and 16-sector caches"
            assert np.allclose(ext["x8"], ref["x"], atol=1e-12), "x8 mismatch against reference aligned.npz"
            assert ext["x24"].shape == (n_eyes, 24), f"Unexpected x24 shape {ext['x24'].shape}"
            assert np.allclose(ext["x24"][:, :8], ref["x"], atol=1e-12)
        print(f"Verified Indiana caches: {n_eyes} eyes, x8/x24 bit-consistent within 1e-12.")
        return

    from octvf.datasets import (
        circle_alignment,
        eligible_indiana_patients,
        get_indiana_fields,
        normalize_circle,
        read_indiana_oct,
        write_csv,
    )
    from octvf.vf_geometry import load_vf_grid

    _, positions = load_vf_grid()
    patients = eligible_indiana_patients(indiana_dir)
    scans = read_indiana_oct(indiana_dir)
    orientation = {side: circle_alignment(scans, side) for side in ("R", "L")}
    if any(res["median_sector_disagreement_um"] > 3 for res in orientation.values()):
        raise ValueError(f"Vendor 6-sector circle alignment check failed: {orientation}")
    fields = get_indiana_fields(positions, patients, indiana_dir)

    candidates = defaultdict(list)
    for (patient, eye), exams in fields.items():
        if patient not in patients:
            continue
        for vf in exams:
            for scan in scans[(patient, eye)]:
                days = abs(vf[0] - scan[0])
                if days <= 90:
                    candidates[patient].append((days, vf[0], -scan[1], scan[0], eye, vf, scan))

    image_angle = (180.0 - np.arange(768) / 768.0 * 360.0) % 360.0
    bin8 = (image_angle // 45.0).astype(int)
    bin16 = (image_angle // 22.5).astype(int) % 16
    assert np.array_equal(bin16 // 2, bin8)

    sources, ids, x8_list, x24_list, td_list, pd_list = [], [], [], [], [], []
    repeat_td = {90: [], 180: []}
    repeat_pd = {90: [], 180: []}
    for patient, samples in sorted(candidates.items()):
        days, _, _, _, eye, vf, scan = min(samples, key=lambda value: value[:5])
        align = orientation[eye]
        circle = normalize_circle(scan[3], align["phase_samples"], align["reverse"])
        x8 = np.array([circle[bin8 == s].mean() for s in range(8)], dtype=float)
        ang16 = np.array([circle[bin16 == a].mean() for a in range(16)], dtype=float)
        assert np.allclose(0.5 * (ang16[0::2] + ang16[1::2]), x8, atol=1e-12)
        ang16_res = ang16 - np.repeat(x8, 2)
        x24 = np.concatenate([x8, ang16_res])

        ids.append(int(patient))
        x8_list.append(x8)
        x24_list.append(x24)
        td_list.append(vf[1])
        pd_list.append(vf[2])

        row = {
            "patient": int(patient),
            "eye": eye,
            "days": days,
            "quality": scan[1],
            "diameter_mm": scan[2],
            "vf_missing_fixation_loss": vf[3],
            "has_all_PD": bool(np.isfinite(vf[2]).all()),
        }
        for limit in (90, 180):
            later = [exam for exam in fields[(patient, eye)] if 7 <= exam[0] - vf[0] <= limit]
            follow = min(later, key=lambda exam: exam[0], default=None)
            row[f"repeat_7_{limit}_days"] = follow[0] - vf[0] if follow is not None else ""
            repeat_td[limit].append(follow[1] if follow is not None else np.full(52, np.nan))
            repeat_pd[limit].append(follow[2] if follow is not None else np.full(52, np.nan))
        sources.append(row)

    x8_arr = np.asarray(x8_list, dtype=float)
    x24_arr = np.asarray(x24_list, dtype=float)
    with np.load(aligned_npz, allow_pickle=False) as ref:
        assert list(ref["ids"]) == ids
        assert np.allclose(x8_arr, ref["x"], atol=1e-12)

    stage3_out = STAGES_DIR / "stage3_central"
    stage3_out.mkdir(parents=True, exist_ok=True)
    write_csv(stage3_out / "indiana_pairing_qc.csv", sources)
    summary = {
        "glaucoma_patients": len(patients),
        "with_eligible_oct": len(patients & {p for p, _ in scans}),
        "with_eligible_field": len(patients & {p for p, _ in fields}),
        "paired_patients": len(sources),
        "paired_same_day": sum(r["days"] == 0 for r in sources),
        "paired_eyes": dict(Counter(r["eye"] for r in sources)),
        "paired_median_day_gap": float(np.median([r["days"] for r in sources])) if sources else None,
        "paired_field_missing_fixation_loss": sum(r["vf_missing_fixation_loss"] for r in sources),
        "complete_pd": sum(r["has_all_PD"] for r in sources),
        "repeat_fields_within_days": {str(lim): sum(r[f"repeat_7_{lim}_days"] != "" for r in sources) for lim in (90, 180)},
        "scan_orientation": orientation,
    }
    (stage3_out / "indiana_cohort.json").write_text(json.dumps(summary, indent=2) + "\n")

    sec16_npz.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(sec16_npz, ids=np.asarray(ids), x8=x8_arr, x24=x24_arr, td=np.asarray(td_list), pd=np.asarray(pd_list))
    print(f"Prepared and verified Indiana features: {len(ids)} eyes -> {sec16_npz}")


if __name__ == "__main__":
    main()
