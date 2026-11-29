"""Dataset loaders, optic-disc QC, multi-scale OCT feature extraction, anti-leakage overlap checks, and Indiana alignment."""

from collections import defaultdict
import csv
from dataclasses import dataclass, replace
import io
from pathlib import Path
import re
from zipfile import ZipFile

import numpy as np
from scipy.ndimage import center_of_mass, find_objects, label, map_coordinates

from .paths import DATA_DIR

N_GDP_TOTAL = 1000
N_GF_EXPECTED = {"test": 489, "training": 1083}
POLAR_BANDS = ((40.0, 55.0), (55.0, 70.0), (70.0, 85.0), (85.0, 112.0))


@dataclass
class RingEye:
    """Subject eye with 40-dim ring features and overlap fingerprint."""

    key: str
    age: float
    gender: str
    race: str
    md: float
    td: np.ndarray
    fingerprint: np.ndarray
    features: np.ndarray
    status: str


@dataclass
class FullEye:
    """Subject eye with 40-dim ring features, 72-dim wide-field polar features, and 2x32x32 CNN map."""

    key: str
    age: float
    gender: str
    race: str
    md: float
    td: np.ndarray
    fingerprint: np.ndarray
    features: np.ndarray
    polar72: np.ndarray
    cnn_map: np.ndarray
    ring_valid_share: float
    fullpolar_valid_share: float
    fallback_bins: int
    status: str


def read_csv(path):
    """Read UTF-8/BOM CSV file into a list of dicts."""
    with Path(path).open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def write_csv(path, rows, bom=True):
    """Write list of dicts to CSV, optionally with UTF-8 BOM."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    enc = "utf-8-sig" if bom else "utf-8"
    with path.open("w", encoding=enc, newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def disc_center(valid):
    """Locate the central invalid optic-disc cup/hole component within a normalized 225x225 valid mask."""
    regions, _ = label(~valid)
    sizes = np.bincount(regions.ravel())
    candidates = []
    for region, bounds in enumerate(find_objects(regions), 1):
        if bounds is None or not 450 <= sizes[region] <= 6500:
            continue
        if max(axis.stop - axis.start for axis in bounds) > 125:
            continue
        cy, cx = center_of_mass(~valid, regions, region)
        distance = np.hypot(cy - 112, cx - 112)
        if distance <= 36:
            candidates.append((distance, cy, cx))
    if not candidates:
        return None
    return min(candidates)[1:]


def extract_pilot_ring_features(rnfl, rng):
    """Extract Stage-1 pilot 8-sector, 40-dim local, and shuffled-local ring features from 225x225 RNFL."""
    valid = np.isfinite(rnfl) & (rnfl > 0)
    center = disc_center(valid)
    if center is None:
        return "center_unresolved", {}
    yy, xx = np.indices(rnfl.shape)
    y, x = yy - center[0], xx - center[1]
    radius = np.hypot(x, y)
    inside = (radius >= 55) & (radius < 85)
    angle = np.mod(np.arctan2(y, x), 2 * np.pi)
    angular_subregion = np.floor(angle * 16 / (2 * np.pi)).astype(int) % 16
    region = 2 * angular_subregion + (radius >= 70)
    possible = np.bincount(region[inside], minlength=32)
    use = inside & valid
    counts = np.bincount(region[use], minlength=32)
    coverage = counts / np.maximum(possible, 1)
    qc = {
        "center_row": round(center[0], 3),
        "center_col": round(center[1], 3),
        "min_subregion_coverage": round(float(coverage.min()), 5),
    }
    if coverage.min() < 0.50:
        return "insufficient_ring_coverage", qc
    total = np.bincount(region[use], weights=rnfl[use], minlength=32)
    sector = total.reshape(8, 4).sum(axis=1) / counts.reshape(8, 4).sum(axis=1)
    residual = (total / counts).reshape(8, 4) - sector[:, None]
    shuffled = np.stack([rng.permutation(row) for row in residual])
    return (sector, np.r_[sector, residual.ravel()], np.r_[sector, shuffled.ravel()]), qc


def ring_features(image):
    """Extract normalized 24x24 overlap fingerprint, 40-dim ring features, and QC status."""
    finite = np.isfinite(image) & (image > 0)
    size = image.shape[0]
    scale = (size - 1) / 224.0
    normalized = np.linspace(0, size - 1, 225)
    yy, xx = np.meshgrid(normalized, normalized, indexing="ij")
    valid_normalized = map_coordinates(finite, [yy, xx], order=0)
    center = disc_center(valid_normalized)
    cy, cx = np.array(center if center is not None else (112, 112)) * scale
    offsets = np.linspace(-89, 89, 24) * scale
    fy, fx = np.meshgrid(cy + offsets, cx + offsets, indexing="ij")
    fingerprint = map_coordinates(image.astype(float), [fy, fx], order=1, cval=np.nan)
    fingerprint[~map_coordinates(finite, [fy, fx], order=0)] = np.nan
    fingerprint[fingerprint <= 0] = np.nan
    if center is None:
        return fingerprint, np.empty(0), "center_unresolved"

    yy, xx = np.indices(image.shape)
    dy, dx = cy - yy, xx - cx
    rr = np.hypot(dy, dx) / scale
    angle = np.arctan2(dy, dx) % (2 * np.pi)
    angular_bin = np.floor(angle * 16 / (2 * np.pi)).astype(int) % 16
    bins = 2 * angular_bin + (rr >= 70)
    ring = (rr >= 55) & (rr < 85)
    mask = ring & finite
    area = np.bincount(bins[ring], minlength=32)
    count = np.bincount(bins[mask], minlength=32)
    if min(count / np.maximum(area, 1)) < 0.50:
        return fingerprint, np.empty(0), "insufficient_ring_coverage"
    totals = np.bincount(bins[mask], weights=image[mask], minlength=32)
    sector = totals.reshape(8, 4).sum(axis=1) / count.reshape(8, 4).sum(axis=1)
    local = totals / count - np.repeat(sector, 4)
    return fingerprint, np.r_[sector, local], "passed"


def extract_full_features(image):
    """Extract 40-dim ring features, 72-dim multi-ring polar residuals, and disc-centered 2x32x32 CNN input."""
    fp, ring40, status = ring_features(image)
    if status != "passed":
        return fp, ring40, np.empty(0), np.empty(0), 0.0, 0.0, 0, status

    finite = np.isfinite(image) & (image > 0)
    size = image.shape[0]
    scale = (size - 1) / 224.0
    normalized = np.linspace(0, size - 1, 225)
    yy_n, xx_n = np.meshgrid(normalized, normalized, indexing="ij")
    valid_normalized = map_coordinates(finite, [yy_n, xx_n], order=0)
    center = disc_center(valid_normalized)
    assert center is not None
    cy, cx = np.array(center, dtype=float) * scale

    yy, xx = np.indices(image.shape)
    dy, dx = cy - yy, xx - cx
    rr = np.hypot(dy, dx) / scale
    angle = np.arctan2(dy, dx) % (2 * np.pi)
    ang16 = np.floor(angle * 16 / (2 * np.pi)).astype(int) % 16

    sector = ring40[:8]
    sup_res, inf_res = [], []
    fallback_bins = 0
    for lo, hi in POLAR_BANDS:
        band_mask = (rr >= lo) & (rr < hi) & finite
        for a in range(16):
            mask = band_mask & (ang16 == a)
            cnt = int(mask.sum())
            val = float(image[mask].mean() - sector[a // 2]) if cnt >= 5 else 0.0
            if cnt < 5:
                fallback_bins += 1
            (sup_res if a < 8 else inf_res).append(val)
    polar72 = np.concatenate([sector, np.asarray(sup_res, dtype=float), np.asarray(inf_res, dtype=float)])

    total_valid = max(1, int(finite.sum()))
    ring_share = float(((rr >= 55) & (rr < 85) & finite).sum() / total_valid)
    fullpolar_share = float(((rr >= 40) & (rr < 112) & finite).sum() / total_valid)

    offsets = np.linspace(-108.0, 108.0, 32) * scale
    gy, gx = np.meshgrid(cy + offsets, cx + offsets, indexing="ij")
    vals = map_coordinates(image.astype(np.float32), [gy, gx], order=1, mode="constant", cval=0.0)
    msk = map_coordinates(finite.astype(np.float32), [gy, gx], order=0, mode="constant", cval=0.0) > 0.5
    msk &= np.isfinite(vals) & (vals > 0)
    vals = np.where(msk, vals, 0.0).astype(np.float32)
    cnn_map = np.stack([vals, msk.astype(np.float32)], axis=0)
    return fp, ring40, polar72, cnn_map, ring_share, fullpolar_share, fallback_bins, status


def _eye_from_record(row, data, shape):
    td = np.asarray(data["tds"], dtype=float)
    image = data["rnflt"]
    if image.shape != (shape, shape) or td.shape != (52,) or not np.isfinite(td).all():
        raise ValueError(f"Unexpected release fields for {row['filename']}")
    fp, features, status = ring_features(image)
    return RingEye(
        Path(row["filename"]).stem,
        float(row["age"]),
        row["gender"].lower(),
        row["race"].lower(),
        float(data["md"]),
        td,
        fp,
        features,
        status,
    )


def _full_eye_from_record(row, data, shape):
    td = np.asarray(data["tds"], dtype=float)
    image = data["rnflt"]
    if image.shape != (shape, shape) or td.shape != (52,) or not np.isfinite(td).all():
        raise ValueError(f"Unexpected release fields for {row['filename']}")
    fp, ring40, polar72, cnn_map, r_share, p_share, fb, status = extract_full_features(image)
    return FullEye(
        Path(row["filename"]).stem,
        float(row["age"]),
        row["gender"].lower(),
        row["race"].lower(),
        float(data["md"]),
        td,
        fp,
        ring40,
        polar72,
        cnn_map,
        r_share,
        p_share,
        fb,
        status,
    )


def load_gdp(points, data_dir=DATA_DIR):
    """Load all 1,000 Harvard-GDP records (for overlap audit) and 443 glaucoma-positive eyes."""
    records = read_csv(data_dir / "data_summary.csv")
    assert len(records) == N_GDP_TOTAL
    all_records, development = [], []
    with ZipFile(data_dir / "rnflt.zip") as archive:
        for row in records:
            with np.load(io.BytesIO(archive.read(f"RNFLT/{row['filename']}.npz")), allow_pickle=False) as data:
                eye = _eye_from_record(row, data, 225)
            if not np.array_equal(eye.td, [float(row[point["td"]]) for point in points]):
                raise ValueError(f"TD order mismatch for {eye.key}")
            all_records.append(eye)
            if row["glaucoma"] == "1":
                development.append(eye)
    return all_records, development


def load_gf(split="test", data_dir=DATA_DIR):
    """Load official Harvard-GF test (489 glaucoma) or training (1,083 glaucoma) split."""
    expected = N_GF_EXPECTED[split]
    rows = [
        row
        for row in read_csv(data_dir / "harvard_gf_summary.csv")
        if row["use"] == split and row["glaucoma"] == "yes"
    ]
    if len(rows) != expected:
        raise ValueError(f"Expected {expected} official {split} records, got {len(rows)}")
    paths = [data_dir / f"HarvardGF_{split}" / row["filename"] for row in rows]
    missing = sum(not path.exists() for path in paths)
    if missing:
        raise RuntimeError(f"{missing}/{expected} official {split} records missing under {data_dir}")
    eyes = []
    for row, path in zip(rows, paths):
        with np.load(path, allow_pickle=False) as data:
            eyes.append(_eye_from_record(row, data, 200))
    return eyes


def similarly_aligned(a, b):
    """Check whether two normalized 24x24 thickness fingerprints match up to horizontal reflection."""
    for other in (b, b[:, ::-1]):
        valid = np.isfinite(a) & np.isfinite(other)
        if valid.sum() < 320:
            continue
        x, y = a[valid], other[valid]
        if abs(x - y).mean() <= 6 and np.std(x) > 0 and np.std(y) > 0 and np.corrcoef(x, y)[0, 1] >= 0.985:
            return True
    return False


def audit_overlap(reference_pool, candidate_eyes):
    """Screen candidate eyes for exact TD duplicates and near-duplicate VF/image+demographic matches."""
    signatures = {eye.td.tobytes(): eye.key for eye in reference_pool}
    by_demographics = defaultdict(list)
    for eye in reference_pool:
        by_demographics[(eye.gender, eye.race)].append(eye)
    kept, audit = [], []
    signatures_seen = {}
    for eye in candidate_eyes:
        key = eye.td.tobytes()
        status, match = "", ""
        if key in signatures:
            status, match = "exact_TD_cross_release", signatures[key]
        elif key in signatures_seen:
            status, match = "exact_TD_within_GF", signatures_seen[key]
        else:
            for cand in by_demographics[(eye.gender, eye.race)]:
                if abs(eye.age - cand.age) > 1:
                    continue
                td_close = (
                    abs(eye.md - cand.md) <= 0.5
                    and abs(eye.td - cand.td).mean() <= 1
                    and np.std(eye.td) > 0
                    and np.std(cand.td) > 0
                    and np.corrcoef(eye.td, cand.td)[0, 1] >= 0.97
                )
                if td_close or similarly_aligned(eye.fingerprint, cand.fingerprint):
                    status, match = ("possible_TD_match" if td_close else "possible_image_match"), cand.key
                    break
        if not status:
            kept.append(eye)
        audit.append(
            {
                "gf_id": eye.key,
                "overlap_status": status or "no_match_flagged",
                "linked_id": match,
                "oct_status": eye.status,
            }
        )
        signatures_seen[key] = eye.key
    return kept, audit


def matrix_from_ring_eyes(eyes):
    """Filter QC-passed RingEyes and stack feature/TD arrays."""
    good = [eye for eye in eyes if eye.status == "passed"]
    return good, np.stack([eye.features for eye in good]), np.stack([eye.td for eye in good])


def load_all_full_cohorts(points, data_dir=DATA_DIR):
    """Load 851-eye dev set (GDP + GF-test) and untouched 997-eye GF-training set with full 2D maps."""
    records = read_csv(data_dir / "data_summary.csv")
    assert len(records) == N_GDP_TOTAL
    all_gdp, gdp_pos = [], []
    with ZipFile(data_dir / "rnflt.zip") as archive:
        for row in records:
            with np.load(io.BytesIO(archive.read(f"RNFLT/{row['filename']}.npz")), allow_pickle=False) as data:
                eye = _full_eye_from_record(row, data, 225)
            if not np.array_equal(eye.td, [float(row[point["td"]]) for point in points]):
                raise ValueError(f"TD order mismatch for {eye.key}")
            all_gdp.append(eye)
            if row["glaucoma"] == "1":
                gdp_pos.append(eye)

    def _load_gf_full(split):
        expected = N_GF_EXPECTED[split]
        rows = [
            row
            for row in read_csv(data_dir / "harvard_gf_summary.csv")
            if row["use"] == split and row["glaucoma"] == "yes"
        ]
        assert len(rows) == expected
        eyes = []
        for row in rows:
            with np.load(data_dir / f"HarvardGF_{split}" / row["filename"], allow_pickle=False) as data:
                eyes.append(_full_eye_from_record(row, data, 200))
        return eyes

    gf_test = _load_gf_full("test")
    gf_train = _load_gf_full("training")

    gf_test_filtered, _ = audit_overlap(all_gdp, gf_test)
    dev = [replace(e, key="GDP:" + e.key) for e in gdp_pos] + [
        replace(e, key="GF-test:" + e.key) for e in gf_test_filtered
    ]

    earlier = [replace(e, key="GDP:" + e.key) for e in all_gdp]
    earlier.extend(replace(e, key="GF-test:" + e.key) for e in gf_test)
    untouched, audit = audit_overlap(earlier, gf_train)

    dev_eyes = [e for e in dev if e.status == "passed"]
    eval_eyes = [e for e in untouched if e.status == "passed"]
    assert len(dev_eyes) == 851 and len(eval_eyes) == 997
    return dev_eyes, eval_eyes, audit, len(gf_train), untouched


# --- Indiana University Spectralis Preprocessing (openpyxl loaded lazily) ---

def _indiana_first_sheet(filename, indiana_dir=DATA_DIR / "Indiana"):
    from openpyxl import load_workbook

    return load_workbook(indiana_dir / filename, read_only=True, data_only=True).worksheets[0]


def read_indiana_oct(indiana_dir=DATA_DIR / "Indiana"):
    """Load quality-filtered 768-point Spectralis circle scans indexed by (subject, eye)."""
    by_eye = defaultdict(list)
    for row in _indiana_first_sheet("Circumpapillary.xlsx", indiana_dir).iter_rows(min_row=2, values_only=True):
        _, day, _, n, _, subject, eye, scan, diameter = row[:9]
        quality = row[13]
        if (
            scan != "OCT Circle Scan"
            or n != 768
            or not isinstance(day, (int, float))
            or not isinstance(diameter, (int, float))
            or not 3.3 <= diameter <= 3.7
            or not isinstance(quality, (int, float))
            or quality < 20
            or eye not in ("R", "L")
        ):
            continue
        try:
            circle = np.asarray(row[29 : 29 + 768], dtype=float)
            mean = np.asarray(row[16:22], dtype=float)
        except (TypeError, ValueError):
            continue
        if np.isfinite(circle).all() and (circle > 0).all() and np.isfinite(mean).all():
            by_eye[int(subject), eye].append((day, quality, diameter, circle, mean))
    return by_eye


def normalize_circle(values, phase, reverse):
    return np.roll(values[..., ::-1] if reverse else values, phase, axis=-1)


def circle_alignment(scans, side):
    """Align Spectralis 768-pt scan ordering solely against vendor 6-sector OCT values."""
    refs = [records[0] for (_, eye), records in sorted(scans.items()) if eye == side]
    if len(refs) > 120:
        refs = [refs[i] for i in np.linspace(0, len(refs) - 1, 120, dtype=int)]
    array = np.stack([row[3] for row in refs])
    observed = np.stack([row[4] for row in refs])
    angle = np.arange(array.shape[1]) / array.shape[1] * 360
    sectors = [
        (angle < 45) | (angle >= 315),
        (45 <= angle) & (angle < 90),
        (270 <= angle) & (angle < 315),
        (135 <= angle) & (angle < 225),
        (90 <= angle) & (angle < 135),
        (225 <= angle) & (angle < 270),
    ]

    def loss(phase, reverse):
        aligned = normalize_circle(array, phase, reverse)
        means = np.column_stack([aligned[:, mask].mean(axis=1) for mask in sectors])
        return float(np.median(abs(means - observed).mean(axis=1)))

    scores = sorted((loss(phase, reverse), phase, reverse) for phase in range(0, 768, 8) for reverse in (False, True))
    _, center, reverse = scores[0]
    best = min(
        (loss(phase % 768, reverse), phase % 768, reverse)
        for phase in range(center - 7, center + 8)
    )
    opposite = next(value for value, _, parity in scores if parity != reverse)
    return {
        "median_sector_disagreement_um": best[0],
        "phase_samples": best[1],
        "reverse": best[2],
        "opposite_direction_best_disagreement_um": opposite,
        "scan_examples": len(refs),
    }


def get_indiana_fields(positions, patients, indiana_dir=DATA_DIR / "Indiana"):
    """Load reliable SITA-Standard 24-2 visual fields for eligible Indiana PWG patients."""
    from openpyxl import load_workbook

    workbook = load_workbook(indiana_dir / "Visual_Fields.xlsx", read_only=True, data_only=True)
    coordinates = {}
    for index, right_x, left_x, y in workbook["Test patterns"].iter_rows(
        min_row=2, max_row=55, max_col=4, values_only=True
    ):
        if right_x != -left_x:
            raise ValueError("Unexpected VF coordinate convention")
        coordinates[(right_x, y)] = int(index)
    if set(coordinates) - set(positions) != {(15, 3), (15, -3)}:
        raise ValueError("24-2 grids do not agree")
    sheet = iter(workbook["HFA 24-2"].values)
    header = {h: i for i, h in enumerate(next(sheet)) if h is not None}
    td_cols = [header[f"TD{coordinates[p]}"] for p in positions]
    pd_cols = [header[f"PD{coordinates[p]}"] for p in positions]
    by_eye = defaultdict(list)
    for row in sheet:
        _, date, subject, eye, _, strategy = row[:6]
        if subject not in patients or not isinstance(date, (int, float)):
            continue
        name = str(strategy).strip().upper()
        if re.search(r"FAST|24-2C|SFASTER", name) or not name.startswith(("SS-24-2", "SS 24-2", "SITA STANDARD")):
            continue
        if eye not in ("OD", "OS"):
            continue
        fixation_loss, fp = row[11], row[12]
        if not isinstance(fp, (float, int)) or not 0 <= fp <= 0.15:
            continue
        if isinstance(fixation_loss, (float, int)) and fixation_loss > 0.20:
            continue
        td = np.array([row[i] if isinstance(row[i], (float, int)) else np.nan for i in td_cols])
        pd = np.array([row[i] if isinstance(row[i], (float, int)) else np.nan for i in pd_cols])
        if np.isfinite(td).all():
            by_eye[int(subject), {"OD": "R", "OS": "L"}[eye]].append(
                (date, td, pd, not isinstance(fixation_loss, (float, int)))
            )
    return by_eye


def eligible_indiana_patients(indiana_dir=DATA_DIR / "Indiana"):
    """Return subject IDs for adult primary open-angle glaucoma/suspect (PWG) >= 18 yr."""
    return {
        int(row[1])
        for row in _indiana_first_sheet("Master_Subject_List.xlsx", indiana_dir).iter_rows(min_row=2, values_only=True)
        if row[2] == "PWG"
        and isinstance(row[1], (float, int))
        and isinstance(row[0], (float, int))
        and row[0] >= 18
    }
