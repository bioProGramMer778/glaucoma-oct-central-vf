"""Population-average Jansonius nerve-fiber-bundle and geometric VF-to-peripapillary mapping."""

import numpy as np


def bundle_parameters(psi):
    """Average-path trajectory coefficients (Jansonius et al. 2009 and erratum)."""
    psi = np.asarray(psi)
    parabola = 0.00083 * psi**2 + 0.020 * psi - 2.65
    superior_b = np.exp(-1.9 + 3.9 * np.tanh(-(psi - 121) / 14))
    inferior_b = -np.exp(0.7 + 1.5 * np.tanh((psi + 90) / 25))
    b = np.where(psi >= 60, superior_b, np.where(psi <= -60, inferior_b, parabola))
    c = np.where(
        psi >= 0,
        1.9 + 1.4 * np.tanh((psi - 121) / 14),
        1.0 + 0.5 * np.tanh((-psi - 90) / 25),
    )
    return b, c


def circular_gap(a, b):
    """Minimum wrapped angular distance in degrees [0, 180]."""
    return np.abs((np.asarray(a) - np.asarray(b) + 180) % 360 - 180)


def anatomical_angles(positions):
    """Map 24-2 VF coordinates onto peripapillary ring angles in degrees (temporal=0, superior=90)."""
    x, field_y = np.asarray(positions, dtype=float).T
    retina_y = -field_y
    warped_y = retina_y - 2 * (np.maximum(x, 0) / 15) ** 2
    retinal_r = np.hypot(x - 15, warped_y)
    retinal_phi = np.degrees(np.arctan2(warped_y, x - 15))
    candidates = np.linspace(-179.99, 180, 36000)
    b, c = bundle_parameters(candidates)
    path_at_point = candidates + b * (np.maximum(retinal_r[:, None] - 4, 0)) ** c
    best = np.argmin((path_at_point - retinal_phi[:, None]) ** 2, axis=1)
    incidence = candidates[best]
    incidence_b, incidence_c = bundle_parameters(incidence)

    radius = np.linspace(4, 10, 6001)
    phi = np.radians(incidence[:, None] + incidence_b[:, None] * (radius - 4) ** incidence_c[:, None])
    shifted_x = radius * np.cos(phi)
    unwarped_y = radius * np.sin(phi) + 2 * (np.maximum(shifted_x + 15, 0) / 15) ** 2 - 2
    on_ring = np.argmin(np.abs(np.hypot(shifted_x, unwarped_y) - 6), axis=1)
    rows = np.arange(len(x))
    return np.degrees(np.arctan2(unwarped_y[rows, on_ring], -shifted_x[rows, on_ring])) % 360


def straight_angles(positions):
    """Straight-line geometric projection from VF locus to optic disc center (temporal=0, superior=90)."""
    x, y = np.asarray(positions).T
    return np.degrees(np.arctan2(-y - 2, 15 - x)) % 360


def within_hemifield_permutation(positions, angles):
    """Reverse angular rank within each visual hemifield as a mismatched anatomical control."""
    y = np.asarray(positions)[:, 1]
    result = np.asarray(angles).copy()
    for side in (y > 0, y < 0):
        ids = np.flatnonzero(side)
        signed = (angles[ids] + 180) % 360 - 180
        ordered = ids[np.argsort(signed, kind="stable")]
        result[ordered] = angles[ordered[::-1]]
    return result


def selected_subregions(angles, reflection):
    """Select the 8 nearest fine peripapillary subsectors for each projected VF point."""
    image_angles = (angles if reflection == "temporal_right" else 180 - angles) % 360
    angular_centers = (np.arange(16) + 0.5) * 22.5
    nearest = np.argsort(circular_gap(image_angles[:, None], angular_centers), axis=1, kind="stable")[:, :4]
    return np.sort(np.concatenate([2 * nearest, 2 * nearest + 1], axis=1), axis=1)
