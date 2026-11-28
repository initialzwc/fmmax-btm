"""Coordinate frame conversions, grating vectors, and polarization bases."""

from __future__ import annotations

from typing import Iterable, Tuple

import numpy as np


def rot2d(phi_deg: float) -> np.ndarray:
    """Return the 2x2 counter-clockwise rotation matrix for angle ``phi_deg``."""
    phi = np.deg2rad(phi_deg)
    c, s = float(np.cos(phi)), float(np.sin(phi))
    return np.array([[c, -s], [s, c]], dtype=np.float64)


def grating_vector(
    period_um: float,
    orientation_deg: float,
    wavelength_um: float,
) -> np.ndarray:
    """Return normalized 1D grating vector ``K = (lambda / Lambda) * [cos(phi), sin(phi)]``.

    ``orientation_deg`` is the angle of the grating wavevector K (perpendicular to grooves)
    measured counter-clockwise from the global +x axis.
    """
    if period_um <= 0.0:
        raise ValueError(f"period_um must be positive, got {period_um}")
    if wavelength_um <= 0.0:
        raise ValueError(f"wavelength_um must be positive, got {wavelength_um}")
    phi = np.deg2rad(orientation_deg)
    mag = wavelength_um / period_um
    return np.array([mag * np.cos(phi), mag * np.sin(phi)], dtype=np.float64)


def to_grating_frame(k_xy_global: np.ndarray, orientation_deg: float) -> np.ndarray:
    """Transform in-plane wavevector(s) from global xy to grating local xy (K along +x').

    Supports shape ``(2,)`` or ``(..., 2)``.
    """
    k = np.asarray(k_xy_global, dtype=np.float64)
    r_inv = rot2d(-orientation_deg)
    return k @ r_inv.T


def to_global_frame(k_xy_local: np.ndarray, orientation_deg: float) -> np.ndarray:
    """Transform in-plane wavevector(s) from grating local xy back to global xy.

    Supports shape ``(2,)`` or ``(..., 2)``.
    """
    k = np.asarray(k_xy_local, dtype=np.float64)
    r = rot2d(orientation_deg)
    return k @ r.T


def sp_basis(
    k_vec: np.ndarray,
    normal: Tuple[float, float, float] = (0.0, 0.0, 1.0),
) -> Tuple[np.ndarray, np.ndarray]:
    """Return orthonormal ``(e_s, e_p)`` polarization basis vectors for wavevector ``k_vec``.

    - ``e_s`` is perpendicular to the plane of incidence spanned by ``k_vec`` and ``normal``.
    - ``e_p = k_hat x e_s`` lies in the plane of incidence and is perpendicular to ``k_vec``.
    - At normal incidence (``k_hat || normal``), falls back to ``e_s = [0, 1, 0]``,
      ``e_p = k_hat x e_s``.
    """
    k = np.asarray(k_vec, dtype=np.float64)
    k_norm = float(np.linalg.norm(k))
    if k_norm == 0.0:
        raise ValueError("k_vec must be non-zero")
    k_hat = k / k_norm

    n_hat = np.asarray(normal, dtype=np.float64)
    n_hat = n_hat / float(np.linalg.norm(n_hat))

    s = np.cross(n_hat, k_hat)
    s_norm = float(np.linalg.norm(s))
    if s_norm < 1e-12:
        # Normal incidence: match the kx -> 0+ limit of n_hat x k_hat -> [0, 1, 0]
        e_s = np.array([0.0, 1.0, 0.0], dtype=np.float64)
        if abs(float(np.dot(k_hat, e_s))) > 0.9:
            e_s = np.array([1.0, 0.0, 0.0], dtype=np.float64)
        e_s = e_s - float(np.dot(e_s, k_hat)) * k_hat
        e_s = e_s / float(np.linalg.norm(e_s))
    else:
        e_s = s / s_norm

    e_p = np.cross(k_hat, e_s)
    e_p = e_p / float(np.linalg.norm(e_p))
    return e_s, e_p


def check_k_closure(
    couplers: Iterable[Tuple[float, float, int]],
    wavelength_um: float,
) -> np.ndarray:
    """Compute vector sum ``sum_i m_i * K_i`` for a sequence of ``(period_um, orientation_deg, order)``.

    A closed waveguide k-diagram (no net angular shift between input and output) has
    residual close to ``[0.0, 0.0]``.
    """
    total = np.zeros(2, dtype=np.float64)
    for period_um, orientation_deg, order in couplers:
        total += order * grating_vector(period_um, orientation_deg, wavelength_um)
    return total
