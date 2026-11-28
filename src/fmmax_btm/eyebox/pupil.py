"""Eyebox pupil efficiency, uniformity metrics, and stray-light reporting."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Optional, Tuple

import numpy as np
from shapely import affinity
from shapely.geometry import Point, Polygon
from shapely.strtree import STRtree

from fmmax_btm.config.schema import EyeboxSpec
from fmmax_btm.tracer.beams import ExitBeam, TraceResult


@dataclass
class PupilEfficiencyResult:
    """Angle- and position-resolved Eyebox pupil efficiency."""

    eta: np.ndarray  # shape (n_wl, n_fov_y, n_fov_x, n_eye_y, n_eye_x)
    wavelengths_um: np.ndarray
    fov_x_deg: np.ndarray
    fov_y_deg: np.ndarray
    eye_x_mm: np.ndarray
    eye_y_mm: np.ndarray
    pupil_diameter_mm: float
    eye_relief_mm: float


def project_to_eyebox(exit_beam: ExitBeam, eye_relief_mm: float) -> Polygon:
    """Project an outcoupled waveguide beam polygon onto the parallel Eyebox plane."""
    kx, ky, kz = float(exit_beam.k_out[0]), float(exit_beam.k_out[1]), float(exit_beam.k_out[2])
    if abs(kz) < 1e-12:
        raise ValueError("Cannot project grazing exit beam (kz ~ 0) to Eyebox")
    dx = eye_relief_mm * (kx / abs(kz))
    dy = eye_relief_mm * (ky / abs(kz))
    return affinity.translate(exit_beam.polygon_at_wg, xoff=dx, yoff=dy)


def pupil_efficiency(
    result: TraceResult,
    eyebox: Optional[EyeboxSpec] = None,
    k_tol: float = 1e-2,
    pupil_quad_segs: int = 32,
) -> PupilEfficiencyResult:
    """Compute exact circular-pupil efficiency ``eta[wl, fov_y, fov_x, eye_y, eye_x]``.

    Only eye-side exit beams whose in-plane wavevector matches the input FOV direction
    within ``k_tol`` are counted as signal; mismatched beams are classified as ghosts.
    """
    eb_spec = eyebox if eyebox is not None else result.layout.spec.eyebox
    fov_spec = result.layout.spec.source.fov_deg

    n_wl = len(result.wavelengths_um)
    n_fx, n_fy = fov_spec.n
    n_ex, n_ey = eb_spec.sampling

    cx, cy = eb_spec.center
    w, h = eb_spec.size
    eye_x = np.linspace(cx - w / 2.0, cx + w / 2.0, n_ex)
    eye_y = np.linspace(cy - h / 2.0, cy + h / 2.0, n_ey)
    fov_x = np.linspace(fov_spec.x[0], fov_spec.x[1], n_fx)
    fov_y = np.linspace(fov_spec.y[0], fov_spec.y[1], n_fy)

    # Pre-build circular pupil polygons and spatial index
    from shapely import make_valid
    from shapely.errors import GEOSException
    from shapely.ops import unary_union

    def _safe_overlap_area(a, b) -> float:
        try:
            return float(a.intersection(b).area)
        except GEOSException:
            v = make_valid(a)
            polys = []
            stack = [v]
            while stack:
                g = stack.pop()
                if g.is_empty:
                    continue
                if isinstance(g, Polygon) and g.area > 1e-12:
                    polys.append(g)
                elif hasattr(g, "geoms"):
                    stack.extend(g.geoms)
            if not polys:
                return 0.0
            return float(unary_union(polys).intersection(b, grid_size=1e-6).area)

    radius = eb_spec.pupil_diameter / 2.0
    pupils: list[Polygon] = []
    pupil_coords: list[Tuple[int, int]] = []
    for iy, yv in enumerate(eye_y):
        for ix, xv in enumerate(eye_x):
            pupils.append(Point(float(xv), float(yv)).buffer(radius, quad_segs=pupil_quad_segs))
            pupil_coords.append((iy, ix))
    pupil_tree = STRtree(pupils)

    field_by_id = {f.fov_id: f for f in result.fields}
    p_in = max(float(result.input_power_per_field), 1e-15)
    eta = np.zeros((n_wl, n_fy, n_fx, n_ey, n_ex), dtype=np.float64)

    for eb in result.exit_beams:
        if eb.side != "eye":
            continue
        f = field_by_id[eb.fov_id]
        k_err = float(np.linalg.norm(eb.k_out[:2] - f.k_xy_in))
        if k_err > k_tol:
            continue  # Ghost beam (wrong output angle)

        eye_poly = project_to_eyebox(eb, eb_spec.eye_relief)
        hit_ids = pupil_tree.query(eye_poly, predicate="intersects")
        for pid in hit_ids:
            p_idx = int(pid)
            overlap_area = _safe_overlap_area(eye_poly, pupils[p_idx])
            if overlap_area > 0.0:
                iy_e, ix_e = pupil_coords[p_idx]
                eta[eb.wl_id, f.iy, f.ix, iy_e, ix_e] += (eb.power_density * overlap_area) / p_in

    return PupilEfficiencyResult(
        eta=eta,
        wavelengths_um=np.asarray(result.wavelengths_um, dtype=np.float64),
        fov_x_deg=fov_x,
        fov_y_deg=fov_y,
        eye_x_mm=eye_x,
        eye_y_mm=eye_y,
        pupil_diameter_mm=eb_spec.pupil_diameter,
        eye_relief_mm=eb_spec.eye_relief,
    )


def _uniformity_stats(arr: np.ndarray, axes: Tuple[int, ...]) -> Dict[str, np.ndarray]:
    amin = np.min(arr, axis=axes)
    amax = np.max(arr, axis=axes)
    amean = np.mean(arr, axis=axes)
    astd = np.std(arr, axis=axes)
    with np.errstate(divide="ignore", invalid="ignore"):
        min_over_max = np.where(amax > 0.0, amin / amax, 0.0)
        cv = np.where(amean > 0.0, astd / amean, 0.0)
    return {
        "min": amin,
        "max": amax,
        "mean": amean,
        "min_over_max": min_over_max,
        "cv": cv,
    }


def eyebox_uniformity(pe: PupilEfficiencyResult) -> Dict[str, np.ndarray]:
    """Compute eyebox spatial uniformity metrics per ``(wl, fov_y, fov_x)``."""
    return _uniformity_stats(pe.eta, axes=(-2, -1))


def fov_uniformity(pe: PupilEfficiencyResult) -> Dict[str, np.ndarray]:
    """Compute FOV angular uniformity metrics per ``(wl, eye_y, eye_x)``."""
    return _uniformity_stats(pe.eta, axes=(-4, -3))


def stray_report(result: TraceResult, k_tol: float = 1e-2) -> Dict[str, float]:
    """Summarize total flux budget: eye signal, eye ghost, world leakage, edge absorption, truncated."""
    field_by_id = {f.fov_id: f for f in result.fields}
    total_input = result.input_power_per_field * len(result.fields) * len(result.wavelengths_um)
    denom = max(total_input, 1e-15)

    eye_signal = 0.0
    eye_ghost = 0.0
    world_leak = 0.0

    for eb in result.exit_beams:
        flux = eb.total_flux
        if eb.side == "world":
            world_leak += flux
        else:
            f = field_by_id[eb.fov_id]
            if float(np.linalg.norm(eb.k_out[:2] - f.k_xy_in)) <= k_tol:
                eye_signal += flux
            else:
                eye_ghost += flux

    edge_abs = float(result.stats.get("absorbed_edge_flux", 0.0))
    trunc = float(result.stats.get("truncated_flux", 0.0))

    return {
        "eye_signal_ratio": eye_signal / denom,
        "eye_ghost_ratio": eye_ghost / denom,
        "world_leak_ratio": world_leak / denom,
        "edge_absorbed_ratio": edge_abs / denom,
        "truncated_ratio": trunc / denom,
        "accounted_total": (eye_signal + eye_ghost + world_leak + edge_abs + trunc) / denom,
    }
