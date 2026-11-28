"""Geometric layout synthesis for 1D full-color (RGB) AR waveguides.

Workflow:
1. Fix Eyebox size & position and sample human eye pupil locations inside the Eyebox.
2. From every pupil location, project the full FOV cone onto the glass substrate -> OC shape.
3. Across ALL configured wavelengths (e.g. RGB) and FOV angles, sweep IC forward fanout along
   k1(lambda, FOV) = k_in + K_IC(lambda) and OC backward fanout along -k2(lambda, FOV);
   their per-(lambda, FOV) intersection union defines the EPE shape.
4. If EPE overlaps IC or OC under full coverage, adjust k-space directions (phi1, phi2) via
   ``solve_k_directions`` while keeping Eyebox fixed and verifying TIR for all RGB wavelengths.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import List, Optional, Sequence, Tuple, Union

import numpy as np
from shapely import affinity
from shapely.geometry import MultiPolygon, Point, Polygon
from shapely.ops import unary_union

Polygonal = Union[Polygon, MultiPolygon]


@dataclass
class KSpaceDesign:
    """Closed 3-grating 1D k-space solution (K_IC + K_EPE + K_OC = 0 for all wavelengths)."""

    phi1_deg: float  # IC -> EPE guided direction
    phi2_deg: float  # EPE -> OC guided direction
    period_ic_um: float
    orientation_ic_deg: float
    period_epe_um: float
    orientation_epe_deg: float
    period_oc_um: float
    orientation_oc_deg: float
    k_ic: np.ndarray  # At reference wavelength
    k_epe: np.ndarray
    k_oc: np.ndarray

    def k_vectors_at(self, wavelength_um: float) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Return ``(K_IC, K_EPE, K_OC)`` normalized grating vectors at any ``wavelength_um``."""
        k_ic = (wavelength_um / self.period_ic_um) * np.array(
            [np.cos(np.deg2rad(self.orientation_ic_deg)), np.sin(np.deg2rad(self.orientation_ic_deg))],
            dtype=np.float64,
        )
        k_epe = (wavelength_um / self.period_epe_um) * np.array(
            [np.cos(np.deg2rad(self.orientation_epe_deg)), np.sin(np.deg2rad(self.orientation_epe_deg))],
            dtype=np.float64,
        )
        k_oc = (wavelength_um / self.period_oc_um) * np.array(
            [np.cos(np.deg2rad(self.orientation_oc_deg)), np.sin(np.deg2rad(self.orientation_oc_deg))],
            dtype=np.float64,
        )
        return k_ic, k_epe, k_oc


@dataclass
class SynthesizedLayout:
    """Result of full-FOV pupil-cone OC projection and multi-wavelength fanout-overlap EPE synthesis."""

    oc_polygon: Polygon
    epe_polygon: Polygon
    epe_raw_polygon: Polygon
    ic_fanout: Polygonal
    oc_back_fanout: Polygonal
    pupil_disks: List[Polygon]
    per_pupil_cones: List[Polygon]
    per_fov_oc: List[Polygon]
    per_fov_epe: List[Polygon]
    ic_overlap_area: float
    oc_overlap_area: float
    epe_coverage_ratio: float


def _fov_corner_and_edge_k_xy(
    fov_x_deg: Tuple[float, float],
    fov_y_deg: Tuple[float, float],
    n_ambient: float = 1.0,
    n_edge: int = 5,
) -> np.ndarray:
    """Sample FOV boundary + interior normalized ``(kx/k0, ky/k0)`` points."""
    xs = np.linspace(fov_x_deg[0], fov_x_deg[1], n_edge)
    ys = np.linspace(fov_y_deg[0], fov_y_deg[1], n_edge)
    pts = []
    for y in ys:
        for x in xs:
            tx = float(np.tan(np.deg2rad(x)))
            ty = float(np.tan(np.deg2rad(y)))
            norm = float(np.sqrt(1.0 + tx * tx + ty * ty))
            pts.append([n_ambient * tx / norm, n_ambient * ty / norm])
    return np.asarray(pts, dtype=np.float64)


def sweep_fanout(
    poly: Polygonal,
    direction_xy: np.ndarray,
    length_mm: float = 120.0,
) -> Polygon:
    """Sweep ``poly`` forward along 2D vector ``direction_xy`` by ``length_mm``."""
    d = np.asarray(direction_xy, dtype=np.float64)
    nrm = float(np.linalg.norm(d))
    if nrm < 1e-12:
        raise ValueError("direction_xy must be non-zero")
    u = d / nrm
    shifted = affinity.translate(poly, xoff=float(u[0] * length_mm), yoff=float(u[1] * length_mm))
    return unary_union([poly, shifted]).convex_hull


def pupil_cone_oc_shape(
    eyebox_poly: Polygonal,
    fov_x_deg: Tuple[float, float],
    fov_y_deg: Tuple[float, float],
    eye_relief_mm: float,
    pupil_diameter_mm: float = 4.0,
    n_pupil_xy: Tuple[int, int] = (5, 3),
    convex: bool = True,
    margin_mm: float = 0.0,
) -> Tuple[Polygon, List[Polygon], List[Polygon]]:
    """Define OC shape by sampling human eye pupil locations inside a fixed Eyebox and
    projecting each pupil's full FOV cone onto the glass substrate at distance ``eye_relief_mm``.

    Returns:
        ``(oc_polygon, pupil_disks, per_pupil_cones)``.
    """
    eb_minx, eb_miny, eb_maxx, eb_maxy = eyebox_poly.bounds
    eb_cx = 0.5 * (eb_minx + eb_maxx)
    eb_cy = 0.5 * (eb_miny + eb_maxy)
    eb_w = eb_maxx - eb_minx
    eb_h = eb_maxy - eb_miny

    rp = 0.5 * max(0.0, float(pupil_diameter_mm))
    hx_c = max(0.0, 0.5 * eb_w - rp)
    hy_c = max(0.0, 0.5 * eb_h - rp)

    nx_p, ny_p = max(1, int(n_pupil_xy[0])), max(1, int(n_pupil_xy[1]))
    pxs = np.linspace(eb_cx - hx_c, eb_cx + hx_c, nx_p) if hx_c > 1e-9 else np.array([eb_cx])
    pys = np.linspace(eb_cy - hy_c, eb_cy + hy_c, ny_p) if hy_c > 1e-9 else np.array([eb_cy])

    fx_min, fx_max = float(fov_x_deg[0]), float(fov_x_deg[1])
    fy_min, fy_max = float(fov_y_deg[0]), float(fov_y_deg[1])

    pupil_disks: List[Polygon] = []
    per_pupil_cones: List[Polygon] = []

    for py in pys:
        for px in pxs:
            pupil = Point(float(px), float(py)).buffer(max(rp, 1e-3), quad_segs=16)
            pupil_disks.append(pupil)

            shifted_corners = []
            for ax in (fx_min, fx_max):
                for ay in (fy_min, fy_max):
                    dx = -eye_relief_mm * float(np.tan(np.deg2rad(ax)))
                    dy = -eye_relief_mm * float(np.tan(np.deg2rad(ay)))
                    shifted_corners.append(affinity.translate(pupil, xoff=dx, yoff=dy))
            per_pupil_cones.append(unary_union(shifted_corners).convex_hull)

    merged = unary_union(per_pupil_cones)
    oc = merged.convex_hull if convex else merged
    if margin_mm != 0.0:
        oc = oc.buffer(margin_mm)
    return oc, pupil_disks, per_pupil_cones


def backtrace_oc_shape(
    eyebox_poly: Polygonal,
    fov_k_xy: np.ndarray,
    eye_relief_mm: float,
    n_ambient: float = 1.0,
    pupil_diameter_mm: float = 4.0,
    convex: bool = True,
    margin_mm: float = 0.0,
) -> Tuple[Polygon, List[Polygon]]:
    """Back-trace Eyebox via full-FOV pupil cones and return ``(oc_polygon, per_fov_oc)``."""
    kz = np.sqrt(np.maximum(n_ambient * n_ambient - np.sum(fov_k_xy**2, axis=-1), 1e-12))
    ax_deg = np.rad2deg(np.arctan(fov_k_xy[:, 0] / kz))
    ay_deg = np.rad2deg(np.arctan(fov_k_xy[:, 1] / kz))
    fov_x = (float(ax_deg.min()), float(ax_deg.max()))
    fov_y = (float(ay_deg.min()), float(ay_deg.max()))

    oc, _, _ = pupil_cone_oc_shape(
        eyebox_poly=eyebox_poly,
        fov_x_deg=fov_x,
        fov_y_deg=fov_y,
        eye_relief_mm=eye_relief_mm,
        pupil_diameter_mm=pupil_diameter_mm,
        convex=convex,
        margin_mm=margin_mm,
    )

    per_fov: List[Polygon] = []
    for k_xy, kzv in zip(fov_k_xy, kz):
        dx = -eye_relief_mm * float(k_xy[0] / kzv)
        dy = -eye_relief_mm * float(k_xy[1] / kzv)
        per_fov.append(affinity.translate(eyebox_poly, xoff=dx, yoff=dy).intersection(oc))

    return oc, per_fov


def kspace_from_directions(
    wavelength_um: float,
    period_ic_um: float,
    phi1_deg: float,
    phi2_deg: float,
    period_oc_um: Optional[float] = None,
) -> KSpaceDesign:
    """Build a closed 3-grating k-space design from guided propagation directions ``(phi1, phi2)``.

    Because ``K_i(lambda) = (lambda / Lambda_i) * u_i``, closure ``K_IC + K_EPE + K_OC == 0``
    holds simultaneously for ALL wavelengths (e.g., R, G, B).
    """
    p_oc = float(period_oc_um if period_oc_um is not None else period_ic_um)
    k1_mag = wavelength_um / period_ic_um
    k2_mag = wavelength_um / p_oc

    k_ic = k1_mag * np.array([np.cos(np.deg2rad(phi1_deg)), np.sin(np.deg2rad(phi1_deg))], dtype=np.float64)
    k2 = k2_mag * np.array([np.cos(np.deg2rad(phi2_deg)), np.sin(np.deg2rad(phi2_deg))], dtype=np.float64)
    k_epe = k2 - k_ic
    k_oc = -k2

    epe_mag = float(np.linalg.norm(k_epe))
    if epe_mag < 1e-9:
        raise ValueError("phi1_deg and phi2_deg produce a degenerate zero K_EPE vector")

    period_epe = float(wavelength_um / epe_mag)
    ori_epe = float(np.rad2deg(np.arctan2(k_epe[1], k_epe[0])))
    ori_oc = float(np.rad2deg(np.arctan2(k_oc[1], k_oc[0])))

    return KSpaceDesign(
        phi1_deg=float(phi1_deg),
        phi2_deg=float(phi2_deg),
        period_ic_um=float(period_ic_um),
        orientation_ic_deg=float(phi1_deg),
        period_epe_um=period_epe,
        orientation_epe_deg=ori_epe,
        period_oc_um=p_oc,
        orientation_oc_deg=ori_oc,
        k_ic=k_ic,
        k_epe=k_epe,
        k_oc=k_oc,
    )


def synthesize_oc_epe(
    ic_poly: Polygonal,
    eyebox_poly: Polygonal,
    fov_x_deg: Tuple[float, float],
    fov_y_deg: Tuple[float, float],
    eye_relief_mm: float,
    k_ic: Optional[np.ndarray] = None,
    k_epe: Optional[np.ndarray] = None,
    k_oc: Optional[np.ndarray] = None,
    kspace_design: Optional[KSpaceDesign] = None,
    wavelengths_um: Sequence[float] = (0.460, 0.532, 0.630),
    n_ambient: float = 1.0,
    pupil_diameter_mm: float = 4.0,
    n_pupil_xy: Tuple[int, int] = (5, 3),
    n_fov_samples: int = 5,
    sweep_len_mm: float = 120.0,
    convex_oc: bool = True,
    convex_epe: bool = True,
    margin_mm: float = 0.0,
    exclude_ic_oc: bool = False,
) -> SynthesizedLayout:
    """Synthesize full-FOV pupil-cone OC and multi-wavelength (RGB) fanout-overlap EPE.

    Pass either ``kspace_design`` (recommended for multi-wavelength RGB) or explicit
    single-wavelength ``(k_ic, k_epe, k_oc)`` arrays.
    """
    oc_poly, pupil_disks, per_pupil_cones = pupil_cone_oc_shape(
        eyebox_poly=eyebox_poly,
        fov_x_deg=fov_x_deg,
        fov_y_deg=fov_y_deg,
        eye_relief_mm=eye_relief_mm,
        pupil_diameter_mm=pupil_diameter_mm,
        n_pupil_xy=n_pupil_xy,
        convex=convex_oc,
        margin_mm=margin_mm,
    )

    fov_k_xy = _fov_corner_and_edge_k_xy(fov_x_deg, fov_y_deg, n_ambient=n_ambient, n_edge=n_fov_samples)
    kz_arr = np.sqrt(np.maximum(n_ambient * n_ambient - np.sum(fov_k_xy**2, axis=-1), 1e-12))

    if kspace_design is not None:
        k_triples = [kspace_design.k_vectors_at(float(wl)) for wl in wavelengths_um]
    elif k_ic is not None and k_epe is not None and k_oc is not None:
        k_triples = [
            (
                np.asarray(k_ic, dtype=np.float64),
                np.asarray(k_epe, dtype=np.float64),
                np.asarray(k_oc, dtype=np.float64),
            )
        ]
    else:
        raise ValueError("Provide either 'kspace_design' or explicit (k_ic, k_epe, k_oc)")

    ic_fans: List[Polygon] = []
    oc_backs: List[Polygon] = []
    per_fov_oc: List[Polygon] = []
    per_fov_epe: List[Polygon] = []

    for k_in, kzv in zip(fov_k_xy, kz_arr):
        dx = -eye_relief_mm * float(k_in[0] / kzv)
        dy = -eye_relief_mm * float(k_in[1] / kzv)
        oc_f = affinity.translate(eyebox_poly, xoff=dx, yoff=dy).intersection(oc_poly)
        if not oc_f.is_empty and oc_f.area > 1e-9:
            per_fov_oc.append(oc_f)

    for ki, ke, _ in k_triples:
        for k_in, kzv in zip(fov_k_xy, kz_arr):
            dx = -eye_relief_mm * float(k_in[0] / kzv)
            dy = -eye_relief_mm * float(k_in[1] / kzv)
            oc_f = affinity.translate(eyebox_poly, xoff=dx, yoff=dy).intersection(oc_poly)
            if oc_f.is_empty or oc_f.area <= 1e-9:
                continue

            k1 = k_in + ki
            k2 = k1 + ke
            ic_fan_f = sweep_fanout(ic_poly, k1, length_mm=sweep_len_mm)
            oc_back_f = sweep_fanout(oc_f, -k2, length_mm=sweep_len_mm)
            ic_fans.append(ic_fan_f)
            oc_backs.append(oc_back_f)

            overlap_f = ic_fan_f.intersection(oc_back_f)
            if not overlap_f.is_empty and overlap_f.area > 1e-6:
                per_fov_epe.append(overlap_f)

    if not per_fov_epe:
        raise ValueError(
            "IC forward fanout and OC backward fanout do not overlap! "
            "Adjust k-space directions (phi1, phi2) or IC/Eyebox placement."
        )

    ic_fanout_union = unary_union(ic_fans)
    oc_back_union = unary_union(oc_backs)
    epe_merged = unary_union(per_fov_epe)
    epe_raw = epe_merged.convex_hull if convex_epe else epe_merged

    ic_ov = float(epe_raw.intersection(ic_poly).area)
    oc_ov = float(epe_raw.intersection(oc_poly).area)

    epe_poly = epe_raw
    if exclude_ic_oc:
        epe_poly = epe_raw.difference(ic_poly).difference(oc_poly)
    if margin_mm != 0.0:
        epe_poly = epe_poly.buffer(margin_mm)

    coverage = float(epe_poly.intersection(epe_raw).area / max(epe_raw.area, 1e-12))

    return SynthesizedLayout(
        oc_polygon=oc_poly,
        epe_polygon=epe_poly,
        epe_raw_polygon=epe_raw,
        ic_fanout=ic_fanout_union,
        oc_back_fanout=oc_back_union,
        pupil_disks=pupil_disks,
        per_pupil_cones=per_pupil_cones,
        per_fov_oc=per_fov_oc,
        per_fov_epe=per_fov_epe,
        ic_overlap_area=ic_ov,
        oc_overlap_area=oc_ov,
        epe_coverage_ratio=coverage,
    )


def solve_k_directions(
    ic_poly: Polygonal,
    eyebox_poly: Polygonal,
    fov_x_deg: Tuple[float, float],
    fov_y_deg: Tuple[float, float],
    eye_relief_mm: float,
    wavelengths_um: Sequence[float] = (0.460, 0.532, 0.630),
    period_ic_um: float = 0.365,
    n_substrate: float = 2.0,
    n_ambient: float = 1.0,
    pupil_diameter_mm: float = 4.0,
    phi1_candidates: Tuple[float, ...] = (-30.0, -35.0, -40.0, -45.0, -50.0, -55.0, -60.0),
    phi2_candidates: Tuple[float, ...] = (30.0, 35.0, 40.0, 45.0, 50.0, 55.0, 60.0),
    min_clearance_mm: float = 0.0,
) -> Tuple[KSpaceDesign, SynthesizedLayout]:
    """Find closed k-space directions ``(phi1, phi2)`` that eliminate IC/EPE/OC overlap
    while keeping Eyebox & IC fixed and guaranteeing full-FOV TIR across ALL ``wavelengths_um`` (RGB).
    """
    wls = [float(w) for w in wavelengths_um]
    wl_ref = wls[len(wls) // 2]
    fov_k_xy = _fov_corner_and_edge_k_xy(fov_x_deg, fov_y_deg, n_ambient=n_ambient, n_edge=3)
    best: Optional[Tuple[float, KSpaceDesign, SynthesizedLayout]] = None

    ic_guard = ic_poly.buffer(min_clearance_mm) if min_clearance_mm > 0 else ic_poly

    for phi1 in phi1_candidates:
        for phi2 in phi2_candidates:
            design = kspace_from_directions(wl_ref, period_ic_um, phi1, phi2)

            # Verify full FOV stays inside TIR annulus [n_ambient, n_substrate] for EVERY RGB wavelength
            tir_ok = True
            for wl in wls:
                ki, ke, _ = design.k_vectors_at(wl)
                k1_all = np.linalg.norm(fov_k_xy + ki, axis=-1)
                k2_all = np.linalg.norm(fov_k_xy + ki + ke, axis=-1)
                if (
                    k1_all.min() <= n_ambient + 1e-3
                    or k1_all.max() >= n_substrate - 1e-3
                    or k2_all.min() <= n_ambient + 1e-3
                    or k2_all.max() >= n_substrate - 1e-3
                ):
                    tir_ok = False
                    break
            if not tir_ok:
                continue

            try:
                syn = synthesize_oc_epe(
                    ic_poly=ic_poly,
                    eyebox_poly=eyebox_poly,
                    fov_x_deg=fov_x_deg,
                    fov_y_deg=fov_y_deg,
                    eye_relief_mm=eye_relief_mm,
                    kspace_design=design,
                    wavelengths_um=wls,
                    n_ambient=n_ambient,
                    pupil_diameter_mm=pupil_diameter_mm,
                    n_fov_samples=3,
                    exclude_ic_oc=False,
                )
            except ValueError:
                continue

            oc_guard = syn.oc_polygon.buffer(min_clearance_mm) if min_clearance_mm > 0 else syn.oc_polygon
            ov_ic = float(syn.epe_raw_polygon.intersection(ic_guard).area)
            ov_oc = float(syn.epe_raw_polygon.intersection(oc_guard).area)
            if ov_ic < 1e-4 and ov_oc < 1e-4:
                score = float(syn.epe_polygon.area)
                if best is None or score < best[0]:
                    best = (score, design, syn)

    if best is None:
        raise ValueError(
            "No overlap-free RGB k-space direction found in candidate grid. "
            "Check TIR compatibility for wavelengths_um or expand phi1/phi2 range."
        )
    return best[1], best[2]
