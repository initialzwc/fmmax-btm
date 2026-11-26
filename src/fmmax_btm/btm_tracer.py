"""Vectorized Beam Tracing Method (BTM) engine for planar AR waveguides.

Tracks 2D polygonal cross-section beams through planar waveguides with
exact Shapely polygon clipping at grating boundaries and exact pixel-area
overlap integration at the Eyebox detector plane (zero Monte Carlo noise).
"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass, field
from typing import Callable, List, Literal, Optional, Sequence, Tuple

import numpy as np
from shapely import affinity
from shapely.geometry import Polygon, box
from shapely.ops import unary_union


@dataclass
class BeamPolygon:
    """Represents a continuous beam tube with a 2D polygonal cross-section."""

    polygon: Polygon
    k_vec: np.ndarray  # Normalized momentum vector n * dir: (kx, ky, kz)
    jones: np.ndarray  # Complex Jones amplitude [Es, Ep], shape (2,)
    z_plane: float  # Current z surface (0.0 or thickness_mm)
    opl: float = 0.0  # Optical path length in [mm]
    bounces: int = 0

    @property
    def intensity(self) -> float:
        return float(np.sum(np.abs(self.jones) ** 2))

    @property
    def total_flux(self) -> float:
        return self.intensity * self.polygon.area


# Type alias for Jones LUT callback:
# (k_xy_in: np.ndarray, order: int, mode: Literal["R", "T"]) -> np.ndarray (2x2 complex)
JonesLookupFn = Callable[[np.ndarray, int, str], np.ndarray]


@dataclass
class GratingRegion:
    """Defines a surface-relief grating region on one waveguide face."""

    name: str
    polygon: Polygon
    z_plane: float  # 0.0 (bottom) or thickness_mm (top)
    period_um: float
    grating_angle_deg: float  # Grating vector orientation in xy-plane (degrees)
    orders_r: Sequence[int] = field(default_factory=lambda: (0, -1))
    orders_t: Sequence[int] = field(default_factory=lambda: (0, -1))
    jones_fn: Optional[JonesLookupFn] = None
    is_outcoupler: bool = False

    def grating_vector_norm(self, wavelength_um: float) -> np.ndarray:
        """Returns normalized grating vector (lambda / Lambda) * [cos(phi), sin(phi)]."""
        phi = np.deg2rad(self.grating_angle_deg)
        mag = wavelength_um / self.period_um
        return np.array([mag * np.cos(phi), mag * np.sin(phi)], dtype=np.float64)


class WaveguideBTM:
    """Planar waveguide simulator using the Beam Tracing Method (BTM)."""

    def __init__(
        self,
        thickness_mm: float = 0.5,
        n_substrate: float = 1.7,
        n_ambient: float = 1.0,
        wavelength_um: float = 0.532,
        max_bounces: int = 30,
        min_flux_ratio: float = 1e-5,
    ) -> None:
        self.thickness_mm = thickness_mm
        self.n_substrate = n_substrate
        self.n_ambient = n_ambient
        self.wavelength_um = wavelength_um
        self.max_bounces = max_bounces
        self.min_flux_ratio = min_flux_ratio
        self.gratings: List[GratingRegion] = []

    def add_grating(self, grating: GratingRegion) -> None:
        self.gratings.append(grating)

    def _gratings_on_plane(self, z_plane: float, tol: float = 1e-6) -> List[GratingRegion]:
        return [g for g in self.gratings if abs(g.z_plane - z_plane) < tol]

    def _default_jones(self, order: int, mode: str) -> np.ndarray:
        if mode == "R" and order == 0:
            return np.eye(2, dtype=np.complex128) * 0.95
        if mode == "T" and order == -1:
            return np.eye(2, dtype=np.complex128) * 0.35
        return np.eye(2, dtype=np.complex128) * 0.1

    def trace(
        self,
        initial_beams: Sequence[BeamPolygon],
        eyebox_bounds: Tuple[float, float, float, float],
        eyebox_res: Tuple[int, int] = (64, 64),
        eye_relief_mm: float = 15.0,
        coherent: bool = False,
    ) -> Tuple[np.ndarray, int]:
        """Trace beams through the waveguide and integrate irradiance on the Eyebox.

        Args:
            initial_beams: Initial beams inside the waveguide (already incoupled or
                incident on an incoupler).
            eyebox_bounds: (xmin, ymin, xmax, ymax) in [mm].
            eyebox_res: (nx, ny) resolution of the Eyebox detector grid.
            eye_relief_mm: Distance from the outcoupling waveguide surface to Eyebox [mm].
            coherent: If True, accumulate complex amplitudes with OPL phase before squaring.

        Returns:
            irradiance: 2D array of shape (ny, nx) representing Eyebox irradiance.
            num_traced_segments: Total number of polygon segments processed.
        """
        xmin, ymin, xmax, ymax = eyebox_bounds
        nx, ny = eyebox_res
        dx_pix = (xmax - xmin) / nx
        dy_pix = (ymax - ymin) / ny
        pix_area = dx_pix * dy_pix

        if coherent:
            eyebox_field = np.zeros((ny, nx, 2), dtype=np.complex128)
        else:
            eyebox_irr = np.zeros((ny, nx), dtype=np.float64)

        initial_total_flux = sum(b.total_flux for b in initial_beams)
        flux_threshold = max(initial_total_flux * self.min_flux_ratio, 1e-15)

        queue: deque[BeamPolygon] = deque(initial_beams)
        num_segments = 0
        k0_rad_per_mm = 2.0 * np.pi / (self.wavelength_um * 1e-3)

        while queue:
            beam = queue.popleft()
            num_segments += 1

            if beam.bounces > self.max_bounces or beam.total_flux < flux_threshold:
                continue
            if beam.polygon.is_empty or beam.polygon.area < 1e-10:
                continue

            # Propagate from current z_plane to opposite surface if kz points there
            kx, ky, kz = beam.k_vec
            target_z = self.thickness_mm if beam.z_plane == 0.0 else 0.0
            dz = target_z - beam.z_plane

            # If beam is pointing into the waveguide towards target_z
            if dz * kz > 1e-9:
                dx = dz * (kx / kz)
                dy = dz * (ky / kz)
                prop_poly = affinity.translate(beam.polygon, xoff=dx, yoff=dy)
                step_len = np.sqrt(dx * dx + dy * dy + dz * dz)
                new_opl = beam.opl + self.n_substrate * step_len
            else:
                # Beam is already evaluated on its interaction plane
                prop_poly = beam.polygon
                target_z = beam.z_plane
                new_opl = beam.opl

            gratings_here = self._gratings_on_plane(target_z)

            # 1. Process region outside all gratings on this surface (pure Fresnel / TIR)
            if gratings_here:
                grating_union = unary_union([g.polygon for g in gratings_here])
                outside_poly = prop_poly.difference(grating_union)
            else:
                outside_poly = prop_poly

            if not outside_poly.is_empty and outside_poly.area > 1e-10:
                k_xy_sq = kx * kx + ky * ky
                # Total internal reflection inside substrate
                if k_xy_sq > self.n_ambient ** 2:
                    k_refl = np.array([kx, ky, -kz], dtype=np.float64)
                    queue.append(
                        BeamPolygon(
                            polygon=outside_poly,
                            k_vec=k_refl,
                            jones=beam.jones.copy(),
                            z_plane=target_z,
                            opl=new_opl,
                            bounces=beam.bounces + 1,
                        )
                    )

            # 2. Process intersections with each grating on this surface
            for grating in gratings_here:
                inter = prop_poly.intersection(grating.polygon)
                if inter.is_empty or inter.area < 1e-10:
                    continue

                # Handle MultiPolygon / GeometryCollection cleanly
                sub_polys = (
                    list(inter.geoms)
                    if hasattr(inter, "geoms")
                    else [inter]
                )
                sub_polys = [p for p in sub_polys if isinstance(p, Polygon) and p.area > 1e-10]
                if not sub_polys:
                    continue

                g_norm = grating.grating_vector_norm(self.wavelength_um)

                for poly_part in sub_polys:
                    # --- Reflected diffraction orders (staying inside waveguide) ---
                    for m in grating.orders_r:
                        k_xy_new = np.array([kx, ky]) + m * g_norm
                        k_xy_sq = float(np.dot(k_xy_new, k_xy_new))
                        if k_xy_sq >= self.n_substrate ** 2:
                            continue  # Evanescent in substrate

                        kz_new = -np.sign(kz) * np.sqrt(self.n_substrate ** 2 - k_xy_sq)
                        if grating.jones_fn is not None:
                            j_mat = grating.jones_fn(np.array([kx, ky]), m, "R")
                        else:
                            j_mat = self._default_jones(m, "R")

                        new_jones = j_mat @ beam.jones
                        child = BeamPolygon(
                            polygon=poly_part,
                            k_vec=np.array([k_xy_new[0], k_xy_new[1], kz_new]),
                            jones=new_jones,
                            z_plane=target_z,
                            opl=new_opl,
                            bounces=beam.bounces + 1,
                        )
                        if child.total_flux >= flux_threshold and k_xy_sq > self.n_ambient ** 2:
                            queue.append(child)

                    # --- Transmitted diffraction orders (outcoupling toward Eyebox) ---
                    if grating.is_outcoupler:
                        for m in grating.orders_t:
                            k_xy_new = np.array([kx, ky]) + m * g_norm
                            k_xy_sq = float(np.dot(k_xy_new, k_xy_new))
                            if k_xy_sq >= self.n_ambient ** 2:
                                continue  # Cannot escape into air

                            kz_air = np.sign(kz) * np.sqrt(self.n_ambient ** 2 - k_xy_sq)
                            if grating.jones_fn is not None:
                                j_mat = grating.jones_fn(np.array([kx, ky]), m, "T")
                            else:
                                j_mat = self._default_jones(m, "T")

                            out_jones = j_mat @ beam.jones
                            if np.sum(np.abs(out_jones) ** 2) * poly_part.area < flux_threshold:
                                continue

                            # Project outcoupled beam polygon to Eyebox plane
                            dx_eye = eye_relief_mm * (k_xy_new[0] / abs(kz_air))
                            dy_eye = eye_relief_mm * (k_xy_new[1] / abs(kz_air))
                            eye_poly = affinity.translate(poly_part, xoff=dx_eye, yoff=dy_eye)
                            eye_opl = new_opl + self.n_ambient * np.sqrt(
                                dx_eye * dx_eye + dy_eye * dy_eye + eye_relief_mm * eye_relief_mm
                            )

                            # Rasterize overlap with Eyebox pixel grid
                            b_xmin, b_ymin, b_xmax, b_ymax = eye_poly.bounds
                            ix0 = max(0, int(np.floor((b_xmin - xmin) / dx_pix)))
                            ix1 = min(nx, int(np.ceil((b_xmax - xmin) / dx_pix)))
                            iy0 = max(0, int(np.floor((b_ymin - ymin) / dy_pix)))
                            iy1 = min(ny, int(np.ceil((b_ymax - ymin) / dy_pix)))

                            if ix0 >= ix1 or iy0 >= iy1:
                                continue

                            phase = np.exp(1j * k0_rad_per_mm * eye_opl) if coherent else 1.0
                            irr_val = float(np.sum(np.abs(out_jones) ** 2))

                            for iy in range(iy0, iy1):
                                py0 = ymin + iy * dy_pix
                                py1 = py0 + dy_pix
                                for ix in range(ix0, ix1):
                                    px0 = xmin + ix * dx_pix
                                    px1 = px0 + dx_pix
                                    pix_box = box(px0, py0, px1, py1)
                                    overlap_area = eye_poly.intersection(pix_box).area
                                    if overlap_area > 0.0:
                                        frac = overlap_area / pix_area
                                        if coherent:
                                            eyebox_field[iy, ix] += out_jones * phase * np.sqrt(frac)
                                        else:
                                            eyebox_irr[iy, ix] += irr_val * frac

        if coherent:
            eyebox_irr = np.sum(np.abs(eyebox_field) ** 2, axis=-1)

        return eyebox_irr, num_segments
