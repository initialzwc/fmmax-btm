"""FOV sampling, polarization decomposition, and IC beam launching."""

from __future__ import annotations

from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
from shapely.geometry import Polygon

from fmmax_btm.config.loader import Coupler, Layout
from fmmax_btm.geometry.tiling import Tile
from fmmax_btm.grating.cache import JonesCache
from fmmax_btm.materials import Material
from fmmax_btm.tracer.beams import Beam, ExitBeam, FieldSample


def sample_fov(layout: Layout) -> List[FieldSample]:
    """Generate the grid of ``FieldSample`` directions configured in ``layout.spec.source``."""
    fov = layout.spec.source.fov_deg
    n_amb = layout.n_ambient
    xs = np.linspace(fov.x[0], fov.x[1], fov.n[0])
    ys = np.linspace(fov.y[0], fov.y[1], fov.n[1])

    samples: List[FieldSample] = []
    fid = 0
    for iy, ty_deg in enumerate(ys):
        for ix, tx_deg in enumerate(xs):
            tx = float(np.tan(np.deg2rad(tx_deg)))
            ty = float(np.tan(np.deg2rad(ty_deg)))
            norm = float(np.sqrt(1.0 + tx * tx + ty * ty))
            kx = n_amb * tx / norm
            ky = n_amb * ty / norm
            kz = n_amb / norm
            samples.append(
                FieldSample(
                    fov_id=fid,
                    ix=ix,
                    iy=iy,
                    theta_x_deg=float(tx_deg),
                    theta_y_deg=float(ty_deg),
                    k_xy_in=np.array([kx, ky], dtype=np.float64),
                    kz_in=kz,
                )
            )
            fid += 1
    return samples


def initial_polarizations(polarization: str) -> List[Tuple[np.ndarray, float]]:
    """Return list of ``(jones_sp, weight)`` pairs for the configured source polarization."""
    p = polarization.lower()
    if p in ("s", "te"):
        return [(np.array([1.0 + 0.0j, 0.0 + 0.0j], dtype=np.complex128), 1.0)]
    if p in ("p", "tm"):
        return [(np.array([0.0 + 0.0j, 1.0 + 0.0j], dtype=np.complex128), 1.0)]
    if p == "unpolarized":
        return [
            (np.array([1.0 + 0.0j, 0.0 + 0.0j], dtype=np.complex128), 0.5),
            (np.array([0.0 + 0.0j, 1.0 + 0.0j], dtype=np.complex128), 0.5),
        ]
    raise ValueError(f"Unsupported polarization: {polarization!r}")


def _extract_polys(geom, area_tol: float = 1e-10) -> List[Polygon]:
    if geom.is_empty:
        return []
    if isinstance(geom, Polygon):
        return [geom] if geom.area > area_tol else []
    if hasattr(geom, "geoms"):
        out: List[Polygon] = []
        for g in geom.geoms:
            out.extend(_extract_polys(g, area_tol=area_tol))
        return out
    return []


def launch_beams(
    layout: Layout,
    field: FieldSample,
    wl_id: int,
    wavelength_um: float,
    ic_coupler: Coupler,
    ic_tiles: Sequence[Tile],
    cache: JonesCache,
    n_substrate: float,
    n_ambient: float,
    flux_threshold: float,
    n_terms: int = 15,
    nx: int = 128,
    registry: Optional[Dict[str, Material]] = None,
) -> Tuple[List[Beam], List[ExitBeam]]:
    """Couple an incident ambient plane wave through the IC into guided waveguide ``Beam``s.

    The incident wave arrives from ambient onto ``ic_coupler.face``:
    - Transmitted orders (``ic_coupler.spec.orders.T``) enter the waveguide substrate.
    - Reflected orders (``ic_coupler.spec.orders.R``) bounce back into ambient (recorded as leakage).
    """
    pols = initial_polarizations(layout.spec.source.polarization)
    # Propagation direction into substrate: +z if IC is on bottom face, -z if IC is on top face
    dir_into_sub = +1.0 if ic_coupler.face == "bottom" else -1.0
    refl_side = "world" if ic_coupler.face == "bottom" else "eye"
    orders_all = sorted(set(ic_coupler.spec.orders.R) | set(ic_coupler.spec.orders.T))

    guided: List[Beam] = []
    reflected_exits: List[ExitBeam] = []

    for tile in ic_tiles:
        inter = layout.input_pupil.intersection(tile.polygon)
        sub_polys = _extract_polys(inter)
        if not sub_polys:
            continue

        resp = cache.get_or_solve(
            coupler=ic_coupler,
            wavelength_um=wavelength_um,
            k_xy_global=field.k_xy_in,
            incidence="ambient",
            n_substrate=n_substrate,
            n_ambient=n_ambient,
            params=tile.params,
            param_key=tile.param_key,
            orders=orders_all,
            n_terms=n_terms,
            nx=nx,
            base_dir=layout.base_dir,
            registry=registry,
        )

        k_g = ic_coupler.k_vector(wavelength_um)

        for poly in sub_polys:
            c = poly.centroid
            ref_pt = np.array([c.x, c.y], dtype=np.float64)

            for j_init, pol_w in pols:
                # Transmitted orders -> guided inside substrate
                for m in ic_coupler.spec.orders.T:
                    r = resp["T"].get(m)
                    if r is None or not r.propagating:
                        continue
                    k_xy_new = field.k_xy_in + m * k_g
                    k_sq = float(np.dot(k_xy_new, k_xy_new))
                    if k_sq >= n_substrate * n_substrate - 1e-12:
                        continue
                    kz_new = dir_into_sub * float(np.sqrt(n_substrate * n_substrate - k_sq))
                    j_out = r.J_sp @ j_init
                    beam = Beam(
                        polygon=poly,
                        k=np.array([k_xy_new[0], k_xy_new[1], kz_new], dtype=np.float64),
                        jones_sp=j_out,
                        pol_weight=pol_w,
                        face=ic_coupler.face,
                        opl=0.0,
                        bounces=0,
                        fov_id=field.fov_id,
                        wl_id=wl_id,
                        history=(f"{ic_coupler.name}:T{m:+d}",),
                        ref_point=ref_pt,
                        phase=0.0,
                    )
                    if beam.total_flux >= flux_threshold:
                        guided.append(beam)

                # Reflected orders -> back to ambient
                for m in ic_coupler.spec.orders.R:
                    r = resp["R"].get(m)
                    if r is None or not r.propagating:
                        continue
                    k_xy_new = field.k_xy_in + m * k_g
                    k_sq = float(np.dot(k_xy_new, k_xy_new))
                    if k_sq >= n_ambient * n_ambient - 1e-12:
                        continue
                    kz_air = -dir_into_sub * float(np.sqrt(n_ambient * n_ambient - k_sq))
                    j_out = r.J_sp @ j_init
                    p_dens = float(pol_w * np.sum(np.abs(j_out) ** 2))
                    if p_dens * poly.area >= flux_threshold:
                        reflected_exits.append(
                            ExitBeam(
                                polygon_at_wg=poly,
                                k_out=np.array([k_xy_new[0], k_xy_new[1], kz_air], dtype=np.float64),
                                jones_sp=j_out,
                                pol_weight=pol_w,
                                power_density=p_dens,
                                fov_id=field.fov_id,
                                wl_id=wl_id,
                                side=refl_side,
                                coupler_name=ic_coupler.name,
                                order=m,
                                opl=0.0,
                                history=(f"{ic_coupler.name}:R{m:+d}",),
                            )
                        )

    return guided, reflected_exits
