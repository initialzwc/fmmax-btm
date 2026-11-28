"""Generalized IC -> EPE -> OC Beam Tracing Method (BTM) engine with gradient tiles."""

from __future__ import annotations

from collections import deque
from typing import Dict, List, Literal, Optional, Tuple

import numpy as np
from shapely import affinity, make_valid
from shapely.errors import GEOSException
from shapely.geometry import Polygon
from shapely.ops import unary_union
from shapely.strtree import STRtree

from fmmax_btm.config.loader import Coupler, Layout
from fmmax_btm.geometry.tiling import Tile, build_tile_index, tile_coupler
from fmmax_btm.grating.cache import JonesCache
from fmmax_btm.materials import Material, resolve_material
from fmmax_btm.tracer.beams import Beam, ExitBeam, FieldSample, TraceResult
from fmmax_btm.tracer.source import launch_beams, sample_fov


def _clean_for_overlay(g):
    polys = _extract_polys(make_valid(g))
    if not polys:
        return Polygon()
    return unary_union(polys)


def _safe_intersection(a, b):
    try:
        return a.intersection(b)
    except GEOSException:
        ca, cb = _clean_for_overlay(a), _clean_for_overlay(b)
        if ca.is_empty or cb.is_empty:
            return Polygon()
        return ca.intersection(cb, grid_size=1e-6)


def _safe_difference(a, b):
    try:
        return a.difference(b)
    except GEOSException:
        ca, cb = _clean_for_overlay(a), _clean_for_overlay(b)
        if ca.is_empty:
            return Polygon()
        if cb.is_empty:
            return ca
        return ca.difference(cb, grid_size=1e-6)


def _extract_polys(geom, area_tol: float = 1e-10) -> List[Polygon]:
    if geom.is_empty:
        return []
    if isinstance(geom, Polygon):
        if geom.area <= area_tol:
            return []
        if not geom.is_valid:
            return _extract_polys(make_valid(geom), area_tol=area_tol)
        return [geom]
    if hasattr(geom, "geoms"):
        out: List[Polygon] = []
        for g in geom.geoms:
            out.extend(_extract_polys(g, area_tol=area_tol))
        return out
    return []


def _fresnel_sp_power_normalized(
    k_xy_sq: float,
    n1: float,
    n2: float,
) -> Tuple[np.ndarray, Optional[np.ndarray]]:
    """Return power-normalized diagonal 2x2 (s, p) Fresnel ``(J_r, J_t)`` from ``n1`` to ``n2``.

    If total internal reflection occurs (``k_xy_sq >= n2^2``), ``J_t`` is ``None`` and
    ``|J_r| == 1`` with exact TIR phase shifts.
    """
    kz1 = float(np.sqrt(max(n1 * n1 - k_xy_sq, 1e-15)))
    cos1 = kz1 / n1
    if k_xy_sq >= n2 * n2 - 1e-12:
        # Total internal reflection: unit magnitude with exact Goos-Hanchen phase
        kappa = float(np.sqrt(max(k_xy_sq - n2 * n2, 0.0)))
        rs = (n1 * cos1 - 1j * kappa) / (n1 * cos1 + 1j * kappa)
        rp = (n2 * n2 * cos1 - 1j * n1 * kappa) / (n2 * n2 * cos1 + 1j * n1 * kappa)
        return np.diag([rs, rp]).astype(np.complex128), None

    kz2 = float(np.sqrt(n2 * n2 - k_xy_sq))
    cos2 = kz2 / n2
    rs = (n1 * cos1 - n2 * cos2) / (n1 * cos1 + n2 * cos2)
    rp = (n2 * cos1 - n1 * cos2) / (n2 * cos1 + n1 * cos2)
    ts = (2.0 * n1 * cos1) / (n1 * cos1 + n2 * cos2)
    tp = (2.0 * n1 * cos1) / (n2 * cos1 + n1 * cos2)
    scale = float(np.sqrt(kz2 / kz1))
    j_r = np.diag([rs, rp]).astype(np.complex128)
    j_t = np.diag([scale * ts, scale * tp]).astype(np.complex128)
    return j_r, j_t


class Tracer:
    """Generalized 1D AR waveguide BTM tracer supporting IC, EPE, OC, and gradient tiles."""

    def __init__(
        self,
        layout: Layout,
        cache: Optional[JonesCache] = None,
        max_bounces: int = 40,
        min_flux_ratio: float = 1e-5,
        n_terms: int = 15,
        nx: int = 128,
        registry: Optional[Dict[str, Material]] = None,
    ) -> None:
        self.layout = layout
        self.cache = cache if cache is not None else JonesCache()
        self.max_bounces = max_bounces
        self.min_flux_ratio = min_flux_ratio
        self.n_terms = n_terms
        self.nx = nx
        self.registry = registry

        # Pre-tile all couplers and build per-face STRtree spatial indices
        self.coupler_tiles: Dict[str, List[Tile]] = {}
        self._face_entries: Dict[Literal["top", "bottom"], List[Tuple[Coupler, Tile]]] = {
            "top": [],
            "bottom": [],
        }
        for coupler in layout.couplers:
            tiles = tile_coupler(coupler, base_dir=layout.base_dir)
            self.coupler_tiles[coupler.name] = tiles
            for t in tiles:
                self._face_entries[coupler.face].append((coupler, t))

        self._face_trees: Dict[Literal["top", "bottom"], Optional[STRtree]] = {}
        for face in ("top", "bottom"):
            entries = self._face_entries[face]
            self._face_trees[face] = (
                build_tile_index([t for _, t in entries]) if entries else None
            )

    def _indices_at_wl(self, wavelength_um: float) -> Tuple[float, float]:
        n_sub = float(
            resolve_material(
                self.layout.spec.waveguide.substrate,
                base_dir=self.layout.base_dir,
                registry=self.registry,
            )
            .n(wavelength_um)
            .real
        )
        n_amb = float(
            resolve_material(
                self.layout.spec.waveguide.ambient,
                base_dir=self.layout.base_dir,
                registry=self.registry,
            )
            .n(wavelength_um)
            .real
        )
        return n_sub, n_amb

    def trace_field(
        self,
        field: FieldSample,
        wl_id: int,
        wavelength_um: float,
    ) -> Tuple[List[ExitBeam], Dict[str, float]]:
        """Trace a single ``(field, wavelength)`` through the full waveguide."""
        n_sub, n_amb = self._indices_at_wl(wavelength_um)
        thickness = self.layout.spec.waveguide.thickness
        input_power = float(self.layout.input_pupil.area)
        flux_threshold = max(input_power * self.min_flux_ratio, 1e-15)

        ics = self.layout.couplers_by_role("IC")
        if not ics:
            raise ValueError("Layout must contain at least one coupler with role='IC'")

        queue: deque[Beam] = deque()
        exits: List[ExitBeam] = []
        for ic in ics:
            guided, ic_refl = launch_beams(
                layout=self.layout,
                field=field,
                wl_id=wl_id,
                wavelength_um=wavelength_um,
                ic_coupler=ic,
                ic_tiles=self.coupler_tiles[ic.name],
                cache=self.cache,
                n_substrate=n_sub,
                n_ambient=n_amb,
                flux_threshold=flux_threshold,
                n_terms=self.n_terms,
                nx=self.nx,
                registry=self.registry,
            )
            queue.extend(guided)
            exits.extend(ic_refl)

        num_segments = 0
        absorbed_edge_flux = 0.0
        truncated_flux = 0.0

        while queue:
            beam = queue.popleft()
            num_segments += 1

            if beam.bounces >= self.max_bounces or beam.total_flux < flux_threshold:
                truncated_flux += beam.total_flux
                continue
            if beam.polygon.is_empty or beam.polygon.area < 1e-10:
                continue

            kx, ky, kz = float(beam.k[0]), float(beam.k[1]), float(beam.k[2])
            next_face: Literal["top", "bottom"] = "top" if beam.face == "bottom" else "bottom"
            dz = thickness if next_face == "top" else -thickness

            # Ensure beam is propagating toward next_face
            if dz * kz <= 1e-12:
                truncated_flux += beam.total_flux
                continue

            dx = dz * (kx / kz)
            dy = dz * (ky / kz)
            prop_poly = affinity.translate(beam.polygon, xoff=dx, yoff=dy)
            step_len = float(np.sqrt(dx * dx + dy * dy + dz * dz))
            new_opl = beam.opl + n_sub * step_len

            # Clip to finite waveguide outline if specified
            if self.layout.outline is not None:
                clipped = _safe_intersection(prop_poly, self.layout.outline)
                lost_area = max(0.0, prop_poly.area - clipped.area)
                absorbed_edge_flux += beam.power_density * lost_area
                if clipped.is_empty or clipped.area < 1e-10:
                    continue
                prop_poly = clipped

            # Query tiles on next_face via STRtree
            tree = self._face_trees[next_face]
            entries = self._face_entries[next_face]
            hit_indices = list(tree.query(prop_poly, predicate="intersects")) if tree is not None else []

            hit_polys: List[Polygon] = []
            hit_area = 0.0
            exit_side: Literal["eye", "world"] = "eye" if next_face == "top" else "world"

            # 1. Interact with every intersecting coupler tile on next_face
            for idx in hit_indices:
                coupler, tile = entries[int(idx)]
                inter = _safe_intersection(prop_poly, tile.polygon)
                sub_polys = _extract_polys(inter)
                if not sub_polys:
                    continue
                hit_polys.extend(sub_polys)
                for sp in sub_polys:
                    hit_area += sp.area

                orders_r = coupler.spec.orders.R
                orders_t = coupler.spec.orders.T
                # Include -1/0/+1 for IC re-interaction outcoupling if not already listed
                orders_all = sorted(set(orders_r) | set(orders_t))

                resp = self.cache.get_or_solve(
                    coupler=coupler,
                    wavelength_um=wavelength_um,
                    k_xy_global=np.array([kx, ky], dtype=np.float64),
                    incidence="substrate",
                    n_substrate=n_sub,
                    n_ambient=n_amb,
                    params=tile.params,
                    param_key=tile.param_key,
                    orders=orders_all,
                    n_terms=self.n_terms,
                    nx=self.nx,
                    base_dir=self.layout.base_dir,
                    registry=self.registry,
                )
                k_g = coupler.k_vector(wavelength_um)

                for poly_part in sub_polys:
                    # Reflected orders staying inside substrate
                    for m in orders_r:
                        r = resp["R"].get(m)
                        if r is None or not r.propagating:
                            continue
                        k_xy_new = np.array([kx, ky], dtype=np.float64) + m * k_g
                        k_sq = float(np.dot(k_xy_new, k_xy_new))
                        if k_sq >= n_sub * n_sub - 1e-12:
                            continue
                        kz_new = -np.sign(kz) * float(np.sqrt(n_sub * n_sub - k_sq))
                        j_new = r.J_sp @ beam.jones_sp
                        child = Beam(
                            polygon=poly_part,
                            k=np.array([k_xy_new[0], k_xy_new[1], kz_new], dtype=np.float64),
                            jones_sp=j_new,
                            pol_weight=beam.pol_weight,
                            face=next_face,
                            opl=new_opl,
                            bounces=beam.bounces + 1,
                            fov_id=beam.fov_id,
                            wl_id=beam.wl_id,
                            history=beam.history + (f"{coupler.name}:R{m:+d}",),
                            ref_point=beam.ref_point,
                            phase=beam.phase,
                        )
                        if child.total_flux >= flux_threshold:
                            queue.append(child)
                        else:
                            truncated_flux += child.total_flux

                    # Transmitted orders leaving into ambient (eye or world side)
                    for m in orders_t:
                        r = resp["T"].get(m)
                        if r is None or not r.propagating:
                            continue
                        k_xy_new = np.array([kx, ky], dtype=np.float64) + m * k_g
                        k_sq = float(np.dot(k_xy_new, k_xy_new))
                        if k_sq >= n_amb * n_amb - 1e-12:
                            continue
                        kz_air = np.sign(kz) * float(np.sqrt(n_amb * n_amb - k_sq))
                        j_out = r.J_sp @ beam.jones_sp
                        p_dens = float(beam.pol_weight * np.sum(np.abs(j_out) ** 2))
                        if p_dens * poly_part.area > 1e-18:
                            exits.append(
                                ExitBeam(
                                    polygon_at_wg=poly_part,
                                    k_out=np.array(
                                        [k_xy_new[0], k_xy_new[1], kz_air], dtype=np.float64
                                    ),
                                    jones_sp=j_out,
                                    pol_weight=beam.pol_weight,
                                    power_density=p_dens,
                                    fov_id=beam.fov_id,
                                    wl_id=beam.wl_id,
                                    side=exit_side,
                                    coupler_name=coupler.name,
                                    order=m,
                                    opl=new_opl,
                                    history=beam.history + (f"{coupler.name}:T{m:+d}",),
                                )
                            )

            # 2. Region outside all gratings on next_face (exact Fresnel / TIR)
            if not hit_polys:
                outside_polys = [prop_poly]
            elif hit_area >= prop_poly.area - 1e-9:
                outside_polys = []
            else:
                outside_geom = _safe_difference(prop_poly, unary_union(hit_polys))
                outside_polys = _extract_polys(outside_geom)
            if outside_polys:
                k_sq = kx * kx + ky * ky
                j_r_fresnel, j_t_fresnel = _fresnel_sp_power_normalized(k_sq, n_sub, n_amb)
                j_refl = j_r_fresnel @ beam.jones_sp
                k_refl = np.array([kx, ky, -kz], dtype=np.float64)

                for op in outside_polys:
                    child = Beam(
                        polygon=op,
                        k=k_refl,
                        jones_sp=j_refl,
                        pol_weight=beam.pol_weight,
                        face=next_face,
                        opl=new_opl,
                        bounces=beam.bounces + 1,
                        fov_id=beam.fov_id,
                        wl_id=beam.wl_id,
                        history=beam.history,
                        ref_point=beam.ref_point,
                        phase=beam.phase,
                    )
                    if child.total_flux >= flux_threshold:
                        queue.append(child)
                    else:
                        truncated_flux += child.total_flux

                    if j_t_fresnel is not None:
                        kz_air = np.sign(kz) * float(np.sqrt(max(n_amb * n_amb - k_sq, 0.0)))
                        j_out = j_t_fresnel @ beam.jones_sp
                        p_dens = float(beam.pol_weight * np.sum(np.abs(j_out) ** 2))
                        if p_dens * op.area > 1e-18:
                            exits.append(
                                ExitBeam(
                                    polygon_at_wg=op,
                                    k_out=np.array([kx, ky, kz_air], dtype=np.float64),
                                    jones_sp=j_out,
                                    pol_weight=beam.pol_weight,
                                    power_density=p_dens,
                                    fov_id=beam.fov_id,
                                    wl_id=beam.wl_id,
                                    side=exit_side,
                                    coupler_name="fresnel",
                                    order=0,
                                    opl=new_opl,
                                    history=beam.history + ("fresnel:T",),
                                )
                            )

        return exits, {
            "num_segments": float(num_segments),
            "absorbed_edge_flux": absorbed_edge_flux,
            "truncated_flux": truncated_flux,
        }

    def run(self) -> TraceResult:
        """Trace all configured ``(wavelength, FOV)`` combinations and return ``TraceResult``."""
        fields = sample_fov(self.layout)
        wls = list(self.layout.spec.source.wavelengths_um)
        all_exits: List[ExitBeam] = []
        tot_seg = 0
        tot_edge = 0.0
        tot_trunc = 0.0

        for wl_id, wl in enumerate(wls):
            for field in fields:
                exits, st = self.trace_field(field, wl_id, wl)
                all_exits.extend(exits)
                tot_seg += int(st["num_segments"])
                tot_edge += st["absorbed_edge_flux"]
                tot_trunc += st["truncated_flux"]

        return TraceResult(
            layout=self.layout,
            fields=fields,
            wavelengths_um=wls,
            exit_beams=all_exits,
            input_power_per_field=float(self.layout.input_pupil.area),
            stats={
                "num_segments": tot_seg,
                "cache_hits": self.cache.hits,
                "cache_misses": self.cache.misses,
                "absorbed_edge_flux": tot_edge,
                "truncated_flux": tot_trunc,
            },
        )
