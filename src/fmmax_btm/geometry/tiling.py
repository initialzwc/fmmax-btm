"""Discretize gradient grating regions into piecewise-constant Tiles with STRtree indexing."""

from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass
from typing import TYPE_CHECKING, Dict, List, Optional, Sequence, Tuple

import numpy as np
from shapely.geometry import MultiPolygon, Polygon, box
from shapely.ops import unary_union
from shapely.strtree import STRtree

from fmmax_btm.config.schema import TilingSpec
from fmmax_btm.geometry.gradient import ParamField, build_param_fields
from fmmax_btm.grating.cache import make_param_key

if TYPE_CHECKING:
    from fmmax_btm.config.loader import Coupler


@dataclass(frozen=True)
class Tile:
    """Piecewise-constant sub-region of a gradient grating coupler."""

    polygon: Polygon
    params: Dict[str, float]
    param_key: str


def _quantize(val: float, step: Optional[float]) -> float:
    if step is None or step <= 0.0:
        return round(float(val), 8)
    return round(round(float(val) / step) * step, 8)


def _extract_polygons(geom, area_tol: float = 1e-10) -> List[Polygon]:
    if geom.is_empty:
        return []
    if isinstance(geom, Polygon):
        return [geom] if geom.area > area_tol else []
    if hasattr(geom, "geoms"):
        out: List[Polygon] = []
        for g in geom.geoms:
            out.extend(_extract_polygons(g, area_tol=area_tol))
        return out
    return []


def _tile_single_linear(
    coupler: Coupler,
    param_name: str,
    grad_spec,
    tspec: TilingSpec,
) -> List[Tile]:
    """Exact straight-strip tiling perpendicular to ``grad_spec.axis_deg`` (zero staircase)."""
    phi = np.deg2rad(float(grad_spec.axis_deg))
    ux, uy = float(np.cos(phi)), float(np.sin(phi))
    vx, vy = -uy, ux

    s0, v0 = float(grad_spec.from_pt[0]), float(grad_spec.from_pt[1])
    s1, v1 = float(grad_spec.to_pt[0]), float(grad_spec.to_pt[1])
    clamp = bool(grad_spec.clamp)
    step_q = tspec.quantize.get(param_name)

    minx, miny, maxx, maxy = coupler.polygon.bounds
    corners = np.array(
        [[minx, miny], [maxx, miny], [maxx, maxy], [minx, maxy]], dtype=np.float64
    )
    s_vals = corners[:, 0] * ux + corners[:, 1] * uy
    t_vals = corners[:, 0] * vx + corners[:, 1] * vy
    s_min, s_max = float(s_vals.min()) - 1e-6, float(s_vals.max()) + 1e-6
    t_min, t_max = float(t_vals.min()) - 5.0, float(t_vals.max()) + 5.0

    def _eval_s(s: float) -> float:
        if abs(s1 - s0) < 1e-12:
            return 0.5 * (v0 + v1)
        frac = (s - s0) / (s1 - s0)
        if clamp:
            frac = min(1.0, max(0.0, frac))
        return v0 + frac * (v1 - v0)

    breaks = [s_min, s_max]
    if abs(s1 - s0) >= 1e-12 and abs(v1 - v0) >= 1e-12:
        if step_q is not None and step_q > 0.0:
            v_lo = min(_eval_s(s_min), _eval_s(s_max))
            v_hi = max(_eval_s(s_min), _eval_s(s_max))
            k_min = int(np.floor(v_lo / step_q - 0.5))
            k_max = int(np.ceil(v_hi / step_q + 0.5))
            for k in range(k_min, k_max + 1):
                v_mid = (k + 0.5) * step_q
                frac = (v_mid - v0) / (v1 - v0)
                if clamp and (frac <= 0.0 or frac >= 1.0):
                    continue
                s_cut = s0 + frac * (s1 - s0)
                if s_min + 1e-7 < s_cut < s_max - 1e-7:
                    breaks.append(float(s_cut))
        else:
            cell = max(float(tspec.cell_mm), 1e-3)
            n_steps = max(1, int(np.ceil((s_max - s_min) / cell)))
            for s_cut in np.linspace(s_min, s_max, n_steps + 1)[1:-1]:
                breaks.append(float(s_cut))

    breaks = sorted(set(round(b, 8) for b in breaks))

    grouped_polys: Dict[str, List[Polygon]] = defaultdict(list)
    grouped_params: Dict[str, Dict[str, float]] = {}

    for sa, sb in zip(breaks[:-1], breaks[1:]):
        if sb - sa < 1e-7:
            continue
        strip = Polygon(
            [
                (sa * ux + t_min * vx, sa * uy + t_min * vy),
                (sb * ux + t_min * vx, sb * uy + t_min * vy),
                (sb * ux + t_max * vx, sb * uy + t_max * vy),
                (sa * ux + t_max * vx, sa * uy + t_max * vy),
            ]
        )
        inter = coupler.polygon.intersection(strip)
        subs = _extract_polygons(inter)
        if not subs:
            continue
        val = _quantize(_eval_s(0.5 * (sa + sb)), step_q)
        params = {param_name: val}
        pkey = make_param_key(params)
        grouped_polys[pkey].extend(subs)
        grouped_params[pkey] = params

    tiles: List[Tile] = []
    for pkey, polys in grouped_polys.items():
        merged = unary_union(polys)
        for p in _extract_polygons(merged):
            tiles.append(Tile(polygon=p, params=grouped_params[pkey], param_key=pkey))
    return tiles


def tile_coupler(
    coupler: Coupler,
    fields: Optional[Dict[str, ParamField]] = None,
    spec: Optional[TilingSpec] = None,
    base_dir=None,
) -> List[Tile]:
    """Partition ``coupler.polygon`` into piecewise-constant ``Tile`` polygons.

    Steps:
    1. If the coupler has no gradient fields, returns one tile per connected polygon with ``params={}``.
    2. For a single linear gradient, slices exact straight strips perpendicular to ``axis_deg``.
    3. Otherwise covers ``coupler.polygon`` with a regular grid of size ``cell_mm``, evaluates and
       quantizes fields, and merges cells sharing the same quantized parameter key via ``unary_union``.
    """
    tspec = spec if spec is not None else (coupler.spec.tiling or TilingSpec())

    # Exact straight-strip fast path for a single linear gradient (eliminates staircase fragmentation)
    if fields is None and len(coupler.spec.gradient) == 1:
        (pname, gspec), = coupler.spec.gradient.items()
        if getattr(gspec, "type", None) == "linear":
            tiles = _tile_single_linear(coupler, pname, gspec, tspec)
            if len(tiles) > tspec.max_tiles:
                raise ValueError(
                    f"Coupler {coupler.name!r} generated {len(tiles)} tiles, exceeding max_tiles={tspec.max_tiles}. "
                    "Increase tiling.cell_mm or coarsen tiling.quantize."
                )
            return tiles

    pfields = fields if fields is not None else build_param_fields(coupler, base_dir=base_dir)
    if not pfields:
        return [
            Tile(polygon=p, params={}, param_key="default")
            for p in _extract_polygons(coupler.polygon)
        ]

    cell = float(tspec.cell_mm)
    xmin, ymin, xmax, ymax = coupler.polygon.bounds
    nx = max(1, int(np.ceil((xmax - xmin) / cell)))
    ny = max(1, int(np.ceil((ymax - ymin) / cell)))

    grouped_polys: Dict[str, List[Polygon]] = defaultdict(list)
    grouped_params: Dict[str, Dict[str, float]] = {}

    for iy in range(ny):
        y0 = ymin + iy * cell
        y1 = min(ymax, y0 + cell)
        for ix in range(nx):
            x0 = xmin + ix * cell
            x1 = min(xmax, x0 + cell)
            inter = coupler.polygon.intersection(box(x0, y0, x1, y1))
            for sub in _extract_polygons(inter):
                pt = sub.representative_point()
                px = np.array([pt.x], dtype=np.float64)
                py = np.array([pt.y], dtype=np.float64)
                params = {
                    name: _quantize(float(fn(px, py)[0]), tspec.quantize.get(name))
                    for name, fn in pfields.items()
                }
                pkey = make_param_key(params)
                grouped_polys[pkey].append(sub)
                grouped_params[pkey] = params

    tiles: List[Tile] = []
    for pkey, polys in grouped_polys.items():
        merged = unary_union(polys)
        for p in _extract_polygons(merged):
            tiles.append(Tile(polygon=p, params=grouped_params[pkey], param_key=pkey))

    if len(tiles) > tspec.max_tiles:
        raise ValueError(
            f"Coupler {coupler.name!r} generated {len(tiles)} tiles, exceeding max_tiles={tspec.max_tiles}. "
            "Increase tiling.cell_mm or coarsen tiling.quantize."
        )
    return tiles


def build_tile_index(tiles: Sequence[Tile]) -> STRtree:
    """Build a Shapely ``STRtree`` spatial index over ``tiles`` for fast beam intersection."""
    return STRtree([t.polygon for t in tiles])
