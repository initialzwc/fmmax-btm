"""Spatial parameter fields p(x, y) for gradient 1D grating structures."""

from __future__ import annotations

import csv
from pathlib import Path
from typing import TYPE_CHECKING, Dict, Optional, Protocol, Sequence, Tuple, Union

import numpy as np
from scipy.interpolate import RegularGridInterpolator
from shapely.geometry import MultiPolygon, Point, Polygon
from shapely.prepared import prep

from fmmax_btm.config.schema import GradientFieldSpec
from fmmax_btm.io.shapes import shape_from_spec

if TYPE_CHECKING:
    from fmmax_btm.config.loader import Coupler


class ParamField(Protocol):
    """Callable evaluating a grating parameter on coordinate arrays ``(x, y)`` in mm."""

    def __call__(self, x: np.ndarray, y: np.ndarray) -> np.ndarray: ...


def constant_field(value: float) -> ParamField:
    v = float(value)

    def _eval(x: np.ndarray, y: np.ndarray) -> np.ndarray:
        xa = np.asarray(x, dtype=np.float64)
        return np.full_like(xa, v, dtype=np.float64)

    return _eval


def linear_field(
    axis_deg: float,
    from_pt: Tuple[float, float],
    to_pt: Tuple[float, float],
    clamp: bool = True,
) -> ParamField:
    """Linear ramp along unit axis ``[cos(axis_deg), sin(axis_deg)]`` from ``(s0, v0)`` to ``(s1, v1)``."""
    phi = np.deg2rad(axis_deg)
    ux, uy = float(np.cos(phi)), float(np.sin(phi))
    s0, v0 = float(from_pt[0]), float(from_pt[1])
    s1, v1 = float(to_pt[0]), float(to_pt[1])
    if abs(s1 - s0) < 1e-12:
        return constant_field(0.5 * (v0 + v1))

    def _eval(x: np.ndarray, y: np.ndarray) -> np.ndarray:
        s = np.asarray(x, dtype=np.float64) * ux + np.asarray(y, dtype=np.float64) * uy
        t = (s - s0) / (s1 - s0)
        if clamp:
            t = np.clip(t, 0.0, 1.0)
        return v0 + t * (v1 - v0)

    return _eval


def radial_field(
    center: Tuple[float, float],
    r_values: Sequence[Tuple[float, float]],
    clamp: bool = True,
) -> ParamField:
    """Piecewise-linear radial profile from ``center`` using ``[(r0, v0), (r1, v1), ...]``."""
    if len(r_values) < 2:
        raise ValueError("radial_field requires at least 2 (r, value) pairs")
    cx, cy = float(center[0]), float(center[1])
    pts = sorted((float(r), float(v)) for r, v in r_values)
    rs = np.array([p[0] for p in pts], dtype=np.float64)
    vs = np.array([p[1] for p in pts], dtype=np.float64)

    def _eval(x: np.ndarray, y: np.ndarray) -> np.ndarray:
        r = np.hypot(np.asarray(x, dtype=np.float64) - cx, np.asarray(y, dtype=np.float64) - cy)
        if clamp:
            return np.interp(r, rs, vs)
        # Linear extrapolation outside [rs[0], rs[-1]]
        out = np.interp(r, rs, vs)
        lo = r < rs[0]
        hi = r > rs[-1]
        if np.any(lo):
            slope = (vs[1] - vs[0]) / (rs[1] - rs[0])
            out = np.where(lo, vs[0] + slope * (r - rs[0]), out)
        if np.any(hi):
            slope = (vs[-1] - vs[-2]) / (rs[-1] - rs[-2])
            out = np.where(hi, vs[-1] + slope * (r - rs[-1]), out)
        return out

    return _eval


def poly2d_field(
    coeffs: Dict[Tuple[int, int], float],
    origin: Tuple[float, float] = (0.0, 0.0),
) -> ParamField:
    """2D polynomial ``sum_{i,j} c_{i,j} * (x - x0)^i * (y - y0)^j``."""
    x0, y0 = float(origin[0]), float(origin[1])
    terms = [(int(i), int(j), float(c)) for (i, j), c in coeffs.items()]

    def _eval(x: np.ndarray, y: np.ndarray) -> np.ndarray:
        dx = np.asarray(x, dtype=np.float64) - x0
        dy = np.asarray(y, dtype=np.float64) - y0
        acc = np.zeros_like(dx, dtype=np.float64)
        for i, j, c in terms:
            acc = acc + c * (dx**i) * (dy**j)
        return acc

    return _eval


def grid_field(
    path: Union[str, Path],
    method: str = "linear",
) -> ParamField:
    """Load a regular 2D grid from CSV (columns ``x, y, value``) and return an interpolator."""
    xs_list, ys_list, vs_list = [], [], []
    with Path(path).open("r", encoding="utf-8", newline="") as f:
        for row in csv.reader(f):
            if not row or len(row) < 3:
                continue
            try:
                xs_list.append(float(row[0].strip()))
                ys_list.append(float(row[1].strip()))
                vs_list.append(float(row[2].strip()))
            except ValueError:
                continue
    if not xs_list:
        raise ValueError(f"No valid (x, y, value) rows found in {path}")

    xs_u = np.unique(xs_list)
    ys_u = np.unique(ys_list)
    if xs_u.size * ys_u.size != len(xs_list):
        raise ValueError(
            f"CSV grid {path} must form a complete regular grid (got {len(xs_list)} pts "
            f"for {xs_u.size} x {ys_u.size})"
        )
    xi = {v: i for i, v in enumerate(xs_u)}
    yi = {v: i for i, v in enumerate(ys_u)}
    grid = np.empty((xs_u.size, ys_u.size), dtype=np.float64)
    for xv, yv, vv in zip(xs_list, ys_list, vs_list):
        grid[xi[xv], yi[yv]] = vv

    interp = RegularGridInterpolator(
        (xs_u, ys_u),
        grid,
        method=method,
        bounds_error=False,
        fill_value=None,
    )

    def _eval(x: np.ndarray, y: np.ndarray) -> np.ndarray:
        xa = np.asarray(x, dtype=np.float64)
        ya = np.asarray(y, dtype=np.float64)
        pts = np.stack([xa.ravel(), ya.ravel()], axis=-1)
        return interp(pts).reshape(xa.shape)

    return _eval


def zones_field(
    zones: Sequence[Tuple[Union[Polygon, MultiPolygon], float]],
    default: float = 0.0,
) -> ParamField:
    """Piecewise-constant parameter field defined by ordered ``(polygon, value)`` zones."""
    prepared = [(prep(poly), float(val)) for poly, val in zones]
    default_val = float(default)

    def _eval(x: np.ndarray, y: np.ndarray) -> np.ndarray:
        xa = np.asarray(x, dtype=np.float64)
        ya = np.asarray(y, dtype=np.float64)
        out = np.full(xa.size, default_val, dtype=np.float64)
        xf, yf = xa.ravel(), ya.ravel()
        for k in range(xf.size):
            pt = Point(float(xf[k]), float(yf[k]))
            for p_geom, val in prepared:
                if p_geom.covers(pt):
                    out[k] = val
                    break
        return out.reshape(xa.shape)

    return _eval


def field_from_spec(
    spec: GradientFieldSpec,
    default_value: float = 0.0,
    base_dir: Optional[Union[str, Path]] = None,
) -> ParamField:
    """Build a ``ParamField`` from a Pydantic ``GradientFieldSpec``."""
    if spec.type == "constant":
        return constant_field(spec.value if spec.value is not None else default_value)
    if spec.type == "linear":
        if spec.from_pt is None or spec.to_pt is None:
            raise ValueError("linear gradient requires 'from' and 'to' [s, value] pairs")
        return linear_field(spec.axis_deg, spec.from_pt, spec.to_pt, clamp=spec.clamp)
    if spec.type == "radial":
        if spec.center is None or not spec.r_values:
            raise ValueError("radial gradient requires 'center' and 'r_values'")
        return radial_field(spec.center, spec.r_values, clamp=spec.clamp)
    if spec.type == "poly2d":
        if not spec.coeffs:
            raise ValueError("poly2d gradient requires 'coeffs'")
        parsed: Dict[Tuple[int, int], float] = {}
        for k_str, val in spec.coeffs.items():
            parts = [p.strip() for p in k_str.split(",")]
            if len(parts) != 2:
                raise ValueError(f"poly2d coeff key must be 'i,j', got {k_str!r}")
            parsed[(int(parts[0]), int(parts[1]))] = float(val)
        return poly2d_field(parsed, origin=spec.origin)
    if spec.type == "grid":
        if spec.file is None:
            raise ValueError("grid gradient requires 'file'")
        p = Path(spec.file)
        if not p.is_absolute() and base_dir is not None:
            p = Path(base_dir) / p
        return grid_field(p, method=spec.method)
    if spec.type == "zones":
        if not spec.zones:
            raise ValueError("zones gradient requires non-empty 'zones'")
        z_list = [(shape_from_spec(z.shape, base_dir=base_dir), z.value) for z in spec.zones]
        return zones_field(z_list, default=spec.default if spec.default is not None else default_value)
    raise ValueError(f"Unsupported gradient field type: {spec.type!r}")


def build_param_fields(
    coupler: Coupler,
    base_dir: Optional[Union[str, Path]] = None,
) -> Dict[str, ParamField]:
    """Build parameter fields for all gradient parameters configured on ``coupler``."""
    fields: Dict[str, ParamField] = {}
    profile = coupler.spec.profile
    for param_name, gspec in coupler.spec.gradient.items():
        default_val = float(getattr(profile, param_name, 0.0) or 0.0)
        fields[param_name] = field_from_spec(gspec, default_value=default_val, base_dir=base_dir)
    return fields


def sample_fields(
    fields: Dict[str, ParamField],
    polygon: Union[Polygon, MultiPolygon],
    res_mm: float = 0.25,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, Dict[str, np.ndarray]]:
    """Sample parameter fields on a regular grid covering ``polygon``."""
    xmin, ymin, xmax, ymax = polygon.bounds
    nx = max(2, int(np.ceil((xmax - xmin) / res_mm)) + 1)
    ny = max(2, int(np.ceil((ymax - ymin) / res_mm)) + 1)
    xs = np.linspace(xmin, xmax, nx)
    ys = np.linspace(ymin, ymax, ny)
    xx, yy = np.meshgrid(xs, ys, indexing="xy")

    p_poly = prep(polygon)
    mask = np.zeros_like(xx, dtype=bool)
    for iy in range(ny):
        for ix in range(nx):
            mask[iy, ix] = p_poly.covers(Point(float(xx[iy, ix]), float(yy[iy, ix])))

    values: Dict[str, np.ndarray] = {}
    for name, fn in fields.items():
        arr = fn(xx, yy)
        values[name] = np.where(mask, arr, np.nan)
    return xx, yy, mask, values
