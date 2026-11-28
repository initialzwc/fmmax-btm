"""Polygon readers for IC, EPE, OC, and waveguide outlines.

Supports inline vertices, circles, rectangles, WKT, GeoJSON, CSV, DXF (via ``ezdxf``),
and GDSII/OASIS (via optional ``gdstk``).
"""

from __future__ import annotations

import csv
import json
from pathlib import Path
from typing import TYPE_CHECKING, Any, Optional, Sequence, Tuple, Union

import numpy as np
from shapely import make_valid, wkt as shapely_wkt
from shapely.geometry import MultiPolygon, Point, Polygon, box, shape as geojson_shape
from shapely.geometry.base import BaseGeometry
from shapely.ops import orient, unary_union

if TYPE_CHECKING:
    from fmmax_btm.config.schema import ShapeSpec

Polygonal = Union[Polygon, MultiPolygon]


def clean_polygon(geom: BaseGeometry, tol: float = 1e-9) -> Polygonal:
    """Repair invalid geometries, extract polygonal parts, and normalize orientation."""
    if geom is None or geom.is_empty:
        raise ValueError("Geometry is empty")

    fixed = geom if geom.is_valid else make_valid(geom)
    polys: list[Polygon] = []

    def _collect(g: BaseGeometry) -> None:
        if isinstance(g, Polygon):
            if g.area > tol:
                polys.append(orient(g, sign=1.0))
        elif hasattr(g, "geoms"):
            for sub in g.geoms:
                _collect(sub)

    _collect(fixed)
    if not polys:
        raise ValueError("Geometry contains no non-degenerate polygons")

    merged = unary_union(polys)
    if isinstance(merged, Polygon):
        return orient(merged, sign=1.0)
    if isinstance(merged, MultiPolygon):
        return MultiPolygon([orient(p, sign=1.0) for p in merged.geoms if p.area > tol])
    raise ValueError(f"Expected Polygon or MultiPolygon after cleaning, got {type(merged).__name__}")


def read_polygon_inline(vertices: Sequence[Sequence[float]]) -> Polygon:
    """Create a cleaned Shapely Polygon from a list of ``[x, y]`` vertices."""
    if len(vertices) < 3:
        raise ValueError(f"Polygon requires at least 3 vertices, got {len(vertices)}")
    poly = clean_polygon(Polygon(vertices))
    if isinstance(poly, MultiPolygon):
        # Return unioned multipolygon only if self-intersecting split occurred; otherwise single
        return poly  # type: ignore[return-value]
    return poly


def read_circle(
    center: Tuple[float, float],
    radius: float,
    n_seg: int = 128,
) -> Polygon:
    """Create a polygonal approximation of a circle."""
    if radius <= 0.0:
        raise ValueError(f"Circle radius must be positive, got {radius}")
    quad_segs = max(4, int(np.ceil(n_seg / 4)))
    return clean_polygon(Point(center[0], center[1]).buffer(radius, quad_segs=quad_segs))  # type: ignore[return-value]


def read_rect(
    bounds: Optional[Tuple[float, float, float, float]] = None,
    center: Optional[Tuple[float, float]] = None,
    size: Optional[Tuple[float, float]] = None,
) -> Polygon:
    """Create an axis-aligned rectangle from ``(xmin, ymin, xmax, ymax)`` or ``center + size``."""
    if bounds is not None:
        xmin, ymin, xmax, ymax = bounds
        if xmax <= xmin or ymax <= ymin:
            raise ValueError(f"Invalid rect bounds: {bounds}")
        return clean_polygon(box(xmin, ymin, xmax, ymax))  # type: ignore[return-value]
    if center is not None and size is not None:
        cx, cy = center
        w, h = size
        if w <= 0.0 or h <= 0.0:
            raise ValueError(f"Rect size must be positive, got {size}")
        return clean_polygon(box(cx - w / 2.0, cy - h / 2.0, cx + w / 2.0, cy + h / 2.0))  # type: ignore[return-value]
    raise ValueError("read_rect requires either bounds or both center and size")


def read_wkt(text: str) -> Polygonal:
    """Parse a WKT string into a cleaned Polygon / MultiPolygon."""
    return clean_polygon(shapely_wkt.loads(text))


def read_geojson(
    path: Union[str, Path],
    feature: Optional[str] = None,
) -> Polygonal:
    """Read polygon(s) from a GeoJSON file.

    If ``feature`` is given, selects features whose ``id`` or ``properties['name']`` matches.
    """
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    gtype = data.get("type")

    if gtype == "FeatureCollection":
        geoms = []
        for feat in data.get("features", []):
            if feature is not None:
                props = feat.get("properties") or {}
                if feat.get("id") != feature and props.get("name") != feature:
                    continue
            if feat.get("geometry") is not None:
                geoms.append(geojson_shape(feat["geometry"]))
        if not geoms:
            raise ValueError(f"No matching features found in {path} (feature={feature!r})")
        return clean_polygon(unary_union(geoms))

    if gtype == "Feature":
        return clean_polygon(geojson_shape(data["geometry"]))

    return clean_polygon(geojson_shape(data))


def read_csv_vertices(path: Union[str, Path]) -> Polygonal:
    """Read 2D polygon vertices from a CSV file (columns ``x, y`` with optional header)."""
    pts: list[Tuple[float, float]] = []
    with Path(path).open("r", encoding="utf-8", newline="") as f:
        reader = csv.reader(f)
        for row in reader:
            if not row or len(row) < 2:
                continue
            try:
                x, y = float(row[0].strip()), float(row[1].strip())
            except ValueError:
                continue  # skip header row
            pts.append((x, y))
    if len(pts) < 3:
        raise ValueError(f"CSV file {path} contains fewer than 3 valid (x, y) points")
    return clean_polygon(Polygon(pts))


def read_dxf(
    path: Union[str, Path],
    layer: Optional[str] = None,
    unit_scale: float = 1.0,
    chord_tol: float = 0.01,
) -> Polygonal:
    """Read closed 2D shapes from a DXF file using ``ezdxf``.

    Supports ``LWPOLYLINE``, ``POLYLINE``, ``CIRCLE``, and ``HATCH`` entities.
    """
    try:
        import ezdxf
        from ezdxf import path as dxf_path
    except ImportError as exc:
        raise ImportError(
            "Reading DXF files requires 'ezdxf'. Install with: pip install ezdxf"
        ) from exc

    doc = ezdxf.readfile(str(path))
    msp = doc.modelspace()
    polys: list[Polygon] = []

    for entity in msp:
        if layer is not None and entity.dxf.layer != layer:
            continue
        etype = entity.dxftype()

        if etype == "CIRCLE":
            c = entity.dxf.center
            r = float(entity.dxf.radius) * unit_scale
            polys.append(
                Point(float(c.x) * unit_scale, float(c.y) * unit_scale).buffer(r, quad_segs=32)
            )
        elif etype in ("LWPOLYLINE", "POLYLINE"):
            p = dxf_path.make_path(entity)
            pts = [(v.x * unit_scale, v.y * unit_scale) for v in p.flattening(chord_tol)]
            if len(pts) >= 3:
                polys.append(Polygon(pts))
        elif etype == "HATCH":
            for p in dxf_path.from_hatch(entity):
                pts = [(v.x * unit_scale, v.y * unit_scale) for v in p.flattening(chord_tol)]
                if len(pts) >= 3:
                    polys.append(Polygon(pts))

    if not polys:
        raise ValueError(f"No polygonal entities found in DXF {path} (layer={layer!r})")
    return clean_polygon(unary_union(polys))


def read_gds(
    path: Union[str, Path],
    layer: int,
    datatype: int = 0,
    cell: Optional[str] = None,
    unit_scale: float = 1e-3,
) -> Polygonal:
    """Read polygons from a GDSII/OASIS file using optional ``gdstk``.

    Default ``unit_scale=1e-3`` converts standard GDS microns to millimeters.
    """
    try:
        import gdstk
    except ImportError as exc:
        raise ImportError(
            "Reading GDS files requires 'gdstk'. Install with: pip install gdstk"
        ) from exc

    p = Path(path)
    lib = gdstk.read_oas(str(p)) if p.suffix.lower() in (".oas", ".oasis") else gdstk.read_gds(str(p))

    if cell is not None:
        target_cells = [c for c in lib.cells if c.name == cell]
        if not target_cells:
            raise ValueError(f"Cell {cell!r} not found in {path}")
        top = target_cells[0]
    else:
        tops = lib.top_level()
        if not tops:
            raise ValueError(f"No top-level cell found in {path}")
        top = tops[0]

    polys: list[Polygon] = []
    for poly in top.get_polygons(layer=layer, datatype=datatype):
        pts = np.asarray(poly.points, dtype=np.float64) * unit_scale
        if len(pts) >= 3:
            polys.append(Polygon(pts))

    if not polys:
        raise ValueError(
            f"No polygons found on layer ({layer}, {datatype}) in {path}"
        )
    return clean_polygon(unary_union(polys))


def shape_from_spec(
    spec: Union["ShapeSpec", dict[str, Any]],
    base_dir: Optional[Union[str, Path]] = None,
) -> Polygonal:
    """Resolve a ``ShapeSpec`` (or plain dict) into a cleaned Shapely Polygon / MultiPolygon."""
    if not isinstance(spec, dict):
        data = spec.model_dump(exclude_none=True)
    else:
        data = {k: v for k, v in spec.items() if v is not None}

    def _resolve(file_path: str) -> Path:
        p = Path(file_path)
        if not p.is_absolute() and base_dir is not None:
            p = Path(base_dir) / p
        return p

    if "polygon" in data:
        return read_polygon_inline(data["polygon"])
    if "circle" in data:
        c = data["circle"]
        return read_circle(
            center=tuple(c["center"]),
            radius=float(c["radius"]),
            n_seg=int(c.get("n_seg", 128)),
        )
    if "rect" in data:
        r = data["rect"]
        if isinstance(r, (list, tuple)) and len(r) == 4:
            return read_rect(bounds=tuple(float(v) for v in r))
        return read_rect(
            bounds=tuple(r["bounds"]) if "bounds" in r else None,
            center=tuple(r["center"]) if "center" in r else None,
            size=tuple(r["size"]) if "size" in r else None,
        )
    if "wkt" in data:
        return read_wkt(data["wkt"])
    if "gds" in data:
        return read_gds(
            path=_resolve(data["gds"]),
            layer=int(data["layer"]),
            datatype=int(data.get("datatype", 0)),
            cell=data.get("cell"),
            unit_scale=float(data.get("unit_scale", 1e-3)),
        )
    if "file" in data:
        fp = _resolve(data["file"])
        ext = fp.suffix.lower()
        if ext == ".dxf":
            return read_dxf(
                path=fp,
                layer=data.get("layer"),
                unit_scale=float(data.get("unit_scale", 1.0)),
            )
        if ext in (".geojson", ".json"):
            return read_geojson(path=fp, feature=data.get("feature"))
        if ext == ".csv":
            return read_csv_vertices(path=fp)
        if ext in (".gds", ".gdsii", ".oas", ".oasis"):
            return read_gds(
                path=fp,
                layer=int(data["layer"]),
                datatype=int(data.get("datatype", 0)),
                cell=data.get("cell"),
                unit_scale=float(data.get("unit_scale", 1e-3)),
            )
        raise ValueError(f"Unsupported shape file extension: {ext!r}")

    raise ValueError(f"Unrecognized ShapeSpec fields: {list(data.keys())}")
