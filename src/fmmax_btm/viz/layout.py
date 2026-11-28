"""2D spatial layout visualization for AR waveguide couplers and grating orientations."""

from __future__ import annotations

from typing import Optional

import matplotlib.pyplot as plt
from matplotlib.axes import Axes
from matplotlib.figure import Figure
from matplotlib.patches import Polygon as MplPolygon, Rectangle
import numpy as np
from shapely.geometry import MultiPolygon, Polygon

from fmmax_btm.config.loader import Layout

_ROLE_COLORS = {
    "IC": "#1f77b4",
    "EPE": "#ff7f0e",
    "OC": "#2ca02c",
}


def _iter_polygons(geom: Polygon | MultiPolygon):
    if isinstance(geom, Polygon):
        yield geom
    elif isinstance(geom, MultiPolygon):
        yield from geom.geoms


def plot_layout(
    layout: Layout,
    show_orientation: bool = True,
    show_eyebox: bool = True,
    ax: Optional[Axes] = None,
) -> Figure:
    """Plot waveguide outline, IC/EPE/OC regions, grating K-vector arrows, and Eyebox."""
    if ax is None:
        fig, ax = plt.subplots(figsize=(9, 5.5))
    else:
        fig = ax.figure  # type: ignore[assignment]

    if layout.outline is not None:
        for p in _iter_polygons(layout.outline):
            xy = np.asarray(p.exterior.coords)
            ax.add_patch(
                MplPolygon(
                    xy,
                    closed=True,
                    facecolor="#f5f5f5",
                    edgecolor="#555555",
                    linewidth=1.2,
                    label="Waveguide outline",
                )
            )

    for coupler in layout.couplers:
        color = _ROLE_COLORS.get(coupler.role, "#9467bd")
        linestyle = "-" if coupler.face == "top" else "--"
        label = f"{coupler.name} ({coupler.role}, {coupler.face}, Λ={coupler.period_um}μm, φ={coupler.orientation_deg:.1f}°)"
        first = True
        for p in _iter_polygons(coupler.polygon):
            xy = np.asarray(p.exterior.coords)
            ax.add_patch(
                MplPolygon(
                    xy,
                    closed=True,
                    facecolor=color,
                    edgecolor=color,
                    alpha=0.28,
                    linewidth=1.6,
                    linestyle=linestyle,
                    label=label if first else None,
                )
            )
            ax.plot(xy[:, 0], xy[:, 1], color=color, linewidth=1.6, linestyle=linestyle)
            first = False

        if show_orientation:
            centroid = coupler.polygon.centroid
            minx, miny, maxx, maxy = coupler.polygon.bounds
            arrow_len = max(1.5, 0.25 * min(maxx - minx, maxy - miny))
            phi = np.deg2rad(coupler.orientation_deg)
            dx, dy = arrow_len * np.cos(phi), arrow_len * np.sin(phi)
            ax.annotate(
                "",
                xy=(centroid.x + dx, centroid.y + dy),
                xytext=(centroid.x, centroid.y),
                arrowprops=dict(arrowstyle="->", color=color, lw=2.0),
            )
            ax.text(
                centroid.x - 0.35 * dx,
                centroid.y - 0.35 * dy,
                coupler.name,
                color="#111111",
                fontsize=9,
                fontweight="bold",
                ha="center",
                va="center",
            )

    if show_eyebox:
        cx, cy = layout.spec.eyebox.center
        w, h = layout.spec.eyebox.size
        ax.add_patch(
            Rectangle(
                (cx - w / 2.0, cy - h / 2.0),
                w,
                h,
                facecolor="none",
                edgecolor="#d62728",
                linewidth=1.5,
                linestyle=":",
                label=f"Eyebox ({w}×{h} mm)",
            )
        )

    ax.autoscale()
    ax.set_aspect("equal", adjustable="box")
    ax.set_xlabel("x [mm]")
    ax.set_ylabel("y [mm]")
    ax.set_title("AR Waveguide Layout & 1D Grating Orientations (arrows = K)")
    ax.grid(True, alpha=0.3)
    ax.legend(loc="upper left", bbox_to_anchor=(1.02, 1.0), fontsize=8)
    fig.tight_layout()
    return fig
