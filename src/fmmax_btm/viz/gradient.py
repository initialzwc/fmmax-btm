"""Visualization for gradient grating parameter fields and quantized tiles."""

from __future__ import annotations

from typing import Optional, Sequence

import matplotlib.pyplot as plt
from matplotlib.axes import Axes
from matplotlib.figure import Figure
import numpy as np

from fmmax_btm.config.loader import Coupler
from fmmax_btm.geometry.gradient import build_param_fields, sample_fields
from fmmax_btm.geometry.tiling import Tile


def plot_gradient(
    coupler: Coupler,
    param: str = "depth_um",
    tiles: Optional[Sequence[Tile]] = None,
    res_mm: float = 0.25,
    ax: Optional[Axes] = None,
) -> Figure:
    """Plot spatial heatmap of ``param`` across ``coupler`` with optional tile boundaries."""
    fields = build_param_fields(coupler)
    if param not in fields:
        raise KeyError(
            f"Parameter {param!r} has no gradient on coupler {coupler.name!r}. "
            f"Available: {list(fields.keys())}"
        )

    xx, yy, _, vals = sample_fields({param: fields[param]}, coupler.polygon, res_mm=res_mm)

    if ax is None:
        fig, ax = plt.subplots(figsize=(6.5, 4.8))
    else:
        fig = ax.figure  # type: ignore[assignment]

    pcm = ax.pcolormesh(xx, yy, vals[param], cmap="viridis", shading="auto")
    plt.colorbar(pcm, ax=ax, label=param)

    if tiles is not None:
        for t in tiles:
            xy = np.asarray(t.polygon.exterior.coords)
            ax.plot(xy[:, 0], xy[:, 1], color="white", lw=0.7, alpha=0.8)

    ax.set_aspect("equal", adjustable="box")
    ax.set_xlabel("x [mm]")
    ax.set_ylabel("y [mm]")
    n_unique = len({t.param_key for t in tiles}) if tiles is not None else None
    suffix = f" ({len(tiles)} tiles, {n_unique} unique)" if tiles is not None else ""
    ax.set_title(f"{coupler.name}: {param} gradient{suffix}")
    fig.tight_layout()
    return fig
