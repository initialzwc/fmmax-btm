"""Visualization for Eyebox pupil efficiency maps."""

from __future__ import annotations

from typing import Optional, Tuple

import matplotlib.pyplot as plt
from matplotlib.axes import Axes
from matplotlib.figure import Figure
import numpy as np

from fmmax_btm.eyebox.pupil import PupilEfficiencyResult


def plot_pupil_efficiency(
    pe: PupilEfficiencyResult,
    wl_idx: int = 0,
    fov_idx: Optional[Tuple[int, int]] = None,
    ax: Optional[Axes] = None,
) -> Figure:
    """Plot 2D Eyebox pupil efficiency map (either for one ``(iy, ix)`` FOV or mean over FOV)."""
    if fov_idx is not None:
        iy, ix = fov_idx
        data = pe.eta[wl_idx, iy, ix] * 100.0
        subtitle = (
            f"FOV=({pe.fov_x_deg[ix]:+.1f}°, {pe.fov_y_deg[iy]:+.1f}°), "
            f"λ={pe.wavelengths_um[wl_idx]:.3f} μm"
        )
    else:
        data = np.mean(pe.eta[wl_idx], axis=(0, 1)) * 100.0
        subtitle = f"FOV-averaged, λ={pe.wavelengths_um[wl_idx]:.3f} μm"

    if ax is None:
        fig, ax = plt.subplots(figsize=(6.8, 4.8))
    else:
        fig = ax.figure  # type: ignore[assignment]

    extent = [
        float(pe.eye_x_mm[0]),
        float(pe.eye_x_mm[-1]),
        float(pe.eye_y_mm[0]),
        float(pe.eye_y_mm[-1]),
    ]
    im = ax.imshow(data, origin="lower", extent=extent, cmap="inferno", aspect="equal")
    plt.colorbar(im, ax=ax, label="Pupil Efficiency [%]")
    ax.set_xlabel("Eyebox x [mm]")
    ax.set_ylabel("Eyebox y [mm]")
    ax.set_title(
        f"Pupil Efficiency (d={pe.pupil_diameter_mm} mm, ER={pe.eye_relief_mm} mm)\n{subtitle}"
    )
    fig.tight_layout()
    return fig
