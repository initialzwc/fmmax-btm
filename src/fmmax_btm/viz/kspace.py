"""Multi-wavelength (RGB) k-space diagnostic diagram for AR diffractive waveguides."""

from __future__ import annotations

from typing import Optional

import matplotlib.pyplot as plt
from matplotlib.axes import Axes
from matplotlib.figure import Figure
from matplotlib.patches import Circle
import numpy as np

from fmmax_btm.config.loader import Layout, find_best_closure_orders


def _fov_boundary_k_xy(layout: Layout, n_ambient: float, n_pts: int = 32) -> np.ndarray:
    """Return closed boundary curve ``(M, 2)`` of the rectangular FOV in normalized k-space."""
    fx0, fx1 = layout.spec.source.fov_deg.x
    fy0, fy1 = layout.spec.source.fov_deg.y
    top = np.column_stack([np.linspace(fx0, fx1, n_pts), np.full(n_pts, fy1)])
    right = np.column_stack([np.full(n_pts, fx1), np.linspace(fy1, fy0, n_pts)])
    bottom = np.column_stack([np.linspace(fx1, fx0, n_pts), np.full(n_pts, fy0)])
    left = np.column_stack([np.full(n_pts, fx0), np.linspace(fy0, fy1, n_pts)])
    angles = np.vstack([top, right, bottom, left])

    tx = np.tan(np.deg2rad(angles[:, 0]))
    ty = np.tan(np.deg2rad(angles[:, 1]))
    norm = np.sqrt(1.0 + tx * tx + ty * ty)
    return np.column_stack([n_ambient * tx / norm, n_ambient * ty / norm])


def _wl_color(wl_um: float) -> str:
    if wl_um < 0.495:
        return "#2563eb"  # Blue
    if wl_um < 0.580:
        return "#16a34a"  # Green
    return "#dc2626"  # Red


def plot_kspace(
    layout: Layout,
    wavelength_um: Optional[float] = None,
    ax: Optional[Axes] = None,
) -> Figure:
    """Plot the normalized k-space diagram (kx/k0, ky/k0) for all configured wavelengths (RGB).

    If ``wavelength_um`` is given, plots only that single wavelength; otherwise plots every
    wavelength in ``layout.spec.source.wavelengths_um`` inside the shared TIR annulus.
    """
    wls = [wavelength_um] if wavelength_um is not None else list(layout.spec.source.wavelengths_um)
    n_amb = layout.n_ambient
    n_sub = layout.n_substrate

    if ax is None:
        fig, ax = plt.subplots(figsize=(6.8, 6.8))
    else:
        fig = ax.figure  # type: ignore[assignment]

    # TIR annulus circles
    ax.add_patch(
        Circle((0, 0), n_sub, facecolor="#e8f1fa", edgecolor="#1f77b4", lw=1.4, label=f"n_sub = {n_sub}")
    )
    ax.add_patch(
        Circle((0, 0), n_amb, facecolor="white", edgecolor="#333333", lw=1.2, ls="--", label=f"n_amb = {n_amb}")
    )

    fov_ring = _fov_boundary_k_xy(layout, n_amb)
    ax.plot(fov_ring[:, 0], fov_ring[:, 1], color="#111111", lw=1.6, label="Input FOV (air)")

    ics = layout.couplers_by_role("IC")
    epes = layout.couplers_by_role("EPE")
    ocs = layout.couplers_by_role("OC")
    chain = ([ics[0]] if ics else []) + ([epes[0]] if epes else []) + ([ocs[0]] if ocs else [])

    max_res = 0.0
    if chain:
        for wl in wls:
            col = _wl_color(wl)
            best_orders, residual = find_best_closure_orders(chain, wl)
            max_res = max(max_res, float(np.linalg.norm(residual)))
            origin = np.zeros(2, dtype=np.float64)
            k_ring = fov_ring.copy()

            for idx, (coupler, order) in enumerate(zip(chain, best_orders)):
                k_vec = order * coupler.k_vector(wl)
                ax.annotate(
                    "",
                    xy=tuple(origin + k_vec),
                    xytext=tuple(origin),
                    arrowprops=dict(arrowstyle="->", color=col, lw=1.8, alpha=0.85),
                )
                origin = origin + k_vec
                k_ring = k_ring + k_vec
                lbl = f"λ={wl*1000:.0f} nm (IC→EPE→OC)" if idx == 0 else None
                ax.plot(k_ring[:, 0], k_ring[:, 1], color=col, lw=1.5, alpha=0.9, label=lbl)

        wl_str = ", ".join(f"{w*1000:.0f}" for w in wls)
        ax.set_title(f"RGB k-space Diagram (λ=[{wl_str}] nm, n_sub={n_sub}, res={max_res:.1e})")
    else:
        ax.set_title(f"k-space Diagram (n_sub={n_sub})")

    lim = n_sub * 1.12
    ax.set_xlim(-lim, lim)
    ax.set_ylim(-lim, lim)
    ax.set_aspect("equal", adjustable="box")
    ax.set_xlabel("kx / k0")
    ax.set_ylabel("ky / k0")
    ax.grid(True, alpha=0.3)
    ax.legend(loc="upper right", fontsize=8)
    fig.tight_layout()
    return fig
