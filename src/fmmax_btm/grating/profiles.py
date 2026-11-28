"""1D grating cross-section profile builders (binary, slanted, trapezoid, blazed, multilevel)."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple, Union

import matplotlib.pyplot as plt
from matplotlib.axes import Axes
from matplotlib.figure import Figure
import numpy as np

from fmmax_btm.config.schema import ProfileSpec
from fmmax_btm.materials import Material, resolve_material


@dataclass(frozen=True)
class Layer1D:
    """Single z-invariant slice of a 1D periodic grating (substrate -> ambient order)."""

    thickness_um: float
    eps_x: np.ndarray  # shape (1,) for homogeneous layer, or (nx,) complex128


def _eps_from_mask(mask: np.ndarray, n_ridge: complex, n_groove: complex) -> np.ndarray:
    m = mask.astype(np.float64)
    return (m * (complex(n_ridge) ** 2) + (1.0 - m) * (complex(n_groove) ** 2)).astype(
        np.complex128
    )


def binary(
    duty: float,
    depth_um: float,
    n_ridge: complex,
    n_groove: complex = 1.0,
    nx: int = 128,
) -> List[Layer1D]:
    """1D binary rectangular grating."""
    if depth_um <= 0.0:
        return []
    x = (np.arange(nx, dtype=np.float64) + 0.5) / nx
    eps_x = _eps_from_mask(x < duty, n_ridge, n_groove)
    return [Layer1D(thickness_um=float(depth_um), eps_x=eps_x)]


def slanted(
    duty: float,
    depth_um: float,
    slant_deg: float,
    period_um: float,
    n_ridge: complex,
    n_groove: complex = 1.0,
    nx: int = 128,
    n_slices: int = 12,
) -> List[Layer1D]:
    """1D slanted surface-relief grating approximated by ``n_slices`` staircase layers.

    ``slant_deg`` is the tilt angle of the ridge sidewall relative to the surface normal (z).
    """
    if depth_um <= 0.0:
        return []
    if abs(slant_deg) < 1e-9 or n_slices <= 1:
        return binary(duty, depth_um, n_ridge, n_groove, nx=nx)

    x = (np.arange(nx, dtype=np.float64) + 0.5) / nx
    dz = depth_um / n_slices
    tan_s = float(np.tan(np.deg2rad(slant_deg)))
    layers: List[Layer1D] = []

    for i in range(n_slices):
        z_mid = (i + 0.5) * dz
        shift_frac = (z_mid * tan_s) / period_um
        x_shifted = (x - shift_frac) % 1.0
        eps_x = _eps_from_mask(x_shifted < duty, n_ridge, n_groove)
        layers.append(Layer1D(thickness_um=float(dz), eps_x=eps_x))
    return layers


def trapezoid(
    duty: float,
    depth_um: float,
    sidewall_deg: float,
    period_um: float,
    n_ridge: complex,
    n_groove: complex = 1.0,
    nx: int = 128,
    n_slices: int = 12,
) -> List[Layer1D]:
    """1D symmetric trapezoidal grating where ``duty`` is the mid-height duty cycle.

    ``sidewall_deg = 90`` gives a vertical binary grating; smaller angles taper toward the top.
    """
    if depth_um <= 0.0:
        return []
    if sidewall_deg >= 89.999 or n_slices <= 1:
        return binary(duty, depth_um, n_ridge, n_groove, nx=nx)

    x = (np.arange(nx, dtype=np.float64) + 0.5) / nx
    dz = depth_um / n_slices
    cot_sw = 1.0 / float(np.tan(np.deg2rad(sidewall_deg)))
    layers: List[Layer1D] = []

    for i in range(n_slices):
        z_mid = (i + 0.5) * dz
        # Width narrows as z increases (from substrate at z=0 to top at z=depth_um)
        delta_w = 2.0 * (z_mid - 0.5 * depth_um) * cot_sw / period_um
        w_frac = float(np.clip(duty - delta_w, 0.0, 1.0))
        mask = np.abs(x - 0.5) < (0.5 * w_frac)
        layers.append(Layer1D(thickness_um=float(dz), eps_x=_eps_from_mask(mask, n_ridge, n_groove)))
    return layers


def blazed(
    depth_um: float,
    period_um: float,
    n_ridge: complex,
    n_groove: complex = 1.0,
    blaze_deg: Optional[float] = None,
    nx: int = 128,
    n_slices: int = 12,
) -> List[Layer1D]:
    """1D triangular / sawtooth blazed grating approximated by ``n_slices`` layers."""
    h = float(depth_um)
    if h <= 0.0 and blaze_deg is not None:
        h = period_um * float(np.tan(np.deg2rad(blaze_deg)))
    if h <= 0.0:
        return []

    x = (np.arange(nx, dtype=np.float64) + 0.5) / nx
    dz = h / n_slices
    layers: List[Layer1D] = []
    for i in range(n_slices):
        z_mid = (i + 0.5) * dz
        w_frac = float(np.clip(1.0 - z_mid / h, 0.0, 1.0))
        layers.append(Layer1D(thickness_um=float(dz), eps_x=_eps_from_mask(x < w_frac, n_ridge, n_groove)))
    return layers


def multilevel(
    levels: Sequence[Tuple[float, float, float]],
    n_ridge: complex,
    n_groove: complex = 1.0,
    nx: int = 128,
) -> List[Layer1D]:
    """1D multilevel staircase grating defined by bars ``(x0_frac, x1_frac, height_um)``."""
    heights = sorted({float(h) for _, _, h in levels if h > 0.0})
    if not heights:
        return []

    x = (np.arange(nx, dtype=np.float64) + 0.5) / nx
    layers: List[Layer1D] = []
    z_prev = 0.0
    for h in heights:
        dz = h - z_prev
        if dz <= 1e-12:
            continue
        z_mid = 0.5 * (z_prev + h)
        mask = np.zeros(nx, dtype=bool)
        for x0, x1, bh in levels:
            if bh >= z_mid:
                mask |= (x >= x0) & (x < x1)
        layers.append(Layer1D(thickness_um=float(dz), eps_x=_eps_from_mask(mask, n_ridge, n_groove)))
        z_prev = h
    return layers


def with_residual_and_coating(
    layers: List[Layer1D],
    residual_um: float,
    n_residual: complex,
    coatings: Sequence[Tuple[float, complex]] = (),
) -> List[Layer1D]:
    """Prepend a uniform residual layer (substrate side) and append uniform coatings (ambient side)."""
    stack: List[Layer1D] = []
    if residual_um > 0.0:
        stack.append(
            Layer1D(
                thickness_um=float(residual_um),
                eps_x=np.array([complex(n_residual) ** 2], dtype=np.complex128),
            )
        )
    stack.extend(layers)
    for t_um, n_coat in coatings:
        if t_um > 0.0:
            stack.append(
                Layer1D(
                    thickness_um=float(t_um),
                    eps_x=np.array([complex(n_coat) ** 2], dtype=np.complex128),
                )
            )
    return stack


def build_stack(
    profile: ProfileSpec,
    period_um: float,
    wavelength_um: float,
    params: Optional[Dict[str, float]] = None,
    n_ambient: complex = 1.0,
    nx: int = 128,
    base_dir: Optional[Union[str, Path]] = None,
    registry: Optional[Dict[str, Material]] = None,
) -> List[Layer1D]:
    """Build a 1D layer stack from a ``ProfileSpec`` with optional gradient parameter overrides."""
    overrides = params or {}
    depth_um = float(overrides.get("depth_um", profile.depth_um))
    duty = float(overrides.get("duty", profile.duty))
    slant_deg = float(overrides.get("slant_deg", profile.slant_deg))
    sidewall_deg = float(overrides.get("sidewall_deg", profile.sidewall_deg))
    residual_um = float(overrides.get("residual_um", profile.residual_um))
    blaze_deg = overrides.get("blaze_deg", profile.blaze_deg)

    n_ridge = resolve_material(profile.ridge, base_dir=base_dir, registry=registry).n(wavelength_um)
    n_groove = (
        resolve_material(profile.groove, base_dir=base_dir, registry=registry).n(wavelength_um)
        if profile.groove is not None
        else complex(n_ambient)
    )

    if profile.type == "binary":
        core = binary(duty, depth_um, n_ridge, n_groove, nx=nx)
    elif profile.type == "slanted":
        core = slanted(
            duty, depth_um, slant_deg, period_um, n_ridge, n_groove, nx=nx, n_slices=profile.n_slices
        )
    elif profile.type == "trapezoid":
        core = trapezoid(
            duty,
            depth_um,
            sidewall_deg,
            period_um,
            n_ridge,
            n_groove,
            nx=nx,
            n_slices=profile.n_slices,
        )
    elif profile.type == "blazed":
        core = blazed(
            depth_um,
            period_um,
            n_ridge,
            n_groove,
            blaze_deg=float(blaze_deg) if blaze_deg is not None else None,
            nx=nx,
            n_slices=profile.n_slices,
        )
    elif profile.type == "multilevel":
        if not profile.levels:
            raise ValueError("multilevel profile requires non-empty 'levels'")
        core = multilevel(profile.levels, n_ridge, n_groove, nx=nx)
    else:
        raise ValueError(f"Unsupported profile type: {profile.type!r}")

    coatings = [
        (
            float(c.thickness_um),
            resolve_material(c.material, base_dir=base_dir, registry=registry).n(wavelength_um),
        )
        for c in profile.coatings
    ]
    return with_residual_and_coating(core, residual_um, n_ridge, coatings)


def plot_profile(
    layers: Sequence[Layer1D],
    period_um: float,
    ax: Optional[Axes] = None,
) -> Figure:
    """Visualize the 1D grating cross-section refractive index ``Re(n(x, z))``."""
    if ax is None:
        fig, ax = plt.subplots(figsize=(6.0, 3.2))
    else:
        fig = ax.figure  # type: ignore[assignment]

    if not layers:
        ax.set_title("Empty grating stack")
        return fig

    nx = max(len(layer.eps_x) for layer in layers)
    x_edges = np.linspace(0.0, period_um, nx + 1)
    z_curr = 0.0
    vmax = 1.0
    for layer in layers:
        n_real = np.real(np.sqrt(layer.eps_x))
        vmax = max(vmax, float(np.max(n_real)))

    for layer in layers:
        n_row = np.real(np.sqrt(layer.eps_x))
        if len(n_row) == 1:
            n_row = np.full(nx, n_row[0], dtype=np.float64)
        z_next = z_curr + layer.thickness_um
        ax.pcolormesh(
            x_edges,
            [z_curr, z_next],
            n_row[None, :],
            cmap="viridis",
            vmin=1.0,
            vmax=max(vmax, 1.01),
            shading="flat",
        )
        z_curr = z_next

    ax.set_xlabel("x [μm]")
    ax.set_ylabel("z [μm] (substrate → ambient)")
    ax.set_title(f"1D Grating Profile (Λ={period_um} μm, total h={z_curr:.3f} μm)")
    fig.tight_layout()
    return fig
