"""Core data structures for Beam Tracing Method (BTM) v2."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any, Dict, List, Literal, Tuple

import numpy as np
from shapely.geometry import Polygon

if TYPE_CHECKING:
    from fmmax_btm.config.loader import Layout


@dataclass(frozen=True)
class FieldSample:
    """Single sampled field-of-view (FOV) direction in air."""

    fov_id: int
    ix: int
    iy: int
    theta_x_deg: float
    theta_y_deg: float
    k_xy_in: np.ndarray  # normalized (kx/k0, ky/k0) in ambient
    kz_in: float  # positive real kz/k0 in ambient


@dataclass
class Beam:
    """Guided beam polygon propagating inside the waveguide substrate."""

    polygon: Polygon
    k: np.ndarray  # normalized (kx, ky, kz), |k| == n_substrate
    jones_sp: np.ndarray  # complex128 (2,), z-Poynting-flux normalized [E_s, E_p]
    pol_weight: float
    face: Literal["top", "bottom"]
    opl: float
    bounces: int
    fov_id: int
    wl_id: int
    history: Tuple[str, ...] = ()
    ref_point: np.ndarray = field(default_factory=lambda: np.zeros(2, dtype=np.float64))
    phase: float = 0.0

    @property
    def power_density(self) -> float:
        """Surface z-Poynting flux density S_z (power per unit xy-area)."""
        return float(self.pol_weight * np.sum(np.abs(self.jones_sp) ** 2))

    @property
    def total_flux(self) -> float:
        return self.power_density * float(self.polygon.area)


@dataclass(frozen=True)
class ExitBeam:
    """Outcoupled beam polygon leaving the waveguide into ambient (eye or world side)."""

    polygon_at_wg: Polygon
    k_out: np.ndarray  # normalized (kx, ky, kz), |k_out| == n_ambient
    jones_sp: np.ndarray
    pol_weight: float
    power_density: float  # z-Poynting flux density S_z (power per unit xy-area)
    fov_id: int
    wl_id: int
    side: Literal["eye", "world"]
    coupler_name: str
    order: int
    opl: float
    history: Tuple[str, ...] = ()

    @property
    def total_flux(self) -> float:
        return self.power_density * float(self.polygon_at_wg.area)


@dataclass
class TraceResult:
    """Complete angle-resolved output of a waveguide BTM simulation."""

    layout: "Layout"
    fields: List[FieldSample]
    wavelengths_um: List[float]
    exit_beams: List[ExitBeam]
    input_power_per_field: float
    stats: Dict[str, Any] = field(default_factory=dict)
