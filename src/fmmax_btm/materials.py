"""Optical material dispersion models n(lambda) for AR waveguide gratings."""

from __future__ import annotations

import csv
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Optional, Protocol, Sequence, Tuple, Union

import numpy as np

from fmmax_btm.config.schema import MaterialRef


class Material(Protocol):
    """Protocol for an optical material returning complex refractive index n + i*k."""

    def n(self, wavelength_um: float) -> complex: ...


@dataclass(frozen=True)
class ConstantMaterial:
    value: complex

    def n(self, wavelength_um: float) -> complex:
        return complex(self.value)


@dataclass(frozen=True)
class SellmeierMaterial:
    """Standard Sellmeier dispersion: n^2(lambda) = 1 + sum_i B_i * lambda^2 / (lambda^2 - C_i)."""

    B: Tuple[float, ...]
    C: Tuple[float, ...]

    def n(self, wavelength_um: float) -> complex:
        l2 = float(wavelength_um) ** 2
        n2 = 1.0 + sum(b * l2 / (l2 - c) for b, c in zip(self.B, self.C))
        return complex(np.sqrt(max(n2, 1e-12)), 0.0)


@dataclass(frozen=True)
class TabulatedMaterial:
    """Interpolated n(lambda), k(lambda) table from CSV or arrays (wavelength in um)."""

    wavelengths_um: np.ndarray
    n_vals: np.ndarray
    k_vals: np.ndarray

    def n(self, wavelength_um: float) -> complex:
        wl = float(wavelength_um)
        nv = float(np.interp(wl, self.wavelengths_um, self.n_vals))
        kv = float(np.interp(wl, self.wavelengths_um, self.k_vals))
        return complex(nv, kv)


def constant(n: complex) -> ConstantMaterial:
    return ConstantMaterial(complex(n))


def sellmeier(B: Sequence[float], C: Sequence[float]) -> SellmeierMaterial:
    if len(B) != len(C) or len(B) == 0:
        raise ValueError("Sellmeier B and C coefficients must have equal non-zero length")
    return SellmeierMaterial(tuple(float(v) for v in B), tuple(float(v) for v in C))


def from_csv(path: Union[str, Path]) -> TabulatedMaterial:
    """Load tabulated (wavelength_um, n[, k]) data from CSV."""
    wls, ns, ks = [], [], []
    with Path(path).open("r", encoding="utf-8", newline="") as f:
        for row in csv.reader(f):
            if not row or len(row) < 2:
                continue
            try:
                wl = float(row[0].strip())
                nv = float(row[1].strip())
                kv = float(row[2].strip()) if len(row) >= 3 and row[2].strip() else 0.0
            except ValueError:
                continue
            wls.append(wl)
            ns.append(nv)
            ks.append(kv)
    if len(wls) < 2:
        raise ValueError(f"Material CSV {path} must contain at least 2 valid rows")
    order = np.argsort(wls)
    return TabulatedMaterial(
        wavelengths_um=np.asarray(wls, dtype=np.float64)[order],
        n_vals=np.asarray(ns, dtype=np.float64)[order],
        k_vals=np.asarray(ks, dtype=np.float64)[order],
    )


def from_refractiveindex(shelf: str, book: str, page: str) -> Material:
    """Load material from optional ``refractiveindex`` package."""
    try:
        from refractiveindex import RefractiveIndexMaterial
    except ImportError as exc:
        raise ImportError(
            "Using refractiveindex.info requires 'refractiveindex'. "
            "Install with: pip install refractiveindex"
        ) from exc

    ri = RefractiveIndexMaterial(shelf=shelf, book=book, page=page)

    class _RIMaterial:
        def n(self, wavelength_um: float) -> complex:
            wl_nm = float(wavelength_um) * 1000.0
            nv = float(ri.get_refractive_index(wl_nm))
            try:
                kv = float(ri.get_extinction_coefficient(wl_nm))
            except Exception:
                kv = 0.0
            return complex(nv, kv)

    return _RIMaterial()


# Built-in common optical materials for AR waveguides
MATERIALS: Dict[str, Material] = {
    "Air": constant(1.0),
    # Fused silica (Malitson)
    "SiO2": sellmeier(
        [0.6961663, 0.4079426, 0.8974794],
        [0.0684043**2, 0.1162414**2, 9.896161**2],
    ),
    # N-BK7 (Schott)
    "N-BK7": sellmeier(
        [1.03961212, 0.231792344, 1.01046945],
        [0.00600069867, 0.0200179144, 103.560653],
    ),
    # N-SF6 (Schott, n ~ 1.81 at 532nm)
    "N-SF6": sellmeier(
        [1.77931763, 0.338149866, 2.08734474],
        [0.0133714182, 0.0617533621, 174.01759],
    ),
    # High-index glass & common grating ridge materials (approximate visible)
    "LASF35": sellmeier(
        [2.00029547, 0.298926886, 1.80691843],
        [0.0121426017, 0.0538736236, 156.530829],
    ),
    "TiO2": constant(2.40),
    "SiN": constant(2.02),
    "Resin_1.7": constant(1.70),
    "Resin_1.9": constant(1.90),
    "Glass_1.8": constant(1.80),
    "Glass_2.0": constant(2.00),
}


def resolve_material(
    ref: MaterialRef,
    base_dir: Optional[Union[str, Path]] = None,
    registry: Optional[Dict[str, Material]] = None,
) -> Material:
    """Resolve a ``MaterialRef`` into a ``Material`` instance."""
    if ref.n is not None:
        return constant(complex(ref.n, ref.k))
    if ref.file is not None:
        p = Path(ref.file)
        if not p.is_absolute() and base_dir is not None:
            p = Path(base_dir) / p
        return from_csv(p)
    if ref.material is not None:
        reg = registry if registry is not None else MATERIALS
        if ref.material in reg:
            return reg[ref.material]
        raise KeyError(
            f"Unknown material {ref.material!r}. Available built-ins: {sorted(reg.keys())}"
        )
    raise ValueError(f"Cannot resolve MaterialRef: {ref}")
