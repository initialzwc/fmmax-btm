"""Load, validate, and serialize AR waveguide layouts."""

from __future__ import annotations

from dataclasses import dataclass
from itertools import product
import json
from pathlib import Path
from typing import Dict, List, Literal, Optional, Tuple, Union

import numpy as np
from shapely.geometry import MultiPolygon, Polygon
import yaml

from fmmax_btm.config.schema import CouplerSpec, LayoutSpec
from fmmax_btm.geometry.frames import check_k_closure, grating_vector
from fmmax_btm.io.shapes import shape_from_spec

Polygonal = Union[Polygon, MultiPolygon]


@dataclass
class Coupler:
    """Resolved runtime coupler with Shapely geometry and grating metadata."""

    spec: CouplerSpec
    polygon: Polygonal

    @property
    def name(self) -> str:
        return self.spec.name

    @property
    def role(self) -> Literal["IC", "EPE", "OC"]:
        return self.spec.role

    @property
    def face(self) -> Literal["top", "bottom"]:
        return self.spec.face

    @property
    def period_um(self) -> float:
        return self.spec.period_um

    @property
    def orientation_deg(self) -> float:
        assert self.spec.orientation_deg is not None
        return self.spec.orientation_deg

    def k_vector(self, wavelength_um: float) -> np.ndarray:
        return grating_vector(self.period_um, self.orientation_deg, wavelength_um)


@dataclass
class Layout:
    """Resolved runtime waveguide layout."""

    spec: LayoutSpec
    couplers: List[Coupler]
    input_pupil: Polygonal
    outline: Optional[Polygonal] = None
    base_dir: Optional[Path] = None

    def couplers_by_role(self, role: Literal["IC", "EPE", "OC"]) -> List[Coupler]:
        return [c for c in self.couplers if c.role == role]

    def coupler_by_name(self, name: str) -> Coupler:
        for c in self.couplers:
            if c.name == name:
                return c
        raise KeyError(f"Coupler {name!r} not found")

    @property
    def n_substrate(self) -> float:
        if self.spec.waveguide.substrate.n is not None:
            return self.spec.waveguide.substrate.n
        raise ValueError(
            "Substrate refractive index 'n' is not specified as a constant; "
            "material dispersion resolution is required."
        )

    @property
    def n_ambient(self) -> float:
        if self.spec.waveguide.ambient.n is not None:
            return self.spec.waveguide.ambient.n
        return 1.0


@dataclass
class ValidationIssue:
    severity: Literal["error", "warning"]
    code: str
    message: str


def fov_k_xy_samples(spec: LayoutSpec, n_ambient: float = 1.0) -> np.ndarray:
    """Return sampled in-plane normalized wavevectors ``(N, 2)`` for the configured FOV grid."""
    fx = np.linspace(spec.source.fov_deg.x[0], spec.source.fov_deg.x[1], spec.source.fov_deg.n[0])
    fy = np.linspace(spec.source.fov_deg.y[0], spec.source.fov_deg.y[1], spec.source.fov_deg.n[1])
    gx, gy = np.meshgrid(fx, fy, indexing="xy")
    tx = np.tan(np.deg2rad(gx.ravel()))
    ty = np.tan(np.deg2rad(gy.ravel()))
    norm = np.sqrt(1.0 + tx * tx + ty * ty)
    kx = n_ambient * tx / norm
    ky = n_ambient * ty / norm
    return np.stack([kx, ky], axis=-1)


def find_best_closure_orders(
    couplers: List[Coupler],
    wavelength_um: float,
) -> Tuple[Tuple[int, ...], np.ndarray]:
    """Find the non-zero diffraction order combination minimizing ``||sum m_i K_i||``.

    Uses each coupler's configured non-zero orders (from ``orders.R`` / ``orders.T``)
    when available, falling back to ``(+1, -1)``. Prefers positive orders on ties.
    """
    candidates_per_coupler: List[List[int]] = []
    for c in couplers:
        configured = sorted(
            {m for m in (*c.spec.orders.R, *c.spec.orders.T) if m != 0},
            key=lambda m: (abs(m), -m),
        )
        candidates_per_coupler.append(configured if configured else [1, -1])

    best_orders: Tuple[int, ...] = tuple(opts[0] for opts in candidates_per_coupler)
    best_res = np.array([np.inf, np.inf], dtype=np.float64)
    best_norm = float("inf")

    for orders in product(*candidates_per_coupler):
        res = check_k_closure(
            [(c.period_um, c.orientation_deg, m) for c, m in zip(couplers, orders)],
            wavelength_um,
        )
        nrm = float(np.linalg.norm(res))
        if nrm < best_norm - 1e-12:
            best_norm = nrm
            best_orders = orders
            best_res = res
    return best_orders, best_res


def load_layout(path: Union[str, Path]) -> Layout:
    """Load and validate a YAML or JSON layout file into a runtime ``Layout``."""
    p = Path(path)
    text = p.read_text(encoding="utf-8")
    if p.suffix.lower() == ".json":
        raw = json.loads(text)
    else:
        raw = yaml.safe_load(text)
    return layout_from_dict(raw, base_dir=p.parent)


def layout_from_dict(data: Dict, base_dir: Optional[Union[str, Path]] = None) -> Layout:
    """Build a runtime ``Layout`` from a plain dictionary."""
    spec = LayoutSpec.model_validate(data)
    bdir = Path(base_dir) if base_dir is not None else None
    couplers = [
        Coupler(spec=cs, polygon=shape_from_spec(cs.shape, base_dir=bdir))
        for cs in spec.couplers
    ]
    input_pupil = shape_from_spec(spec.source.input_pupil, base_dir=bdir)
    outline = (
        shape_from_spec(spec.waveguide.outline, base_dir=bdir)
        if spec.waveguide.outline is not None
        else None
    )
    return Layout(
        spec=spec,
        couplers=couplers,
        input_pupil=input_pupil,
        outline=outline,
        base_dir=bdir,
    )


def dump_layout(layout: Layout, path: Union[str, Path]) -> None:
    """Serialize a ``Layout``'s specification back to YAML or JSON."""
    p = Path(path)
    data = layout.spec.model_dump(mode="json", by_alias=True, exclude_none=True)
    if p.suffix.lower() == ".json":
        p.write_text(json.dumps(data, indent=2), encoding="utf-8")
    else:
        p.write_text(yaml.safe_dump(data, sort_keys=False), encoding="utf-8")


def validate_layout(
    layout: Layout,
    k_closure_tol: float = 1e-3,
    area_tol: float = 1e-6,
) -> List[ValidationIssue]:
    """Run geometric and physical sanity checks on a resolved ``Layout``.

    Checks:
    1. Same-face coupler non-overlap.
    2. All couplers lie inside ``waveguide.outline`` (if provided).
    3. ``n_substrate > n_ambient``.
    4. k-vector closure (``K_IC + K_EPE + K_OC ≈ 0`` or ``K_IC + K_OC ≈ 0``).
    5. TIR confinement (``n_ambient < |k_xy| < n_substrate``) across sampled FOV & wavelengths.
    """
    issues: List[ValidationIssue] = []

    # 1. Same-face overlap check
    for face in ("top", "bottom"):
        face_couplers = [c for c in layout.couplers if c.face == face]
        for i in range(len(face_couplers)):
            for j in range(i + 1, len(face_couplers)):
                c1, c2 = face_couplers[i], face_couplers[j]
                overlap = c1.polygon.intersection(c2.polygon).area
                if overlap > area_tol:
                    issues.append(
                        ValidationIssue(
                            severity="error",
                            code="COUPLER_OVERLAP",
                            message=(
                                f"Couplers {c1.name!r} and {c2.name!r} on {face!r} face "
                                f"overlap by {overlap:.4f} mm^2"
                            ),
                        )
                    )

    # 2. Waveguide outline containment check
    if layout.outline is not None:
        for c in layout.couplers:
            outside_area = c.polygon.difference(layout.outline).area
            if outside_area > area_tol:
                issues.append(
                    ValidationIssue(
                        severity="error",
                        code="OUTSIDE_OUTLINE",
                        message=(
                            f"Coupler {c.name!r} extends {outside_area:.4f} mm^2 "
                            "outside waveguide outline"
                        ),
                    )
                )

    # 3. Refractive index check
    try:
        n_sub = layout.n_substrate
        n_amb = layout.n_ambient
    except ValueError as exc:
        issues.append(ValidationIssue("warning", "MATERIAL_UNRESOLVED", str(exc)))
        return issues

    if n_sub <= n_amb:
        issues.append(
            ValidationIssue(
                severity="error",
                code="INVALID_INDEX",
                message=f"n_substrate ({n_sub}) must exceed n_ambient ({n_amb}) for TIR",
            )
        )
        return issues

    # 4. k-vector closure & 5. TIR confinement checks
    ics = layout.couplers_by_role("IC")
    epes = layout.couplers_by_role("EPE")
    ocs = layout.couplers_by_role("OC")

    if not ics or not ocs:
        issues.append(
            ValidationIssue(
                severity="warning",
                code="INCOMPLETE_CHAIN",
                message="Layout should contain at least one IC and one OC for k-closure/TIR checks",
            )
        )
        return issues

    chain = [ics[0]] + ([epes[0]] if epes else []) + [ocs[0]]
    k_fov = fov_k_xy_samples(layout.spec, n_ambient=n_amb)

    for wl in layout.spec.source.wavelengths_um:
        best_orders, residual = find_best_closure_orders(chain, wl)
        res_norm = float(np.linalg.norm(residual))
        if res_norm > k_closure_tol:
            issues.append(
                ValidationIssue(
                    severity="error",
                    code="K_CLOSURE_FAILED",
                    message=(
                        f"At lambda={wl} um, k-vector loop does not close: "
                        f"best orders {best_orders} give residual {res_norm:.5f} > {k_closure_tol}"
                    ),
                )
            )

        # Trace FOV k-points through IC (and EPE) using the best closure orders
        k_curr = k_fov.copy()
        for step_idx, (coupler, order) in enumerate(zip(chain[:-1], best_orders[:-1])):
            k_curr = k_curr + order * coupler.k_vector(wl)
            k_mag = np.linalg.norm(k_curr, axis=-1)
            below_tir = int(np.sum(k_mag <= n_amb))
            above_sub = int(np.sum(k_mag >= n_sub))
            if below_tir > 0 or above_sub > 0:
                issues.append(
                    ValidationIssue(
                        severity="error",
                        code="TIR_VIOLATION",
                        message=(
                            f"At lambda={wl} um after {coupler.name!r} (order {order:+d}): "
                            f"{below_tir} FOV pts <= n_ambient ({n_amb}), "
                            f"{above_sub} FOV pts >= n_substrate ({n_sub}) "
                            f"(|k| range [{k_mag.min():.3f}, {k_mag.max():.3f}])"
                        ),
                    )
                )

    return issues
