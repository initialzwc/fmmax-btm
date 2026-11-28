"""Pydantic v2 configuration schemas for 1D AR waveguide layouts."""

from __future__ import annotations

from typing import Dict, List, Literal, Optional, Tuple, Union

from pydantic import BaseModel, Field, model_validator


class UnitsSpec(BaseModel):
    length: Literal["mm"] = "mm"
    grating: Literal["um"] = "um"


class MaterialRef(BaseModel):
    """Material reference: constant refractive index (n, k) or named material model."""

    n: Optional[float] = Field(default=None, gt=0.0)
    k: float = Field(default=0.0, ge=0.0)
    material: Optional[str] = None
    model: Optional[Literal["constant", "csv", "sellmeier", "refractiveindex"]] = None
    file: Optional[str] = None

    @model_validator(mode="after")
    def _check_source(self) -> "MaterialRef":
        if self.n is None and self.material is None and self.file is None:
            raise ValueError("MaterialRef requires at least one of 'n', 'material', or 'file'")
        return self


class CircleSpec(BaseModel):
    center: Tuple[float, float]
    radius: float = Field(gt=0.0)
    n_seg: int = Field(default=128, ge=16)


class RectSpec(BaseModel):
    bounds: Optional[Tuple[float, float, float, float]] = None
    center: Optional[Tuple[float, float]] = None
    size: Optional[Tuple[float, float]] = None

    @model_validator(mode="after")
    def _check_rect(self) -> "RectSpec":
        if self.bounds is None and (self.center is None or self.size is None):
            raise ValueError("RectSpec requires either 'bounds' or both 'center' and 'size'")
        return self


class ShapeSpec(BaseModel):
    """Arbitrary 2D shape specification (inline geometry or external CAD/GIS file)."""

    polygon: Optional[List[Tuple[float, float]]] = None
    circle: Optional[CircleSpec] = None
    rect: Optional[Union[RectSpec, Tuple[float, float, float, float]]] = None
    wkt: Optional[str] = None
    file: Optional[str] = None
    gds: Optional[str] = None
    layer: Optional[Union[str, int]] = None
    datatype: int = 0
    feature: Optional[str] = None
    cell: Optional[str] = None
    unit_scale: Optional[float] = Field(default=None, gt=0.0)

    @model_validator(mode="after")
    def _check_single_source(self) -> "ShapeSpec":
        sources = [
            name
            for name in ("polygon", "circle", "rect", "wkt", "file", "gds")
            if getattr(self, name) is not None
        ]
        if len(sources) != 1:
            raise ValueError(
                f"ShapeSpec must specify exactly one of polygon/circle/rect/wkt/file/gds; got {sources}"
            )
        if self.gds is not None and self.layer is None:
            raise ValueError("ShapeSpec with 'gds' requires 'layer'")
        return self


class CoatingLayerSpec(BaseModel):
    material: MaterialRef
    thickness_um: float = Field(gt=0.0)


class ProfileSpec(BaseModel):
    """1D grating cross-section profile specification."""

    type: Literal["binary", "slanted", "trapezoid", "blazed", "multilevel"] = "binary"
    ridge: MaterialRef = Field(default_factory=lambda: MaterialRef(n=2.0))
    groove: Optional[MaterialRef] = None  # Defaults to ambient
    depth_um: float = Field(default=0.100, ge=0.0)
    duty: float = Field(default=0.5, gt=0.0, lt=1.0)
    slant_deg: float = Field(default=0.0, gt=-85.0, lt=85.0)
    sidewall_deg: float = Field(default=90.0, gt=0.0, le=90.0)
    blaze_deg: Optional[float] = Field(default=None, gt=0.0, lt=85.0)
    levels: Optional[List[Tuple[float, float, float]]] = None  # (x0_frac, x1_frac, height_um)
    residual_um: float = Field(default=0.0, ge=0.0)
    n_slices: int = Field(default=12, ge=1)
    coatings: List[CoatingLayerSpec] = Field(default_factory=list)


class GradientZoneSpec(BaseModel):
    shape: ShapeSpec
    value: float


class GradientFieldSpec(BaseModel):
    """Spatial variation specification for a single grating parameter (e.g. depth_um, duty)."""

    type: Literal["constant", "linear", "radial", "poly2d", "grid", "zones"]
    # constant
    value: Optional[float] = None
    # linear: along axis_deg, from [s0, v0] to [s1, v1]
    axis_deg: float = 0.0
    from_pt: Optional[Tuple[float, float]] = Field(default=None, alias="from")
    to_pt: Optional[Tuple[float, float]] = Field(default=None, alias="to")
    clamp: bool = True
    # radial
    center: Optional[Tuple[float, float]] = None
    r_values: Optional[List[Tuple[float, float]]] = None
    # poly2d
    origin: Tuple[float, float] = (0.0, 0.0)
    coeffs: Optional[Dict[str, float]] = None  # e.g. {"0,0": 0.1, "1,0": 0.005}
    # grid
    file: Optional[str] = None
    method: Literal["linear", "nearest"] = "linear"
    # zones
    zones: Optional[List[GradientZoneSpec]] = None
    default: Optional[float] = None

    model_config = {"populate_by_name": True}


class TilingSpec(BaseModel):
    cell_mm: float = Field(default=0.5, gt=0.0)
    quantize: Dict[str, float] = Field(default_factory=dict)
    max_tiles: int = Field(default=2000, ge=1)


class OrdersSpec(BaseModel):
    R: List[int] = Field(default_factory=lambda: [0])
    T: List[int] = Field(default_factory=lambda: [0])


class CouplerSpec(BaseModel):
    """Specification for an IC, EPE, or OC 1D grating coupler."""

    name: str
    role: Literal["IC", "EPE", "OC"]
    face: Literal["top", "bottom"] = "bottom"
    shape: ShapeSpec
    period_um: float = Field(gt=0.0)
    orientation_deg: Optional[float] = None
    groove_angle_deg: Optional[float] = None
    profile: ProfileSpec = Field(default_factory=ProfileSpec)
    gradient: Dict[str, GradientFieldSpec] = Field(default_factory=dict)
    tiling: Optional[TilingSpec] = None
    orders: OrdersSpec = Field(default_factory=OrdersSpec)

    @model_validator(mode="after")
    def _resolve_orientation(self) -> "CouplerSpec":
        if self.orientation_deg is None and self.groove_angle_deg is None:
            raise ValueError(
                f"Coupler {self.name!r} must specify 'orientation_deg' (K-vector angle) "
                "or 'groove_angle_deg' (groove line angle)"
            )
        if self.orientation_deg is not None and self.groove_angle_deg is not None:
            raise ValueError(
                f"Coupler {self.name!r} cannot specify both 'orientation_deg' and 'groove_angle_deg'"
            )
        if self.orientation_deg is None:
            self.orientation_deg = float(self.groove_angle_deg) + 90.0  # type: ignore[arg-type]
        return self


class WaveguideSpec(BaseModel):
    thickness: float = Field(gt=0.0, description="Waveguide thickness in mm")
    substrate: MaterialRef = Field(default_factory=lambda: MaterialRef(n=1.7))
    ambient: MaterialRef = Field(default_factory=lambda: MaterialRef(n=1.0))
    outline: Optional[ShapeSpec] = None


class FovSpec(BaseModel):
    x: Tuple[float, float]
    y: Tuple[float, float]
    n: Tuple[int, int] = (3, 3)

    @model_validator(mode="after")
    def _check_fov(self) -> "FovSpec":
        if self.x[1] < self.x[0] or self.y[1] < self.y[0]:
            raise ValueError(f"FOV bounds must satisfy min <= max; got x={self.x}, y={self.y}")
        if self.n[0] < 1 or self.n[1] < 1:
            raise ValueError(f"FOV sample counts must be >= 1; got n={self.n}")
        return self


class SourceSpec(BaseModel):
    wavelengths_um: List[float] = Field(min_length=1)
    fov_deg: FovSpec
    polarization: Literal["unpolarized", "TE", "TM", "s", "p"] = "unpolarized"
    input_pupil: ShapeSpec


class EyeboxSpec(BaseModel):
    center: Tuple[float, float]
    size: Tuple[float, float]
    eye_relief: float = Field(gt=0.0)
    pupil_diameter: float = Field(default=4.0, gt=0.0)
    sampling: Tuple[int, int] = (11, 11)

    @model_validator(mode="after")
    def _check_size(self) -> "EyeboxSpec":
        if self.size[0] <= 0.0 or self.size[1] <= 0.0:
            raise ValueError(f"Eyebox size must be positive, got {self.size}")
        if self.sampling[0] < 1 or self.sampling[1] < 1:
            raise ValueError(f"Eyebox sampling must be >= 1, got {self.sampling}")
        return self


class LayoutSpec(BaseModel):
    """Top-level AR waveguide simulation layout specification."""

    units: UnitsSpec = Field(default_factory=UnitsSpec)
    waveguide: WaveguideSpec
    source: SourceSpec
    couplers: List[CouplerSpec] = Field(min_length=1)
    eyebox: EyeboxSpec

    @model_validator(mode="after")
    def _check_unique_names(self) -> "LayoutSpec":
        names = [c.name for c in self.couplers]
        if len(names) != len(set(names)):
            raise ValueError(f"Duplicate coupler names found: {names}")
        return self
