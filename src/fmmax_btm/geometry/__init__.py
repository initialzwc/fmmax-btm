"""Geometry utilities: coordinate frames, grating vectors, and spatial fields."""

from fmmax_btm.geometry.frames import (
    check_k_closure,
    grating_vector,
    rot2d,
    sp_basis,
    to_global_frame,
    to_grating_frame,
)
from fmmax_btm.geometry.gradient import (
    ParamField,
    build_param_fields,
    constant_field,
    field_from_spec,
    grid_field,
    linear_field,
    poly2d_field,
    radial_field,
    sample_fields,
    zones_field,
)
from fmmax_btm.geometry.synthesis import (
    KSpaceDesign,
    SynthesizedLayout,
    backtrace_oc_shape,
    kspace_from_directions,
    pupil_cone_oc_shape,
    solve_k_directions,
    sweep_fanout,
    synthesize_oc_epe,
)
from fmmax_btm.geometry.tiling import Tile, build_tile_index, tile_coupler

__all__ = [
    "KSpaceDesign",
    "ParamField",
    "SynthesizedLayout",
    "Tile",
    "backtrace_oc_shape",
    "build_param_fields",
    "build_tile_index",
    "check_k_closure",
    "constant_field",
    "field_from_spec",
    "grating_vector",
    "grid_field",
    "kspace_from_directions",
    "linear_field",
    "poly2d_field",
    "pupil_cone_oc_shape",
    "radial_field",
    "rot2d",
    "sample_fields",
    "solve_k_directions",
    "sp_basis",
    "sweep_fanout",
    "synthesize_oc_epe",
    "tile_coupler",
    "to_global_frame",
    "to_grating_frame",
    "zones_field",
]
