"""fmmax-btm: AR waveguide simulation combining fmmax (RCWA) and Beam Tracing Method (BTM)."""

from fmmax_btm.btm_tracer import BeamPolygon, GratingRegion, WaveguideBTM
from fmmax_btm.rcwa_lut import GratingSpec, solve_grating_1d_fmmax

__all__ = [
    "BeamPolygon",
    "GratingRegion",
    "WaveguideBTM",
    "GratingSpec",
    "solve_grating_1d_fmmax",
]
