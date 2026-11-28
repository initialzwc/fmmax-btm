"""1D grating profiles, power-normalized RCWA solver, and HDF5 Jones cache."""

from fmmax_btm.grating.cache import JonesCache, make_param_key
from fmmax_btm.grating.profiles import (
    Layer1D,
    binary,
    blazed,
    build_stack,
    multilevel,
    plot_profile,
    slanted,
    trapezoid,
    with_residual_and_coating,
)
from fmmax_btm.grating.rcwa1d import (
    OrderResponse,
    energy_check,
    expansion_1d,
    reciprocity_check,
    solve_1d,
    solve_1d_batch,
)

__all__ = [
    "JonesCache",
    "Layer1D",
    "OrderResponse",
    "binary",
    "blazed",
    "build_stack",
    "energy_check",
    "expansion_1d",
    "make_param_key",
    "multilevel",
    "plot_profile",
    "reciprocity_check",
    "slanted",
    "solve_1d",
    "solve_1d_batch",
    "trapezoid",
    "with_residual_and_coating",
]
