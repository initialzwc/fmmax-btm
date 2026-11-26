"""RCWA grating solver and Jones matrix lookup table (LUT) using fmmax.

Directly wraps `facebookresearch/fmmax` (installed via `pip install fmmax`)
to compute diffraction amplitudes and efficiencies of 1D surface-relief
gratings (SRGs) for AR waveguides.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Tuple

import jax
import jax.numpy as jnp
import numpy as np
from fmmax import basis, fmm, scattering


@dataclass
class GratingSpec:
    """Physical parameters for a 1D binary surface-relief grating (SRG)."""

    period_um: float = 0.400
    duty_cycle: float = 0.50
    depth_um: float = 0.150
    n_ambient: float = 1.0
    n_substrate: float = 1.7
    n_ridge: float = 2.0
    wavelength_um: float = 0.532
    approximate_num_terms: int = 21
    grid_nx: int = 128


def solve_grating_1d_fmmax(
    spec: GratingSpec,
    inc_k_xy_norm: Tuple[float, float] = (0.0, 0.0),
    orders: Tuple[int, ...] = (-1, 0, 1),
) -> Dict[str, Dict[int, np.ndarray]]:
    """Solve 1D binary grating S-matrix using fmmax and extract per-order 2x2 Jones matrices.

    Args:
        spec: Grating physical specification.
        inc_k_xy_norm: Normalized in-plane incident wavevector (kx/k0, ky/k0).
            For example, incidence from substrate at angle theta in x-z plane has
            inc_k_xy_norm = (n_substrate * sin(theta), 0.0).
        orders: Diffraction orders m along the grating periodicity axis (x) to extract.

    Returns:
        Dictionary {"R": {m: J_2x2}, "T": {m: J_2x2}} mapping mode ("R" or "T") and
        diffraction order m to a 2x2 complex amplitude transfer matrix.
    """
    # Enable float64/complex128 for numerically stable RCWA eigensolve on CPU/Accelerate
    jax.config.update("jax_enable_x64", True)

    wavelength = jnp.asarray(spec.wavelength_um, dtype=jnp.float64)
    # 1D grating periodic along x with period `period_um`, uniform along y
    primitive_lattice_vectors = basis.LatticeVectors(
        u=jnp.array([spec.period_um, 0.0]),
        v=jnp.array([0.0, spec.period_um]),
    )
    expansion = basis.generate_expansion(
        primitive_lattice_vectors=primitive_lattice_vectors,
        approximate_num_terms=spec.approximate_num_terms,
        truncation=basis.Truncation.CIRCULAR,
    )

    # Convert normalized (kx/k0, ky/k0) to fmmax in-plane wavevector (2*pi/lambda * k_norm)
    k0 = 2.0 * jnp.pi / wavelength
    in_plane_wavevector = k0 * jnp.array(inc_k_xy_norm, dtype=jnp.float64)

    min_nx, min_ny = basis.min_array_shape_for_expansion(expansion)
    nx = max(spec.grid_nx, min_nx)
    ny = max(1, min_ny)

    # Layer 0: Substrate (incident medium, semi-infinite)
    eps_sub = jnp.full((1, 1), spec.n_substrate ** 2, dtype=jnp.complex128)
    # Layer 1: 1D Grating ridge + ambient/groove (periodic along x, uniform along y)
    x_grid = jnp.linspace(0.0, 1.0, nx, endpoint=False)
    is_ridge = (x_grid < spec.duty_cycle).astype(jnp.float64)
    eps_grating_1d = (
        is_ridge * (spec.n_ridge ** 2) + (1.0 - is_ridge) * (spec.n_ambient ** 2)
    )
    eps_grating = jnp.broadcast_to(eps_grating_1d[:, None], (nx, ny)).astype(
        jnp.complex128
    )
    # Layer 2: Ambient (transmission medium, semi-infinite)
    eps_amb = jnp.full((1, 1), spec.n_ambient ** 2, dtype=jnp.complex128)

    formulation = fmm.Formulation.FFT
    solve_sub = fmm.eigensolve_isotropic_media(
        wavelength=wavelength,
        in_plane_wavevector=in_plane_wavevector,
        primitive_lattice_vectors=primitive_lattice_vectors,
        permittivity=eps_sub,
        expansion=expansion,
        formulation=formulation,
    )
    solve_grat = fmm.eigensolve_isotropic_media(
        wavelength=wavelength,
        in_plane_wavevector=in_plane_wavevector,
        primitive_lattice_vectors=primitive_lattice_vectors,
        permittivity=eps_grating,
        expansion=expansion,
        formulation=formulation,
    )
    solve_amb = fmm.eigensolve_isotropic_media(
        wavelength=wavelength,
        in_plane_wavevector=in_plane_wavevector,
        primitive_lattice_vectors=primitive_lattice_vectors,
        permittivity=eps_amb,
        expansion=expansion,
        formulation=formulation,
    )

    s_mat = scattering.stack_s_matrix(
        layer_solve_results=[solve_sub, solve_grat, solve_amb],
        layer_thicknesses=[
            jnp.asarray(0.0),
            jnp.asarray(spec.depth_um),
            jnp.asarray(0.0),
        ],
        force_x64_solve=True,
    )

    # Locate the (0, 0) incident index and (m, 0) diffracted indices in expansion
    coeffs = np.asarray(expansion.basis_coefficients)  # shape (num_terms, 2)
    num_terms = expansion.num_terms

    idx_inc = int(np.where((coeffs[:, 0] == 0) & (coeffs[:, 1] == 0))[0][0])
    s11 = np.asarray(s_mat.s11)  # Transmission (layer 0 -> layer 2)
    s21 = np.asarray(s_mat.s21)  # Reflection (layer 0 -> layer 0)

    result: Dict[str, Dict[int, np.ndarray]] = {"R": {}, "T": {}}
    for m in orders:
        matches = np.where((coeffs[:, 0] == m) & (coeffs[:, 1] == 0))[0]
        if len(matches) == 0:
            result["R"][m] = np.zeros((2, 2), dtype=np.complex128)
            result["T"][m] = np.zeros((2, 2), dtype=np.complex128)
            continue

        idx_out = int(matches[0])
        # Extract 2x2 polarization sub-blocks (TE/TM basis in fmmax)
        j_r = np.array(
            [
                [s21[idx_out, idx_inc], s21[idx_out, idx_inc + num_terms]],
                [s21[idx_out + num_terms, idx_inc], s21[idx_out + num_terms, idx_inc + num_terms]],
            ],
            dtype=np.complex128,
        )
        j_t = np.array(
            [
                [s11[idx_out, idx_inc], s11[idx_out, idx_inc + num_terms]],
                [s11[idx_out + num_terms, idx_inc], s11[idx_out + num_terms, idx_inc + num_terms]],
            ],
            dtype=np.complex128,
        )
        result["R"][m] = j_r
        result["T"][m] = j_t

    return result
