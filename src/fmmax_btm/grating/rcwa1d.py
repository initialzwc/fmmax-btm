"""Power-normalized, bidirectional 1D RCWA solver in the s/p polarization basis via fmmax."""

from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache
from typing import Dict, Literal, Optional, Sequence, Tuple

import jax
import jax.numpy as jnp
import numpy as np
from fmmax import basis, fields, fmm, scattering

from fmmax_btm.geometry.frames import sp_basis
from fmmax_btm.grating.profiles import Layer1D


@dataclass(frozen=True)
class OrderResponse:
    """Power-normalized diffraction response for a single 1D order ``m`` in the (s, p) basis."""

    m: int
    k_xy_local: np.ndarray  # shape (2,), normalized (kx/k0, ky/k0) in grating local frame
    kz: float  # positive real kz/k0 if propagating, 0.0 if evanescent
    propagating: bool
    J_sp: np.ndarray  # shape (2, 2) complex128; |J_sp[out, in]|^2 == diffraction efficiency
    eff: np.ndarray  # shape (2, 2) float64; [[s->s, p->s], [s->p, p->p]]


def expansion_1d(n_terms: int = 21) -> basis.Expansion:
    """Create a strictly 1D Fourier expansion with harmonics ``(m, 0)`` only."""
    half = max(1, (int(n_terms) - 1) // 2)
    m_arr = np.arange(-half, half + 1, dtype=np.int32)
    coeffs = np.stack([m_arr, np.zeros_like(m_arr)], axis=-1)
    return basis.Expansion(basis_coefficients=coeffs)


def _extract_mode_efields_jax(
    solve_res: fmm.LayerSolveResult,
    forward: bool,
    num_terms: int,
) -> jnp.ndarray:
    """JAX-traceable extraction of E-field vectors ``(num_terms, 3, 2)`` for all harmonics."""
    eye = jnp.eye(2 * num_terms, dtype=jnp.complex128)
    zeros = jnp.zeros_like(eye)
    ef, _ = fields.fields_from_wave_amplitudes(
        eye if forward else zeros,
        zeros if forward else eye,
        solve_res,
    )
    ex, ey, ez = ef[0], ef[1], ef[2]
    idx_arr = jnp.arange(num_terms)
    col0 = jnp.stack([ex[idx_arr, idx_arr], ey[idx_arr, idx_arr], ez[idx_arr, idx_arr]], axis=-1)
    col1 = jnp.stack(
        [
            ex[idx_arr, idx_arr + num_terms],
            ey[idx_arr, idx_arr + num_terms],
            ez[idx_arr, idx_arr + num_terms],
        ],
        axis=-1,
    )
    return jnp.stack([col0, col1], axis=-1)  # (num_terms, 3, 2)


@lru_cache(maxsize=64)
def _get_jit_rcwa_kernel(
    n_terms: int,
    layer_shapes: Tuple[int, ...],
    formulation: fmm.Formulation,
    incidence: str,
):
    """Compile and cache a JAX-JIT 1D RCWA kernel for a fixed stack structure."""
    exp = expansion_1d(n_terms)
    num_terms = exp.num_terms
    n_layers = len(layer_shapes)

    @jax.jit
    def _kernel(
        wl: jnp.ndarray,
        period_um: jnp.ndarray,
        kx_in: jnp.ndarray,
        ky_in: jnp.ndarray,
        n_sub: jnp.ndarray,
        n_amb: jnp.ndarray,
        eps_layers: Tuple[jnp.ndarray, ...],
        thk_layers: Tuple[jnp.ndarray, ...],
    ):
        k0 = 2.0 * jnp.pi / wl
        in_plane_k = k0 * jnp.stack([kx_in, ky_in])
        lat = basis.LatticeVectors(
            u=jnp.stack([period_um, jnp.asarray(0.0, dtype=jnp.float64)]),
            v=jnp.stack([jnp.asarray(0.0, dtype=jnp.float64), period_um]),
        )

        solve_sub = fmm.eigensolve_isotropic_media(
            wavelength=wl,
            in_plane_wavevector=in_plane_k,
            primitive_lattice_vectors=lat,
            permittivity=jnp.full((1, 1), n_sub * n_sub, dtype=jnp.complex128),
            expansion=exp,
            formulation=formulation,
        )
        solve_amb = fmm.eigensolve_isotropic_media(
            wavelength=wl,
            in_plane_wavevector=in_plane_k,
            primitive_lattice_vectors=lat,
            permittivity=jnp.full((1, 1), n_amb * n_amb, dtype=jnp.complex128),
            expansion=exp,
            formulation=formulation,
        )

        layer_results = [solve_sub]
        thicknesses = [jnp.asarray(0.0, dtype=jnp.float64)]
        for i in range(n_layers):
            layer_results.append(
                fmm.eigensolve_isotropic_media(
                    wavelength=wl,
                    in_plane_wavevector=in_plane_k,
                    primitive_lattice_vectors=lat,
                    permittivity=eps_layers[i],
                    expansion=exp,
                    formulation=formulation,
                )
            )
            thicknesses.append(thk_layers[i])
        layer_results.append(solve_amb)
        thicknesses.append(jnp.asarray(0.0, dtype=jnp.float64))

        s_mat = scattering.stack_s_matrix(
            layer_solve_results=layer_results,
            layer_thicknesses=thicknesses,
            force_x64_solve=True,
        )

        if incidence == "substrate":
            s_r = s_mat.s21
            s_t = s_mat.s11
            e_in_all = _extract_mode_efields_jax(solve_sub, True, num_terms)
            e_r_all = _extract_mode_efields_jax(solve_sub, False, num_terms)
            e_t_all = _extract_mode_efields_jax(solve_amb, True, num_terms)
        else:
            s_r = s_mat.s12
            s_t = s_mat.s22
            e_in_all = _extract_mode_efields_jax(solve_amb, False, num_terms)
            e_r_all = _extract_mode_efields_jax(solve_amb, True, num_terms)
            e_t_all = _extract_mode_efields_jax(solve_sub, False, num_terms)

        return s_r, s_t, e_in_all, e_r_all, e_t_all

    return _kernel


def _sp_transform_matrix(e_modes_3x2: np.ndarray, k_vec: np.ndarray) -> np.ndarray:
    """Build 2x2 matrix mapping fmmax eigenmode amplitudes -> physical (E_s, E_p)."""
    e_s, e_p = sp_basis(k_vec)
    basis_2x3 = np.stack([e_s, e_p], axis=0)  # (2, 3)
    return basis_2x3 @ e_modes_3x2  # (2, 2)


def _s_block(s_mat: np.ndarray, idx_out: int, idx_in: int, num_terms: int) -> np.ndarray:
    return np.array(
        [
            [s_mat[idx_out, idx_in], s_mat[idx_out, idx_in + num_terms]],
            [s_mat[idx_out + num_terms, idx_in], s_mat[idx_out + num_terms, idx_in + num_terms]],
        ],
        dtype=np.complex128,
    )


def solve_1d(
    stack: Sequence[Layer1D],
    period_um: float,
    wavelength_um: float,
    k_xy_local: Tuple[float, float] | np.ndarray,
    n_substrate: float = 1.7,
    n_ambient: float = 1.0,
    incidence: Literal["substrate", "ambient"] = "substrate",
    orders: Optional[Sequence[int]] = None,
    n_terms: int = 21,
    formulation: fmm.Formulation = fmm.Formulation.FFT,
) -> Dict[str, Dict[int, OrderResponse]]:
    """Solve a 1D multi-layer grating stack and return power-normalized (s, p) Jones matrices.

    Layer ordering is ``substrate (z < 0) -> stack[0..L-1] -> ambient (z > H)``.

    Args:
        stack: Sequence of ``Layer1D`` slices from substrate side to ambient side.
        period_um: Grating period along local x in microns.
        wavelength_um: Vacuum wavelength in microns.
        k_xy_local: Normalized incident in-plane wavevector ``(kx/k0, ky/k0)`` in grating frame.
        n_substrate: Real refractive index of the substrate half-space.
        n_ambient: Real refractive index of the ambient half-space.
        incidence: Which half-space the incident plane wave arrives from.
        orders: Diffraction orders ``m`` to return. If ``None``, returns all orders in expansion.
        n_terms: Approximate number of 1D Fourier harmonics ``(m, 0)``.
        formulation: ``fmmax`` FMM formulation (default ``FFT``).

    Returns:
        ``{"R": {m: OrderResponse}, "T": {m: OrderResponse}}``.
    """
    jax.config.update("jax_enable_x64", True)

    kx_in, ky_in = float(k_xy_local[0]), float(k_xy_local[1])
    n_inc = float(n_substrate if incidence == "substrate" else n_ambient)
    n_tr = float(n_ambient if incidence == "substrate" else n_substrate)

    kz_in_sq = n_inc * n_inc - (kx_in * kx_in + ky_in * ky_in)
    if kz_in_sq <= 0.0:
        raise ValueError(
            f"Incident wavevector ({kx_in:.4f}, {ky_in:.4f}) is evanescent in {incidence} (n={n_inc})"
        )
    kz_in = float(np.sqrt(kz_in_sq))

    exp = expansion_1d(n_terms)
    num_terms = exp.num_terms
    coeffs = np.asarray(exp.basis_coefficients)  # (num_terms, 2)
    m_to_idx = {int(coeffs[i, 0]): i for i in range(num_terms)}
    idx_inc = m_to_idx[0]

    min_nx, _ = basis.min_array_shape_for_expansion(exp)
    eps_layers_list = []
    thk_layers_list = []
    layer_shapes_list = []
    for layer in stack:
        eps_1d = np.asarray(layer.eps_x, dtype=np.complex128)
        if eps_1d.size == 1:
            eps_2d = jnp.full((1, 1), eps_1d.ravel()[0], dtype=jnp.complex128)
            layer_shapes_list.append(1)
        else:
            if eps_1d.size < min_nx:
                x_old = np.linspace(0.0, 1.0, eps_1d.size, endpoint=False)
                x_new = np.linspace(0.0, 1.0, min_nx, endpoint=False)
                eps_1d = np.interp(x_new, x_old, np.real(eps_1d)) + 1j * np.interp(
                    x_new, x_old, np.imag(eps_1d)
                )
            eps_2d = jnp.asarray(eps_1d[:, None], dtype=jnp.complex128)
            layer_shapes_list.append(int(eps_1d.size))
        eps_layers_list.append(eps_2d)
        thk_layers_list.append(jnp.asarray(layer.thickness_um, dtype=jnp.float64))

    kernel = _get_jit_rcwa_kernel(n_terms, tuple(layer_shapes_list), formulation, incidence)
    s_r_j, s_t_j, e_in_j, e_r_j, e_t_j = kernel(
        jnp.asarray(wavelength_um, dtype=jnp.float64),
        jnp.asarray(period_um, dtype=jnp.float64),
        jnp.asarray(kx_in, dtype=jnp.float64),
        jnp.asarray(ky_in, dtype=jnp.float64),
        jnp.asarray(n_substrate, dtype=jnp.float64),
        jnp.asarray(n_ambient, dtype=jnp.float64),
        tuple(eps_layers_list),
        tuple(thk_layers_list),
    )

    s_r = np.asarray(s_r_j)
    s_t = np.asarray(s_t_j)
    e_in_all = np.asarray(e_in_j)
    e_r_all = np.asarray(e_r_j)
    e_t_all = np.asarray(e_t_j)

    dir_in, dir_r, dir_t = (+1.0, -1.0, +1.0) if incidence == "substrate" else (-1.0, +1.0, -1.0)

    m_in = _sp_transform_matrix(e_in_all[idx_inc], np.array([kx_in, ky_in, dir_in * kz_in]))
    m_in_inv = np.linalg.inv(m_in)

    target_orders = list(m_to_idx.keys()) if orders is None else [int(m) for m in orders]
    k_g = wavelength_um / period_um

    result: Dict[str, Dict[int, OrderResponse]] = {"R": {}, "T": {}}
    for m in target_orders:
        kx_m = kx_in + m * k_g
        ky_m = ky_in
        k_xy_m = np.array([kx_m, ky_m], dtype=np.float64)
        k_sq = kx_m * kx_m + ky_m * ky_m

        if m not in m_to_idx:
            zeros_j = np.zeros((2, 2), dtype=np.complex128)
            zeros_e = np.zeros((2, 2), dtype=np.float64)
            result["R"][m] = OrderResponse(m, k_xy_m, 0.0, False, zeros_j, zeros_e)
            result["T"][m] = OrderResponse(m, k_xy_m, 0.0, False, zeros_j, zeros_e)
            continue

        idx_out = m_to_idx[m]

        # Reflection
        kz_r_sq = n_inc * n_inc - k_sq
        if kz_r_sq > 1e-12:
            kz_r = float(np.sqrt(kz_r_sq))
            m_r = _sp_transform_matrix(e_r_all[idx_out], np.array([kx_m, ky_m, dir_r * kz_r]))
            j_r = np.sqrt(kz_r / kz_in) * (m_r @ _s_block(s_r, idx_out, idx_inc, num_terms) @ m_in_inv)
            result["R"][m] = OrderResponse(m, k_xy_m, kz_r, True, j_r, np.abs(j_r) ** 2)
        else:
            result["R"][m] = OrderResponse(
                m, k_xy_m, 0.0, False, np.zeros((2, 2), dtype=np.complex128), np.zeros((2, 2))
            )

        # Transmission
        kz_t_sq = n_tr * n_tr - k_sq
        if kz_t_sq > 1e-12:
            kz_t = float(np.sqrt(kz_t_sq))
            m_t = _sp_transform_matrix(e_t_all[idx_out], np.array([kx_m, ky_m, dir_t * kz_t]))
            j_t = np.sqrt(kz_t / kz_in) * (m_t @ _s_block(s_t, idx_out, idx_inc, num_terms) @ m_in_inv)
            result["T"][m] = OrderResponse(m, k_xy_m, kz_t, True, j_t, np.abs(j_t) ** 2)
        else:
            result["T"][m] = OrderResponse(
                m, k_xy_m, 0.0, False, np.zeros((2, 2), dtype=np.complex128), np.zeros((2, 2))
            )

    return result


def solve_1d_batch(
    stack: Sequence[Layer1D],
    period_um: float,
    wavelength_um: float,
    k_xy_list: Sequence[Tuple[float, float]] | np.ndarray,
    n_substrate: float = 1.7,
    n_ambient: float = 1.0,
    incidence: Literal["substrate", "ambient"] = "substrate",
    orders: Optional[Sequence[int]] = None,
    n_terms: int = 21,
) -> list[Dict[str, Dict[int, OrderResponse]]]:
    """Solve a 1D grating stack over a batch of incident local wavevectors ``k_xy_list``."""
    return [
        solve_1d(
            stack=stack,
            period_um=period_um,
            wavelength_um=wavelength_um,
            k_xy_local=(float(k[0]), float(k[1])),
            n_substrate=n_substrate,
            n_ambient=n_ambient,
            incidence=incidence,
            orders=orders,
            n_terms=n_terms,
        )
        for k in k_xy_list
    ]


def energy_check(resp: Dict[str, Dict[int, OrderResponse]]) -> Dict[str, float]:
    """Sum diffraction efficiencies across all R and T orders for s and p incident polarizations.

    For a lossless grating solved with ``orders=None``, both ``total_s`` and ``total_p``
    must equal ``1.0`` (``max_err ~ 0``).
    """
    total_s = 0.0
    total_p = 0.0
    for mode in ("R", "T"):
        for r in resp[mode].values():
            if r.propagating:
                # Column 0 is s-polarized incidence, column 1 is p-polarized incidence
                total_s += float(r.eff[0, 0] + r.eff[1, 0])
                total_p += float(r.eff[0, 1] + r.eff[1, 1])
    return {
        "total_s": total_s,
        "total_p": total_p,
        "max_err": max(abs(1.0 - total_s), abs(1.0 - total_p)),
    }


def reciprocity_check(
    stack: Sequence[Layer1D],
    period_um: float,
    wavelength_um: float,
    k_xy_local: Tuple[float, float],
    order: int,
    mode: Literal["R", "T"] = "T",
    n_substrate: float = 1.7,
    n_ambient: float = 1.0,
    incidence: Literal["substrate", "ambient"] = "substrate",
    n_terms: int = 21,
) -> float:
    """Verify electromagnetic reciprocity between forward ``k_in -> k_out`` and reversed ``-k_out -> -k_in``.

    Returns the maximum difference in total efficiency between the forward and reversed paths.
    """
    fwd = solve_1d(
        stack, period_um, wavelength_um, k_xy_local, n_substrate, n_ambient, incidence, (order,), n_terms
    )[mode][order]
    if not fwd.propagating:
        raise ValueError(f"Order {order} ({mode}) is evanescent; cannot check reciprocity")

    rev_incidence: Literal["substrate", "ambient"] = (
        incidence if mode == "R" else ("ambient" if incidence == "substrate" else "substrate")
    )
    k_rev = (-float(fwd.k_xy_local[0]), -float(fwd.k_xy_local[1]))
    rev = solve_1d(
        stack, period_um, wavelength_um, k_rev, n_substrate, n_ambient, rev_incidence, (order,), n_terms
    )[mode][order]

    # Full 2x2 polarization efficiency matrix satisfies eff_fwd == eff_rev^T under Lorentz reciprocity
    return float(np.max(np.abs(fwd.eff - rev.eff.T)))
