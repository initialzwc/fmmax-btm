"""End-to-end minimal example: fmmax (RCWA) + Beam Tracing Method (BTM).

Simulates a 1D planar AR waveguide:
1. Uses `fmmax` (JAX CPU / Accelerate) to solve the out-coupler grating S-matrix
   and extract complex 2x2 Jones matrices for R_0 and T_{-1}.
2. Runs noise-free 2D polygon Beam Tracing (BTM) across the waveguide.
3. Plots and saves the Eyebox irradiance distribution (`eyebox_irradiance.png`).
"""

import os
import time

# Recommended on Apple Silicon (M-series) for stable & fast complex eigensolve
os.environ.setdefault("JAX_PLATFORMS", "cpu")

import matplotlib.pyplot as plt
import numpy as np
from shapely.geometry import box

from fmmax_btm import BeamPolygon, GratingRegion, GratingSpec, WaveguideBTM, solve_grating_1d_fmmax


def main() -> None:
    wavelength_um = 0.532
    period_um = 0.400
    n_sub = 1.7
    thickness_mm = 0.5

    # Guided mode normalized wavevector after +1 incoupling from normal incidence:
    # kx = lambda / Lambda = 0.532 / 0.400 = 1.33 (satisfies 1.0 < 1.33 < 1.7 TIR)
    kx_guided = wavelength_um / period_um
    kz_guided = float(np.sqrt(n_sub ** 2 - kx_guided ** 2))

    print("1. Solving grating Jones matrices via fmmax (JAX RCWA)...")
    t0 = time.perf_counter()
    spec = GratingSpec(
        period_um=period_um,
        duty_cycle=0.45,
        depth_um=0.120,
        n_ambient=1.0,
        n_substrate=n_sub,
        n_ridge=2.0,
        wavelength_um=wavelength_um,
        approximate_num_terms=21,
    )
    jones_table = solve_grating_1d_fmmax(
        spec=spec,
        inc_k_xy_norm=(kx_guided, 0.0),
        orders=(-1, 0, 1),
    )
    t_rcwa = time.perf_counter() - t0

    j_r0 = jones_table["R"][0]
    j_tm1 = jones_table["T"][-1]
    print(f"   RCWA solve time: {t_rcwa:.3f} s")
    print(f"   |J_R0|  (0th-order TIR reflection): {np.linalg.norm(j_r0):.4f}")
    print(f"   |J_T-1| (-1st-order outcoupling):   {np.linalg.norm(j_tm1):.4f}")

    # Cache LUT lookup for the outcoupler grating
    def outcoupler_jones(k_xy: np.ndarray, order: int, mode: str) -> np.ndarray:
        if mode in jones_table and order in jones_table[mode]:
            return jones_table[mode][order]
        return np.zeros((2, 2), dtype=np.complex128)

    # 2. Build waveguide & gratings
    wg = WaveguideBTM(
        thickness_mm=thickness_mm,
        n_substrate=n_sub,
        n_ambient=1.0,
        wavelength_um=wavelength_um,
        max_bounces=40,
        min_flux_ratio=1e-5,
    )

    outcoupler = GratingRegion(
        name="outcoupler",
        polygon=box(4.0, -6.0, 22.0, 6.0),
        z_plane=thickness_mm,
        period_um=period_um,
        grating_angle_deg=0.0,
        orders_r=(0,),
        orders_t=(-1,),
        jones_fn=outcoupler_jones,
        is_outcoupler=True,
    )
    wg.add_grating(outcoupler)

    # Initial incoupled beam polygon (3mm x 3mm) starting at z = 0.0
    init_beam = BeamPolygon(
        polygon=box(-1.5, -1.5, 1.5, 1.5),
        k_vec=np.array([kx_guided, 0.0, kz_guided], dtype=np.float64),
        jones=np.array([1.0 + 0.0j, 0.0 + 0.0j], dtype=np.complex128),  # TE polarized
        z_plane=0.0,
        opl=0.0,
    )

    # 3. Run Beam Tracing Method (BTM)
    print("2. Running vectorized Beam Tracing Method (BTM)...")
    t1 = time.perf_counter()
    eyebox_bounds = (4.0, -6.0, 22.0, 6.0)
    irr, n_seg = wg.trace(
        initial_beams=[init_beam],
        eyebox_bounds=eyebox_bounds,
        eyebox_res=(90, 60),
        eye_relief_mm=15.0,
        coherent=False,
    )
    t_btm = time.perf_counter() - t1
    print(f"   BTM trace time: {t_btm * 1000:.2f} ms | Segments traced: {n_seg}")
    print(f"   Peak Eyebox irradiance: {irr.max():.4f} | Mean: {irr.mean():.4f}")

    # 4. Plot & save Eyebox irradiance
    fig, ax = plt.subplots(figsize=(7, 4.5))
    im = ax.imshow(
        irr,
        origin="lower",
        extent=[eyebox_bounds[0], eyebox_bounds[2], eyebox_bounds[1], eyebox_bounds[3]],
        cmap="inferno",
        aspect="auto",
    )
    ax.set_title("Eyebox Irradiance (fmmax RCWA + BTM)")
    ax.set_xlabel("x [mm]")
    ax.set_ylabel("y [mm]")
    plt.colorbar(im, ax=ax, label="Normalized Irradiance")
    plt.tight_layout()
    plt.savefig("eyebox_irradiance.png", dpi=150)
    print("3. Saved eyebox_irradiance.png")


if __name__ == "__main__":
    main()
