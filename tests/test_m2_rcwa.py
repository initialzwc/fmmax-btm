"""Unit tests for M2: materials, 1D profiles, normalized bidirectional RCWA, and HDF5 cache."""

from __future__ import annotations

import os
from pathlib import Path

os.environ.setdefault("JAX_PLATFORMS", "cpu")

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pytest

from fmmax_btm import (
    MATERIALS,
    JonesCache,
    build_stack,
    energy_check,
    load_layout,
    plot_profile,
    reciprocity_check,
    resolve_material,
    solve_1d,
)
from fmmax_btm.config import MaterialRef, ProfileSpec
from fmmax_btm.grating.profiles import binary, blazed, multilevel, slanted, trapezoid
from fmmax_btm.materials import from_csv

REPO_ROOT = Path(__file__).resolve().parents[1]
EXAMPLE_YAML = REPO_ROOT / "examples" / "layout_1d_3grating.yaml"


class TestMaterials:
    def test_builtin_sellmeier_and_csv(self, tmp_path: Path) -> None:
        # Fused silica at 532 nm is ~1.4607; N-SF6 is ~1.816
        assert MATERIALS["SiO2"].n(0.532).real == pytest.approx(1.4607, abs=2e-3)
        assert MATERIALS["N-SF6"].n(0.532).real == pytest.approx(1.816, abs=5e-3)

        csv_file = tmp_path / "custom.csv"
        csv_file.write_text("wl_um,n,k\n0.45,2.10,0.01\n0.65,1.90,0.00\n", encoding="utf-8")
        mat = from_csv(csv_file)
        assert mat.n(0.55).real == pytest.approx(2.00)
        assert mat.n(0.55).imag == pytest.approx(0.005)

        m_ref = resolve_material(MaterialRef(material="N-SF6"))
        assert m_ref.n(0.532).real > 1.8


class TestProfiles:
    def test_all_profile_builders_and_plot(self, tmp_path: Path) -> None:
        b = binary(0.5, 0.12, 2.0, 1.0, nx=64)
        assert len(b) == 1 and b[0].thickness_um == pytest.approx(0.12)

        s = slanted(0.5, 0.25, 30.0, 0.38, 2.0, 1.0, nx=64, n_slices=10)
        assert len(s) == 10
        assert sum(l.thickness_um for l in s) == pytest.approx(0.25)

        t = trapezoid(0.5, 0.15, 75.0, 0.40, 2.0, 1.0, nx=64, n_slices=8)
        assert len(t) == 8

        bl = blazed(0.18, 0.40, 2.0, 1.0, nx=64, n_slices=8)
        assert len(bl) == 8

        ml = multilevel([(0.0, 0.5, 0.10), (0.5, 0.8, 0.20)], 2.0, 1.0, nx=64)
        assert len(ml) == 2
        assert sum(l.thickness_um for l in ml) == pytest.approx(0.20)

        spec = ProfileSpec(type="slanted", depth_um=0.2, duty=0.5, slant_deg=25.0, residual_um=0.03)
        stack = build_stack(spec, period_um=0.38, wavelength_um=0.532, params={"depth_um": 0.15})
        assert sum(l.thickness_um for l in stack) == pytest.approx(0.18)

        fig = plot_profile(stack, 0.38)
        out = tmp_path / "profile.png"
        fig.savefig(out)
        plt.close(fig)
        assert out.exists() and out.stat().st_size > 1000


class TestRCWA1D:
    @pytest.mark.parametrize("incidence", ["ambient", "substrate"])
    def test_fresnel_flat_interface_exact(self, incidence: str) -> None:
        n_sub, n_amb = 1.7, 1.0
        kx, ky = 0.45, 0.30
        resp = solve_1d(
            stack=[],
            period_um=0.40,
            wavelength_um=0.532,
            k_xy_local=(kx, ky),
            n_substrate=n_sub,
            n_ambient=n_amb,
            incidence=incidence,
            orders=(0,),
            n_terms=7,
        )
        n1 = n_amb if incidence == "ambient" else n_sub
        n2 = n_sub if incidence == "ambient" else n_amb
        kz1 = np.sqrt(n1**2 - kx**2 - ky**2)
        kz2 = np.sqrt(n2**2 - kx**2 - ky**2)
        c1, c2 = kz1 / n1, kz2 / n2
        rs = (n1 * c1 - n2 * c2) / (n1 * c1 + n2 * c2)
        rp = (n2 * c1 - n1 * c2) / (n2 * c1 + n1 * c2)

        jr = resp["R"][0].J_sp
        jt = resp["T"][0].J_sp
        # Off-diagonal cross-polarization must be zero for flat isotropic interface
        assert abs(jr[0, 1]) < 1e-10 and abs(jr[1, 0]) < 1e-10
        assert abs(jt[0, 1]) < 1e-10 and abs(jt[1, 0]) < 1e-10
        assert abs(jr[0, 0]) ** 2 == pytest.approx(rs**2, abs=1e-10)
        assert abs(jr[1, 1]) ** 2 == pytest.approx(rp**2, abs=1e-10)
        assert energy_check(resp)["max_err"] < 1e-10

    def test_energy_conservation_and_symmetry(self) -> None:
        # 1. Symmetric binary grating at normal ambient incidence: +1 and -1 efficiencies must match
        stack_bin = binary(0.5, 0.14, 2.0, 1.0, nx=128)
        resp_bin = solve_1d(
            stack=stack_bin,
            period_um=0.38,
            wavelength_um=0.532,
            k_xy_local=(0.0, 0.0),
            n_substrate=1.8,
            n_ambient=1.0,
            incidence="ambient",
            orders=None,
            n_terms=15,
        )
        assert energy_check(resp_bin)["max_err"] < 1e-10
        np.testing.assert_allclose(resp_bin["T"][1].eff, resp_bin["T"][-1].eff, atol=1e-9)

        # 2. Slanted grating breaks +1/-1 symmetry & conserves energy (conical substrate incidence)
        stack_sl = slanted(0.5, 0.25, 30.0, 0.38, 2.0, 1.0, nx=128, n_slices=10)
        resp_sl_amb = solve_1d(
            stack=stack_sl,
            period_um=0.38,
            wavelength_um=0.532,
            k_xy_local=(0.0, 0.0),
            n_substrate=1.8,
            n_ambient=1.0,
            incidence="ambient",
            orders=None,
            n_terms=15,
        )
        assert energy_check(resp_sl_amb)["max_err"] < 1e-10
        assert abs(resp_sl_amb["T"][1].eff[0, 0] - resp_sl_amb["T"][-1].eff[0, 0]) > 0.05

        resp_sl_sub = solve_1d(
            stack=stack_sl,
            period_um=0.38,
            wavelength_um=0.532,
            k_xy_local=(1.25, 0.35),
            n_substrate=1.8,
            n_ambient=1.0,
            incidence="substrate",
            orders=None,
            n_terms=15,
        )
        assert energy_check(resp_sl_sub)["max_err"] < 1e-10

    def test_reciprocity(self) -> None:
        stack_sl = slanted(0.45, 0.20, 25.0, 0.38, 2.0, 1.0, nx=128, n_slices=8)
        err_t = reciprocity_check(
            stack=stack_sl,
            period_um=0.38,
            wavelength_um=0.532,
            k_xy_local=(0.05, 0.02),
            order=1,
            mode="T",
            n_substrate=1.8,
            n_ambient=1.0,
            incidence="ambient",
            n_terms=15,
        )
        assert err_t < 5e-4


class TestJonesCache:
    def test_cache_hits_and_hdf5_roundtrip(self, tmp_path: Path) -> None:
        layout = load_layout(EXAMPLE_YAML)
        oc = layout.coupler_by_name("OC")
        cache = JonesCache()

        k_global = np.array([1.2124, 0.7000])
        r1 = cache.get_or_solve(
            coupler=oc,
            wavelength_um=0.532,
            k_xy_global=k_global,
            incidence="substrate",
            n_substrate=layout.n_substrate,
            n_ambient=layout.n_ambient,
            params={"depth_um": 0.09},
            orders=(0, 1),
            n_terms=11,
        )
        assert cache.misses == 1 and cache.hits == 0

        r2 = cache.get_or_solve(
            coupler=oc,
            wavelength_um=0.532,
            k_xy_global=k_global,
            incidence="substrate",
            n_substrate=layout.n_substrate,
            n_ambient=layout.n_ambient,
            params={"depth_um": 0.09},
            orders=(0, 1),
            n_terms=11,
        )
        assert cache.misses == 1 and cache.hits == 1
        np.testing.assert_allclose(r1["T"][1].J_sp, r2["T"][1].J_sp)

        h5_path = tmp_path / "jones_cache.h5"
        cache.save(h5_path)
        loaded = JonesCache.load(h5_path)
        assert len(loaded) == 1

        r3 = loaded.get_or_solve(
            coupler=oc,
            wavelength_um=0.532,
            k_xy_global=k_global,
            incidence="substrate",
            n_substrate=layout.n_substrate,
            n_ambient=layout.n_ambient,
            params={"depth_um": 0.09},
            orders=(0, 1),
            n_terms=11,
        )
        assert loaded.hits == 1 and loaded.misses == 0
        np.testing.assert_allclose(r1["T"][1].J_sp, r3["T"][1].J_sp, atol=1e-14)
        np.testing.assert_allclose(r1["R"][0].J_sp, r3["R"][0].J_sp, atol=1e-14)
