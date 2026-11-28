"""End-to-end tests for M4 (BTM v2 tracer) and M5 (Eyebox pupil efficiency & uniformity)."""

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
    Tracer,
    eyebox_uniformity,
    fov_uniformity,
    load_layout,
    plot_pupil_efficiency,
    pupil_efficiency,
    stray_report,
)
from fmmax_btm.config import layout_from_dict

REPO_ROOT = Path(__file__).resolve().parents[1]
EXAMPLE_YAML = REPO_ROOT / "examples" / "layout_1d_3grating.yaml"


class TestTracerAndPupilEfficiency:
    def test_2grating_flux_conservation_and_eyebox_signal(self) -> None:
        """Simple 1D IC -> OC waveguide verifies energy conservation and non-zero Eyebox efficiency."""
        cfg = {
            "waveguide": {
                "thickness": 0.5,
                "substrate": {"n": 1.8},
                "ambient": {"n": 1.0},
                "outline": {"rect": [-5.0, -10.0, 30.0, 10.0]},
            },
            "source": {
                "wavelengths_um": [0.532],
                "fov_deg": {"x": [0.0, 0.0], "y": [0.0, 0.0], "n": [1, 1]},
                "polarization": "s",
                "input_pupil": {"rect": [-1.5, -1.5, 1.5, 1.5]},
            },
            "couplers": [
                {
                    "name": "IC",
                    "role": "IC",
                    "face": "bottom",
                    "shape": {"rect": [-2.0, -2.0, 2.0, 2.0]},
                    "period_um": 0.380,
                    "orientation_deg": 0.0,
                    "profile": {"type": "slanted", "ridge": {"n": 2.0}, "depth_um": 0.22, "duty": 0.5, "slant_deg": 25.0, "n_slices": 6},
                    "orders": {"R": [-1, 0, 1], "T": [-1, 0, 1]},
                },
                {
                    "name": "OC",
                    "role": "OC",
                    "face": "top",
                    "shape": {"rect": [4.0, -5.0, 24.0, 5.0]},
                    "period_um": 0.380,
                    "orientation_deg": 180.0,
                    "profile": {"type": "binary", "ridge": {"n": 2.0}, "depth_um": 0.08, "duty": 0.45},
                    "orders": {"R": [-1, 0, 1], "T": [-1, 0, 1]},
                },
            ],
            "eyebox": {
                "center": [12.0, 0.0],
                "size": [12.0, 6.0],
                "eye_relief": 15.0,
                "pupil_diameter": 4.0,
                "sampling": [7, 5],
            },
        }
        layout = layout_from_dict(cfg)
        result = Tracer(layout, max_bounces=40, min_flux_ratio=1e-5, n_terms=11).run()
        budget = stray_report(result)

        # Total accounted flux cannot exceed 1.0 (energy conservation!)
        assert budget["accounted_total"] <= 1.0 + 1e-4
        assert budget["eye_signal_ratio"] > 0.05

        pe = pupil_efficiency(result)
        assert pe.eta.shape == (1, 1, 1, 5, 7)
        assert pe.eta.max() > 0.002
        assert pe.eta.max() <= 1.0

    def test_3grating_gradient_e2e(self, tmp_path: Path) -> None:
        """Full 3-grating (IC + gradient EPE + gradient OC) simulation and plotting."""
        layout = load_layout(EXAMPLE_YAML)
        # Keep test fast: single wavelength & center FOV + coarser tiling
        layout.spec.source.wavelengths_um = [0.532]
        layout.spec.source.fov_deg.x = (0.0, 0.0)
        layout.spec.source.fov_deg.y = (0.0, 0.0)
        layout.spec.source.fov_deg.n = (1, 1)
        layout.spec.source.polarization = "s"
        layout.coupler_by_name("EPE").spec.tiling.cell_mm = 2.0
        layout.coupler_by_name("EPE").spec.tiling.quantize = {"depth_um": 0.02}
        layout.coupler_by_name("OC").spec.tiling.cell_mm = 2.0
        layout.coupler_by_name("OC").spec.tiling.quantize = {"depth_um": 0.02}

        result = Tracer(layout, max_bounces=100, min_flux_ratio=1e-5, n_terms=9).run()
        pe = pupil_efficiency(result)
        assert pe.eta.shape == (1, 1, 1, 9, 13)
        assert pe.eta.max() > 0.0
        assert pe.eta.max() <= 1.0

        eb_u = eyebox_uniformity(pe)
        fv_u = fov_uniformity(pe)
        assert 0.0 <= float(eb_u["min_over_max"][0, 0, 0]) <= 1.0
        assert 0.0 <= float(fv_u["min_over_max"][0, 4, 6]) <= 1.0

        fig = plot_pupil_efficiency(pe, wl_idx=0, fov_idx=(0, 0))
        out = tmp_path / "pe_3grating.png"
        fig.savefig(out)
        plt.close(fig)
        assert out.exists() and out.stat().st_size > 1000
