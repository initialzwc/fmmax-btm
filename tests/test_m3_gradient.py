"""Unit tests for M3: gradient parameter fields, tiling, STRtree indexing, and visualization."""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pytest
from shapely.geometry import box

from fmmax_btm import build_tile_index, load_layout, plot_gradient, tile_coupler
from fmmax_btm.geometry.gradient import (
    constant_field,
    grid_field,
    linear_field,
    poly2d_field,
    radial_field,
    zones_field,
)

REPO_ROOT = Path(__file__).resolve().parents[1]
EXAMPLE_YAML = REPO_ROOT / "examples" / "layout_1d_3grating.yaml"


class TestGradientFields:
    def test_constant_linear_radial_poly2d(self) -> None:
        xs = np.array([0.0, 5.0, 10.0])
        ys = np.array([0.0, 0.0, 0.0])

        np.testing.assert_allclose(constant_field(0.1)(xs, ys), [0.1, 0.1, 0.1])

        lin = linear_field(0.0, (0.0, 0.04), (10.0, 0.14), clamp=True)
        np.testing.assert_allclose(lin(xs, ys), [0.04, 0.09, 0.14])
        np.testing.assert_allclose(lin(np.array([-5.0, 20.0]), np.zeros(2)), [0.04, 0.14])

        rad = radial_field((0.0, 0.0), [(0.0, 0.05), (10.0, 0.15)])
        np.testing.assert_allclose(rad(xs, ys), [0.05, 0.10, 0.15])

        poly = poly2d_field({(0, 0): 0.1, (1, 0): 0.01, (0, 2): 0.002}, origin=(0.0, 0.0))
        np.testing.assert_allclose(poly(np.array([2.0]), np.array([3.0])), [0.1 + 0.02 + 0.018])

    def test_grid_and_zones(self, tmp_path: Path) -> None:
        csv_p = tmp_path / "duty_grid.csv"
        rows = ["x,y,value"]
        for x in (0.0, 5.0, 10.0):
            for y in (-5.0, 5.0):
                rows.append(f"{x},{y},{0.3 + 0.02 * x}")
        csv_p.write_text("\n".join(rows) + "\n", encoding="utf-8")

        gf = grid_field(csv_p, method="linear")
        np.testing.assert_allclose(gf(np.array([2.5, 7.5]), np.array([0.0, 0.0])), [0.35, 0.45])

        zf = zones_field([(box(0, 0, 5, 5), 0.05), (box(5, 0, 10, 5), 0.12)], default=0.01)
        np.testing.assert_allclose(
            zf(np.array([2.0, 7.0, -1.0]), np.array([2.0, 2.0, 2.0])), [0.05, 0.12, 0.01]
        )


class TestTilingAndViz:
    def test_tile_coupler_preserves_area_and_merges(self, tmp_path: Path) -> None:
        layout = load_layout(EXAMPLE_YAML)

        # IC has no gradient -> single tile
        ic = layout.coupler_by_name("IC")
        ic_tiles = tile_coupler(ic)
        assert len(ic_tiles) == 1
        assert ic_tiles[0].param_key == "default"
        assert ic_tiles[0].polygon.area == pytest.approx(ic.polygon.area, rel=1e-6)

        # EPE has linear gradient depth_um in [0.04, 0.12] quantized by 0.005 -> ~17 unique parameter values
        epe = layout.coupler_by_name("EPE")
        epe_tiles = tile_coupler(epe)
        n_unique = len({t.param_key for t in epe_tiles})
        assert 10 <= n_unique <= 20
        total_area = sum(t.polygon.area for t in epe_tiles)
        assert total_area == pytest.approx(epe.polygon.area, rel=1e-6)

        # STRtree query hits expected tile(s) around centroid
        tree = build_tile_index(epe_tiles)
        c = epe.polygon.centroid
        hits = tree.query(box(c.x - 0.5, c.y - 0.5, c.x + 0.5, c.y + 0.5))
        assert len(hits) >= 1

        # OC has tilted linear gradient at 30 deg -> plot_gradient works
        oc = layout.coupler_by_name("OC")
        oc_tiles = tile_coupler(oc)
        assert sum(t.polygon.area for t in oc_tiles) == pytest.approx(oc.polygon.area, rel=1e-6)

        fig = plot_gradient(oc, param="depth_um", tiles=oc_tiles, res_mm=0.5)
        out = tmp_path / "oc_grad.png"
        fig.savefig(out)
        plt.close(fig)
        assert out.exists() and out.stat().st_size > 1000
