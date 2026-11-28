"""Unit tests for M1: frames, shape readers, YAML layout loader/validator, and viz."""

from __future__ import annotations

import json
from pathlib import Path

import ezdxf
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pytest

from fmmax_btm import (
    check_k_closure,
    dump_layout,
    grating_vector,
    load_layout,
    plot_kspace,
    plot_layout,
    sp_basis,
    to_global_frame,
    to_grating_frame,
    validate_layout,
)
from fmmax_btm.config import layout_from_dict
from fmmax_btm.io import (
    clean_polygon,
    read_circle,
    read_csv_vertices,
    read_dxf,
    read_geojson,
    read_polygon_inline,
    read_rect,
    read_wkt,
)

REPO_ROOT = Path(__file__).resolve().parents[1]
EXAMPLE_YAML = REPO_ROOT / "examples" / "layout_1d_3grating.yaml"


class TestFrames:
    def test_rotation_roundtrip_single_and_batch(self) -> None:
        k = np.array([1.2, -0.45])
        k_loc = to_grating_frame(k, 37.5)
        k_back = to_global_frame(k_loc, 37.5)
        np.testing.assert_allclose(k_back, k, atol=1e-12)

        batch = np.array([[1.0, 0.0], [0.0, 1.0], [-0.5, 0.8]])
        np.testing.assert_allclose(
            to_global_frame(to_grating_frame(batch, -60.0), -60.0), batch, atol=1e-12
        )

    def test_grating_vector_aligned_in_local_frame(self) -> None:
        k_g = grating_vector(0.400, -38.0, 0.532)
        k_loc = to_grating_frame(k_g, -38.0)
        np.testing.assert_allclose(k_loc, [0.532 / 0.400, 0.0], atol=1e-12)

    def test_sp_basis_orthonormal(self) -> None:
        for k_vec in ([1.1, 0.4, 1.2], [0.0, 0.0, 1.0], [0.0, 0.0, -1.7]):
            k = np.asarray(k_vec, dtype=np.float64)
            k_hat = k / np.linalg.norm(k)
            e_s, e_p = sp_basis(k)
            np.testing.assert_allclose(np.linalg.norm(e_s), 1.0, atol=1e-12)
            np.testing.assert_allclose(np.linalg.norm(e_p), 1.0, atol=1e-12)
            np.testing.assert_allclose(np.dot(e_s, e_p), 0.0, atol=1e-12)
            np.testing.assert_allclose(np.dot(e_s, k_hat), 0.0, atol=1e-12)
            np.testing.assert_allclose(np.dot(e_p, k_hat), 0.0, atol=1e-12)

    def test_k_closure_symmetric_triangle(self) -> None:
        res = check_k_closure([(0.380, -30.0, 1), (0.380, 90.0, 1), (0.380, -150.0, 1)], 0.532)
        np.testing.assert_allclose(res, [0.0, 0.0], atol=1e-12)


class TestShapes:
    def test_inline_circle_rect_wkt(self) -> None:
        p = read_polygon_inline([[0, 0], [4, 0], [4, 3], [0, 3]])
        assert p.area == pytest.approx(12.0)

        c = read_circle((1.0, -1.0), 2.0, n_seg=128)
        assert c.area == pytest.approx(np.pi * 4.0, rel=1e-3)

        r1 = read_rect(bounds=(-1, -2, 3, 2))
        r2 = read_rect(center=(1, 0), size=(4, 4))
        assert r1.symmetric_difference(r2).area < 1e-9

        w = read_wkt("POLYGON ((0 0, 2 0, 2 5, 0 5, 0 0))")
        assert w.area == pytest.approx(10.0)

    def test_geojson_and_csv(self, tmp_path: Path) -> None:
        gj = {
            "type": "FeatureCollection",
            "features": [
                {
                    "type": "Feature",
                    "properties": {"name": "OC"},
                    "geometry": {
                        "type": "Polygon",
                        "coordinates": [[[0, 0], [10, 0], [10, 5], [0, 5], [0, 0]]],
                    },
                },
                {
                    "type": "Feature",
                    "properties": {"name": "EPE"},
                    "geometry": {
                        "type": "Polygon",
                        "coordinates": [[[0, 0], [3, 0], [3, 3], [0, 3], [0, 0]]],
                    },
                },
            ],
        }
        gj_path = tmp_path / "couplers.geojson"
        gj_path.write_text(json.dumps(gj), encoding="utf-8")
        assert read_geojson(gj_path, feature="OC").area == pytest.approx(50.0)
        assert read_geojson(gj_path, feature="EPE").area == pytest.approx(9.0)

        csv_path = tmp_path / "poly.csv"
        csv_path.write_text("x,y\n0,0\n6,0\n6,2\n0,2\n", encoding="utf-8")
        assert read_csv_vertices(csv_path).area == pytest.approx(12.0)

    def test_dxf_layers(self, tmp_path: Path) -> None:
        doc = ezdxf.new()
        msp = doc.modelspace()
        msp.add_circle(center=(0.0, 0.0), radius=2.0, dxfattribs={"layer": "IC"})
        msp.add_lwpolyline(
            [(5.0, -4.0), (15.0, -4.0), (15.0, 4.0), (5.0, 4.0)],
            close=True,
            dxfattribs={"layer": "OC"},
        )
        dxf_path = tmp_path / "layout.dxf"
        doc.saveas(dxf_path)

        ic_poly = read_dxf(dxf_path, layer="IC")
        oc_poly = read_dxf(dxf_path, layer="OC")
        assert ic_poly.area == pytest.approx(np.pi * 4.0, rel=1e-2)
        assert oc_poly.area == pytest.approx(80.0, rel=1e-6)

    def test_clean_polygon_repairs_bowtie(self) -> None:
        from shapely.geometry import Polygon

        bowtie = Polygon([(0, 0), (2, 2), (2, 0), (0, 2)])
        cleaned = clean_polygon(bowtie)
        assert cleaned.is_valid
        assert cleaned.area == pytest.approx(2.0)


class TestConfigAndValidation:
    def test_example_yaml_loads_and_validates(self, tmp_path: Path) -> None:
        layout = load_layout(EXAMPLE_YAML)
        assert len(layout.couplers) == 3
        issues = validate_layout(layout)
        assert issues == []

        # Round-trip dump & reload
        out_yaml = tmp_path / "roundtrip.yaml"
        dump_layout(layout, out_yaml)
        reloaded = load_layout(out_yaml)
        assert validate_layout(reloaded) == []

    def test_groove_angle_conversion(self) -> None:
        layout = load_layout(EXAMPLE_YAML)
        expected_ori = layout.coupler_by_name("IC").orientation_deg
        data = layout.spec.model_dump(mode="python", by_alias=True, exclude_none=True)
        data["couplers"][0].pop("orientation_deg")
        data["couplers"][0]["groove_angle_deg"] = expected_ori - 90.0
        layout2 = layout_from_dict(data)
        assert layout2.coupler_by_name("IC").orientation_deg == pytest.approx(expected_ori)
        assert validate_layout(layout2) == []

    def test_detects_overlap_outline_kclosure_tir(self) -> None:
        base = load_layout(EXAMPLE_YAML).spec.model_dump(mode="python", by_alias=True, exclude_none=True)

        # 1. Overlap on same face (move EPE over IC on bottom face)
        d_overlap = json.loads(json.dumps(base))
        d_overlap["couplers"][1]["shape"] = {"rect": [-1.0, -1.0, 5.0, 5.0]}
        codes = {i.code for i in validate_layout(layout_from_dict(d_overlap))}
        assert "COUPLER_OVERLAP" in codes

        # 2. Outside outline
        d_out = json.loads(json.dumps(base))
        d_out["waveguide"]["outline"] = {"rect": [0.0, -5.0, 10.0, 5.0]}
        codes = {i.code for i in validate_layout(layout_from_dict(d_out))}
        assert "OUTSIDE_OUTLINE" in codes

        # 3. Broken k-closure
        d_k = json.loads(json.dumps(base))
        d_k["couplers"][2]["period_um"] = 0.450
        codes = {i.code for i in validate_layout(layout_from_dict(d_k))}
        assert "K_CLOSURE_FAILED" in codes

        # 4. TIR violation (substrate index too low)
        d_tir = json.loads(json.dumps(base))
        d_tir["waveguide"]["substrate"]["n"] = 1.25
        codes = {i.code for i in validate_layout(layout_from_dict(d_tir))}
        assert "TIR_VIOLATION" in codes


class TestViz:
    def test_plot_layout_and_kspace(self, tmp_path: Path) -> None:
        layout = load_layout(EXAMPLE_YAML)
        fig1 = plot_layout(layout)
        p1 = tmp_path / "layout.png"
        fig1.savefig(p1)
        plt.close(fig1)
        assert p1.exists() and p1.stat().st_size > 1000

        fig2 = plot_kspace(layout)
        p2 = tmp_path / "kspace.png"
        fig2.savefig(p2)
        plt.close(fig2)
        assert p2.exists() and p2.stat().st_size > 1000
