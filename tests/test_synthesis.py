"""Unit tests for full-FOV pupil-cone OC synthesis, RGB k-space solver, and interactive HTML export."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
from shapely.geometry import Point, box

from fmmax_btm import (
    export_interactive_html,
    kspace_from_directions,
    load_layout,
    solve_k_directions,
    synthesize_oc_epe,
)


def test_full_cone_oc_and_rgb_epe_zero_overlap() -> None:
    wls = (0.460, 0.532, 0.630)
    ic_poly = Point(0.0, 0.0).buffer(2.0, quad_segs=32)
    eyebox_poly = box(16.0, -4.0, 28.0, 4.0)  # Fixed Eyebox=(22,0), 12x8 mm

    design = kspace_from_directions(0.532, 0.365, -45.0, 45.0)
    syn = synthesize_oc_epe(
        ic_poly=ic_poly,
        eyebox_poly=eyebox_poly,
        fov_x_deg=(-10.0, 10.0),
        fov_y_deg=(-7.5, 7.5),
        eye_relief_mm=18.0,
        kspace_design=design,
        wavelengths_um=wls,
        pupil_diameter_mm=4.0,
    )

    # Full-FOV pupil-cone OC must span W_eb + 2 * ER * tan(FOV_x) (no edge FOV discarded)
    oc_minx, oc_miny, oc_maxx, oc_maxy = syn.oc_polygon.bounds
    expected_dx = 18.0 * np.tan(np.deg2rad(10.0))
    expected_dy = 18.0 * np.tan(np.deg2rad(7.5))
    assert (oc_maxx - oc_minx) == pytest.approx(12.0 + 2.0 * expected_dx, rel=0.03)
    assert (oc_maxy - oc_miny) == pytest.approx(8.0 + 2.0 * expected_dy, rel=0.03)

    # Zero overlap with IC & OC AND 100% RGB EPE coverage
    assert syn.ic_overlap_area == pytest.approx(0.0, abs=1e-6)
    assert syn.oc_overlap_area == pytest.approx(0.0, abs=1e-6)
    assert syn.epe_coverage_ratio == pytest.approx(1.0, abs=1e-6)
    assert len(syn.pupil_disks) == 15


def test_solve_k_directions_rgb_on_fixed_eyebox() -> None:
    wls = (0.460, 0.532, 0.630)
    ic_poly = Point(0.0, 0.0).buffer(2.0, quad_segs=32)
    eyebox_poly = box(16.0, -4.0, 28.0, 4.0)

    design, syn = solve_k_directions(
        ic_poly=ic_poly,
        eyebox_poly=eyebox_poly,
        fov_x_deg=(-10.0, 10.0),
        fov_y_deg=(-7.5, 7.5),
        eye_relief_mm=18.0,
        wavelengths_um=wls,
        period_ic_um=0.365,
        n_substrate=2.0,
        n_ambient=1.0,
        pupil_diameter_mm=4.0,
    )
    for wl in wls:
        ki, ke, ko = design.k_vectors_at(wl)
        np.testing.assert_allclose(ki + ke + ko, [0.0, 0.0], atol=1e-12)
    assert syn.ic_overlap_area == pytest.approx(0.0, abs=1e-6)
    assert syn.oc_overlap_area == pytest.approx(0.0, abs=1e-6)
    assert syn.epe_coverage_ratio == pytest.approx(1.0, abs=1e-6)


def test_export_interactive_html_from_rgb_yaml(tmp_path: Path) -> None:
    yaml_path = Path(__file__).resolve().parents[1] / "examples" / "layout_1d_3grating.yaml"
    layout = load_layout(yaml_path)
    out = export_interactive_html(layout, tmp_path / "wg_rgb.html")
    assert out.exists()
    html = out.read_text(encoding="utf-8")
    assert "__LAYOUT_JSON__" not in html
    assert '"nSub": 2.0' in html
    assert '"nGrating": 1.9' in html
    assert '"wavelengths": [0.46, 0.532, 0.63]' in html
