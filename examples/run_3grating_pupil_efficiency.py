"""End-to-end 3-grating (IC + gradient EPE + gradient OC) pupil efficiency simulation."""

from __future__ import annotations

import os
from pathlib import Path
import time

os.environ.setdefault("JAX_PLATFORMS", "cpu")

import matplotlib

matplotlib.use("Agg")
import numpy as np

from fmmax_btm import (
    Tracer,
    eyebox_uniformity,
    fov_uniformity,
    load_layout,
    plot_pupil_efficiency,
    pupil_efficiency,
    stray_report,
    validate_layout,
)


def main() -> None:
    yaml_path = Path(__file__).parent / "layout_1d_3grating.yaml"
    layout = load_layout(yaml_path)
    issues = validate_layout(layout)
    if issues:
        for i in issues:
            print(f"[{i.severity.upper()}] {i.code}: {i.message}")

    # Use 3x3 FOV for quick interactive demo
    layout.spec.source.fov_deg.n = (3, 3)

    t0 = time.perf_counter()
    tracer = Tracer(layout, max_bounces=120, min_flux_ratio=1e-5, n_terms=11)
    result = tracer.run()
    t_trace = time.perf_counter() - t0

    pe = pupil_efficiency(result)
    eb_u = eyebox_uniformity(pe)
    fv_u = fov_uniformity(pe)
    stray = stray_report(result)

    print(f"Trace time: {t_trace:.2f} s | segments={result.stats['num_segments']} "
          f"| RCWA misses={result.stats['cache_misses']}, hits={result.stats['cache_hits']}")
    print(f"Exit beams: {len(result.exit_beams)}")
    print(f"Pupil efficiency (FOV-avg): mean={pe.eta.mean()*100:.3f}%, max={pe.eta.max()*100:.3f}%")
    print(f"Center-FOV eyebox min/max uniformity: {eb_u['min_over_max'][0, 1, 1]:.3f}")
    print(f"Center-Eyebox FOV min/max uniformity: {fv_u['min_over_max'][0, 4, 6]:.3f}")
    print(f"Flux budget: eye_signal={stray['eye_signal_ratio']*100:.2f}%, "
          f"world_leak={stray['world_leak_ratio']*100:.2f}%, "
          f"edge_abs={stray['edge_absorbed_ratio']*100:.2f}%")

    fig = plot_pupil_efficiency(pe, wl_idx=0, fov_idx=None)
    fig.savefig("pupil_efficiency_3grating.png", dpi=150)
    print("Saved pupil_efficiency_3grating.png")


if __name__ == "__main__":
    main()
