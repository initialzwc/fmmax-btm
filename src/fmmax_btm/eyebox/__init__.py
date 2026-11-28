"""Eyebox evaluation: pupil efficiency, uniformity, and stray-light analysis."""

from fmmax_btm.eyebox.pupil import (
    PupilEfficiencyResult,
    eyebox_uniformity,
    fov_uniformity,
    project_to_eyebox,
    pupil_efficiency,
    stray_report,
)

__all__ = [
    "PupilEfficiencyResult",
    "eyebox_uniformity",
    "fov_uniformity",
    "project_to_eyebox",
    "pupil_efficiency",
    "stray_report",
]
