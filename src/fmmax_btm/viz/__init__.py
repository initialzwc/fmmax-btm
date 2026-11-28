"""Visualization helpers for waveguide layouts and k-space diagnostics."""

from fmmax_btm.viz.eyebox import plot_pupil_efficiency
from fmmax_btm.viz.gradient import plot_gradient
from fmmax_btm.viz.interactive import export_interactive_html
from fmmax_btm.viz.kspace import plot_kspace
from fmmax_btm.viz.layout import plot_layout

__all__ = ["export_interactive_html", "plot_gradient", "plot_kspace", "plot_layout", "plot_pupil_efficiency"]
