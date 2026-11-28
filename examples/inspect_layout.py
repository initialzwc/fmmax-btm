"""Load, validate, and visualize a 1D AR waveguide layout (M1 demo)."""

from pathlib import Path
import matplotlib

matplotlib.use("Agg")

from fmmax_btm import load_layout, plot_kspace, plot_layout, validate_layout


def main() -> None:
    yaml_path = Path(__file__).parent / "layout_1d_3grating.yaml"
    layout = load_layout(yaml_path)
    issues = validate_layout(layout)

    print(f"Loaded layout: {yaml_path.name} ({len(layout.couplers)} couplers)")
    if not issues:
        print("Validation passed with 0 issues.")
    else:
        for issue in issues:
            print(f"[{issue.severity.upper()}] {issue.code}: {issue.message}")

    fig_layout = plot_layout(layout)
    fig_layout.savefig("waveguide_layout.png", dpi=150)

    fig_k = plot_kspace(layout)
    fig_k.savefig("waveguide_kspace.png", dpi=150)
    print("Saved waveguide_layout.png and waveguide_kspace.png")


if __name__ == "__main__":
    main()
