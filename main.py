"""
main.py — Entry Point for PLA Scaffold Degradation Simulation
==============================================================
Usage:
    python main.py                     # static plots
    python main.py --animate           # static plots + animated GIF
    python main.py --config alt.yaml   # use a different config file
    python main.py --no-show           # save plots without displaying
"""

import argparse

from solver.time_stepping import run_simulation
from postprocessing.visualize import plot_all
from postprocessing.animate import create_animation


def main():
    parser = argparse.ArgumentParser(
        description="PLA Scaffold Degradation Simulation"
    )
    parser.add_argument(
        "--animate", action="store_true",
        help="Generate an animated GIF of the degradation process"
    )
    parser.add_argument(
        "--config", type=str, default=None,
        help="Path to a custom config YAML file"
    )
    parser.add_argument(
        "--no-show", action="store_true",
        help="Save plots without showing the matplotlib window"
    )
    args = parser.parse_args()

    # If a custom config is provided, reload geometry before running
    if args.config:
        import mesh.scaffold_geometry as geo
        geo._cfg = geo.load_config(args.config)
        # Re-derive all module-level constants from the new config
        # (This is a simple reload — for full config hot-swap, restart Python)

    # Step 1 — Run the simulation
    results = run_simulation()

    # Step 2 — Static plots
    plot_all(results, save=True, show=not args.no_show)

    # Step 3 — Animated GIF (optional)
    if args.animate:
        create_animation(results)


if __name__ == "__main__":
    main()
