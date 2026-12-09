#!/usr/bin/env python3
"""Solve an exported final airfoil and save section loads and surface pressure.

Run from the repository root after installing the ``all`` extra:

    python examples/07_custom_airfoil.py final.dat --mach 0.2 --alpha 4

The input is a single airfoil contour in Selig or Lednicer coordinate format,
not a CAD solid or STL. The coefficients are two-dimensional inviscid section
coefficients. In particular, computed pressure drag includes numerical error
and is not total viscous drag or finite-wing induced drag.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src import solve_airfoil  # noqa: E402
from src.post.postprocess import forces, surface_pressure  # noqa: E402


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("geometry", type=Path)
    parser.add_argument("--mach", type=float, default=0.2)
    parser.add_argument("--alpha", type=float, default=4.0, help="incidence in degrees")
    parser.add_argument("--output", type=Path, default=Path("custom_airfoil_results"))
    parser.add_argument("--n-surface", type=int, default=48)
    parser.add_argument("--n-radial", type=int, default=24)
    parser.add_argument("--first-cell-height", type=float, default=0.02)
    parser.add_argument("--far-field-radius", type=float, default=10.0)
    args = parser.parse_args()
    mesh = {
        "n_surface": args.n_surface,
        "n_radial": args.n_radial,
        "first_cell_height": args.first_cell_height,
        "far_field_radius": args.far_field_radius,
    }
    result = solve_airfoil(
        str(args.geometry),
        mach=args.mach,
        alpha=args.alpha,
        **mesh,
        backend="numba",
        tolerance=1e-5,
        max_iterations=60_000,
        print_interval=0,
    )
    print(result.summary())
    if not result.converged:
        return 1
    load = forces(result)
    if not np.isfinite([load.cl, load.cd, load.cm]).all():
        raise RuntimeError("non-finite section coefficients")
    args.output.mkdir(parents=True, exist_ok=True)
    summary = {
        "geometry_file": str(args.geometry.resolve()),
        "geometry_sha256": hashlib.sha256(args.geometry.read_bytes()).hexdigest(),
        "mach": args.mach,
        "alpha_deg": args.alpha,
        "converged": result.converged,
        "iterations": result.iterations,
        "residual": result.residual,
        "cl": load.cl,
        "cd": load.cd,
        "cm_c4": load.cm,
        "model": "2D inviscid compressible Euler; pressure forces only",
        "mesh": mesh,
        "limitations": (
            "No skin friction, separation, or finite-wing induced drag; mesh study required."
        ),
    }
    (args.output / "summary.json").write_text(
        json.dumps(summary, indent=2) + "\n", encoding="utf-8"
    )
    trace = surface_pressure(result)
    np.savetxt(
        args.output / "surface_pressure.csv",
        np.column_stack([trace["x"], trace["y"], trace["cp"], trace["upper"].astype(int)]),
        delimiter=",",
        header="x_over_c,y_over_c,cp,upper_surface",
        comments="",
    )
    print(load.summary())
    print(f"Wrote {args.output / 'summary.json'} and {args.output / 'surface_pressure.csv'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
