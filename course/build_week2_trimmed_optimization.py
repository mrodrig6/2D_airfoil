#!/usr/bin/env python3
"""Build the Week 2 trimmed two-condition JAX optimization study.

Every geometry is trimmed in incidence to carry the required section lift.
The design variables are maximum camber ``m`` and its crest location ``p``;
incidence is an operating response, not a free design choice.  The study then
screens the trimmed geometry at a higher-Mach dash condition.

Run from the repository root after installing the repository's ``all`` extra:

    python course/build_week2_trimmed_optimization.py

The outputs go to ``course/week2_trimmed_figures/``.  They are deliberately
not certification data: the study is a teaching artifact for interpreting a
JAX-adjoint optimization, a constraint boundary, and a robust recommendation.
"""

from __future__ import annotations

import csv
import sys
from dataclasses import dataclass
from pathlib import Path
from time import perf_counter

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import LinearSegmentedColormap

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.post.postprocess import forces, scalar_field, surface_pressure  # noqa: E402
from src.sensitivity import four_digit_case  # noqa: E402

OUT = Path(__file__).resolve().parent / "week2_trimmed_figures"
THICKNESS = 0.12
CRUISE_MACH, CRUISE_CL = 0.78, 0.75
DASH_MACH, DASH_CL = 0.84, 0.55
MACH_LIMIT = 1.60
# The pressure-integral moment convention used by this solver gives values of
# order -0.2 at the present dash condition.  This represents an allowable
# tail/trim-load limit for this teaching screen, rather than an arbitrary
# textbook coefficient of order -0.08.
CM_MIN = -0.300
# The robust choice reserves numerical/modeling margin rather than sitting on
# a nominal constraint boundary.
# Sixteen trimmed map points are enough to show intersecting constraint
# boundaries.  The optimizer histories, not a dense contour interpolation,
# are where this exercise uses the JAX adjoint.
GRID_CAMBER = np.linspace(0.012, 0.050, 4)
GRID_CREST = np.linspace(0.25, 0.55, 4)
BOUNDS = ((0.012, 0.050), (0.25, 0.55))
MESH = dict(n_surface=48, n_radial=24, far_field_radius=10.0, first_cell_height=0.015)
# The map is a screening study.  Use the compiled forward path and a tolerance
# adequate for separating design regions; the final selected cases can later
# be recomputed on a refined mesh.
SOLVER = dict(backend="numba", tolerance=1e-5, max_iterations=25_000, print_interval=0)
VARIABLES = ("camber", "camber_position", "alpha")
COURSE_CMAP = "course_light_greys"


def register_course_colormap() -> None:
    """Register a print-friendly light grayscale map for course figures."""
    if COURSE_CMAP not in plt.colormaps:
        # Keep the darkest filled contour visibly lighter than black.  Black is
        # reserved for contour and constraint lines, so photocopies retain them.
        colors = plt.get_cmap("Greys")(np.linspace(0.08, 0.58, 256))
        cmap = LinearSegmentedColormap.from_list(COURSE_CMAP, colors)
        plt.colormaps.register(cmap)


def elapsed(seconds: float) -> str:
    minutes, seconds = divmod(round(seconds), 60)
    return f"{minutes:d}m {seconds:02d}s" if minutes else f"{seconds:d}s"


@dataclass
class TrimmedPoint:
    camber: float
    crest: float
    alpha_cruise: float
    alpha_dash: float
    cd_cruise: float
    mach_dash: float
    cm_dash: float
    cruise_case: object
    dash_case: object


def trim(camber: float, crest: float, *, mach: float, target_cl: float, guess: float):
    """Trim alpha by forward-solve secant iterations.

    The map needs values, not derivatives.  Keeping the adjoint out of this
    inner loop makes the study practical to run while reserving JAX for the
    optimization traces that students interpret.
    """
    alpha = guess
    previous: tuple[float, float] | None = None
    for _ in range(7):
        case = four_digit_case(camber, crest, THICKNESS, mach=mach, alpha=alpha, **MESH, **SOLVER)
        cl = forces(case.solve()).cl
        error = cl - target_cl
        if abs(error) <= 2.0e-3:
            return alpha, case
        if previous is None:
            # A bounded first move establishes the secant slope cheaply.
            increment = 0.50 if error < 0.0 else -0.50
        else:
            old_alpha, old_error = previous
            slope = (error - old_error) / (alpha - old_alpha)
            if abs(slope) < 1.0e-5:
                raise RuntimeError("trim secant slope is too small")
            increment = float(np.clip(-error / slope, -0.75, 0.75))
        previous = (alpha, error)
        alpha += increment
    raise RuntimeError(
        f"trim did not reach CL={target_cl:.3f} at m={camber:.4f}, p={crest:.3f}; "
        f"last alpha={alpha:.3f} deg"
    )


def evaluate(
    camber: float,
    crest: float,
    *,
    gradient: bool = False,
    cruise_guess: float = 3.0,
    dash_guess: float = 2.0,
) -> tuple[TrimmedPoint, np.ndarray | None]:
    """Trim one geometry at both conditions and optionally return dCD/d(m,p)|CL."""
    alpha_cruise, cruise = trim(
        camber, crest, mach=CRUISE_MACH, target_cl=CRUISE_CL, guess=cruise_guess
    )
    alpha_dash, dash = trim(camber, crest, mach=DASH_MACH, target_cl=DASH_CL, guess=dash_guess)
    cruise_result, dash_result = cruise.solve(), dash.solve()
    cruise_load, dash_load = forces(cruise_result), forces(dash_result)
    point = TrimmedPoint(
        camber=camber,
        crest=crest,
        alpha_cruise=alpha_cruise,
        alpha_dash=alpha_dash,
        cd_cruise=cruise_load.cd,
        mach_dash=float(np.max(scalar_field(dash_result.state, dash_result.flow, "mach"))),
        cm_dash=dash_load.cm,
        cruise_case=cruise,
        dash_case=dash,
    )
    if not gradient:
        return point, None

    # Implicit differentiation of the trim condition: dCD/dx at constant CL.
    _, dcd = cruise.value_and_gradient("cd", VARIABLES)
    _, dcl = cruise.value_and_gradient("cl", VARIABLES)
    derivative = np.array(
        [dcd[name] - dcd["alpha"] * dcl[name] / dcl["alpha"] for name in VARIABLES[:2]]
    )
    return point, derivative


def draw_map(x, y, values, *, label: str, filename: str, constraints=(), paths=()):
    fig, ax = plt.subplots(figsize=(6.0, 4.1), constrained_layout=True)
    filled = ax.contourf(x, y, values, levels=10, cmap=COURSE_CMAP)
    lines = ax.contour(x, y, values, levels=8, colors="#202020", linewidths=0.65)
    ax.clabel(lines, inline=True, fontsize=11, fmt="%.3f")
    for constraint, style, text in constraints:
        line = ax.contour(
            x,
            y,
            constraint[0],
            levels=[constraint[1]],
            colors="black",
            linewidths=2.0,
            linestyles=style,
        )
        ax.clabel(line, fmt={constraint[1]: text}, inline=True, fontsize=11)
    for (name, path, color), style, marker in zip(paths, ("-", "-."), ("o", "s"), strict=False):
        ax.plot(
            100 * path[:, 0],
            path[:, 1],
            color=color,
            marker=marker,
            markersize=3.5,
            linestyle=style,
            linewidth=1.5,
            label=name,
            clip_on=False,
        )
        ax.annotate(
            "start",
            (100 * path[0, 0], path[0, 1]),
            xytext=(4, -12),
            textcoords="offset points",
            fontsize=7,
        )
    if paths:
        ax.legend(frameon=False, fontsize=10, loc="best")
    fig.colorbar(filled, ax=ax, label=label)
    ax.set(xlabel="maximum camber, % chord", ylabel="camber-crest location, $p/c$")
    fig.savefig(OUT / filename, dpi=220)
    plt.close(fig)


def draw_dash_fields(label: str, point: TrimmedPoint) -> None:
    """Use one Mach scale and distinct pressure line styles for both designs."""
    from matplotlib.tri import Triangulation

    display = {"nominal": "Lowest-drag grid point", "robust": "Balanced recommendation"}[label]
    result = point.dash_case.solve()
    mesh = result.mesh
    values = scalar_field(result.state, result.flow, "mach")
    tri = Triangulation(mesh.node_coords[:, 0], mesh.node_coords[:, 1], mesh.elements)
    # These contours interpolate cell values. Report the raw cell maximum too.
    sums = np.bincount(mesh.elements.ravel(), np.repeat(values, 3), minlength=mesh.n_nodes)
    counts = np.bincount(mesh.elements.ravel(), minlength=mesh.n_nodes)
    nodal = sums / np.maximum(counts, 1)
    fig, ax = plt.subplots(figsize=(6.0, 3.5), constrained_layout=True)
    art = ax.tricontourf(tri, nodal, levels=np.linspace(0.0, 1.8, 25), cmap=COURSE_CMAP)
    ax.tricontour(tri, nodal, levels=[1.0], colors="#444444", linewidths=0.7)
    section = point.dash_case.case.airfoil
    ax.fill(section.x, section.y, facecolor="white", edgecolor="#202020", linewidth=1.0)
    ax.set(
        xlim=(-0.25, 1.25),
        ylim=(-0.35, 0.35),
        xlabel="$x/c$",
        ylabel="$y/c$",
        title=rf"{display}: $M_\infty={DASH_MACH}$"
        + "\n"
        + rf"$\alpha={point.alpha_dash:.2f}^\circ$; cell maximum Mach = {point.mach_dash:.3f}",
    )
    ax.set_aspect("equal")
    fig.colorbar(art, ax=ax, label="Mach number", ticks=np.arange(0.0, 1.81, 0.3))
    fig.savefig(OUT / f"{label}_dash_mach.png", dpi=220)
    plt.close(fig)

    trace = surface_pressure(result)
    fig, ax = plt.subplots(figsize=(5.2, 3.6), constrained_layout=True)
    for mask, name, color, style in (
        (trace["upper"], "upper surface", "#202020", "-"),
        (~trace["upper"], "lower surface", "#707070", "--"),
    ):
        order = np.argsort(trace["x"][mask])
        ax.plot(
            trace["x"][mask][order],
            -trace["cp"][mask][order],
            color=color,
            linestyle=style,
            linewidth=1.6,
            label=name,
        )
    ax.set(xlabel="$x/c$", ylabel="$-C_p$", title=f"{display}: dash pressure")
    ax.legend(frameon=False, fontsize=8)
    fig.savefig(OUT / f"{label}_dash_cp.png", dpi=220)
    plt.close(fig)


def optimise(
    starts: tuple[tuple[float, float], ...],
) -> list[tuple[str, TrimmedPoint, list[np.ndarray]]]:
    """Draw short projected JAX-gradient descent traces after cruise trim.

    A line-search optimizer repeatedly samples a noisy shock-containing
    discrete objective and can spend dozens of expensive evaluations trying to
    satisfy a mathematical line-search condition.  Fixed, scaled steps make a
    transparent teaching trace and bound the JAX work deterministically.
    """
    answers = []
    span = np.array([BOUNDS[0][1] - BOUNDS[0][0], BOUNDS[1][1] - BOUNDS[1][0]])
    lower = np.array([BOUNDS[0][0], BOUNDS[1][0]])
    upper = np.array([BOUNDS[0][1], BOUNDS[1][1]])
    for run, start in enumerate(starts, start=1):
        history: list[np.ndarray] = []
        x = np.asarray(start, dtype=float)
        for iteration in range(5):
            point, gradient = evaluate(float(x[0]), float(x[1]), gradient=True)
            history.append(x.copy())
            print(
                f"[optimisation {run}] step {iteration + 1:02d}/5: "
                f"m={100 * x[0]:.2f}% p={x[1]:.3f} "
                f"CDcruise={point.cd_cruise:.4f} Mdash={point.mach_dash:.3f} "
                f"Cmdash={point.cm_dash:.3f}",
                flush=True,
            )
            # Normalize units before stepping: m is O(10^-2), p is O(10^-1).
            scaled_gradient = gradient * span
            norm = np.linalg.norm(scaled_gradient)
            if norm < 1.0e-12:
                break
            x = np.clip(x - 0.18 * span * scaled_gradient / norm, lower, upper)
        point, _ = evaluate(float(x[0]), float(x[1]))
        history.append(x.copy())
        answers.append((f"JAX start {run}", point, history))
    return answers


def balanced_recommendation(feasible: list[TrimmedPoint]) -> TrimmedPoint:
    """Choose margin balance first and drag second from computed feasible points.

    Hard-coded ``robust`` margins are unjustified until the map exists.  This
    score instead normalizes each positive nominal margin by the largest
    available margin in this grid, maximizes the smaller one, then chooses the
    lower-drag member of the best-balanced band.
    """
    mach_scale = max(MACH_LIMIT - point.mach_dash for point in feasible)
    cm_scale = max(point.cm_dash - CM_MIN for point in feasible)
    if mach_scale <= 0.0 or cm_scale <= 0.0:
        raise RuntimeError("nominal feasible points have no positive constraint margin")

    def score(point: TrimmedPoint) -> float:
        return min((MACH_LIMIT - point.mach_dash) / mach_scale, (point.cm_dash - CM_MIN) / cm_scale)

    best = max(score(point) for point in feasible)
    balanced = [point for point in feasible if score(point) >= 0.85 * best]
    return min(balanced, key=lambda point: point.cd_cruise)


def write_candidates(rows: list[tuple[str, TrimmedPoint]], robust_point: TrimmedPoint) -> None:
    with (OUT / "candidate_summary.csv").open("w", newline="") as f:
        writer = csv.writer(f, lineterminator="\n")
        writer.writerow(
            (
                "candidate",
                "camber_percent",
                "crest_x_over_c",
                "alpha_cruise_deg",
                "alpha_dash_deg",
                "cd_cruise",
                "max_mach_dash",
                "cm_dash",
                "nominal_feasible",
                "balanced_recommendation",
            )
        )
        for name, point in rows:
            nominal = point.mach_dash <= MACH_LIMIT and point.cm_dash >= CM_MIN
            writer.writerow(
                (
                    name,
                    100 * point.camber,
                    point.crest,
                    point.alpha_cruise,
                    point.alpha_dash,
                    point.cd_cruise,
                    point.mach_dash,
                    point.cm_dash,
                    nominal,
                    point is robust_point,
                )
            )


def draw_tradeoff(cd, mach, cm, candidate_rows, robust_grid) -> None:
    """Compare grid candidates on one common tradeoff plot."""
    fig, ax = plt.subplots(figsize=(5.8, 4.0), constrained_layout=True)
    scatter = ax.scatter(
        cd.ravel(),
        mach.ravel(),
        c=cm.ravel(),
        cmap=COURSE_CMAP,
        s=55,
        edgecolors="black",
        linewidths=0.35,
    )
    ax.axhline(MACH_LIMIT, color="black", linestyle="--", linewidth=1.6, label=r"$M_{max}=1.60$")
    ax.axvline(robust_grid.cd_cruise, color="#555555", linestyle=":", linewidth=1.0)
    for name, point in candidate_rows[:2]:
        ax.plot(point.cd_cruise, point.mach_dash, marker="*", color="black", markersize=11)
        ax.annotate(
            "lowest-drag grid point"
            if name.startswith("unconstrained")
            else "balanced recommendation",
            (point.cd_cruise, point.mach_dash),
            xytext=(5, 5),
            textcoords="offset points",
            fontsize=7,
        )
    fig.colorbar(scatter, ax=ax, label=r"dash $C_m$")
    ax.set(xlabel=r"cruise $C_D$", ylabel=r"dash $M_{max}$")
    ax.legend(frameon=False, fontsize=8)
    fig.savefig(OUT / "dash_tradeoff.png", dpi=220)
    plt.close(fig)


def main() -> None:
    OUT.mkdir(exist_ok=True)
    register_course_colormap()
    started = perf_counter()
    print(f"Writing trimmed two-condition study to {OUT}", flush=True)
    print("[grid] each geometry is forward-trimmed to cruise and dash lift targets", flush=True)

    shape = (len(GRID_CREST), len(GRID_CAMBER))
    cd, mach, cm, alpha = (np.full(shape, np.nan) for _ in range(4))
    points: list[TrimmedPoint] = []
    total = cd.size
    for i, crest in enumerate(GRID_CREST):
        # The first (lowest-camber) point needs the greatest trimmed incidence.
        # Subsequent points use the previous solution as a warm start.
        cruise_guess, dash_guess = 3.0, 2.0
        for j, camber in enumerate(GRID_CAMBER):
            number = i * len(GRID_CAMBER) + j + 1
            print(
                f"[grid {number:02d}/{total}] m={100 * camber:.2f}% p={crest:.3f} ...",
                end=" ",
                flush=True,
            )
            point, _ = evaluate(
                float(camber), float(crest), cruise_guess=cruise_guess, dash_guess=dash_guess
            )
            cruise_guess, dash_guess = point.alpha_cruise, point.alpha_dash
            points.append(point)
            cd[i, j], mach[i, j], cm[i, j], alpha[i, j] = (
                point.cd_cruise,
                point.mach_dash,
                point.cm_dash,
                point.alpha_cruise,
            )
            print(
                f"CD={point.cd_cruise:.4f}, M={point.mach_dash:.3f}, Cm={point.cm_dash:.3f}",
                flush=True,
            )
            np.savez(
                OUT / "trimmed_design_sweep.npz",
                camber=GRID_CAMBER,
                crest=GRID_CREST,
                cd=cd,
                mach_dash=mach,
                cm_dash=cm,
                alpha_cruise=alpha,
                completed=number,
            )

    # Per-point checkpoints above preserve the full grid before optimization.
    runs = optimise(((0.020, 0.30), (0.040, 0.50)))
    np.savez(
        OUT / "jax_paths.npz",
        **{f"run_{i}": np.asarray(history) for i, (_, _, history) in enumerate(runs, start=1)},
    )
    nominal_grid = min(points, key=lambda point: point.cd_cruise)
    feasible = [
        point for point in points if point.mach_dash <= MACH_LIMIT and point.cm_dash >= CM_MIN
    ]
    if not feasible:
        raise RuntimeError(
            "no nominally feasible grid point: revise the design bounds or nominal constraints"
        )
    robust_grid = balanced_recommendation(feasible)
    candidate_rows = [
        ("unconstrained grid minimum", nominal_grid),
        ("robust grid recommendation", robust_grid),
    ]
    candidate_rows.extend((name, point) for name, point, _ in runs)
    write_candidates(candidate_rows, robust_grid)

    x, y = np.meshgrid(100 * GRID_CAMBER, GRID_CREST)
    paths = [
        (name, np.asarray(history), color)
        for (name, _, history), color in zip(runs, ("#303030", "#777777"), strict=True)
    ]
    draw_map(x, y, alpha, label=r"trimmed cruise $\alpha$ (deg)", filename="trim_alpha_map.png")
    draw_map(
        x,
        y,
        cd,
        label=r"cruise $C_D$",
        filename="trimmed_cd_map.png",
        constraints=(
            ((mach, MACH_LIMIT), "--", r"dash $M_{max}=1.60$"),
            ((cm, CM_MIN), ":", r"dash $C_m=-0.300$"),
        ),
        paths=paths,
    )
    draw_tradeoff(cd, mach, cm, candidate_rows, robust_grid)

    for label, point in (("nominal", nominal_grid), ("robust", robust_grid)):
        draw_dash_fields(label, point)

    print(
        f"[done] wrote maps, candidate CSV, and dash fields in {elapsed(perf_counter() - started)}",
        flush=True,
    )


if __name__ == "__main__":
    main()
