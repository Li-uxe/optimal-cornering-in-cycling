"""Reproduce Table 4 and Figures 3 and 5 from the optimizer's 25 m solution."""

import argparse
import csv
from functools import partial
from pathlib import Path

import numpy as np
from scipy.integrate import quad_vec
from scipy.optimize import brentq

from racing_line_optimizer import (
    A, DENSE_TOL, R_IN, R_OUT, V_CAP, a_minus, bezier, circular_solution,
    endpoints, signed_curvature_and_speed,
)
import matplotlib.pyplot as plt


ROOT = Path(__file__).resolve().parents[1]
ENTRY_RADIUS = 25.0
COLORS = ["#16856b", "#2563eb", "#92509d", "#bc501c"]


def read_solution(summary):
    with summary.open(encoding="utf-8-sig", newline="") as stream:
        matches = [row for row in csv.DictReader(stream)
                   if float(row["entry_radius_m"]) == ENTRY_RADIUS]
    if len(matches) != 1:
        raise ValueError(f"{summary} must contain one 25 m solution (found {len(matches)}).")
    row = matches[0]
    controls = np.array([float(row[key]) for key in ("p1_x_m", "p1_y_m", "p2_x_m", "p2_y_m")])
    gauss_time = float(row["time_nq200_s"])
    if not np.isfinite(controls).all() or not np.isfinite(gauss_time):
        raise ValueError(f"{summary} contains non-finite values for the 25 m solution.")
    return controls, gauss_time


def polar_path(bias, u):
    """Position and u derivatives for r(theta) = 25 + bias * cos(theta)**2."""
    angle = np.pi * (u - 0.5)
    cos, sin = np.cos(angle), np.sin(angle)
    radial = np.column_stack((cos, sin))
    tangent = np.column_stack((-sin, cos))
    radius = (ENTRY_RADIUS + bias * cos**2)[:, None]
    first = (-2 * bias * cos * sin)[:, None]
    second = (-2 * bias * (cos**2 - sin**2))[:, None]
    return (radius * radial,
            np.pi * (first * radial + radius * tangent),
            np.pi**2 * ((second - radius) * radial + 2 * first * tangent))


def evaluate_path(name, geometry, tolerance):
    grid = np.linspace(0.0, 1.0, 20001)
    points, first, second = geometry(grid)
    curvature, speed = signed_curvature_and_speed(first, second)
    radii = np.linalg.norm(points, axis=1)
    acceleration = speed**2 * curvature
    margins = [radii.min() - R_IN, R_OUT - radii.max(), points[:, 0].min(),
               np.linalg.norm(first, axis=1).min() - 1e-4,
               acceleration.min() - a_minus, A - acceleration.max(), V_CAP - speed.max()]
    if not (np.all(np.asarray(margins) >= -tolerance) and np.all(curvature > 0)):
        raise ValueError(f"{name} fails the geometric or physical checks on the 20,001-point grid.")
    if not np.allclose(points[[0, -1]], endpoints(ENTRY_RADIUS), rtol=0, atol=1e-12):
        raise ValueError(f"{name} has incorrect endpoints.")

    # Split the adaptive time integral where the active speed limit changes.
    cap_curvature = A / V_CAP**2

    def cap_difference(u):
        _, d1, d2 = geometry(np.array([u]))
        kappa, _ = signed_curvature_and_speed(d1, d2)
        return abs(kappa[0]) - cap_curvature

    capped = np.abs(curvature) <= cap_curvature
    switches = [brentq(cap_difference, grid[i], grid[i + 1])
                for i in np.flatnonzero(capped[:-1] != capped[1:])]

    def integrands(u):
        _, d1, d2 = geometry(np.array([u]))
        _, local_speed = signed_curvature_and_speed(d1, d2)
        ds_du = np.linalg.norm(d1[0])
        return np.array([ds_du, ds_du / local_speed[0]])

    (length, time), error = quad_vec(integrands, 0, 1, points=switches,
                                     epsabs=1e-10, epsrel=1e-11)
    if not np.isfinite(error) or error > 1e-8:
        raise ValueError(f"Adaptive integration did not converge for {name}.")
    row = {"trajectory": name, "length_m": length, "time_s": time,
           "average_speed_m_s": length / time}
    return row, points[::10]


def draw_track(ax):
    angle = np.linspace(-np.pi / 2, np.pi / 2, 501)
    arc = np.column_stack((np.cos(angle), np.sin(angle)))
    outline = np.vstack((R_OUT * arc, R_IN * arc[::-1]))
    ax.fill(*outline.T, facecolor="#f1f2f3", edgecolor="#8f969b", linewidth=0.9)
    ax.set(xlabel="x (m)", ylabel="y (m)", aspect="equal", xlim=(-3, 34), ylim=(-33, 33))
    ax.set_axisbelow(True)
    ax.grid(alpha=0.18)


def save_geometry(controls, curve, output):
    p0, p3 = endpoints(ENTRY_RADIUS)
    polygon = np.vstack((p0, controls.reshape(2, 2), p3))
    fig, ax = plt.subplots(figsize=(6, 7), layout="constrained")
    draw_track(ax)
    ax.plot(*curve.T, color=COLORS[3], linewidth=2.4, label="Optimized Bézier")
    ax.plot(*polygon.T, "--", color=COLORS[1], linewidth=1.2, label="Control polygon")
    ax.scatter(*polygon[[0, 3]].T, color="black", s=26, zorder=4)
    ax.scatter(*polygon[[1, 2]].T, color=COLORS[1], marker="s", s=32, zorder=4)
    for i in (0, 3):
        x, y = polygon[i]
        ax.annotate(f"$P_{i}$ ({x:g}, {y:g})", (x, y), xytext=(6, -14 if i == 0 else 8),
                    textcoords="offset points", fontsize=9)
    for i in (1, 2):
        x, y = polygon[i]
        ax.annotate(f"$P_{i}$ ({x:.3f}, {y:.3f})", (x, y), xytext=(1, y * 0.6),
                    fontsize=9, va="center", arrowprops={"arrowstyle": "-", "color": "#8293ab"})
    ax.annotate("", xy=curve[int(0.36 * len(curve))], xytext=curve[int(0.325 * len(curve))],
                arrowprops={"arrowstyle": "->", "color": COLORS[3], "lw": 2})
    ax.set_title("Optimized Bézier trajectory at 25 m endpoints")
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.10), ncol=2, frameon=False)
    fig.savefig(output, dpi=200)
    plt.close(fig)


def save_comparison(rows, paths, output):
    fig, (track, times) = plt.subplots(1, 2, figsize=(9, 6), layout="constrained")
    draw_track(track)
    for row, points, color in zip(rows, paths, COLORS):
        track.plot(*points.T, color=color, linewidth=1.9)
    track.scatter(*np.array(endpoints(ENTRY_RADIUS)).T, s=20, color="black", zorder=4)
    track.set_title("Paths at 25 m endpoints")
    bars = times.barh([row["trajectory"] for row in rows], [row["time_s"] for row in rows],
                      color=COLORS, height=0.57)
    times.bar_label(bars, fmt="%.3f", padding=4)
    times.invert_yaxis()
    times.set(xlabel="Travel time (s)", title="Time through the turn",
              xlim=(0, 1.2 * max(row["time_s"] for row in rows)))
    fig.savefig(output, dpi=200)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--summary", type=Path, default=ROOT / "results/primary/racing_line_summary.csv",
                        help="Optimizer CSV containing the 25 m case.")
    parser.add_argument("--output-dir", type=Path, default=ROOT / "runs/fixed_25m")
    args = parser.parse_args()
    try:
        controls, gauss_time = read_solution(args.summary)
    except (OSError, KeyError, ValueError) as exc:
        parser.error(str(exc))

    # Increasing y control coordinates imply a positive y derivative throughout.
    if not np.all(np.diff([-ENTRY_RADIUS, controls[1], controls[3], ENTRY_RADIUS]) > 0):
        raise ValueError("The input control points fail the report's monotonicity check.")
    candidates = [
        ("Inside-biased", partial(polar_path, -4.0), 1e-9),
        ("Exact circle", partial(polar_path, 0.0), 1e-9),
        ("Outside-biased", partial(polar_path, 4.0), 1e-9),
        ("Optimized Bézier", partial(bezier, controls, r_entry=ENTRY_RADIUS), DENSE_TOL),
    ]
    rows, paths = [], []
    for name, geometry, tolerance in candidates:
        row, points = evaluate_path(name, geometry, tolerance)
        rows.append(row)
        paths.append(points)
    optimized_time = rows[-1]["time_s"]
    for row in rows[:-1]:
        row["optimized_time_reduction_pct"] = 100 * (1 - optimized_time / row["time_s"])
    rows[-1]["optimized_time_reduction_pct"] = None

    exact_time = circular_solution(ENTRY_RADIUS)["circle_time_s"]
    if abs(rows[1]["time_s"] - exact_time) > 1e-12:
        raise ValueError("The integrated circular time disagrees with the analytical solution.")
    args.output_dir.mkdir(parents=True, exist_ok=True)
    with (args.output_dir / "table_4.csv").open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    save_geometry(controls, paths[-1], args.output_dir / "figure_3_geometry.png")
    save_comparison(rows, paths, args.output_dir / "figure_5_comparison.png")
    print(f"25 m Bezier time: adaptive {optimized_time:.9f} s, 200-node {gauss_time:.9f} s, "
          f"difference {optimized_time - gauss_time:.3g} s")
    print(f"Saved Table 4 and Figures 3 and 5 in {args.output_dir}")


if __name__ == "__main__":
    main()
