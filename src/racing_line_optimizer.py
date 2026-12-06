"""Compare circular and cubic Bezier racing lines with matching endpoints.

Run all five experiments:
    python racing_line_optimizer.py
Run just the professor's requested endpoints (0, -20) and (0, 20):
    python racing_line_optimizer.py --entry-radii 20
"""

import argparse
import csv
from pathlib import Path

import matplotlib

matplotlib.use("Agg")  # Save figures without requiring a desktop window.
import matplotlib.pyplot as plt
import numpy as np
from numpy.polynomial.legendre import leggauss
from scipy.optimize import minimize


# Physical parameters and track geometry (SI units).
G = 9.81
MU = 0.30
THETA = np.deg2rad(30.0)
A_LAT_MAX = 12.0
V_CAP = 20.0
R_IN = 20.0
R_OUT = 30.0
ENTRY_RADII = [20.0, 22.5, 25.0, 27.5, 30.0]

# Keep the original six starts, quadrature sizes, and SLSQP settings.
INITIAL_GUESSES = [
    [30, -15, 30, 15],
    [35, -10, 35, 10],
    [30, -5, 30, 5],
    [25, -15, 25, 15],
    [40, -15, 40, 15],
    [20, -10, 20, 10],
]
# Expand the old +/-25 y bounds to +/-R_OUT for the full endpoint sweep.
# Bezier control points themselves need not lie inside the track.
BOUNDS = [(0, 2 * R_OUT), (-R_OUT, R_OUT)] * 2
N_QUAD = 100
N_REPORT = 200
N_CHECK = 2001
N_DENSE = 10001
GRID_TOL = 1e-6
DENSE_TOL = 1e-5

a_plus = G * (np.sin(THETA) + MU * np.cos(THETA)) / (
    np.cos(THETA) - MU * np.sin(THETA)
)
a_minus = max(
    0.0,
    G * (np.sin(THETA) - MU * np.cos(THETA)) / (
        np.cos(THETA) + MU * np.sin(THETA)
    ),
)
A = min(a_plus, A_LAT_MAX)

if A <= 0 or A < a_minus or V_CAP <= 0:
    raise ValueError("The physical parameters do not give a feasible speed interval.")


def endpoints(r_entry):
    return np.array([0.0, -r_entry]), np.array([0.0, r_entry])


def bezier(z, u, r_entry):
    """Cubic Bezier curve and its first two derivatives."""
    p0, p3 = endpoints(r_entry)
    p1 = np.asarray(z[:2], dtype=float)
    p2 = np.asarray(z[2:], dtype=float)
    u = np.asarray(u, dtype=float)
    b0 = (1 - u) ** 3
    b1 = 3 * (1 - u) ** 2 * u
    b2 = 3 * (1 - u) * u**2
    b3 = u**3
    gamma = (b0[:, None] * p0 + b1[:, None] * p1
             + b2[:, None] * p2 + b3[:, None] * p3)
    dgamma = (3 * (1 - u) ** 2)[:, None] * (p1 - p0)
    dgamma += (6 * (1 - u) * u)[:, None] * (p2 - p1)
    dgamma += (3 * u**2)[:, None] * (p3 - p2)
    ddgamma = (6 * (1 - u))[:, None] * (p2 - 2 * p1 + p0)
    ddgamma += (6 * u)[:, None] * (p3 - 2 * p2 + p1)
    return gamma, dgamma, ddgamma


def signed_curvature_and_speed(dgamma, ddgamma):
    ds_du = np.linalg.norm(dgamma, axis=1)
    cross = dgamma[:, 0] * ddgamma[:, 1] - dgamma[:, 1] * ddgamma[:, 0]
    signed_curvature = cross / np.maximum(ds_du, 1e-12)**3
    speed = np.minimum(V_CAP, np.sqrt(A / np.maximum(np.abs(signed_curvature), 1e-12)))
    return signed_curvature, speed


def trajectory_values(z, u, r_entry):
    gamma, dgamma, ddgamma = bezier(z, u, r_entry)
    signed_curvature, speed = signed_curvature_and_speed(dgamma, ddgamma)
    return gamma, dgamma, np.abs(signed_curvature), speed


def gauss_legendre_rule(n):
    nodes, weights = leggauss(n)
    return (nodes + 1.0) / 2.0, weights / 2.0


def make_objective(n_quad, r_entry):
    uq, wq = gauss_legendre_rule(n_quad)

    def objective(z):
        _, dgamma, _, speed = trajectory_values(z, uq, r_entry)
        return np.sum(wq * np.linalg.norm(dgamma, axis=1) / speed)

    return objective


def constraint_values(z, u, r_entry):
    """Margins >= 0 mean feasible; retain each margin's physical units."""
    gamma, dgamma, curvature, speed = trajectory_values(z, u, r_entry)
    radius = np.linalg.norm(gamma, axis=1)
    return {
        "inner_margin_m": radius - R_IN,
        "outer_margin_m": R_OUT - radius,
        "sector_margin_m": gamma[:, 0],
        "tangent_margin_m": np.linalg.norm(dgamma, axis=1) - 1e-4,
        "lower_accel_margin_m_s2": speed**2 * curvature - a_minus,
    }


def make_constraints(n_check, r_entry):
    uc = np.linspace(0.0, 1.0, n_check)

    def constraints(z):
        return np.concatenate(list(constraint_values(z, uc, r_entry).values()))

    return constraints


def circular_solution(r_entry):
    """Exact time on the centered semicircle of radius r_entry.

    This is an analytic baseline for a fixed circular path, not a proof of
    global optimality over all admissible paths. There are no connectors.
    """
    if not np.isfinite(r_entry) or not R_IN <= r_entry <= R_OUT:
        raise ValueError(f"Entry radius must be between {R_IN} and {R_OUT} m.")
    speed = min(V_CAP, np.sqrt(A * r_entry))
    lower_margin = speed**2 / r_entry - a_minus
    upper_margin = A - speed**2 / r_entry
    feasible = min(lower_margin, upper_margin) >= -DENSE_TOL
    return {
        "circle_length_m": np.pi * r_entry,
        "circle_time_s": np.pi * r_entry / speed,
        "circle_avg_speed_m_s": speed,
        "circle_lower_accel_margin_m_s2": lower_margin,
        "circle_upper_accel_margin_m_s2": upper_margin,
        "circle_feasible": bool(feasible),
    }


def solve_case(r_entry):
    circle = circular_solution(r_entry)
    objective = make_objective(N_QUAD, r_entry)
    constraints = make_constraints(N_CHECK, r_entry)
    u_dense = np.linspace(0.0, 1.0, N_DENSE)
    solutions = []

    for index, guess in enumerate(INITIAL_GUESSES, start=1):
        result = minimize(
            objective, guess, method="SLSQP", bounds=BOUNDS,
            constraints=[{"type": "ineq", "fun": constraints}],
            options={"maxiter": 2000, "ftol": 1e-12, "disp": False},
        )
        grid_values = constraints(result.x)
        dense_values = constraint_values(result.x, u_dense, r_entry)
        dense_minima = [np.min(values) for values in dense_values.values()]
        finite = (np.isfinite(result.fun) and np.all(np.isfinite(result.x))
                  and np.all(np.isfinite(grid_values))
                  and all(np.all(np.isfinite(values)) for values in dense_values.values()))
        accepted = (finite and result.success and np.min(grid_values) >= -GRID_TOL
                    and min(dense_minima) >= -DENSE_TOL)
        if accepted:
            solutions.append(result)
            status = f"accepted, T(100)={result.fun:.8f} s"
        else:
            status = (f"rejected: {result.message}; "
                      f"grid min={np.min(grid_values):.3e}, "
                      f"dense min={min(dense_minima):.3e}")
        print(f"  start {index}/{len(INITIAL_GUESSES)}: {status}", flush=True)

    if not solutions:
        raise RuntimeError(f"R_ENTRY={r_entry:g}: no feasible SLSQP solution was found.")

    # This is the best feasible solution found by six local SLSQP runs.
    best = min(solutions, key=lambda item: item.fun)
    z_opt = best.x
    uq, wq = gauss_legendre_rule(N_REPORT)
    _, dgamma_q, _, speed_q = trajectory_values(z_opt, uq, r_entry)
    time_opt = np.sum(wq * np.linalg.norm(dgamma_q, axis=1) / speed_q)
    length_opt = np.sum(wq * np.linalg.norm(dgamma_q, axis=1))
    gamma, _, curvature, speed = trajectory_values(z_opt, u_dense, r_entry)
    radius = np.linalg.norm(gamma, axis=1)
    minima = {key: float(np.min(values)) for key, values in
              constraint_values(z_opt, u_dense, r_entry).items()}
    upper_margin = float(np.min(A - speed**2 * curvature))
    cap_margin = float(np.min(V_CAP - speed))
    endpoint_error = float(np.max(np.linalg.norm(
        gamma[[0, -1]] - np.array(endpoints(r_entry)), axis=1,
    )))
    feasible = (min(minima.values()) >= -DENSE_TOL
                and upper_margin >= -DENSE_TOL and cap_margin >= -DENSE_TOL
                and endpoint_error <= 1e-12)

    row = {
        "entry_radius_m": r_entry,
        "p0_x_m": 0.0, "p0_y_m": -r_entry,
        "p3_x_m": 0.0, "p3_y_m": r_entry,
        **circle,
        "bezier_time_s": float(time_opt),
        "bezier_length_m": float(length_opt),
        "bezier_avg_speed_m_s": float(length_opt / time_opt),
        # No comparison percentage is meaningful against an infeasible baseline.
        "improvement_pct": (float(100 * (circle["circle_time_s"] - time_opt)
                                  / circle["circle_time_s"])
                            if circle["circle_feasible"] else None),
        "bezier_feasible": bool(feasible),
        "successful_starts": len(solutions),
        "p1_x_m": float(z_opt[0]), "p1_y_m": float(z_opt[1]),
        "p2_x_m": float(z_opt[2]), "p2_y_m": float(z_opt[3]),
        "min_radius_m": float(radius.min()),
        "max_radius_m": float(radius.max()),
        "min_speed_m_s": float(speed.min()),
        "max_speed_m_s": float(speed.max()),
        "min_curvature_1_m": float(curvature.min()),
        "max_curvature_1_m": float(curvature.max()),
        **minima,
        "upper_accel_margin_m_s2": upper_margin,
        "speed_cap_margin_m_s": cap_margin,
        "endpoint_error_m": endpoint_error,
        "time_nq50_s": float(make_objective(50, r_entry)(z_opt)),
        "time_nq100_s": float(best.fun),
        "time_nq200_s": float(time_opt),
    }
    if not feasible:
        raise RuntimeError(f"R_ENTRY={r_entry:g}: dense constraint validation failed.")
    return row


def save_case_figures(row, output_dir):
    r_entry = row["entry_radius_m"]
    case_dir = output_dir / f"entry_radius_{r_entry:g}"
    case_dir.mkdir(parents=True, exist_ok=True)
    z_opt = [row[key] for key in ("p1_x_m", "p1_y_m", "p2_x_m", "p2_y_m")]
    u = np.linspace(0.0, 1.0, N_DENSE)
    gamma, dgamma, curvature, speed = trajectory_values(z_opt, u, r_entry)
    angles = np.linspace(-np.pi / 2, np.pi / 2, 1001)
    circle = np.column_stack((r_entry * np.cos(angles), r_entry * np.sin(angles)))
    circle[[0, -1]] = endpoints(r_entry)

    fig, ax = plt.subplots(figsize=(8, 7))
    for radius, label in [(R_IN, "Inner boundary"), (R_OUT, "Outer boundary")]:
        ax.plot(radius * np.cos(angles), radius * np.sin(angles), "--", label=label)
    ax.plot(circle[:, 0], circle[:, 1], linewidth=1.5, label="Circular baseline")
    ax.plot(gamma[:, 0], gamma[:, 1], linewidth=2.5, label="Optimized Bezier")
    ax.scatter([0, 0], [-r_entry, r_entry], zorder=5, label="Shared entry / exit")
    ax.set_aspect("equal", adjustable="box")
    ax.set(xlabel="x (m)", ylabel="y (m)",
           title=f"Racing-line comparison: entry radius {r_entry:g} m")
    ax.grid(True)
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(case_dir / "racing_line_trajectories.png", dpi=200)
    plt.close(fig)

    ds_du = np.linalg.norm(dgamma, axis=1)
    distance = np.concatenate(([0.0], np.cumsum(
        0.5 * (ds_du[1:] + ds_du[:-1]) * np.diff(u),
    )))
    fig, ax1 = plt.subplots(figsize=(8, 4.5))
    ax1.plot(distance / distance[-1], speed, label="Bezier speed")
    ax1.axhline(row["circle_avg_speed_m_s"], color="tab:green", linestyle=":",
                label="Circular speed")
    ax1.set(xlabel="Normalized distance along trajectory", ylabel="Speed (m/s)",
            title=f"Speed and curvature: entry radius {r_entry:g} m")
    ax1.grid(True)
    ax2 = ax1.twinx()
    ax2.plot(distance / distance[-1], curvature, color="tab:orange", linestyle="--",
             label="Bezier curvature")
    ax2.set_ylabel("Curvature (1/m)")
    lines1, labels1 = ax1.get_legend_handles_labels()
    lines2, labels2 = ax2.get_legend_handles_labels()
    ax1.legend(lines1 + lines2, labels1 + labels2, loc="best")
    fig.tight_layout()
    fig.savefig(case_dir / "optimized_speed_curvature.png", dpi=200)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(7, 4.5))
    times = [row["circle_time_s"], row["bezier_time_s"]]
    bars = ax.bar(["Circular baseline", "Optimized Bezier"], times)
    ax.set(ylabel="Travel time (s)",
           title=f"Travel-time comparison: entry radius {r_entry:g} m")
    ax.grid(axis="y")
    ax.bar_label(bars, fmt="%.4f", padding=3)
    ax.set_ylim(0, max(times) * 1.12)
    fig.tight_layout()
    fig.savefig(case_dir / "racing_line_time_comparison.png", dpi=200)
    plt.close(fig)


def write_summary(rows, output_dir):
    csv_path = output_dir / "racing_line_summary.csv"
    with csv_path.open("w", newline="", encoding="utf-8-sig") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def save_sweep_figure(rows, output_dir):
    rows = sorted(rows, key=lambda row: row["entry_radius_m"])
    radii = [row["entry_radius_m"] for row in rows]
    fig, ax = plt.subplots(figsize=(8, 4.5))
    ax.plot(radii, [row["circle_time_s"] for row in rows], "o-", label="Circular baseline")
    ax.plot(radii, [row["bezier_time_s"] for row in rows], "s-", label="Optimized Bezier")
    ax.set(xlabel="Entry / exit radius (m)", ylabel="Travel time (s)",
           title="Matching-endpoint racing-line experiments", xticks=radii)
    ax.grid(True)
    ax.legend()
    fig.tight_layout()
    fig.savefig(output_dir / "entry_radius_time_comparison.png", dpi=200)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--entry-radii", nargs="+", type=float, default=ENTRY_RADII,
                        help="Entry/exit radii in metres (default: %(default)s).")
    parser.add_argument("--output-dir", type=Path,
                        default=Path(__file__).resolve().parent / "racing_line_results",
                        help="Directory for the CSV and figures.")
    args = parser.parse_args()
    for radius in args.entry_radii:
        if not np.isfinite(radius) or not R_IN <= radius <= R_OUT:
            parser.error(f"Each entry radius must be between {R_IN} and {R_OUT} m.")
    output_dir = args.output_dir.resolve()
    output_dir.mkdir(parents=True, exist_ok=True)

    print("PHYSICAL PARAMETERS", flush=True)
    print(f"a_plus={a_plus:.6f}, a_minus={a_minus:.6f}, A={A:.6f} m/s^2", flush=True)
    print("Analytic baseline: centered semicircle, R=R_ENTRY, no connectors.", flush=True)
    print("Numerical solution: best feasible cubic Bezier found by six SLSQP starts.", flush=True)
    rows = []
    for r_entry in args.entry_radii:
        print(f"\nR_ENTRY={r_entry:g} m; P0=(0, {-r_entry:g}), P3=(0, {r_entry:g})", flush=True)
        row = solve_case(r_entry)
        rows.append(row)
        # Save after each case so completed results survive a later interruption.
        write_summary(rows, output_dir)
        save_case_figures(row, output_dir)
        print(f"  P1=({row['p1_x_m']:.6f}, {row['p1_y_m']:.6f}) m; "
              f"P2=({row['p2_x_m']:.6f}, {row['p2_y_m']:.6f}) m", flush=True)
        for name in ("inner_margin_m", "outer_margin_m", "sector_margin_m",
                     "tangent_margin_m", "lower_accel_margin_m_s2",
                     "upper_accel_margin_m_s2", "speed_cap_margin_m_s"):
            print(f"  {name}: {row[name]:.8e}", flush=True)
        print("  Quadrature T(50/100/200): "
              f"{row['time_nq50_s']:.8f} / {row['time_nq100_s']:.8f} / "
              f"{row['time_nq200_s']:.8f} s", flush=True)

    save_sweep_figure(rows, output_dir)
    print("\nSUMMARY (each pair shares its endpoints)")
    print(f"{'R (m)':>6} {'Circle T':>10} {'Bezier T':>10} {'Circle L':>10} "
          f"{'Bezier L':>10} {'Circle avg v':>13} {'Bezier avg v':>13} "
          f"{'Improve %':>10} {'Circle OK':>10} {'Bezier OK':>10}")
    for row in rows:
        pct = row["improvement_pct"]
        pct_text = f"{pct:.4f}" if pct is not None else "N/A"
        print(f"{row['entry_radius_m']:6.1f} {row['circle_time_s']:10.6f} "
              f"{row['bezier_time_s']:10.6f} {row['circle_length_m']:10.4f} "
              f"{row['bezier_length_m']:10.4f} {row['circle_avg_speed_m_s']:13.6f} "
              f"{row['bezier_avg_speed_m_s']:13.6f} {pct_text:>10} "
              f"{str(row['circle_feasible']):>10} {str(row['bezier_feasible']):>10}")
    print(f"\nFeasibility: {N_DENSE} sample points, tolerance {DENSE_TOL:g}; "
          "this is a numerical check, not a continuous feasibility proof.")
    print("Time in seconds; length in metres; average speed in m/s.")
    print("Improvement = 100 * (circle time - Bezier time) / circle time.")
    print("A negative improvement means this Bezier solution is slower.")
    print(f"Results saved in: {output_dir}")


if __name__ == "__main__":
    main()
