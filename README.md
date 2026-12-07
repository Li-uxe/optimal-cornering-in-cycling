# Optimal Cornering in Cycling

MATH 303 · Group 9 · December 2026  
Jincheng Li, Allen (Yuhao) Gao, Jamal Sana, and Shanglin Zhuang

Which racing line takes the least time through a banked semicircular turn, and how fast should a cyclist ride along it?

We compare circular and optimized cubic Bézier trajectories under geometric and physical constraints. At an endpoint radius of 20 m, the circle finishes in 4.355 s, slightly ahead of the Bézier curve at 4.369 s. At 25 m, the optimized Bézier trajectory achieves the shortest travel time among all four trajectories tested at the same endpoint positions, reducing travel time from **4.869 s to 3.881 s (20.29% reduction)**.

Our framework provides both the **optimized racing line and its corresponding speed profile**, determining where a cyclist should ride and how fast they should travel at each position to minimize cornering time under the model assumptions.

[Read the report (PDF)](paper/Math303_Final_Report.pdf).

![At 25 m endpoints, the optimized Bézier curve cuts inside the circular reference between the track boundaries.](results/primary/entry_radius_25/racing_line_trajectories.png)

## Results

| Experiment | What to look for | Data |
| --- | --- | --- |
| Four paths with the same 25 m endpoints (Table 4) | The optimized Bézier takes 3.881 s. The inside-biased path is the fastest prescribed reference at 4.666 s. | [Table 4 CSV](results/fixed_25m/table_4.csv) · [Bézier control points (Figure 3)](results/fixed_25m/figure_3_geometry.png) · [Paths and times (Figure 5)](results/fixed_25m/figure_5_comparison.png) |
| Five endpoint radii from 20 to 30 m (Tables 5–7) | The fastest Bézier curve among the five occurs at 25 m. The largest percentage saving against the matching circle occurs at 30 m. | [Summary CSV](results/primary/racing_line_summary.csv) · [Travel-time plot](results/primary/entry_radius_time_comparison.png) |
| Endpoint radii from 24.0 to 26.0 m in 0.1 m steps (§7.3) | The fastest Bézier curve on this grid takes 3.8796 s at 24.6 m. Each radius uses six SLSQP starts. | [Refined sweep CSV](results/refined/racing_line_summary.csv) |

## Run the experiments

From the repository root, install the dependencies in a Python 3.13 environment.

```sh
python -m pip install -r requirements.txt
```

### Five primary cases (Tables 5–7)

```sh
python src/racing_line_optimizer.py --output-dir runs/primary
```

### Fixed 25 m endpoints (Table 4 and Figures 3 and 5)

Use the 25 m control points from the primary run above to draw Figure 3 and compare the four paths. The three prescribed paths follow `r(θ) = 25 + b cos²(θ)`, with `b = −4, 0, +4` metres for the inside-biased, circular and outside-biased paths.

```sh
python src/compare_fixed_paths.py --summary runs/primary/racing_line_summary.csv --output-dir runs/fixed_25m
```

The command writes `table_4.csv`, `figure_3_geometry.png` and `figure_5_comparison.png`. To use the archived primary results, run `python src/compare_fixed_paths.py` with its defaults.

For the numerical check in §6.4, the script splits the adaptive integral at the speed-cap transitions. The 25 m Bézier takes 3.880829679 s by adaptive integration and 3.880827647 s by the optimizer’s 200-node Gauss–Legendre rule. The script also checks the circular time against its analytical value.

### Refined endpoint search (§7.3)

```sh
python src/racing_line_optimizer.py --output-dir runs/refined --entry-radii 24.0 24.1 24.2 24.3 24.4 24.5 24.6 24.7 24.8 24.9 25.0 25.1 25.2 25.3 25.4 25.5 25.6 25.7 25.8 25.9 26.0
```

Both endpoint sweeps write a `racing_line_summary.csv`, a travel-time comparison plot, and trajectory, speed, and timing plots for each radius. Compare the `bezier_time_s` column to find the fastest tested curve. The `improvement_pct` column measures the percentage of time saved against the circle with the same endpoints.
