"""Visualization script for SURE-UAV Global Planner (A*, RRT*, and probability maps)."""

from __future__ import annotations

import os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from planner.global_planner.astar import AStarPlanner
from planner.global_planner.rrt_star import RRTStarPlanner
from planner.global_planner.global_planner import GlobalPlanner
from planner.global_planner.region_prioritizer import CandidateRegion


def generate_visualization(output_path: str = "planner_visualization.png") -> str:
    grid = np.zeros((30, 30), dtype=np.float64)
    grid[5:22, 10:12] = 1.0
    grid[10:25, 20:22] = 1.0

    victim_map = np.zeros((30, 30), dtype=np.float64)
    danger_map = np.zeros((30, 30), dtype=np.float64)
    uncertainty_map = np.full((30, 30), 0.25, dtype=np.float64)
    coverage_map = np.zeros((30, 30), dtype=np.float64)

    # Synthetic Gaussian-like hotspots
    yy, xx = np.mgrid[0:30, 0:30]
    victim_map += 0.90 * np.exp(-((xx - 25) ** 2 + (yy - 25) ** 2) / 12.0)
    victim_map += 0.95 * np.exp(-((xx - 16) ** 2 + (yy - 6) ** 2) / 10.0)
    danger_map += 0.90 * np.exp(-((xx - 16) ** 2 + (yy - 6) ** 2) / 8.0)
    danger_map += 0.20 * np.exp(-((xx - 25) ** 2 + (yy - 25) ** 2) / 10.0)

    regions = [
        CandidateRegion("R_SAFE_HIGH_VICTIM", (25.5, 25.5)),
        CandidateRegion("R_DANGER_TRAP", (16.5, 6.5)),
        CandidateRegion("R_EXPLORE", (6.5, 25.5), uncertainty=0.9),
    ]

    start = (2.5, 2.5)
    gp = GlobalPlanner(resolution=1.0, obstacle_clearance=1.0, run_rrt_star_always=True)
    gp_res = gp.plan(
        grid,
        start,
        regions,
        victim_map=victim_map,
        danger_map=danger_map,
        uncertainty_map=uncertainty_map,
        coverage_map=coverage_map,
    )

    goal = gp_res.selected_region.position if gp_res.selected_region else (25.5, 25.5)
    astar_res = AStarPlanner(resolution=1.0, obstacle_clearance=1.0).plan(grid, start, goal)
    rrt_res = RRTStarPlanner(resolution=1.0, obstacle_clearance=1.0, seed=42).plan(grid, start, goal)

    fig, axes = plt.subplots(1, 3, figsize=(16, 5))

    # 1. Occupancy + Paths
    ax = axes[0]
    ax.imshow(grid, cmap="Greys", origin="lower", extent=[0, 30, 0, 30])
    if astar_res.success:
        ax.plot([p[0] for p in astar_res.path], [p[1] for p in astar_res.path], "b-", lw=2, label="A* path")
    if rrt_res.success:
        ax.plot([p[0] for p in rrt_res.path], [p[1] for p in rrt_res.path], "g--", lw=2, label="RRT* path")
    ax.scatter([start[0]], [start[1]], c="cyan", s=80, marker="o", edgecolors="k", label="Start", zorder=5)
    ax.scatter([goal[0]], [goal[1]], c="gold", s=120, marker="*", edgecolors="k", label="Selected Target", zorder=5)
    ax.set_title("Occupancy Grid & Planned Paths")
    ax.legend(loc="upper left", fontsize=8)

    # 2. Victim Probability Heatmap
    ax = axes[1]
    im1 = ax.imshow(victim_map, cmap="YlOrRd", origin="lower", extent=[0, 30, 0, 30], vmin=0, vmax=1)
    ax.scatter([goal[0]], [goal[1]], c="gold", s=120, marker="*", edgecolors="k")
    ax.set_title("Victim Probability Heatmap")
    fig.colorbar(im1, ax=ax, fraction=0.046)

    # 3. Danger Probability Heatmap
    ax = axes[2]
    im2 = ax.imshow(danger_map, cmap="PuRd", origin="lower", extent=[0, 30, 0, 30], vmin=0, vmax=1)
    ax.scatter([goal[0]], [goal[1]], c="gold", s=120, marker="*", edgecolors="k")
    ax.set_title("Danger Probability Heatmap")
    fig.colorbar(im2, ax=ax, fraction=0.046)

    plt.tight_layout()
    plt.savefig(output_path, dpi=150)
    plt.close(fig)
    return os.path.abspath(output_path)


if __name__ == "__main__":
    out = generate_visualization()
    print(f"Saved visualization to: {out}")

