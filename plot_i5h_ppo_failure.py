"""从同一起终场景的逐步回放生成固定墙 PPO 诊断图。"""

import argparse
import json
from pathlib import Path

import numpy as np
from matplotlib.patches import Rectangle

from render_i5h_results import plot_style, plt, trace


STYLES = {
    "waypoint": ("Known feasible waypoint route", "#13786B"),
    "ppo-original": ("PPO with original resets", "#9A4852"),
    "ppo-curriculum": ("PPO with reset curriculum", "#2F5A8B"),
}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--trace", type=Path, required=True, help="固定墙种子 1000 的回放目录")
    parser.add_argument("--out", type=Path, required=True, help="输出路径，不含扩展名")
    args = parser.parse_args()
    summary = json.loads((args.trace / "summary.json").read_text(encoding="utf-8"))
    rewards = {episode["policy"]: [] for episode in summary["episodes"]}
    for line in (args.trace / summary["trace"]).read_text(encoding="utf-8").splitlines():
        row = json.loads(line)
        if row["event"] == "transition":
            rewards[row["policy"]].append(row["reward"])
    plot_style()
    fig, axes = plt.subplots(2, 2, figsize=(9.1, 6.6), layout="constrained")
    wrist, error, clearance, reward = axes.flat
    fig.suptitle("Fixed-wall i5H rollout diagnostics  |  matched start and goal", fontweight="bold")
    for ax in axes.flat:
        ax.grid(alpha=0.22)
        ax.set_axisbelow(True)
    center, size = np.asarray(summary["wall_center_m"]), np.asarray(summary["wall_size_m"])
    wrist.add_patch(Rectangle((center - size / 2)[[1, 2]], size[1], size[2], color="#d9e2e8", zorder=1))
    wrist.set(xlabel="Wrist lateral position y (m)", ylabel="Wrist height z (m)", title="Wrist path and wall projection")
    error.set(xlabel="Time (s)", ylabel="Distance (mm)", title="Wrist distance to goal")
    error.axhline(1000 * summary["success_radius_m"], color="#667482", ls=":", lw=1)
    clearance.set(xlabel="Time (s)", ylabel="Clearance (mm)", title="Step clearance, capped at 200 mm")
    clearance.axhline(0, color="#667482", ls=":", lw=1)
    reward.set(xlabel="Time (s)", ylabel="Cumulative reward", title="Reward on the original task")

    for method, (label, color) in STYLES.items():
        if method not in rewards:
            continue
        trajectory = trace(args.trace, method)
        points, time = trajectory["wrist"], trajectory["time"]
        wrist.plot(points[:, 1], points[:, 2], color=color, lw=1.65, label=label, zorder=2)
        error.plot(time, 1000 * trajectory["error"], color=color, lw=1.65)
        clearance.plot(time, 1000 * trajectory["clearance"], color=color, lw=1.65)
        reward.plot(time, np.r_[0, np.cumsum(rewards[method])], color=color, lw=1.65)
        if method == "waypoint":
            wrist.scatter(points[0, 1], points[0, 2], color="#172735", s=24, zorder=3)
            wrist.scatter(*trajectory["goal"][[1, 2]], color="#172735", marker="*", s=55, zorder=3)
    wrist.legend(loc="best", fontsize=8)
    fig.supxlabel("One deterministic travel direction, development seed 1000. The shaded wall is a projection.", fontsize=8.5)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    for suffix in (".png", ".pdf"):
        fig.savefig(args.out.with_suffix(suffix), dpi=220)
    plt.close(fig)


if __name__ == "__main__":
    main()
