"""Render GitHub-ready i5H figures from saved simulation telemetry and evaluations."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Rectangle
from matplotlib.ticker import MaxNLocator, PercentFormatter
import numpy as np


PROJECT = Path(__file__).resolve().parent
INK = "#1D2F40"
MUTED = "#4D6173"
GRID = "#E4EBF0"
TEAL = "#13786B"
RED = "#AD3D45"
AMBER = "#9B6618"
SEEDS = list(range(1000, 1006))
POLICY_STYLES = {
    "dls": ("DLS", RED, "--"),
    "apf": ("APF", AMBER, "-."),
    "waypoint": ("Waypoint witness", TEAL, "-"),
}


def load(path):
    with path.open(encoding="utf-8") as stream:
        return json.load(stream)


def trace(path, policy):
    summary = load(path / "summary.json")
    with (path / summary["trace"]).open(encoding="utf-8") as stream:
        rows = [row for line in stream if (row := json.loads(line))["policy"] == policy]
    episode = next(item for item in summary["episodes"] if item["policy"] == policy)
    if rows[0]["event"] != "episode_start" or rows[-1]["event"] != "episode_end":
        raise ValueError(f"{path} does not contain a complete {policy} episode")
    if episode["seed"] != 1000 or episode["source"] != "simulation":
        raise ValueError("Tracking figure expects simulation seed 1000")
    frames = rows[1:-1]
    if [frame["step_index"] for frame in frames] != list(range(episode["steps"])):
        raise ValueError(f"{policy} telemetry step indices do not match the summary")
    observations = np.asarray([rows[0]["observation"]] + [row["next_observation"] for row in frames])
    keys = summary["observation_columns"]
    wrist = observations[:, [keys.index(f"tcp_m.{axis}") for axis in "xyz"]]
    goal = observations[0, [keys.index(f"goal_m.{axis}") for axis in "xyz"]]
    initial_clearance = observations[0, keys.index("obstacle_clearance_m")]
    clearance = np.asarray([initial_clearance] + [frame["clearance_m"] for frame in frames])
    error = np.asarray([np.linalg.norm(goal - wrist[0])] + [frame["tcp_error_m"] for frame in frames])
    time = np.arange(len(observations)) * summary["control_period_s"]
    if not np.isclose(error[-1], episode["final_dist_m"]) or not np.isclose(clearance[1:].min(), episode["min_clearance_m"]):
        raise ValueError(f"{policy} telemetry does not reproduce the archived metrics")
    return {"wrist": wrist, "goal": goal, "clearance": clearance, "error": error, "time": time,
            "summary": summary, "episode": episode}


def plot_style():
    plt.rcParams.update({
        "figure.facecolor": "white", "axes.facecolor": "white", "font.family": "DejaVu Sans",
        "font.size": 10.5, "text.color": INK, "axes.labelcolor": INK, "axes.titlecolor": INK,
        "axes.linewidth": 0.85, "axes.edgecolor": "#A6B3BE",
        "xtick.color": MUTED, "ytick.color": MUTED,
        "axes.spines.top": False, "axes.spines.right": False, "savefig.facecolor": "white",
        "legend.frameon": False,
    })


def render_tracking(logs, destination):
    tracks = {
        "dls": trace(logs / "i5h-wall-traces-seed1000", "dls"),
        "apf": trace(logs / "i5h-wall-traces-seed1000", "apf"),
        "waypoint": trace(logs / "i5h-wall-waypoint-trace-seed1000", "waypoint"),
    }
    reference = tracks["waypoint"]
    start, goal = reference["wrist"][0], reference["goal"]
    for item in tracks.values():
        if not np.array_equal(item["wrist"][0], start) or not np.array_equal(item["goal"], goal):
            raise ValueError("Tracking figure requires the same initial wrist and goal for all policies")
    summary = reference["summary"]
    center = np.asarray(summary["wall_center_m"])
    size = np.asarray(summary["wall_size_m"])

    fig = plt.figure(figsize=(11.7, 6.55))
    layout = fig.add_gridspec(2, 2, width_ratios=(1, 1.36), left=0.081, right=0.972,
                             bottom=0.215, top=0.784, wspace=0.34, hspace=0.43)
    plan = fig.add_subplot(layout[:, 0])
    error = fig.add_subplot(layout[0, 1])
    clearance = fig.add_subplot(layout[1, 1], sharex=error)
    fig.text(0.073, 0.919, "Fixed-wall rollout", fontsize=25, weight="bold")
    fig.text(0.073, 0.865, f"AUBO i5H in MuJoCo {summary['mujoco_version']}  |  seed 1000  |  20 ms control period",
             fontsize=11.4, color=MUTED)
    for ax, title in ((plan, "A   Wrist path, top view"), (error, "B   Distance to goal"),
                      (clearance, "C   Clearance to wall")):
        ax.set_title(title, loc="left", fontsize=12.3, weight="bold", pad=10)
        ax.set_axisbelow(True)
        ax.grid(color=GRID, linewidth=0.8)

    plan.add_patch(Rectangle(center[:2] - size[:2] / 2, size[0], size[1],
                             linewidth=1.15, edgecolor="#758493", facecolor="#D9E2E8", zorder=2))
    plan.plot([start[0], goal[0]], [start[1], goal[1]], color="#687A8A",
              linestyle=":", linewidth=1.55, zorder=3)
    for name, item in tracks.items():
        _, color, linestyle = POLICY_STYLES[name]
        track = item["wrist"]
        plan.plot(track[:, 0], track[:, 1], color=color, linestyle=linestyle, linewidth=2.4, zorder=4)
        error.plot(item["time"], 1000 * item["error"], color=color, linestyle=linestyle, linewidth=2.25)
        clearance.plot(item["time"], 1000 * item["clearance"], color=color, linestyle=linestyle, linewidth=2.25)
    plan.scatter(*start[:2], s=52, color=INK, zorder=6)
    plan.scatter(*goal[:2], s=150, marker="*", color=INK, zorder=6)
    plan.annotate("Start", start[:2], xytext=(9, -13), textcoords="offset points", color=INK, fontsize=9.6)
    plan.annotate("Goal", goal[:2], xytext=(8, 4), textcoords="offset points", color=INK, fontsize=9.6)
    plan.annotate(f"Wall footprint\n({size[2]:.2f} m high)", (center[0] + size[0] / 2, center[1]),
                  xytext=(7, -14), textcoords="offset points", va="center", fontsize=9.1, color=MUTED)
    plan.set(xlabel="World X (m)", ylabel="World Y (m)")
    plan.set_aspect("equal", adjustable="box")
    plan.set_xlim(0.03, 0.80)
    plan.set_ylim(-0.40, 0.39)
    plan.xaxis.set_major_locator(MaxNLocator(nbins=5))
    plan.yaxis.set_major_locator(MaxNLocator(nbins=6))

    success_mm = 1000 * summary["success_radius_m"]
    error.axhspan(0, success_mm, facecolor="#E0F3EF", zorder=0)
    error.axhline(success_mm, linewidth=1, color=TEAL, linestyle=":")
    error.set(ylabel="Distance (mm)", ylim=(0, None))
    error.yaxis.set_major_locator(MaxNLocator(nbins=4))
    error.tick_params(labelbottom=False)
    error.text(6.0, success_mm + 14, f"{success_mm:.0f} mm success radius", ha="right", color=TEAL, fontsize=9)

    arrival = reference["episode"]["time_to_reach_s"]
    for axis in (error, clearance):
        axis.axvline(arrival, color=TEAL, linewidth=1, alpha=0.65, linestyle=":")
    error.annotate(f"First arrival {arrival:.2f} s", xy=(arrival, success_mm), xytext=(8, 30),
                   textcoords="offset points", color=TEAL, fontsize=9.1)
    stopped = tracks["dls"]
    clearance.axhline(0, linewidth=1, color=INK, linestyle=":")
    clearance.scatter(stopped["time"][-1], 1000 * stopped["clearance"][-1], color=RED, s=35, zorder=5)
    clearance.annotate(f"DLS stops at {stopped['time'][-1]:.2f} s", xy=(stopped["time"][-1], 0),
                       xytext=(24, 12), textcoords="offset points", color=RED, fontsize=9.1,
                       arrowprops={"arrowstyle": "-", "color": RED, "linewidth": 0.85})
    clearance.set(xlabel="Simulated time (s)", ylabel="Clearance (mm)", xlim=(-0.055, 6.08))
    clearance.yaxis.set_major_locator(MaxNLocator(nbins=4))
    handles = [Line2D([], [], color=color, linestyle=style, linewidth=2.3, label=label)
               for label, color, style in POLICY_STYLES.values()]
    handles.append(Line2D([], [], color="#687A8A", linestyle=":", linewidth=1.55, label="Straight segment reference"))
    fig.legend(handles=handles, ncol=4, loc="lower center", bbox_to_anchor=(0.53, 0.100), fontsize=9.8)
    fig.text(0.073, 0.065, "Plan view collapses height. Clearance is the minimum conservative capsule distance within each control step.",
             color=MUTED, fontsize=9.05)
    fig.text(0.073, 0.038, "The waypoint witness uses goal joint angles to demonstrate feasibility. All traces are from simulation.",
             color=MUTED, fontsize=9.05)
    fig.savefig(destination, dpi=175)
    plt.close(fig)


def outcome_record(method, result):
    episodes = result["per_episode"]
    count = len(episodes)
    if count != result["episodes"] or count != len(SEEDS):
        raise ValueError(f"{method} has an unexpected sample count")
    success = sum(bool(episode["success"]) for episode in episodes)
    collision = sum(bool(episode["collision"]) for episode in episodes)
    if not np.isclose(success / count, result["success_rate"]) or not np.isclose(collision / count, result["collision_rate"]):
        raise ValueError(f"{method} counts do not reproduce the archived summary")
    return method, count, success, collision


def selected_results(logs):
    fixed = load(logs / "i5h-reach-wall-baselines.json")
    window = load(logs / "i5h-window-eval-1000-1005.json")
    random = load(logs / "i5h-random-ood-wall-baselines.json")
    ppo_fixed = load(logs / "i5h-ppo-fixed-wall-seed11-32768" / "eval.json")
    ppo_rand = load(logs / "i5h-ppo-wall-rand-seed11-4096" / "eval.json")
    ppo_blind = load(logs / "i5h-ppo-wall-rand-blind-seed11-4096" / "eval.json")
    for seeds in (fixed["episode_seeds"], window["seeds"], random["episode_seeds"],
                  ppo_fixed["eval_seeds"], ppo_rand["eval_seeds"], ppo_blind["eval_seeds"]):
        if seeds != SEEDS:
            raise ValueError("Outcome figure requires the same six evaluation seeds")
    visible, blind = (report["evaluation_from_saved_checkpoint_by_task"] for report in (ppo_rand, ppo_blind))
    return [
        ("Fixed wall", [
            ("DLS", fixed["results"]["dls"]),
            ("APF", fixed["results"]["apf"]),
            (f"PPO ({ppo_fixed['timesteps_trained']:,} steps)", ppo_fixed),
            ("Waypoint witness", fixed["closed_loop_detour_witness"]["results"]),
        ]),
        ("Window", [
            ("DLS", window["results"]["dls"]),
            ("APF", window["results"]["apf"]),
            ("RRT-Connect (joint goal)", window["results"]["rrt_connect"]),
        ]),
        ("Random and OOD walls", [
            ("APF / random", random["results"]["wall_rand"]["apf"]),
            ("APF / OOD", random["results"]["wall_ood"]["apf"]),
            (f"PPO ({ppo_rand['timesteps_trained']:,}) / random", visible["wall_rand"]),
            (f"PPO ({ppo_rand['timesteps_trained']:,}) / OOD", visible["wall_ood"]),
            (f"Blind PPO ({ppo_blind['timesteps_trained']:,}) / random", blind["wall_rand_blind"]),
            (f"Blind PPO ({ppo_blind['timesteps_trained']:,}) / OOD", blind["wall_ood_blind"]),
        ]),
    ]


def render_outcomes(logs, destination):
    groups = selected_results(logs)
    fig = plt.figure(figsize=(10.55, 8.5))
    layout = fig.add_gridspec(1, 3, width_ratios=(1.03, 1, 1), left=0.062, right=0.965,
                             top=0.808, bottom=0.187, wspace=0.075)
    labels, success, collision = [fig.add_subplot(layout[0, column]) for column in range(3)]
    top = 0.0
    headings, rows = [], []
    for title, results in groups:
        headings.append((top, title))
        top += 1.0
        for method, report in results:
            rows.append((top, *outcome_record(method, report)))
            top += 1.0
        top += 0.25
    for axis in (labels, success, collision):
        axis.set_ylim(top - 0.7, -0.64)
    labels.set_xlim(0, 1.0)
    labels.axis("off")
    for y, title in headings:
        for axis in (labels, success, collision):
            axis.axhspan(y - 0.42, y + 0.42, color="#EEF3F6", zorder=0)
        labels.text(0.02, y, title, va="center", fontsize=11.1, weight="bold")

    for axis, title, color in ((success, "Reached goal", TEAL), (collision, "Collided", RED)):
        axis.set_title(title, loc="left", fontsize=13, weight="bold", color=color, pad=11)
        axis.set_xlim(0, 1.16)
        axis.set_yticks([])
        axis.set_xticks(np.linspace(0, 1, 5))
        axis.xaxis.set_major_formatter(PercentFormatter(xmax=1, decimals=0))
        axis.spines["left"].set_visible(False)
        axis.set_axisbelow(True)
        axis.xaxis.grid(color=GRID, linewidth=0.8)
        axis.tick_params(axis="x", length=0, pad=8)

    for y, method, count, good, hit in rows:
        labels.text(0.02, y, method, va="center", fontsize=10.2)
        for axis, value, color in ((success, good, TEAL), (collision, hit, RED)):
            axis.barh(y, value / count, height=0.43, color=color, zorder=3)
            axis.text(value / count + 0.025, y, f"{value}/{count}", va="center", fontsize=10.0,
                      color=INK if value else MUTED, weight="bold" if value else "normal")
    fig.text(0.062, 0.93, "Reaching and obstacle avoidance", fontsize=24, weight="bold")
    fig.text(0.062, 0.878, "AUBO i5H in MuJoCo  |  evaluation seeds 1000–1005  |  6 episodes per row",
             fontsize=11.4, color=MUTED)
    fig.text(0.062, 0.111, "Collision counts use each task's simulated envelope.",
             color=MUTED, fontsize=9.4)
    fig.text(0.062, 0.083, "The waypoint witness knows the target joint configuration. PPO values are short-run pilots from training seed 11.",
             color=MUTED, fontsize=9.4)
    fig.text(0.062, 0.055, "OOD walls are taller and wider. Random-wall PPO sees six wall-geometry inputs. Blind PPO omits them.",
             color=MUTED, fontsize=9.4)
    fig.savefig(destination, dpi=175)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--logs", type=Path, default=PROJECT / "logs")
    parser.add_argument("--out", type=Path, default=PROJECT / "figures")
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    plot_style()
    render_tracking(args.logs, args.out / "i5h-fixed-wall-tracking.png")
    render_outcomes(args.logs, args.out / "i5h-simulation-outcomes.png")
    print(f"Rendered two figures in {args.out.resolve()}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
