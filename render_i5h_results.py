"""Load and validate recorded trajectory data for the diagnostics figure."""

import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


INK = "#1D2F40"
MUTED = "#4D6173"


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
