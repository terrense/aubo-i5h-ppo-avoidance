"""用已保存的评估日志绘制三种避障场景的 PPO 与基线结果。"""

import argparse
import json
from math import sqrt
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


PLOT_COLORS = ["#8b3e3e", "#a66c27", "#237268", "#245778", "#6f5486"]


def load(path):
    return json.loads(path.read_text(encoding="utf-8"))


def wilson(k, n):
    z = 1.96
    p = k / n
    denom = 1 + z * z / n
    center = (p + z * z / (2 * n)) / denom
    radius = z / denom * sqrt(p * (1 - p) / n + z * z / (4 * n * n))
    return p, max(0.0, p - max(0.0, center - radius)), max(0.0, min(1.0, center + radius) - p)


def draw_counts(ax, metric, batches, intervals=True):
    ax.set_yticks(np.arange(len(batches)), [label for label, _ in batches])
    for i, (label, rows) in enumerate(batches):
        k, n = sum(bool(row[metric]) for row in rows), len(rows)
        center = k / n
        ax.barh(i, center, color=PLOT_COLORS[i], height=0.42)
        if intervals:
            _, left, right = wilson(k, n)
            ax.errorbar(center, i, xerr=np.array([[left], [right]]), color=PLOT_COLORS[i],
                        capsize=3, fmt="o", markersize=4)
        ax.text(1.045, i, f"{k}/{n}", va="center", ha="left", color="#26364b", fontsize=10)
    ax.invert_yaxis()
    ax.set_xlim(-0.035, 1.22)
    ax.set_xticks([0, 0.5, 1], ["0%", "50%", "100%"])
    ax.grid(axis="x", alpha=0.2)
    ax.spines[["top", "right", "left"]].set_visible(False)


def save(fig, out, name):
    fig.savefig(out / f"{name}.png", dpi=220)
    fig.savefig(out / f"{name}.pdf")
    plt.close(fig)


def plot_ppo(study, out, random_seed29=None):
    classical = load(study / "classical-and-oracle-baselines.json")
    fixed = load(study / "fixed-seed11-65536/eval.json")
    random = load(study / "random-seed11-65536/eval.json")
    assert fixed["eval_seeds"] == random["eval_seeds"] == classical["episode_seeds"]
    baselines = classical["classical_baselines"]
    paired = random["evaluation_from_saved_checkpoint_by_task"]
    additional_pair = None
    if random_seed29:
        additional = load(random_seed29)
        if additional["eval_seeds"] != classical["episode_seeds"]:
            raise ValueError("第二训练种子的评估回合必须与基线配对")
        additional_pair = additional["evaluation_from_saved_checkpoint_by_task"]
    scenes = [("Fixed wall", "fixed", fixed), ("Random wall / ID", "random_id", paired["wall_rand"]),
              ("Larger wall / OOD", "paired_ood", paired["wall_ood"])]
    fig, axes = plt.subplots(3, 2, figsize=(9.0, 9.1), layout="constrained")
    for row_idx, (label, scene_key, ppo) in enumerate(scenes):
        scene = baselines[scene_key]
        batches = [("DLS", scene["dls"]["per_episode"]), ("APF", scene["apf"]["per_episode"]),
                   ("RRT-Connect*", scene["rrt_connect_with_joint_goal"]["per_episode"]),
                   ("PPO / seed 11", ppo["per_episode"])]
        if additional_pair and scene_key != "fixed":
            evaluation_task = "wall_rand" if scene_key == "random_id" else "wall_ood"
            batches.append(("PPO / seed 29", additional_pair[evaluation_task]["per_episode"]))
        count = len(classical["episode_seeds"])
        if any(len(rows) != count for _, rows in batches):
            raise ValueError("场景方法的回合数与冻结场景清单不匹配")
        for col, (metric, title) in enumerate((("success", "Reached"), ("collision", "Detected collision"))):
            ax = axes[row_idx][col]
            # 固定墙重复两条名义运动方向，不能当作 12 个独立抽样场景。
            draw_counts(ax, metric, batches, intervals=scene_key != "fixed")
            ax.set_title(f"{label}  /  {title}", loc="left", fontsize=11, fontweight="bold")
    fig.suptitle("i5H nominal MuJoCo  •  12 evaluation episodes per method and scene", fontsize=13, fontweight="bold")
    fig.supxlabel("Fixed wall repeats two directions. 95% Wilson intervals for sampled walls only.\n"
                  "*RRT-Connect is given joint goals. "
                  "PPO uses 65,536 steps per policy. Each ID/OOD pair shares a random-trained checkpoint.",
                  fontsize=8)
    save(fig, out, "i5h-ppo-vs-planning")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--ppo-study", type=Path, required=True)
    parser.add_argument("--random-seed29", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    plot_ppo(args.ppo_study, args.out, args.random_seed29)


if __name__ == "__main__":
    main()
