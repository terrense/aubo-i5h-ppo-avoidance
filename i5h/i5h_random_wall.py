"""i5H 随机墙、分布外墙及其观测对照。纯 MuJoCo 仿真。"""

from __future__ import annotations

import argparse
from collections import Counter
from dataclasses import replace
import json
from math import radians
from pathlib import Path

import numpy as np

from i5h_reach_wall import (
    DYNAMICS, DETOUR_SHIFT_RAD, PATH_JOINT_INCREMENT_RAD, SCENE, WallConfig,
    I5HReachWallEnv, apf_policy, detour_witness_policy, dls_policy, evaluate, mesh_obstacle_contacts,
    path_clearance,
)

from sim_support import UPSTREAM_COMMIT, UPSTREAM_REPO


TASKS = ("wall_rand", "wall_rand_blind", "wall_ood", "wall_ood_blind")
CENTER_X_M = (0.43, 0.49)
CENTER_Y_M = (-0.035, 0.035)
THICKNESS_M = 0.04
# OOD 只改变形状大小。相同种子使用相同中心、方向、关节扰动，且 OOD 方块严格包含训练方块。
TRAIN_SIZE = {"height_m": (0.32, 0.41), "width_m": (0.20, 0.28)}
OOD_SIZE = {"height_m": (0.425, 0.485), "width_m": (0.285, 0.335)}
ENDPOINT_MIN_M = 0.020
DETOUR_MIN_M = 0.020
MAX_DRAWS = 200


def wall_dimensions(size_range, height_fraction, width_fraction):
    return float(np.interp(height_fraction, [0, 1], size_range["height_m"])), float(
        np.interp(width_fraction, [0, 1], size_range["width_m"])
    )


def segment_intersects_aabb(start, goal, lo, hi):
    """线段与 AABB 的 slab 判定，要求交于墙体内部而非只擦边。"""
    low, high = 0.0, 1.0
    for origin, delta, minimum, maximum in zip(start, goal - start, lo, hi):
        if abs(delta) < 1e-12:
            if not minimum < origin < maximum:
                return False
            continue
        first, last = sorted(((minimum - origin) / delta, (maximum - origin) / delta))
        low, high = max(low, first), min(high, last)
        if low >= high:
            return False
    return True


class I5HRandomWallEnv(I5HReachWallEnv):
    def __init__(self, task, cfg, seed=0):
        # 复用固定墙的 plant、包络和旧 reward。墙位置、末端目标和观测维度由子类接管。
        super().__init__(replace(cfg, scene=SCENE, wall_in_obs=False, wall_ranges=None), seed=seed)
        self.cfg = cfg
        self.task = task
        self.wall_i = 0
        self.wall_geom = self.m.geom("obs_wall").id
        self.observation_dim = 28 if cfg.wall_in_obs else 22

    def _place_wall(self, center_x, center_y, dimensions):
        height, width = dimensions
        self.set_wall(center_x, center_y, height, width, THICKNESS_M)
        self.wall_center = 0.5 * (self.box_lo[0] + self.box_hi[0])
        self.wall_size = self.box_hi[0] - self.box_lo[0]

    def _sample_pair(self):
        rejections = Counter()
        jitter = radians(self.cfg.noise_deg)
        shift = np.asarray(DETOUR_SHIFT_RAD)
        for attempt in range(1, MAX_DRAWS + 1):
            center_x, center_y = self.rng.uniform(*CENTER_X_M), self.rng.uniform(*CENTER_Y_M)
            height_fraction, width_fraction = self.rng.random(2)
            train_size = wall_dimensions(TRAIN_SIZE, height_fraction, width_fraction)
            ood_size = wall_dimensions(OOD_SIZE, height_fraction, width_fraction)
            qa, qb = (self.q_a, self.q_b) if self.rng.random() < 0.5 else (self.q_b, self.q_a)
            q0, qg = qa + self.rng.uniform(-jitter, jitter, 6), qb + self.rng.uniform(-jitter, jitter, 6)
            path = [q0, q0 + shift, qg + shift, qg]
            if any(np.any(q < self.lo) or np.any(q > self.hi) for q in path):
                rejections["joint_limits"] += 1
                continue
            self._place_wall(center_x, center_y, ood_size)
            self._set_q(q0)
            start_xyz, start_clearance = self.tcp(), self.clearance()
            self._set_q(qg)
            goal_xyz, goal_clearance = self.tcp(), self.clearance()
            if min(start_clearance, goal_clearance) < ENDPOINT_MIN_M:
                rejections["ood_endpoint_clearance"] += 1
                continue
            self._place_wall(center_x, center_y, train_size)
            if not segment_intersects_aabb(start_xyz, goal_xyz, self.box_lo[0], self.box_hi[0]):
                rejections["train_wrist_line_clear"] += 1
                continue
            direct = path_clearance(self, [q0, qg])
            if direct["minimum_clearance_m"] >= 0:
                rejections["train_direct_joint_sweep_clear"] += 1
                continue
            self._place_wall(center_x, center_y, ood_size)
            detour = path_clearance(self, path)
            if detour["minimum_clearance_m"] < DETOUR_MIN_M:
                rejections["ood_detour_clearance"] += 1
                continue
            return {
                "q0": q0, "q_goal": qg, "wrist_goal_xyz": goal_xyz, "wrist_start_xyz": start_xyz,
                "center_xy": (center_x, center_y), "train_size": train_size, "ood_size": ood_size,
                "draws": attempt, "rejections": dict(rejections),
                "pair_certificate": {"ood_endpoint_clearances_m": [start_clearance, goal_clearance],
                                     "train_direct_sweep": direct, "ood_detour": detour},
            }
        raise RuntimeError(f"200 次采样内没有通过的场景配对：{dict(rejections)}")

    def reset(self, seed=None, goal=None):
        if seed is not None:
            self.rng = np.random.default_rng(seed)
        scene = self._sample_pair()
        size_key = "ood_size" if self.task.startswith("wall_ood") else "train_size"
        self._place_wall(*scene["center_xy"], scene[size_key])
        self._set_q(scene["q0"])
        self.goal = scene["wrist_goal_xyz"].copy() if goal is None else np.asarray(goal, dtype=float)
        if self.goal.shape != (3,) or not np.isfinite(self.goal).all():
            raise ValueError("目标须为三个有限的坐标值")
        self.q_ref, self.q_goal = scene["q0"].copy(), scene["q_goal"].copy()
        self.last_pair, self.t, self.steps_after_contact = None, 0, 0
        self.last_ref_mask = np.ones(6, dtype=bool)
        self.last_cmd_vel = np.zeros(6)
        self.succeeded = self.succeeded_bonus = self.collided = self.substep_collision = False
        self.min_clearance_step = self.min_clearance_episode = float("inf")
        return self.obs(), {
            "goal": self.goal.copy(), "q_goal": self.q_goal.copy(),
            "sampling_draws": scene["draws"], "rejections": scene["rejections"],
            "pair_certificate": scene["pair_certificate"],
        }


def make_i5h_random_wall_env(task="wall_rand", seed=0, **wall_config_overrides):
    """复现原四个随机墙任务的可见/盲测约定。"""
    if task not in TASKS:
        raise ValueError(f"未知随机墙任务：{task!r}")
    options = dict(
        scene=f"i5h_{task}", query="i5h_paired_random_wall", dynamics=DYNAMICS,
        noise_deg=2.0, conservative_geometry=True, substep_collision_check=True,
    )
    options.update(wall_config_overrides)
    cfg = WallConfig(**options)
    if not np.isfinite(cfg.noise_deg) or cfg.noise_deg < 0:
        raise ValueError("关节采样扰动必须为有限非负值")
    # 保证采样标准及评估语义一致，避免误用非保守或不相干的几何配置。
    cfg = replace(cfg, wall_in_obs=not task.endswith("_blind"), conservative_geometry=True,
                  substep_collision_check=True, wall_ranges=None)
    return I5HRandomWallEnv(task, cfg, seed=seed)


def audit_seed(train, ood, seed):
    train_obs, train_info = train.reset(seed=seed)
    ood_obs, ood_info = ood.reset(seed=seed)
    start, goal = train.q(), train.q_goal.copy()
    if not (np.array_equal(start, ood.q()) and np.array_equal(goal, ood.q_goal)
            and np.array_equal(train_info["goal"], ood_info["goal"])
            and np.allclose(train.wall_center[:2], ood.wall_center[:2], rtol=0, atol=1e-14)
            and np.all(train.wall_size[[0, 2]] < ood.wall_size[[0, 2]])
            and train_info["sampling_draws"] == ood_info["sampling_draws"]
            and train_info["rejections"] == ood_info["rejections"]
            and train_info["pair_certificate"] == ood_info["pair_certificate"]
            and train_obs.shape == ood_obs.shape == (28,)):
        raise ValueError(f"种子 {seed} 的训练与 OOD 场景配对不一致")
    shift = np.asarray(DETOUR_SHIFT_RAD)
    paths = {"direct": [start, goal], "detour": [start, start + shift, goal + shift, goal]}
    scenes = {}
    for env in (train, ood):
        capsules = {label: path_clearance(env, path) for label, path in paths.items()}
        meshes = mesh_obstacle_contacts(env, paths)
        if (capsules["direct"]["minimum_clearance_m"] >= 0
                or capsules["detour"]["minimum_clearance_m"] < DETOUR_MIN_M
                or not meshes["direct"]["poses_with_wall_contacts"]
                or meshes["detour"]["poses_with_wall_contacts"]):
            raise ValueError(f"种子 {seed} 的实际网格没有复现直达受阻和绕行无接触")
        scenes[env.task] = {
            "wall_center_xyz_m": env.wall_center.tolist(), "wall_full_size_xyz_m": env.wall_size.tolist(),
            "capsule_path_clearance": capsules, "official_mesh_wall_contacts": meshes,
        }
    return {"seed": seed, "draws": train_info["sampling_draws"], "rejections": train_info["rejections"],
            "start_rad": start.tolist(), "goal_rad": goal.tolist(),
            "pair_certificate": train_info["pair_certificate"], "scenes": scenes}


def verify_blind_contract(visible, blind, seed):
    first, _ = visible.reset(seed=seed)
    second, _ = blind.reset(seed=seed)
    expected_wall = np.concatenate([visible.wall_center, visible.wall_size / 2])
    if (first.shape != (28,) or second.shape != (22,) or not np.array_equal(first[:22], second)
            or not np.array_equal(first[22:], expected_wall)):
        raise ValueError(f"{blind.task} 必须与对应有墙观测任务共享前 22 维")
    first, *left = visible.step(np.zeros(6))
    second, *right = blind.step(np.zeros(6))
    if not np.array_equal(first[:22], second) or left != right:
        raise ValueError(f"{blind.task} 的动力学或奖励与对应任务不一致")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", required=True, type=Path, help="原仓库之外的全新 JSON 日志文件")
    parser.add_argument("--episodes", default=6, type=int, help="每种任务与基线的回合数")
    parser.add_argument("--seed", default=1000, type=int, help="首回合的固定种子")
    args = parser.parse_args()
    if args.episodes < 1 or args.out.exists() or args.out.resolve().is_relative_to(UPSTREAM_REPO):
        parser.error("--episodes 必须为正，--out 必须是原仓库外的新文件")
    envs = {task: make_i5h_random_wall_env(task) for task in TASKS}
    seeds = list(range(args.seed, args.seed + args.episodes))
    audit = [audit_seed(envs["wall_rand"], envs["wall_ood"], seed) for seed in seeds]
    for seed in seeds:
        for label in ("wall_rand", "wall_ood"):
            verify_blind_contract(envs[label], envs[label + "_blind"], seed)
    reports = {}
    for task, env in envs.items():
        reports[task] = {
            "observation_dim": env.observation_dim,
            "dls": evaluate(env, dls_policy, args.episodes, args.seed),
            "apf": evaluate(env, apf_policy, args.episodes, args.seed),
            "known_waypoint_witness": evaluate(env, detour_witness_policy, args.episodes, args.seed),
        }
        result = reports[task]
        print(f"{task}: DLS 到达/碰撞 {result['dls']['success_rate']:.0%}/{result['dls']['collision_rate']:.0%}，"
              f"APF {result['apf']['success_rate']:.0%}/{result['apf']['collision_rate']:.0%}，"
              f"已知路标 {result['known_waypoint_witness']['success_rate']:.0%}/"
              f"{result['known_waypoint_witness']['collision_rate']:.0%}", flush=True)
    notes = {
        "simulation_only": True, "upstream_reference_commit": UPSTREAM_COMMIT,
        "dynamics": DYNAMICS, "policy_period_s": envs["wall_rand"].cfg.control_dt,
        "success_radius_m": envs["wall_rand"].cfg.success_radius,
        "sampling_contract": {
            "pairing": "每对共用墙 x/y、六维起点和目标，以及随机尺寸的分位数，仅更换宽高区间",
            "center_x_m": CENTER_X_M, "center_y_m": CENTER_Y_M, "thickness_m": THICKNESS_M,
            "train_size_m": TRAIN_SIZE, "ood_size_m": OOD_SIZE,
            "joint_noise_deg_per_axis": envs["wall_rand"].cfg.noise_deg,
            "endpoint_min_conservative_clearance_m": ENDPOINT_MIN_M,
            "detour_min_conservative_clearance_m": DETOUR_MIN_M,
            "max_draws_per_pair": MAX_DRAWS, "max_path_joint_increment_rad": PATH_JOINT_INCREMENT_RAD,
            "train_wrist_segment_must_intersect_wall": True,
        },
        "policy_contact_metric": "保守包络触墙，含 1 ms 仿真子步；与场景验收的官方网格接触分开记录",
        "known_waypoint_witness_uses_goal_joint_angles": True,
        "episode_seeds": seeds, "pairs": audit, "results": reports,
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("x", encoding="utf-8") as stream:
        json.dump(notes, stream, indent=2, ensure_ascii=False, allow_nan=False)
        stream.write("\n")
    print(f"验收日志：{args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
