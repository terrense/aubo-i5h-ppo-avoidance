"""复现 Embodied-X 窗口任务的几何、基线和规划跟踪入口。仅运行仿真。"""

import argparse
import json
import math
from pathlib import Path

import mujoco
import numpy as np

from i5h_reach_wall import (
    DYNAMICS, JOINT_ORDER, SCENE as WALL_SCENE, START_RAD,
    I5HReachWallEnv, WallConfig, apf_policy, collision_spec, dls_policy, evaluate, path_samples,
)
from sim_support import UPSTREAM_COMMIT, UPSTREAM_REPO
from ex_learning.planner import evaluate_planner, path_follower
from ex_planning_lab.core.capsules import link_point_clouds, voxel_downsample


SCENE = "i5h_window_v1"
# 窗面垂直于 X 轴。起点在机器人侧，目标在墙另一侧。尺寸单位为米。
WALL_X = 0.52
Y_LIMITS = (-0.55, 0.55)
Z_LIMITS = (0.00, 0.90)
OPEN_Y = (-0.13, 0.13)
OPEN_Z = (0.42, 0.76)
THICKNESS = 0.04
FORWARD = np.array((0.23, *START_RAD[1:]))
WINDOW_START = FORWARD + np.array((0.0, 0.0, 0.4, 0.0, 0.0, 0.0))
WINDOW_GOAL = FORWARD + np.array((0.0, 0.0, -0.6, 0.0, 0.0, 0.0))
LIFT_WAYPOINT = FORWARD + np.array((0.0, 0.55, 0.0, 0.0, 0.0, 0.0))


def frame_panels():
    """四个相邻盒体围成窗口，盒体只共享边界。"""
    yl, yh = Y_LIMITS
    zl, zh = Z_LIMITS
    a, b = OPEN_Y
    c, d = OPEN_Z
    bounds = {
        "frame_bottom": (yl, yh, zl, c), "frame_top": (yl, yh, d, zh),
        "frame_left": (yl, a, c, d), "frame_right": (b, yh, c, d),
    }
    return {
        name: ([WALL_X, (y0 + y1) / 2, (z0 + z1) / 2], [THICKNESS, y1 - y0, z1 - z0])
        for name, (y0, y1, z0, z1) in bounds.items()
    }


class WindowEnv(I5HReachWallEnv):
    """沿用 i5H 执行模型与原窗口任务的表面点云净距。"""

    def __init__(self, reset_noise_deg=0.0):
        self.panels = frame_panels()
        center, size = self.panels["frame_bottom"]
        options = WallConfig(
            scene=WALL_SCENE, query="i5h_window", dynamics=DYNAMICS, noise_deg=reset_noise_deg,
            shaping_margin=0.02, conservative_geometry=True,
        )
        super().__init__(options, wall_center=center, wall_size=size, start=WINDOW_START, goal=WINDOW_GOAL)
        self.cfg.scene = SCENE
        self.cfg.collision_model = "points"
        self.box_names = list(self.panels)
        centers, sizes = np.asarray(list(self.panels.values())).transpose(1, 0, 2)
        self.box_lo, self.box_hi = centers - sizes / 2, centers + sizes / 2
        links = [capsule.link for capsule in self.capsules]
        self.pairs = [(i, j) for i in range(len(links)) for j in range(len(self.box_names))]
        self._pi, self._pb = np.asarray(self.pairs).T
        mesh_dir = self.urdf_path.parent / "meshes/aubo_i5/collision"
        clouds = link_point_clouds(
            self.urdf_path.read_text(encoding="utf-8"), lambda uri: mesh_dir / Path(uri).name,
            links, self.cfg.point_spacing,
        )
        points = [voxel_downsample(clouds[link], self.cfg.point_voxel) for link in links]
        if any(len(values) == 0 for values in points):
            raise ValueError("官方网格未能为所有 i5H 连杆提供表面采样点")
        offsets = np.cumsum([0] + [len(values) for values in points])
        self.link_body = self.cap_body
        self.pt_local = np.concatenate(points)
        self.pt_slices = [slice(start, end) for start, end in zip(offsets[:-1], offsets[1:])]
        self.pt_margin = self.cfg.point_voxel * math.sqrt(3) + 0.5 * self.cfg.point_spacing
        self.sphere_c = np.asarray([(values.min(0) + values.max(0)) / 2 for values in points])
        self.sphere_r = np.asarray([
            np.linalg.norm(values - center, axis=1).max() for values, center in zip(points, self.sphere_c)
        ])


def witness_path(start, goal):
    return [start, LIFT_WAYPOINT, goal]


def witness_policy(env):
    # 规划器以外的可行性证据，利用了目标关节角和已知路点。
    return path_follower(witness_path(env.q(), env.q_goal.copy()), env, speed=1.0, tol=0.06)


def check_scene(env):
    """用完整的四面框体接触模型独立检查路径，训练执行保持解析检测。"""
    spec, _ = collision_spec(env.urdf_path)
    for name, (center, size) in env.panels.items():
        spec.worldbody.add_geom(
            name=name, type=mujoco.mjtGeom.mjGEOM_BOX, pos=center, size=np.asarray(size) / 2,
        )
    model = spec.compile()
    data = mujoco.MjData(model)
    indices = [model.jnt_qposadr[model.joint(name).id] for name in JOINT_ORDER]
    panel_geom = {model.geom(name).id for name in env.panels}
    results = {}
    for tag, path in (("direct", [env.q_a, env.q_b]), ("window", witness_path(env.q_a, env.q_b))):
        positive = negative = False
        contacts = []
        crossing = []
        min_clearance = math.inf
        samples = 0
        for position in path_samples(path):
            samples += 1
            env._set_q(position)
            data.qpos[indices] = position
            mujoco.mj_forward(model, data)
            panel_contacts = [float(c.dist) for c in data.contact[:data.ncon] if
                              (c.geom1 in panel_geom) != (c.geom2 in panel_geom)]
            if panel_contacts:
                contacts.append(min(panel_contacts))
            min_clearance = min(min_clearance, env.clearance())
            x, y, z = env.tcp()
            positive |= x > WALL_X + THICKNESS / 2
            negative |= x < WALL_X - THICKNESS / 2
            if abs(x - WALL_X) <= THICKNESS / 2 and OPEN_Y[0] < y < OPEN_Y[1] and OPEN_Z[0] < z < OPEN_Z[1]:
                crossing.append([float(x), float(y), float(z)])
        results[tag] = {
            "samples": samples, "mesh_contact_pose_count": len(contacts),
            "min_mesh_contact_m": min(contacts) if contacts else None,
            "min_point_clearance_m": min_clearance, "tcp_reaches_both_sides": bool(positive and negative),
            "tcp_samples_inside_aperture": crossing,
        }
    return results


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True, help="新建仿真报告的 JSON 路径")
    parser.add_argument("--episodes", type=int, default=1)
    parser.add_argument("--seed", type=int, default=1000)
    parser.add_argument("--max-checks", type=int, default=4000)
    parser.add_argument("--reset-noise-deg", type=float, default=0.0, help="起终关节角的均匀扰动幅度（度）")
    parser.add_argument("--geometry-only", action="store_true")
    args = parser.parse_args()
    output = args.out.resolve()
    if output.exists() or output.is_relative_to(UPSTREAM_REPO) or min(args.episodes, args.max_checks) < 1:
        parser.error("--out 必须是原仓库外的新文件，回合数和规划预算须为正")
    if not math.isfinite(args.reset_noise_deg) or args.reset_noise_deg < 0 or args.seed < 0:
        parser.error("关节扰动与随机种子须非负，扰动须为有限值")
    env = WindowEnv(args.reset_noise_deg)
    scene_check = check_scene(env)
    direct, window = scene_check["direct"], scene_check["window"]
    valid = (direct["mesh_contact_pose_count"] > 0 and window["mesh_contact_pose_count"] == 0 and
             window["min_point_clearance_m"] > 0 and window["tcp_reaches_both_sides"] and
             bool(window["tcp_samples_inside_aperture"]))
    if not valid:
        raise RuntimeError(f"窗口几何验收失败：{scene_check}")
    report = {
        "scene": SCENE, "simulation_only": True, "upstream_commit": UPSTREAM_COMMIT,
        "mujoco_version": mujoco.__version__, "dynamics": DYNAMICS, "urdf_sha256": env.urdf_sha256,
        "opening_m": {"y": OPEN_Y, "z": OPEN_Z, "x_center": WALL_X, "wall_thickness": THICKNESS},
        "frame_center_size_m": env.panels, "start_rad": env.q_a.tolist(), "goal_rad": env.q_b.tolist(),
        "observation_fields": 22, "point_cloud_padding_m": env.pt_margin, "geometry_check": scene_check,
        "reset_noise_deg": env.cfg.noise_deg, "policy_period_s": env.cfg.control_dt,
        "collision_check": "Conservative surface point cloud against four window panels at each control sample",
        "mesh_check": "Independent MuJoCo contact test for the nominal direct and witness paths",
    }
    if not args.geometry_only:
        report["seeds"] = list(range(args.seed, args.seed + args.episodes))
        report["initial_conditions"] = []
        for seed in report["seeds"]:
            _, info = env.reset(seed=seed)
            report["initial_conditions"].append({
                "seed": seed, "start_rad": env.q().tolist(), "goal_rad": info["q_goal"].tolist(),
            })
        report["results"] = {
            "dls": evaluate(env, dls_policy, args.episodes, args.seed),
            "apf": evaluate(env, apf_policy, args.episodes, args.seed),
            "witness_with_known_waypoints": evaluate(env, witness_policy, args.episodes, args.seed),
            "rrt_connect": evaluate_planner(env, args.episodes, args.seed, max_checks=args.max_checks),
        }
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("x", encoding="utf-8") as stream:
        json.dump(report, stream, indent=2, allow_nan=False)
        stream.write("\n")
    print(f"直达碰撞位姿 {direct['mesh_contact_pose_count']}，穿窗碰撞位姿 {window['mesh_contact_pose_count']}。")
    for name, result in report.get("results", {}).items():
        print(f"{name} 完成率 {result['success_rate']:.1%}，点云碰撞 {result['collision_rate']:.1%}")


if __name__ == "__main__":
    main()
