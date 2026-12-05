"""Embodied-X 固定墙任务的 i5H 仿真适配器。仅使用本地 MuJoCo 模型。"""

from __future__ import annotations

import argparse
import json
from math import isclose
from pathlib import Path

import mujoco
import numpy as np

from check_i5h_mujoco import MODEL_NAME, WRIST_LINK, collision_spec
from check_models import JOINT_ORDER, check_model
from sim_support import DEFAULT_MODELS_DIR, UPSTREAM_COMMIT, UPSTREAM_REPO, configure_engine_imports


configure_engine_imports()

from ex_learning.baselines import apf_policy, dls_policy, evaluate
from ex_learning.envs.cr10a_reach_wall import SEG_SAMPLES, ReachWallEnv, WallConfig
from ex_learning.planner import path_follower
from ex_mujoco_sim.servo import gains_from_inertia
from ex_planning_lab.core.capsules import fit_capsules
from ex_robot_state.core.urdf_model import UrdfModel


DYNAMICS = "i5h_nominal_urdf_with_simulated_servo"
SCENE = "i5h_fixed_wall_v1"
TIMESTEP_S = 0.001
WALL_CENTER_M = (0.46, 0.0, 0.19)
WALL_SIZE_M = (0.24, 0.04, 0.38)
START_RAD = (0.75, -0.1329326436, 1.9373223221, 0.5601311677, 1.6513752833, 0.2232382584)
GOAL_RAD = (-0.40, -0.1329326436, 1.9373223221, 0.5601311677, 1.6513752833, 0.2232382584)
DETOUR_SHIFT_RAD = (0.0, 0.8, 0.0, 0.0, 0.0, 0.0)
PATH_JOINT_INCREMENT_RAD = 0.01


def make_plant(urdf, model_info, wall_center, wall_size):
    spec, meshes = collision_spec(urdf)
    spec.option.timestep = TIMESTEP_S
    spec.option.integrator = mujoco.mjtIntegrator.mjINT_IMPLICITFAST
    spec.compiler.discardvisual = False
    spec.body(WRIST_LINK).add_site(name="tcp_site", pos=[0, 0, 0], size=[0.01, 0, 0])
    # 训练 plant 沿用旧任务的解析碰撞判定。禁用物理接触，避免模型初始底座/肩部重叠产生冲量。
    for geom in spec.geoms:
        geom.contype = geom.conaffinity = 0
    spec.worldbody.add_geom(
        name="obs_wall", type=mujoco.mjtGeom.mjGEOM_BOX,
        pos=wall_center, size=np.asarray(wall_size) / 2,
        rgba=[0.8, 0.3, 0.3, 0.5], contype=0, conaffinity=0,
    )
    torque_limits = []
    for info in model_info["joints"]:
        joint = info["name"]
        # MuJoCo 仿真力矩限制采用 URDF 标称数值，伺服增益沿用旧任务公式。
        effort = info["effort_limit_nm"]
        motor = spec.add_actuator(name=f"tau_{joint}", target=joint, trntype=mujoco.mjtTrn.mjTRN_JOINT)
        motor.set_to_motor()
        motor.ctrllimited = mujoco.mjtLimited.mjLIMITED_TRUE
        motor.ctrlrange = [-effort, effort]
        torque_limits.append(effort)
    model = spec.compile()
    joint_ids = np.array([model.joint(name).id for name in JOINT_ORDER])
    if (model.nq, model.nv, model.nu) != (6, 6, 6) or not np.array_equal(model.actuator_trnid[:, 0], joint_ids):
        raise ValueError("i5H 模拟模型须有六个按关节顺序排列的力矩执行器")
    if model.nmesh != len(meshes) or model.ngeom != len(meshes) + 1:
        raise ValueError("模拟模型需要保留七个机械臂网格和单独的墙体几何用于显示")
    return model, joint_ids, np.array(torque_limits), meshes


class I5HReachWallEnv(ReachWallEnv):
    """替换机器人和固定场景，复用旧环境的状态、奖励、解析净距和步进。"""

    def __init__(
        self, cfg, seed=0, *, urdf_dir=DEFAULT_MODELS_DIR,
        wall_center=WALL_CENTER_M, wall_size=WALL_SIZE_M, start=START_RAD, goal=GOAL_RAD,
    ):
        self.cfg = cfg
        self.dynamics_preset = DYNAMICS
        if cfg.scene != SCENE or cfg.wall_ranges is not None or cfg.collision_model != "capsules":
            raise ValueError("此 i5H 适配器支持固定墙与 capsules 碰撞距离")
        if cfg.wall_in_obs:
            raise ValueError("固定墙实验使用 22 维观测")
        self.rng = np.random.default_rng(seed)
        self.wall_center = np.asarray(wall_center, dtype=float)
        self.wall_size = np.asarray(wall_size, dtype=float)
        if (self.wall_center.shape != (3,) or self.wall_size.shape != (3,)
                or not np.isfinite(self.wall_center).all() or not np.isfinite(self.wall_size).all()
                or np.any(self.wall_size <= 0)):
            raise ValueError("墙体中心和全尺寸必须是有限的三维值，尺寸为正")
        self.q_a, self.q_b = np.array(start, dtype=float), np.array(goal, dtype=float)
        cache = Path(urdf_dir).resolve()
        self.urdf_path = cache / f"{MODEL_NAME}.urdf"
        urdf = self.urdf_path
        verified = check_model(MODEL_NAME, cache)
        self.urdf_sha256 = verified["sha256"]
        self.m, joint_ids, self.tau_max, meshes = make_plant(urdf, verified, self.wall_center, self.wall_size)
        self.d = mujoco.MjData(self.m)
        self.site = self.m.site("tcp_site").id
        self.qadr, self.dadr = self.m.jnt_qposadr[joint_ids], self.m.jnt_dofadr[joint_ids]
        self.lo = self.m.jnt_range[joint_ids, 0] + cfg.joint_margin
        self.hi = self.m.jnt_range[joint_ids, 1] - cfg.joint_margin
        self.n_sub = round(cfg.control_dt / self.m.opt.timestep)
        if self.n_sub <= 0 or not isclose(self.n_sub * self.m.opt.timestep, cfg.control_dt):
            raise ValueError("控制周期须为 MuJoCo 物理步长的正整数倍")
        for pose in (self.q_a, self.q_b):
            if pose.shape != (6,) or not np.isfinite(pose).all() or np.any(pose < self.lo) or np.any(pose > self.hi):
                raise ValueError("起点和终点必须是限位内的六个有限关节角")
        self._set_q(self.q_a)
        mass = np.zeros((self.m.nv, self.m.nv))
        mujoco.mj_fullM(self.m, mass, self.d.qM)
        self.gains = gains_from_inertia(np.diag(mass)[self.dadr], cfg.bandwidth_hz, 0.9)
        self.goal, self.q_ref = np.zeros(3), self.q_a.copy()
        self.last_cmd_vel = np.zeros(6)
        self.last_ref_mask = np.ones(6, dtype=bool)

        # 继续使用旧环境的向量化净距及 APF 约定。STL 已由模型加载器按厂商软链接校验。
        urdf_xml = urdf.read_text(encoding="utf-8")
        kinematic_model = UrdfModel.from_string(urdf_xml)
        child_origins = {joint.parent: joint.origin[:3, 3] for joint in kinematic_model.joints.values()}
        links = [mesh["link"] for mesh in meshes.values()]
        mesh_dir = cache / "meshes/aubo_i5/collision"
        self.capsules = fit_capsules(urdf_xml, lambda uri: mesh_dir / Path(uri).name, links, child_origins)
        if [capsule.link for capsule in self.capsules] != links:
            raise ValueError("碰撞包络与七个官方链接必须一一对应")
        self.cap_body = np.array([self.m.body(cap.link).id for cap in self.capsules])
        self.cap_a = np.array([cap.a for cap in self.capsules])
        self.cap_b = np.array([cap.b for cap in self.capsules])
        self.cap_r = np.array([cap.radius for cap in self.capsules])
        self.box_names = ["wall"]
        self.box_lo = (self.wall_center - self.wall_size / 2)[None, :]
        self.box_hi = (self.wall_center + self.wall_size / 2)[None, :]
        self.pairs = [(i, 0) for i in range(len(links))]
        self._pi = np.arange(len(links))
        self._pb = np.zeros(len(links), dtype=int)
        self._t = np.linspace(0.0, 1.0, SEG_SAMPLES)
        self.sample_spec = None
        self.last_pair = None
        self.t = self.steps_after_contact = 0
        self.succeeded = self.succeeded_bonus = self.collided = self.substep_collision = False
        self.min_clearance_step = self.min_clearance_episode = float("inf")

    def reset(self, seed=None, goal=None):
        # 旧 reset 的过滤按未修正净距。这里复核 i5H 起点和关节目标都满足所选净距规则。
        for attempt in range(32):
            self.last_pair = None
            obs, info = super().reset(seed=seed if attempt == 0 else None, goal=goal)
            start = self.q()
            self._set_q(info["q_goal"])
            goal_clear = self.clearance()
            self._set_q(start)
            if self.clearance() > 0 and goal_clear > 0 and all(
                    np.all((pose >= self.lo) & (pose <= self.hi)) for pose in (start, info["q_goal"])):
                return obs, info
        raise RuntimeError("固定墙重置未能采样到可用的 i5H 起点及目标")


def make_i5h_env(seed=0, **wall_config_overrides):
    """供基线和 PPO 使用的固定墙工厂。"""
    options = dict(
        scene=SCENE, query="i5h_query", dynamics=DYNAMICS, noise_deg=0.0,
        conservative_geometry=True, substep_collision_check=True,
    )
    options.update(wall_config_overrides)
    return I5HReachWallEnv(WallConfig(**options), seed=seed)


def path_samples(waypoints):
    for start, goal in zip(waypoints[:-1], waypoints[1:]):
        steps = max(1, int(np.ceil(np.max(np.abs(goal - start)) / PATH_JOINT_INCREMENT_RAD)))
        yield from np.linspace(start, goal, steps + 1)


def path_clearance(env, waypoints):
    """以固定的关节增量上限采样路径，记录保守包络净距。"""
    minimum_m = float("inf")
    count = 0
    for pose in path_samples(waypoints):
        env._set_q(pose)
        minimum_m = min(minimum_m, env.clearance())
        count += 1
    return {"samples": count, "minimum_clearance_m": minimum_m}


def mesh_obstacle_contacts(env, paths):
    """使用独立接触模型检查墙体。底座/肩部互相接触不计作墙体接触。"""
    spec, _ = collision_spec(env.urdf_path)
    spec.worldbody.add_geom(
        name="check_wall", type=mujoco.mjtGeom.mjGEOM_BOX,
        pos=env.wall_center, size=env.wall_size / 2,
    )
    model = spec.compile()
    state = mujoco.MjData(model)
    indices = [model.jnt_qposadr[model.joint(name).id] for name in JOINT_ORDER]
    wall_id = model.geom("check_wall").id
    result = {}
    for label, waypoints in paths.items():
        contacts = []
        for pose in path_samples(waypoints):
            state.qpos[indices] = pose
            mujoco.mj_forward(model, state)
            distances = [float(c.dist) for c in state.contact[:state.ncon] if wall_id in (c.geom1, c.geom2)]
            if distances:
                contacts.append(min(distances))
        result[label] = {"poses_with_wall_contacts": len(contacts),
                         "minimum_contact_distance_m": min(contacts) if contacts else None}
    return result


def verify_scene(env):
    start, goal = env.q_a, env.q_b
    shift = np.asarray(DETOUR_SHIFT_RAD)
    paths = {"direct": [start, goal], "detour": [start, start + shift, goal + shift, goal]}
    endpoints = {}
    for key, pose in (("start", start), ("goal", goal)):
        env._set_q(pose)
        endpoints[key] = {"wrist_xyz_m": env.tcp().tolist(), "capsule_clearance_m": env.clearance()}
    capsules = {label: path_clearance(env, path) for label, path in paths.items()}
    meshes = mesh_obstacle_contacts(env, paths)
    if (any(value["capsule_clearance_m"] <= 0 for value in endpoints.values())
            or capsules["direct"]["minimum_clearance_m"] >= 0
            or capsules["detour"]["minimum_clearance_m"] <= 0
            or meshes["direct"]["poses_with_wall_contacts"] == 0
            or meshes["detour"]["poses_with_wall_contacts"]):
        raise ValueError(f"固定墙的起终点/直达/绕行条件未通过：{endpoints}，{capsules}，{meshes}")
    return {"endpoints": endpoints, "max_joint_increment_rad": PATH_JOINT_INCREMENT_RAD,
            "detour_waypoints_rad": np.asarray(paths["detour"]).tolist(),
            "capsule_path_clearance": capsules, "official_mesh_wall_contacts": meshes}


def detour_witness_policy(env):
    """只用于验证动态可行性。这条路线事先知道目标关节角。"""
    start, goal = env.q(), env.q_goal.copy()
    shift = np.asarray(DETOUR_SHIFT_RAD)
    return path_follower([start, start + shift, goal + shift, goal], env, speed=1.0, tol=0.06)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", required=True, type=Path, help="将验收结果写入尚不存在的 JSON 文件")
    parser.add_argument("--episodes", type=int, default=6, help="每种基线的测试局数")
    parser.add_argument("--seed", type=int, default=1000, help="第一局的随机种子")
    args = parser.parse_args()
    if args.episodes < 1 or args.out.exists() or args.out.resolve().is_relative_to(UPSTREAM_REPO):
        parser.error("--episodes 必须为正，--out 必须是原仓库外的新文件")
    env = make_i5h_env()
    scene = verify_scene(env)
    witness = evaluate(env, detour_witness_policy, args.episodes, args.seed)
    if witness["success_rate"] != 1 or witness["collision_rate"] != 0:
        raise ValueError(f"闭环绕行验证未能通过：{witness}")
    result = {
        "scene": SCENE, "upstream_reference_commit": UPSTREAM_COMMIT,
        "simulation_only": True, "dynamics": DYNAMICS, "physics_timestep_s": TIMESTEP_S,
        "mujoco_version": mujoco.__version__, "official_urdf_sha256": env.urdf_sha256,
        "joint_order": list(JOINT_ORDER), "sim_torque_limits_nm": env.tau_max.tolist(),
        "policy_period_s": env.cfg.control_dt, "success_radius_m": env.cfg.success_radius,
        "joint_reset_noise_deg": env.cfg.noise_deg, "control_max_joint_speed_rad_s": env.cfg.max_joint_speed,
        "observation_dim": env.observation_dim, "action_dim": env.action_dim,
        "displayed_robot_meshes": env.m.nmesh,
        "wall_center_m": env.wall_center.tolist(), "wall_size_m": env.wall_size.tolist(),
        "start_rad": env.q_a.tolist(), "goal_rad": env.q_b.tolist(),
        "scene_verification": scene,
        "closed_loop_detour_witness": {"uses_goal_joint_angles": True, "results": witness},
        "episode_seeds": list(range(args.seed, args.seed + args.episodes)),
        "results": {
            "dls": evaluate(env, dls_policy, args.episodes, args.seed),
            "apf": evaluate(env, apf_policy, args.episodes, args.seed),
        },
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("x", encoding="utf-8") as stream:
        json.dump(result, stream, ensure_ascii=False, indent=2, allow_nan=False)
        stream.write("\n")
    for name, metrics in result["results"].items():
        print(f"{name}: 成功 {metrics['success_rate']:.0%}，碰撞 {metrics['collision_rate']:.0%}")
    print(f"已知路标绕行验证：成功 {witness['success_rate']:.0%}，碰撞 {witness['collision_rate']:.0%}")
    print(f"报告：{args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
