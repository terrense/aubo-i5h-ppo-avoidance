"""把 Embodied-X 原始无障碍 ReachEnv 接到 AUBO i5H 标称 MuJoCo 模型。"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import mujoco
import numpy as np

from check_i5h_mujoco import MODEL_NAME, WRIST_LINK, collision_spec
from check_models import JOINT_ORDER, check_model
from i5h_reach_wall import DYNAMICS, TIMESTEP_S
from sim_support import DEFAULT_MODELS_DIR, UPSTREAM_COMMIT, UPSTREAM_REPO

from ex_learning.baselines import dls_policy, evaluate, random_policy
from ex_learning.envs.cr10a_reach import ReachConfig, ReachEnv
from ex_mujoco_sim.servo import gains_from_inertia


SCENE = "i5h_reach_only_v1"
HOME_RAD = (0.28, -0.1329326436, 1.9373223221, 0.5601311677, 1.6513752833, 0.2232382584)
HOME_NOISE_RAD = 0.15
TARGET_OFFSET_LOW_M = (-0.09, -0.10, 0.02)
TARGET_OFFSET_HIGH_M = (0.08, 0.10, 0.14)


def make_models(urdf, verified):
    spec, evidence = collision_spec(urdf)
    # 独立模型保留原始网格接触配置，只重放关节角，不参与训练动力学。
    mesh_probe = spec.compile()
    spec.option.timestep = TIMESTEP_S
    spec.option.integrator = mujoco.mjtIntegrator.mjINT_IMPLICITFAST
    spec.compiler.discardvisual = False
    spec.body(WRIST_LINK).add_site(name="tcp_site", pos=[0, 0, 0], size=[0.01, 0, 0])
    for geom in spec.geoms:
        # 与原 ReachEnv 的仿真策略一致，碰撞几何参与显示，动力学无接触反力。
        geom.contype = geom.conaffinity = 0
    torque_limits = []
    for item in verified["joints"]:
        effort = item["effort_limit_nm"]
        name = item["name"]
        motor = spec.add_actuator(name=f"tau_{name}", target=name, trntype=mujoco.mjtTrn.mjTRN_JOINT)
        motor.set_to_motor()
        motor.ctrllimited = mujoco.mjtLimited.mjLIMITED_TRUE
        motor.ctrlrange = [-effort, effort]
        torque_limits.append(effort)
    model = spec.compile()
    joints = np.asarray([model.joint(name).id for name in JOINT_ORDER])
    if (model.nq, model.nv, model.nu) != (6, 6, 6) or not np.array_equal(model.actuator_trnid[:, 0], joints):
        raise ValueError("i5H 力矩执行器须与官方六关节顺序一致")
    if model.ngeom != len(evidence) or mesh_probe.ngeom != model.ngeom:
        raise ValueError("无障碍模型仅应含七个机器人网格")
    return model, joints, np.asarray(torque_limits), mesh_probe


class I5HReachEnv(ReachEnv):
    """沿用原 ReachEnv 的观测、伺服步进、奖励与结束判据。"""

    def __init__(self, seed=0, urdf_dir=DEFAULT_MODELS_DIR):
        self.cfg = ReachConfig(dynamics=DYNAMICS)
        self.dynamics_preset = self.cfg.dynamics
        cache = Path(urdf_dir).resolve()
        verified = check_model(MODEL_NAME, cache)
        self.urdf_sha256 = verified["sha256"]
        self.m, joints, self.tau_max, self.probe = make_models(cache / f"{MODEL_NAME}.urdf", verified)
        self.d = mujoco.MjData(self.m)
        self.probe_data = mujoco.MjData(self.probe)
        self.probe_qadr = np.asarray([self.probe.joint(name).qposadr[0] for name in JOINT_ORDER])
        self.rng = np.random.default_rng(seed)
        self.site = self.m.site("tcp_site").id
        self.qadr, self.dadr = self.m.jnt_qposadr[joints], self.m.jnt_dofadr[joints]
        self.lo = self.m.jnt_range[joints, 0] + self.cfg.joint_margin
        self.hi = self.m.jnt_range[joints, 1] - self.cfg.joint_margin
        self.n_sub = round(self.cfg.control_dt / self.m.opt.timestep)
        if not math.isclose(self.n_sub * self.m.opt.timestep, self.cfg.control_dt):
            raise ValueError("伺服周期须是物理步长的整数倍")
        self.home = np.asarray(HOME_RAD)
        if np.any(self.home - HOME_NOISE_RAD < self.lo) or np.any(self.home + HOME_NOISE_RAD > self.hi):
            raise ValueError("i5H 初始位姿扰动范围超过关节裕量")
        self._set_q(self.home)
        mass = np.zeros((self.m.nv, self.m.nv))
        mujoco.mj_fullM(self.m, mass, self.d.qM)
        self.gains = gains_from_inertia(np.diag(mass)[self.dadr], self.cfg.bandwidth_hz, 0.9)
        self.home_tcp = self.tcp()
        # 原任务按 XYZ 均匀采样。用 i5H 的名义腕心平移目标盒中心，保持采样方式。
        self.cfg.goal_low = tuple(self.home_tcp + TARGET_OFFSET_LOW_M)
        self.cfg.goal_high = tuple(self.home_tcp + TARGET_OFFSET_HIGH_M)
        self.episode_checks = []

    def reset(self, seed=None, goal=None):
        if seed is not None:
            self.rng = np.random.default_rng(seed)
        q0 = self.home + self.rng.uniform(-HOME_NOISE_RAD, HOME_NOISE_RAD, 6)
        self._set_q(q0)
        self.q_ref = q0.copy()
        self.goal = np.asarray(goal, float) if goal is not None else self.rng.uniform(self.cfg.goal_low, self.cfg.goal_high)
        if self.goal.shape != (3,) or not np.isfinite(self.goal).all():
            raise ValueError("目标须是由三个有限数值组成的笛卡尔坐标")
        self.t = 0
        self.succeeded = False
        self.last_ref_mask = np.ones(6, dtype=bool)
        self.last_cmd_vel = np.zeros(6)
        self.episode_checks.append({
            "seed": seed, "start_joints_rad": q0.tolist(), "goal_xyz_m": self.goal.tolist(),
            "initial_dist_m": float(np.linalg.norm(self.goal - self.tcp())),
            "executed_steps": 0, "plant_max_contact_points": 0, "mesh_checked_poses": 0,
            "mesh_nonadjacent_contact_poses": 0, "mesh_nonadjacent_contact_pairs": [],
        })
        self.check_mesh_pose()
        return self.obs(), {"goal": self.goal.copy()}

    def step(self, action):
        obs, reward, terminated, truncated, info = super().step(action)
        if obs.shape != (21,) or not np.isfinite(obs).all() or not math.isfinite(reward):
            raise ValueError("ReachEnv 预期 21 维有限观测和有限奖励")
        self.episode_checks[-1]["executed_steps"] = self.t
        self.check_mesh_pose()
        return obs, reward, terminated, truncated, info

    def _substep_check(self):
        episode = self.episode_checks[-1]
        episode["plant_max_contact_points"] = max(episode["plant_max_contact_points"], self.d.ncon)

    def check_mesh_pose(self):
        self.probe_data.qpos[self.probe_qadr] = self.q()
        mujoco.mj_forward(self.probe, self.probe_data)
        episode = self.episode_checks[-1]
        episode["mesh_checked_poses"] += 1
        pairs = episode["mesh_nonadjacent_contact_pairs"]
        hit = False
        for contact in self.probe_data.contact[:self.probe_data.ncon]:
            if contact.dist > 0:
                continue
            a, b = self.probe.geom_bodyid[[contact.geom1, contact.geom2]]
            if a == b or self.probe.body_parentid[a] == b or self.probe.body_parentid[b] == a:
                continue  # 关节相连的 CAD 包络可重叠，单列非相邻网格检查。
            hit = True
            pair = sorted((self.probe.body(a).name, self.probe.body(b).name))
            if pair not in pairs:
                pairs.append(pair)
        episode["mesh_nonadjacent_contact_poses"] += hit


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", required=True, type=Path, help="原工作树外尚不存在的 JSON 报告")
    parser.add_argument("--episodes", type=int, default=6, help="每条基线的回合数")
    parser.add_argument("--seed", type=int, default=1000, help="第一回合 seed，共用同一组目标")
    args = parser.parse_args()
    if args.episodes < 1 or args.seed < 0 or args.out.exists() or args.out.resolve().is_relative_to(UPSTREAM_REPO):
        parser.error("回合数须为正、seed 须非负、报告须为原仓库外的新文件")

    env = I5HReachEnv()
    random_rng = np.random.default_rng(0)  # 原 Embodied-X 随机基线的策略种子，与环境种子独立。
    result = {}
    for name, policy in (("random", lambda e: random_policy(e, random_rng)), ("dls_ik", dls_policy)):
        env.episode_checks.clear()
        metrics = evaluate(env, policy, args.episodes, args.seed)
        for episode, checks in zip(metrics["per_episode"], env.episode_checks):
            episode.update(checks)
        result[name] = metrics
        print(f"{name}: 成功 {metrics['success_rate']:.0%}，最终距离中位数 {metrics['final_dist_m_median']*1000:.2f} mm")

    report = {
        "task": SCENE, "simulation_only": True, "upstream_commit": UPSTREAM_COMMIT,
        "dynamics": DYNAMICS, "official_urdf_sha256": env.urdf_sha256, "mujoco_version": mujoco.__version__,
        "joint_order": list(JOINT_ORDER), "home_rad": list(HOME_RAD), "home_noise_rad": HOME_NOISE_RAD,
        "target_frame": "nominal_urdf_base", "target_site": WRIST_LINK, "home_tcp_xyz_m": env.home_tcp.tolist(),
        "goal_uniform_low_xyz_m": env.cfg.goal_low, "goal_uniform_high_xyz_m": env.cfg.goal_high,
        "observation": ["joint_rad", "joint_velocity_rad_s", "tcp_xyz_m", "goal_xyz_m", "goal_minus_tcp_xyz_m"],
        "observation_dim": env.observation_dim, "action_dim": env.action_dim,
        "action_semantics": "normalized_joint_velocity_integrated_to_servo_position_reference",
        "max_joint_speed_rad_s": env.cfg.max_joint_speed, "policy_timestep_s": env.cfg.control_dt,
        "physics_timestep_s": TIMESTEP_S, "max_steps": env.cfg.max_steps,
        "success": "final distance below success_radius_m", "success_radius_m": env.cfg.success_radius,
        "reward": "-distance -0.01*squared_action_norm -0.1*limit_hit; +1 on first arrival",
        "contact_model": {
            "scene_obstacles": 0, "model_meshes": env.m.nmesh, "plant_contact_response": False,
            "plant_contacts_observed_every_physics_substep": True,
            "independent_mesh_check": "nominal nonadjacent robot mesh contact sampled at reset and 50 Hz policy steps",
        },
        "episode_seeds": list(range(args.seed, args.seed + args.episodes)), "results": result,
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("x", encoding="utf-8") as output:
        json.dump(report, output, indent=2, ensure_ascii=False, allow_nan=False)
        output.write("\n")
    print(f"报告：{args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
