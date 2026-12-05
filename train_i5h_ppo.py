"""在 i5H 固定墙或随机墙 MuJoCo 环境训练与回读 PPO。此入口只使用仿真。"""

from __future__ import annotations

import argparse
from datetime import datetime
from hashlib import sha256
import json
from pathlib import Path
from time import monotonic

import gymnasium as gym
import mujoco
import numpy as np
import stable_baselines3 as sb3
import torch
from stable_baselines3.common.monitor import Monitor
from stable_baselines3.common.vec_env import DummyVecEnv, VecNormalize

from sim_support import ENGINE_SOURCE_COMMIT


OOD_EVALUATION_TASKS = {"wall_rand": "wall_ood", "wall_rand_blind": "wall_ood_blind"}
DETOUR_CURRICULUM = {
    "initial_max_remaining_fraction": 0.25,
    "min_remaining_fraction": 0.07,
    "ramp_done_training_fraction": 0.65,
    "final_original_start_probability": 0.50,
    "minimum_start_clearance_m": 0.02,
    "minimum_distance_beyond_success_m": 0.01,
}
DETOUR_OFF_PATH_WEIGHT = 2.0


def detour_path(start, goal, shift):
    return np.array([start, start + shift, goal + shift, goal])


class GymWall(gym.Env):
    """将仿真动作、观测和随机种子接入 Gymnasium。"""

    metadata = {"render_modes": []}

    def __init__(self, env):
        self.env = env
        self.observation_space = gym.spaces.Box(-np.inf, np.inf, (env.observation_dim,), np.float32)
        self.action_space = gym.spaces.Box(-1.0, 1.0, (env.action_dim,), np.float32)

    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed)
        obs, info = self.env.reset(seed=seed)
        return obs.astype(np.float32), info

    def step(self, action):
        obs, reward, terminated, truncated, info = self.env.step(action)
        return obs.astype(np.float32), float(reward), bool(terminated), bool(truncated), info


class DetourStartWall(GymWall):
    """训练重置从已核验路线的后段退到完整起点，动作仍由 PPO 产生。"""

    def __init__(self, env, step_budget, detour_shift):
        super().__init__(env)
        self.step_budget = step_budget
        self.detour_shift = detour_shift
        self.steps = 0
        self.start_remaining = 1.0

    def reset(self, *, seed=None, options=None):
        obs, info = super().reset(seed=seed, options=options)
        env = self.env
        cfg = DETOUR_CURRICULUM
        progress = min(1.0, self.steps / (self.step_budget * cfg["ramp_done_training_fraction"]))
        max_remaining = cfg["initial_max_remaining_fraction"] + progress * (1 - cfg["initial_max_remaining_fraction"])
        self.start_remaining = 1.0
        if self.np_random.random() < cfg["final_original_start_probability"] * progress:
            return obs, info

        start, goal = env.q(), info["q_goal"]
        path = detour_path(start, goal, self.detour_shift)
        cumulative = np.r_[0.0, np.cumsum(np.linalg.norm(np.diff(path, axis=0), axis=1))]
        for _ in range(12):
            remaining = self.np_random.uniform(cfg["min_remaining_fraction"], max_remaining)
            distance = (1.0 - remaining) * cumulative[-1]
            q = np.array([np.interp(distance, cumulative, axis) for axis in path.T])
            if np.any((q < env.lo) | (q > env.hi)):
                continue
            env._set_q(q)
            # 重置不产生动作或奖励，拒绝已到达及靠障碍过近的初态。
            if (env.clearance() >= cfg["minimum_start_clearance_m"] and
                    np.linalg.norm(env.goal - env.tcp()) > env.cfg.success_radius + cfg["minimum_distance_beyond_success_m"]):
                env.q_ref = q.copy()
                self.start_remaining = remaining
                return env.obs().astype(np.float32), info
        env._set_q(start)
        return obs, info

    def step(self, action):
        self.steps += 1
        obs, reward, terminated, truncated, info = super().step(action)
        info["curriculum_start_remaining_fraction"] = self.start_remaining
        return obs, reward, terminated, truncated, info


class DetourProgressWall(GymWall):
    """训练时只替换进度项，保留直达奖励、碰撞、动作开销和原始观测。"""

    def __init__(self, env, detour_shift):
        super().__init__(env)
        self.detour_shift = detour_shift

    def reset(self, *, seed=None, options=None):
        obs, info = super().reset(seed=seed, options=options)
        path = detour_path(self.env.q(), info["q_goal"], self.detour_shift)
        self.starts = path[:-1]
        self.segments = np.diff(path, axis=0)
        self.lengths = np.linalg.norm(self.segments, axis=1)
        self.completed = np.r_[0.0, np.cumsum(self.lengths)[:-1]]
        self.length = self.lengths.sum()
        self.m_per_rad = np.linalg.norm(self.env.goal - self.env.tcp()) / self.length
        self.last_tcp_distance = float(np.linalg.norm(self.env.goal - self.env.tcp()))
        self.last_detour_distance = self.length * self.m_per_rad
        return obs, info

    def step(self, action):
        obs, reward, terminated, truncated, info = super().step(action)
        # 在六维关节空间投影到最近的路线段，进度由剩余长度和偏离路线的距离组成。
        offset = self.env.q() - self.starts
        fraction = np.clip(np.sum(offset * self.segments, axis=1) / self.lengths**2, 0.0, 1.0)
        deviation = np.linalg.norm(offset - fraction[:, None] * self.segments, axis=1)
        idx = int(np.argmin(deviation))
        remaining = self.length - self.completed[idx] - fraction[idx] * self.lengths[idx]
        detour_distance = (max(0.0, remaining) + DETOUR_OFF_PATH_WEIGHT * deviation[idx]) * self.m_per_rad
        reward += (self.env.progress_reward(self.last_detour_distance, detour_distance)
                   - self.env.progress_reward(self.last_tcp_distance, info["dist"]))
        self.last_detour_distance = detour_distance
        self.last_tcp_distance = info["dist"]
        return obs, reward, terminated, truncated, info


def imitate_detour(policy, vec, env, teacher, seeds, epochs):
    """先拟合已知路标策略的动作，供单独的 PPO 热启动对照。"""
    observations, actions = [], []
    positive_y_starts = 0
    for seed in seeds:
        obs, _ = env.reset(seed=seed)
        positive_y_starts += int(env.tcp()[1] > 0)
        act = teacher(env)
        for _ in range(env.cfg.max_steps):
            action = np.asarray(act(obs), dtype=np.float32)
            observations.append(obs.copy())
            actions.append(action)
            obs, _, term, trunc, info = env.step(action)
            if term or trunc:
                break
        if not info["success"] or info["collision"]:
            raise RuntimeError(f"仿真路标示范 seed={seed} 未通过到达和碰撞检查")
    states = np.asarray(observations, dtype=np.float32)
    vec.obs_rms.update(states)
    inputs = torch.from_numpy(vec.normalize_obs(states))
    targets = torch.from_numpy(np.asarray(actions, dtype=np.float32))
    optimizer = torch.optim.Adam(policy.policy.parameters(), lr=1e-3)
    for _ in range(epochs):
        for indices in torch.randperm(len(states)).split(128):
            distribution = policy.policy.get_distribution(inputs[indices]).distribution
            loss = torch.nn.functional.mse_loss(distribution.mean, targets[indices])
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
    return {"demonstration_seeds": seeds, "demonstration_steps": len(states), "epochs": epochs,
            "demonstration_reset_noise_deg": env.cfg.noise_deg,
            "positive_world_y_starts": positive_y_starts,
            "negative_world_y_starts": len(seeds) - positive_y_starts,
            "last_minibatch_mse": float(loss.detach())}


def paired_scenarios(environment, ood, seeds):
    """记录实际回放的同种子场景，并复核墙体难度以外的条件一致。"""
    pairs = []
    for seed in seeds:
        first, train_info = environment.reset(seed=seed)
        second, ood_info = ood.reset(seed=seed)
        if not (
            first.shape == second.shape
            and np.array_equal(environment.q(), ood.q())
            and np.array_equal(environment.q_goal, ood.q_goal)
            and np.array_equal(environment.goal, ood.goal)
            and np.allclose(environment.wall_center[:2], ood.wall_center[:2], rtol=0, atol=1e-14)
            and np.all(environment.wall_size[[0, 2]] < ood.wall_size[[0, 2]])
            and train_info["sampling_draws"] == ood_info["sampling_draws"]
        ):
            raise ValueError(f"种子 {seed} 的分布内与 OOD 场景没有正确配对")
        pairs.append({
            "seed": seed,
            "sampling_draws": train_info["sampling_draws"],
            "wall_center_xy_m": environment.wall_center[:2].tolist(),
            "train_wall_full_size_xyz_m": environment.wall_size.tolist(),
            "ood_wall_full_size_xyz_m": ood.wall_size.tolist(),
            "start_rad": environment.q().tolist(),
            "goal_rad": environment.q_goal.tolist(),
        })
    return pairs


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True, help="需是新建运行目录")
    parser.add_argument("--task", choices=("wall", *OOD_EVALUATION_TASKS), default="wall",
                        help="固定墙（默认）、带墙观测的随机墙、或随机墙盲测")
    parser.add_argument("--seed", type=int, default=11)
    parser.add_argument("--timesteps", type=int, default=4096)
    parser.add_argument("--n-envs", type=int, default=1)
    parser.add_argument("--rollout-steps", type=int, default=1024)
    parser.add_argument("--batch-size", type=int, default=512)
    parser.add_argument("--eval-seed", type=int, default=1000)
    parser.add_argument("--eval-episodes", type=int, default=3)
    parser.add_argument("--imitate-detour-epochs", type=int, default=0,
                        help="可选分支。从仿真路标示范预训练 actor，再运行 PPO")
    parser.add_argument("--imitation-seed-count", type=int, default=2, help="使用连续的训练种子生成示范")
    parser.add_argument("--imitation-noise-deg", type=float,
                        help="只对示范采样的关节角扰动覆盖，单位度")
    parser.add_argument("--curriculum", choices=("detour-start",),
                        help="只改变训练起点，按既有可行绕行路线逐步恢复完整任务")
    parser.add_argument("--reward-progress", choices=("tcp-distance", "detour-distance"), default="tcp-distance",
                        help="训练期的进度项使用目标直线距离或已核验绕行路线距离")
    args = parser.parse_args(argv)
    rollout_size = args.n_envs * args.rollout_steps
    if min(args.timesteps, args.n_envs, args.rollout_steps, args.eval_episodes) < 1:
        parser.error("训练和评估的环境数、步数和回合数均须为正数")
    if args.batch_size < 2 or rollout_size % args.batch_size:
        parser.error("每次采集的步数（n-envs × rollout-steps）必须是 batch-size 的整数倍，且 batch-size 至少为 2")
    if args.imitate_detour_epochs < 0:
        parser.error("仿真示范轮数须为非负数")
    detour_reward = args.reward_progress == "detour-distance"
    if sum((bool(args.curriculum), bool(args.imitate_detour_epochs), detour_reward)) > 1:
        parser.error("课程、进度奖励和示范初始化分别运行，便于归因")
    if args.imitation_seed_count <= 0:
        parser.error("示范种子数须为正数")
    if args.imitation_noise_deg is not None and (
            not np.isfinite(args.imitation_noise_deg) or args.imitation_noise_deg < 0
    ):
        parser.error("示范关节角扰动须为有限非负数")
    train_seed_count = max(args.n_envs, args.imitation_seed_count if args.imitate_detour_epochs else 1)
    if min(args.seed, args.eval_seed) < 0 or max(args.seed + train_seed_count,
                                               args.eval_seed + args.eval_episodes) > 2**32:
        parser.error("种子范围须与 Gymnasium、NumPy 和 SB3 的 RNG 一致")
    if max(args.seed, args.eval_seed) < min(args.seed + train_seed_count, args.eval_seed + args.eval_episodes):
        parser.error("训练环境的初始种子与评估种子区间必须分开")
    output = args.out.resolve()
    if output.exists():
        parser.error("输出目录已存在，请为本轮指定一个新路径")

    from i5h_reach_wall import DETOUR_SHIFT_RAD, detour_witness_policy, make_i5h_env
    from baselines import evaluate

    counterpart = OOD_EVALUATION_TASKS.get(args.task)
    if counterpart:
        from i5h_random_wall import make_i5h_random_wall_env

    def make_task(task, seed, **overrides):
        if task == "wall":
            return make_i5h_env(seed=seed, **overrides)
        return make_i5h_random_wall_env(task, seed=seed, **overrides)

    eval_env = make_task(args.task, args.eval_seed)
    eval_seeds = list(range(args.eval_seed, args.eval_seed + args.eval_episodes))
    eval_envs = {args.task: eval_env}
    if counterpart:
        eval_envs[counterpart] = make_task(counterpart, args.eval_seed)
        pairs = paired_scenarios(eval_env, eval_envs[counterpart], eval_seeds)
    output.mkdir(parents=True, exist_ok=False)
    manifest = {"started_at": datetime.now().astimezone().isoformat(timespec="seconds"),
                "scope": "i5h fixed-wall MuJoCo only", "plant": eval_env.dynamics_preset,
                "upstream_reference_commit": ENGINE_SOURCE_COMMIT, "scene": eval_env.cfg.scene,
                "wall_center_m": eval_env.wall_center.tolist(), "wall_size_m": eval_env.wall_size.tolist(),
                "joint_reset_noise_deg": eval_env.cfg.noise_deg, "official_urdf_sha256": eval_env.urdf_sha256,
                "versions": {"mujoco": mujoco.__version__, "sb3": sb3.__version__,
                             "gymnasium": gym.__version__, "torch": torch.__version__},
                "training_seed": args.seed, "eval_seeds": eval_seeds,
                "timesteps_requested": args.timesteps, "n_envs": args.n_envs, "rollout_steps": args.rollout_steps,
                "batch_size": args.batch_size, "observation_dim": eval_env.observation_dim,
                "action_dim": eval_env.action_dim, "control_dt_s": eval_env.cfg.control_dt,
                "success_radius_m": eval_env.cfg.success_radius,
                "imitate_detour_epochs": args.imitate_detour_epochs,
                "adapter_sha256": sha256(Path(__file__).with_name("i5h_reach_wall.py").read_bytes()).hexdigest()}
    manifest.update(training_task=args.task, evaluation_tasks=list(eval_envs))
    if args.curriculum:
        manifest["training_reset_curriculum"] = {"name": args.curriculum, **DETOUR_CURRICULUM,
                                                "detour_shift_rad": DETOUR_SHIFT_RAD,
                                                "full_evaluation_reset": True}
    if detour_reward:
        manifest["training_reward_progress"] = {"name": args.reward_progress, "detour_shift_rad": DETOUR_SHIFT_RAD,
                                                "off_path_weight": DETOUR_OFF_PATH_WEIGHT,
                                                "evaluation_uses_original_reward": True}
    if args.imitate_detour_epochs:
        manifest.update(imitation_seed_count=args.imitation_seed_count, imitation_noise_override_deg=args.imitation_noise_deg)
    if counterpart:
        from i5h_random_wall import CENTER_X_M, CENTER_Y_M, DETOUR_MIN_M, ENDPOINT_MIN_M, OOD_SIZE, THICKNESS_M, TRAIN_SIZE

        # 随机场景清单替代固定墙中心；带墙观测和盲测对应同一采样协议。
        manifest.pop("wall_center_m")
        manifest.pop("wall_size_m")
        manifest.update(
            scope="i5h random-wall MuJoCo only",
            random_wall_adapter_sha256=sha256(Path(__file__).with_name("i5h_random_wall.py").read_bytes()).hexdigest(),
            wall_sampling={
                "x_center_range_m": CENTER_X_M, "y_center_range_m": CENTER_Y_M, "thickness_m": THICKNESS_M,
                "train_size_ranges_m": TRAIN_SIZE, "ood_size_ranges_m": OOD_SIZE,
                "min_endpoint_clearance_m": ENDPOINT_MIN_M, "min_detour_clearance_m": DETOUR_MIN_M,
            },
            paired_eval_scenes=pairs,
        )
    (output / "run.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")

    def env_factory(rank):
        def factory():
            base = make_task(args.task, args.seed + rank)
            environment, info_keys = GymWall(base), ()
            if args.curriculum:
                environment = DetourStartWall(base, args.timesteps / args.n_envs, np.asarray(DETOUR_SHIFT_RAD))
                info_keys = ("success", "collision", "curriculum_start_remaining_fraction")
            elif detour_reward:
                environment = DetourProgressWall(base, np.asarray(DETOUR_SHIFT_RAD))
                info_keys = ("success", "collision")
            return Monitor(environment, str(output / f"monitor_{rank}"), info_keywords=info_keys)

        return factory

    # 小规模 CPU 运行采用顺序向量环境。网络与 PPO 超参数沿用原固定墙的基线设置。
    torch.set_num_threads(1)
    vec = VecNormalize(DummyVecEnv([env_factory(rank) for rank in range(args.n_envs)]),
                       norm_obs=True, norm_reward=True, clip_obs=10.0)
    options = dict(n_steps=args.rollout_steps, batch_size=args.batch_size, n_epochs=10, learning_rate=3e-4,
                   gamma=0.99, gae_lambda=0.95, clip_range=0.2, ent_coef=0.0,
                   policy_kwargs={"net_arch": [256, 256]})
    if args.imitate_detour_epochs:
        options["policy_kwargs"]["log_std_init"] = -1.6

    def evaluate_actor(actor, statistics, environment):
        def make_policy(_env):
            return lambda obs: actor.predict(statistics.normalize_obs(obs.astype(np.float32)[None]),
                                             deterministic=True)[0][0]

        return evaluate(environment, make_policy, args.eval_episodes, args.eval_seed)

    try:
        policy = sb3.PPO("MlpPolicy", vec, **options, seed=args.seed, verbose=1, device="cpu")
        if args.imitate_detour_epochs:
            seeds = list(range(args.seed, args.seed + args.imitation_seed_count))
            overrides = {} if args.imitation_noise_deg is None else {"noise_deg": args.imitation_noise_deg}
            imitation = imitate_detour(policy, vec, make_task(args.task, args.seed, **overrides), detour_witness_policy,
                                       seeds, args.imitate_detour_epochs)
            warm_start = {task: evaluate_actor(policy, vec, environment) for task, environment in eval_envs.items()}
            imitation["evaluation_before_ppo"] = warm_start[args.task]
            if counterpart:
                imitation["evaluation_before_ppo_by_task"] = warm_start
            (output / "imitation.json").write_text(json.dumps(imitation, indent=2, allow_nan=False) + "\n",
                                                   encoding="utf-8")
        start = monotonic()
        policy.learn(total_timesteps=args.timesteps, progress_bar=False)
        elapsed = monotonic() - start
        actual_steps = policy.num_timesteps
        policy.save(output / "ppo")
        vec.save(str(output / "vecnormalize.pkl"))
    finally:
        vec.close()

    # 以磁盘回读产物为准。评估只做推理，不再更新归一化统计量。
    eval_vec = VecNormalize.load(str(output / "vecnormalize.pkl"),
                                 DummyVecEnv([lambda: GymWall(make_task(args.task, args.eval_seed))]))
    try:
        eval_vec.training = False
        eval_vec.norm_reward = False
        policy = sb3.PPO.load(output / "ppo.zip", device="cpu")
        evaluations = {task: evaluate_actor(policy, eval_vec, environment) for task, environment in eval_envs.items()}
    finally:
        eval_vec.close()
    report = evaluations[args.task].copy()
    report.update(manifest, timesteps_trained=actual_steps, train_wall_s=round(elapsed, 3),
                  checkpoint_readback=True, ppo_options=options)
    if counterpart:
        report["evaluation_from_saved_checkpoint_by_task"] = evaluations
        report["evaluation_uses_training_observation_statistics"] = True
    (output / "eval.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    for task, metrics in evaluations.items():
        print(f"i5H PPO {task}: {actual_steps} 步，成功率 {metrics['success_rate']:.0%}，"
              f"碰撞率 {metrics['collision_rate']:.0%}，日志 {output / 'eval.json'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
