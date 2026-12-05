"""Load i5H PPO checkpoints and compare fixed, paired random and OOD simulation scenes."""

from __future__ import annotations

import argparse
from hashlib import sha256
import json
from pathlib import Path

import numpy as np
import stable_baselines3 as sb3
import torch
from stable_baselines3.common.vec_env import DummyVecEnv, VecNormalize

from i5h_reach_wall import detour_witness_policy, make_i5h_env
from i5h_random_wall import make_i5h_random_wall_env
from train_i5h_ppo import GymWall, paired_scenarios
from baselines import apf_policy, dls_policy, evaluate
from planner import evaluate_planner


def environments(observation_dim):
    if observation_dim not in (22, 28):
        raise ValueError(f"Unexpected checkpoint observation dimension: {observation_dim}")
    suffix = "_blind" if observation_dim == 22 else ""
    return {
        "fixed": make_i5h_env(),
        "random_id": make_i5h_random_wall_env("wall_rand" + suffix),
        "paired_ood": make_i5h_random_wall_env("wall_ood" + suffix),
    }


def evaluate_checkpoint(run, seed, episodes):
    with (run / "eval.json").open(encoding="utf-8") as stream:
        source = json.load(stream)
    task = source["training_task"]
    obs_dim = source["observation_dim"]
    if task == "wall":
        make_training_env = make_i5h_env
    elif task in ("wall_rand", "wall_rand_blind"):
        make_training_env = lambda: make_i5h_random_wall_env(task)
    else:
        raise ValueError(f"Unexpected stored task: {task}")
    scenes = environments(obs_dim)
    pairs = paired_scenarios(scenes["random_id"], scenes["paired_ood"], range(seed, seed + episodes))
    checkpoint, statistics = run / "ppo.zip", run / "vecnormalize.pkl"
    vec = VecNormalize.load(str(statistics), DummyVecEnv([lambda: GymWall(make_training_env())]))
    try:
        vec.training = False
        vec.norm_reward = False
        policy = sb3.PPO.load(checkpoint, device="cpu")
        if policy.observation_space.shape != (obs_dim,) or policy.num_timesteps != source["timesteps_trained"]:
            raise ValueError(f"Saved checkpoint and run manifest disagree: {run}")
        frozen_stats = vec.obs_rms.mean.copy(), vec.obs_rms.var.copy(), vec.obs_rms.count

        def policy_factory(env):
            def act(observation):
                if obs_dim == 28 and env.observation_dim == 22:
                    # 固定墙的模型未变。追加这堵墙的实际中心和半尺寸，以匹配随机墙训练时的输入。
                    observation = np.r_[observation, env.wall_center, env.wall_size / 2]
                batch = vec.normalize_obs(observation.astype(np.float32)[None])
                return policy.predict(batch, deterministic=True)[0][0]
            return act

        results = {name: evaluate(env, policy_factory, episodes, seed) for name, env in scenes.items()}
        if not (np.array_equal(vec.obs_rms.mean, frozen_stats[0])
                and np.array_equal(vec.obs_rms.var, frozen_stats[1]) and vec.obs_rms.count == frozen_stats[2]):
            raise RuntimeError("Held-out evaluation changed the saved training statistics")
    finally:
        vec.close()
    return {
        "training_task": task, "observation_dim": obs_dim, "training_seed": source["training_seed"],
        "timesteps_trained": source["timesteps_trained"],
        "imitation_epochs": source["imitate_detour_epochs"],
        "ppo_zip_sha256": sha256(checkpoint.read_bytes()).hexdigest(),
        "vecnormalize_sha256": sha256(statistics.read_bytes()).hexdigest(),
        "fixed_wall_features_appended_for_28d": obs_dim == 28,
        "paired_wall_scenes": pairs, "results": results,
    }


def classical_baselines(seed, episodes, include_planner):
    results = {}
    for name, env in environments(28).items():
        methods = {
            "dls": evaluate(env, dls_policy, episodes, seed),
            "apf": evaluate(env, apf_policy, episodes, seed),
            "known_waypoint_witness": evaluate(env, detour_witness_policy, episodes, seed),
        }
        if include_planner:
            methods["rrt_connect_with_joint_goal"] = evaluate_planner(env, episodes, seed)
        results[name] = methods
        print(f"完成 {name} 的经典控制与已知路标对照", flush=True)
    return results


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("runs", type=Path, nargs="*", help="含已保存 PPO 检查点及 eval.json 的目录")
    parser.add_argument("--out", required=True, type=Path, help="新的 JSON 文件")
    parser.add_argument("--seed", type=int, default=1000)
    parser.add_argument("--episodes", type=int, default=12)
    parser.add_argument("--classical", action="store_true", help="另行评估原 DLS、APF 及已知路标")
    parser.add_argument("--include-planner", action="store_true", help="给经典对照增加使用目标关节角的 RRT-Connect")
    args = parser.parse_args()
    if args.out.exists():
        parser.error("--out 必须是全新路径")
    if args.episodes < 1 or args.seed < 0 or not (args.runs or args.classical) or (
            args.include_planner and not args.classical):
        parser.error("请指定正回合数与非负种子，并选择检查点或经典控制")
    if len({run.name for run in args.runs}) != len(args.runs):
        parser.error("检查点目录名称须互不重复")
    torch.set_num_threads(1)
    report = {
        "simulation_only": True,
        "episode_seeds": list(range(args.seed, args.seed + args.episodes)),
        "fixed_scene": "两个相反起终方向按种子选择，固定墙无关节扰动",
        "paired_scenes": "相同墙中心、起点与目标关节角，OOD 只加宽加高",
        "policy_metric": "旧评估器的末帧到达判定和回合内保守包络触墙统计",
        "policies": {},
    }
    if args.classical:
        report["classical_baselines"] = classical_baselines(args.seed, args.episodes, args.include_planner)
        report["joint_goal_available_to"] = ["known_waypoint_witness"] + (
            ["rrt_connect_with_joint_goal"] if args.include_planner else []
        )
    for run in args.runs:
        evaluation = evaluate_checkpoint(run, args.seed, args.episodes)
        report["policies"][run.name] = evaluation
        for scene, result in evaluation["results"].items():
            print(f"{run.name} / {scene}: 到达 {result['success_rate']:.0%}，碰撞 {result['collision_rate']:.0%}",
                  flush=True)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("x", encoding="utf-8") as stream:
        json.dump(report, stream, indent=2, ensure_ascii=False, allow_nan=False)
        stream.write("\n")
    print(f"报告：{args.out}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
