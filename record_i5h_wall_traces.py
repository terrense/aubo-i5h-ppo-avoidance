"""在 WSL 仿真记录固定墙逐步轨迹，可读取已保存的 PPO 和归一化参数。"""

from __future__ import annotations

import argparse
from contextlib import ExitStack
import hashlib
import json
from math import isclose, isfinite
from pathlib import Path
import sys


def observation_names(joints):
    return (
        [f"q_rad.{joint}" for joint in joints]
        + [f"dq_rad_s.{joint}" for joint in joints]
        + [f"{field}.{axis}" for field in ("tcp_m", "goal_m", "goal_minus_tcp_m") for axis in "xyz"]
        + ["obstacle_clearance_m"]
    )


class EpisodeRecorder:
    """由原 evaluate 驱动 reset/step，记录器原样返回环境结果。"""

    def __init__(self, env, tags):
        self.env = env
        self.tags = tags
        self.rows = []
        self.step_index = 0

    def __getattr__(self, name):
        return getattr(self.env, name)

    def reset(self, *, seed):
        observation, info = self.env.reset(seed=seed)
        self.observation = observation.tolist()
        self.rows.append({
            **self.tags, "event": "episode_start", "observation": self.observation,
            "q_rad": self.observation[:6],
        })
        return observation, info

    def step(self, action):
        # 保存传给 step 的原动作，再记录执行后的状态。速度动作与下一帧关节角独立。
        input_action = action.tolist()
        if len(input_action) != 6 or any(not -1.0 <= value <= 1.0 for value in input_action):
            raise ValueError("归一化关节速度动作须为六个有限值且介于 -1 和 1")
        next_observation, reward, terminated, truncated, info = self.env.step(action)
        # 读取此控制周期末实际使用的位置参考，环境已完成速度积分和限位裁剪。
        servo_target = self.env.q_ref.tolist()
        if len(servo_target) != 6 or not all(isfinite(value) for value in servo_target):
            raise RuntimeError("仿真伺服位置参考须为六个有限弧度值")
        next_observation_values = next_observation.tolist()
        next_q = self.env.q().tolist()
        if next_q != next_observation_values[:6] or len(next_observation_values) != len(self.observation):
            raise RuntimeError("下一步关节状态和观测格式不一致")
        self.rows.append({
            **self.tags, "event": "transition", "step_index": self.step_index,
            "observation": self.observation, "q_rad": self.observation[:6],
            "action_normalized_joint_velocity": input_action,
            "servo_target_end_of_step_rad": servo_target,
            "next_observation": next_observation_values, "next_q_rad": next_q,
            "reward": float(reward), "success": bool(info["success"]),
            "collision": bool(info["collision"]), "clearance_m": float(info["clearance"]),
            "tcp_error_m": float(info["dist"]), "joint_limit_hit": bool(info["limit_hit"]),
            "terminated": bool(terminated), "truncated": bool(truncated),
        })
        self.observation = next_observation_values
        self.step_index += 1
        return next_observation, reward, terminated, truncated, info

    def finish(self, metrics, columns):
        steps = self.rows[1:]
        last = steps[-1]
        initial_observation = self.rows[0]["observation"]
        if len(initial_observation) != len(columns) or not (last["terminated"] or last["truncated"]):
            raise RuntimeError("回合观测格式不一致，或没有正常结束")
        if (last["success"] != metrics["success"] or last["collision"] != metrics["collision"]
                or not isclose(last["tcp_error_m"], metrics["final_dist_m"], abs_tol=1e-12)
                or not isclose(min(row["clearance_m"] for row in steps), metrics["min_clearance_m"], abs_tol=1e-12)):
            raise RuntimeError("回合轨迹与原评估器指标不一致")
        end = {
            **self.tags, "event": "episode_end", "steps": len(steps),
            "reward_sum": sum(row["reward"] for row in steps),
            "terminated": last["terminated"], "truncated": last["truncated"],
            **metrics,
        }
        self.rows.append(end)
        return end


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True, help="用于写入 JSONL 和 summary.json 的全新目录")
    parser.add_argument("--seed", type=int, default=1000, help="各个算法共用的回合种子")
    parser.add_argument("--policy", choices=("dls", "apf", "waypoint"), action="append", help="可重复指定")
    parser.add_argument("--ppo", metavar="名称=运行目录", action="append", default=[],
                        help="回读固定墙 PPO 检查点，可以重复指定")
    args = parser.parse_args()
    output = args.out.resolve()
    if output.exists() or args.seed < 0:
        parser.error("--out 必须是全新目录，--seed 必须非负")

    # 仿真复现不必为生成轨迹留下 Python 字节码。
    sys.dont_write_bytecode = True
    import mujoco
    from i5h_reach_wall import (
        JOINT_ORDER, SCENE, ENGINE_SOURCE_COMMIT, apf_policy, detour_witness_policy, dls_policy,
        evaluate, make_i5h_env,
    )

    env = make_i5h_env(seed=args.seed)
    columns = observation_names(JOINT_ORDER)
    all_rows = []
    episodes = []
    factory_by_name = {"dls": dls_policy, "apf": apf_policy, "waypoint": detour_witness_policy}
    controllers = dict.fromkeys(args.policy or (() if args.ppo else ("dls", "apf")))
    checkpoints = {}
    with ExitStack() as stack:
        for entry in args.ppo:
            name, _, directory = entry.partition("=")
            if not name or not directory or name in factory_by_name:
                parser.error("--ppo 需要不同于已有策略的唯一名称和固定墙运行目录")
            from stable_baselines3 import PPO
            from stable_baselines3.common.vec_env import DummyVecEnv, VecNormalize
            from train_i5h_ppo import GymWall

            run = Path(directory)
            report = json.loads((run / "eval.json").read_text(encoding="utf-8"))
            if report["training_task"] != "wall" or report["scene"] != SCENE:
                parser.error("--ppo 需要同一固定墙任务的检查点")
            vec = VecNormalize.load(str(run / "vecnormalize.pkl"), DummyVecEnv([lambda: GymWall(env)]))
            stack.callback(vec.close)
            vec.training = False
            vec.norm_reward = False
            model = PPO.load(run / "ppo.zip", device="cpu")

            def make_ppo(_env, actor=model, statistics=vec):
                return lambda obs: actor.predict(statistics.normalize_obs(obs.astype("float32")[None]),
                                                 deterministic=True)[0][0]

            factory_by_name[name] = make_ppo
            controllers[name] = None
            checkpoints[name] = {"directory": str(run), "timesteps_trained": report["timesteps_trained"],
                                 "training_seed": report["training_seed"]}

        for controller in controllers:
            tags = {
                "episode_id": f"{SCENE}/{args.seed}/{controller}", "source": "simulation",
                "robot": "aubo_i5H", "scene": SCENE, "policy": controller, "seed": args.seed,
            }
            recorder = EpisodeRecorder(env, tags)
            result = evaluate(recorder, factory_by_name[controller], episodes=1, seed=args.seed)
            episodes.append(recorder.finish(result["per_episode"][0], columns))
            all_rows.extend(recorder.rows)

    adapter = Path(__file__).with_name("i5h_reach_wall.py")
    summary = {
        "schema_version": 3, "robot": "aubo_i5H", "source": "simulation", "scene": SCENE,
        "engine_source_commit": ENGINE_SOURCE_COMMIT, "adapter_sha256": hashlib.sha256(adapter.read_bytes()).hexdigest(),
        "mujoco_version": mujoco.__version__, "dynamics": env.dynamics_preset, "urdf_sha256": env.urdf_sha256,
        "wall_center_m": env.wall_center.tolist(), "wall_size_m": env.wall_size.tolist(),
        "control_period_s": env.cfg.control_dt, "success_radius_m": env.cfg.success_radius,
        "observation_columns": columns, "action_joint_order": list(JOINT_ORDER),
        "action_semantics": "Normalized joint velocity given to step, multiplied by max_joint_speed_rad_s inside the environment",
        "servo_target_semantics": "Absolute simulated servo position reference q_ref in radians, read after integration and joint-limit clipping at the end of the control interval",
        "max_joint_speed_rad_s": env.cfg.max_joint_speed,
        "clearance_semantics": "Minimum conservative capsule clearance to the wall within the control step, meters",
        "collision_semantics": "Cumulative conservative capsule collision with wall, as detected by original evaluator",
        "trace": "traces.jsonl", "rows": len(all_rows), "episodes": episodes,
        "verified_with": "baselines.evaluate against terminal trace and minimum clearance",
    }
    if checkpoints:
        summary["ppo_checkpoints"] = checkpoints
    # 验证并编码完整日志后再创建输出目录，失败的回合不会留下成功报告。
    log_text = "".join(json.dumps(row, allow_nan=False) + "\n" for row in all_rows)
    summary_text = json.dumps(summary, indent=2, allow_nan=False) + "\n"
    output.mkdir(parents=True, exist_ok=False)
    (output / "traces.jsonl").write_text(log_text, encoding="utf-8")
    (output / "summary.json").write_text(summary_text, encoding="utf-8")
    for episode in episodes:
        print(f"{episode['policy']} seed={episode['seed']} steps={episode['steps']} "
              f"success={episode['success']} collision={episode['collision']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
