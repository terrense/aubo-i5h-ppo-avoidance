"""Reference controllers and fixed-seed episode evaluation."""

from __future__ import annotations

from typing import Callable, Dict, List

import numpy as np

from motion_core import ReachEnv


def dls_policy(env: ReachEnv, gain: float = 3.0, damping: float = 0.05) -> Callable:
    def act(obs):
        err = obs[18:21]
        J = env.jacobian()
        dq = J.T @ np.linalg.solve(J @ J.T + damping ** 2 * np.eye(3), gain * err)
        a = dq / env.cfg.max_joint_speed
        m = np.max(np.abs(a))
        return a / m if m > 1 else a
    return act


def apf_policy(env, gain: float = 3.0, damping: float = 0.05, k_rep: float = 0.02, d0: float = 0.10) -> Callable:
    """Repulsion from EVERY link capsule within d0 of an obstacle (its closest obstacle point),
    mapped to joint space through the point Jacobian, summed with the DLS attraction."""
    import mujoco
    att = dls_policy(env, gain, damping)
    jp = np.zeros((3, env.m.nv))

    def act(obs):
        dq = att(obs) * env.cfg.max_joint_speed
        for d, p_robot, n, body in env.repulsion_points(d0):
            mujoco.mj_jac(env.m, env.d, jp, None, p_robot, body)
            dd = max(d, 0.005)
            dq = dq + jp[:, env.dadr].T @ (k_rep * (1.0 / dd - 1.0 / d0) / dd ** 2 * n)
        a = dq / env.cfg.max_joint_speed
        m = np.max(np.abs(a))
        return a / m if m > 1 else a
    return act


def evaluate(env: ReachEnv, make_policy: Callable[[ReachEnv], Callable], episodes: int, seed: int) -> Dict:
    results: List[Dict] = []
    for ep in range(episodes):
        obs, info = env.reset(seed=seed + ep)
        policy = make_policy(env)
        path, steps_to_success, limit_hits, min_clear = 0.0, None, 0, float("inf")
        prev = env.tcp()
        for k in range(env.cfg.max_steps):
            obs, r, term, trunc, inf = env.step(policy(obs))
            path += float(np.linalg.norm(env.tcp() - prev))
            prev = env.tcp()
            limit_hits += int(inf["limit_hit"])
            min_clear = min(min_clear, inf.get("clearance", float("inf")))
            if inf["success"] and steps_to_success is None:
                steps_to_success = k + 1
            if term or trunc:
                break
        results.append({"success": bool(inf["success"]), "final_dist_m": inf["dist"], "path_m": path,
                        "time_to_reach_s": None if steps_to_success is None else steps_to_success * env.cfg.control_dt,
                        "limit_hit_steps": limit_hits, "collision": bool(inf.get("collision", False)),
                        "min_clearance_m": None if min_clear == float("inf") else min_clear})
    succ = [r for r in results if r["success"]]
    return {"episodes": episodes, "success_rate": len(succ) / episodes,
            "final_dist_m_median": float(np.median([r["final_dist_m"] for r in results])),
            "time_to_reach_s_median": float(np.median([r["time_to_reach_s"] for r in succ])) if succ else None,
            "path_m_median": float(np.median([r["path_m"] for r in results])),
            "limit_hit_episodes": sum(r["limit_hit_steps"] > 0 for r in results),
            "collision_rate": sum(r["collision"] for r in results) / episodes, "per_episode": results}
