"""Shared reaching dynamics, observations, rewards and wall collision metrics."""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Dict, Optional, Tuple

import mujoco
import numpy as np

from servo import servo_torque


SEG_SAMPLES = 32


@dataclass
class ReachConfig:
    max_steps: int = 200
    control_dt: float = 0.02
    max_joint_speed: float = 1.0          # rad/s at |a| = 1
    success_radius: float = 0.02          # m
    goal_low: Tuple[float, float, float] = (-0.95, -0.45, 0.35)
    goal_high: Tuple[float, float, float] = (-0.45, 0.45, 0.95)
    bandwidth_hz: float = 8.0
    joint_margin: float = math.radians(10)
    dynamics: str = "placeholder"         # "placeholder" (the archived M5 setting) | "identified_run02"
    substep_collision_check: bool = False  # legacy: collision is checked once per policy step


class ReachEnv:
    observation_dim = 21
    action_dim = 6

    def _set_q(self, q) -> None:
        mujoco.mj_resetData(self.m, self.d)
        self.d.qpos[self.qadr] = q
        mujoco.mj_forward(self.m, self.d)

    def tcp(self) -> np.ndarray:
        return self.d.site_xpos[self.site].copy()

    def q(self) -> np.ndarray:
        return self.d.qpos[self.qadr].copy()

    def obs(self) -> np.ndarray:
        tcp = self.tcp()
        return np.concatenate([self.q(), self.d.qvel[self.dadr], tcp, self.goal, self.goal - tcp])

    def jacobian(self) -> np.ndarray:
        jp = np.zeros((3, self.m.nv))
        mujoco.mj_jacSite(self.m, self.d, jp, None, self.site)
        return jp[:, self.dadr]

    def step(self, action) -> Tuple[np.ndarray, float, bool, bool, Dict]:
        a = np.clip(np.asarray(action, float), -1.0, 1.0)
        v = a * self.cfg.max_joint_speed
        limit_hit = 0
        for _ in range(self.n_sub):
            self.q_ref = self.q_ref + v * self.m.opt.timestep
            clipped = np.clip(self.q_ref, self.lo, self.hi)
            # Which joints actually moved: capture BEFORE self.q_ref is overwritten. The old code
            # compared `clipped == self.q_ref` AFTER the assignment, which is `clipped == clipped`
            # and therefore always True - the mask never suppressed the velocity feed-forward.
            mask = clipped == self.q_ref
            limit_hit += int(np.any(~mask))
            self.q_ref = clipped
            self.last_ref_mask, self.last_cmd_vel = mask.copy(), v * mask
            q, dq = self.d.qpos[self.qadr], self.d.qvel[self.dadr]
            # a clipped joint is NOT moving in the commanded direction: feeding the servo a desired
            # velocity it cannot follow pushes it against the limit.
            tau = servo_torque(q, dq, self.q_ref, v * mask, self.d.qfrc_bias[self.dadr], self.gains, self.tau_max)
            self.d.ctrl[:] = tau
            mujoco.mj_step(self.m, self.d)
            self._substep_check()
        self.t += 1
        dist = float(np.linalg.norm(self.goal - self.tcp()))
        reward = -dist - 0.01 * float(a @ a) - 0.1 * (limit_hit > 0)
        if dist < self.cfg.success_radius and not self.succeeded:
            reward += 1.0
            self.succeeded = True
        truncated = self.t >= self.cfg.max_steps
        return self.obs(), reward, False, truncated, {"dist": dist, "limit_hit": limit_hit > 0,
                                                      "success": dist < self.cfg.success_radius}

    def _substep_check(self) -> None:
        """Hook called after every physics substep. No-op here; the wall env overrides it to
        detect a collision that happens INSIDE a policy step (the legacy evaluator only looked at
        the state at the end of the step, so a brief intersection was invisible)."""
        return None


@dataclass
class WallConfig(ReachConfig):
    max_steps: int = 300
    scene: str = "wall"
    query: Optional[str] = "sweep_60"  # None: sample start/goal from the scene's sample_queries TCP boxes
    pool_size: int = 256              # sampled mode: valid start / goal configurations (fixed pool_seed)
    pool_seed: int = 7
    collision_model: str = "capsules"  # capsules (1 enclosing capsule/link, coarse) | points (mesh surface samples, tight)
    point_voxel: float = 0.01          # points model: voxel size (m); margin = voxel * sqrt(3)
    point_spacing: float = 0.005       # points model: surface sampling spacing (m)
    noise_deg: float = 8.0
    clearance_cap: float = 0.20
    shaping_margin: float = 0.05
    shaping_weight: float = 1.0
    collision_penalty: float = 10.0
    progress_weight: float = 10.0
    # geometry / detection strictness (both default to the LEGACY behaviour so the archived
    # evaluations stay reproducible; the corrected evaluator turns them on)
    conservative_geometry: bool = False   # subtract the sampling error so the clearance is a
                                           # rigorous LOWER bound (see pair_distances)
    # SIMULATION-ONLY diagnostic switch. The default keeps the archived behaviour: the episode
    # ENDS at the first conservative-envelope contact. That termination is what the training and
    # the completion statistics use, and it must not change.
    #
    # It is also a CENSORING mechanism, and that has to be measured rather than assumed: if the
    # arm is stopped the moment the (conservative) capsule envelope touches the obstacle, the arm
    # never gets the chance to reach a REAL contact, so "the mesh checker found no contact" says
    # nothing about what the unfiltered policy would have done if it had been allowed to continue.
    # With `terminate_on_contact=False` the episode runs on past the envelope contact (up to
    # `post_contact_steps` extra steps) and the independent mesh checker can then measure what
    # actually happens. This mode exists ONLY for the physical-contact diagnostic and MUST NOT
    # be used for a completion statistic or on hardware.
    terminate_on_contact: bool = True
    post_contact_steps: int = 60           # extra steps allowed after the first envelope contact
    # reward shaping (legacy by default; the audited P1-a fixes are opt-in so the archived
    # policies stay comparable)
    gamma: float = 0.99
    discount_consistent_shaping: bool = False  # use gamma*Phi(s') - Phi(s) instead of d_t - d_(t+1)
    limit_penalty: float = 0.0            # the base reward's joint-limit penalty (dropped by legacy)
    # generalisation experiment: a new wall every episode (None = the scene's fixed wall)
    wall_ranges: Optional[Dict[str, Tuple[float, float]]] = None  # keys cx, cy, height, width (m)
    wall_in_obs: bool = False          # append wall centre + half sizes (6) to the observation


class ReachWallEnv(ReachEnv):
    observation_dim = 22

    def _segments_world(self) -> Tuple[np.ndarray, np.ndarray]:
        R = self.d.xmat[self.cap_body].reshape(-1, 3, 3)
        p = self.d.xpos[self.cap_body]
        A = np.einsum("nij,nj->ni", R, self.cap_a) + p
        B = np.einsum("nij,nj->ni", R, self.cap_b) + p
        return A, B

    @staticmethod
    def _unit_away(robot_pt: np.ndarray, box_pt: np.ndarray, centre: np.ndarray) -> np.ndarray:
        n = robot_pt - box_pt
        bad = np.linalg.norm(n, axis=-1) < 1e-9          # robot point inside the box: away from its centre
        n[bad] = robot_pt[bad] - centre[bad]
        return n / (np.linalg.norm(n, axis=-1, keepdims=True) + 1e-12)

    def pair_distances(self, conservative: Optional[bool] = None) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Every (link, box) pair -> (signed clearance, nearest point on the robot surface, unit normal away from the box).

        The capsule-to-box distance is computed by sampling SEG_SAMPLES points along the capsule
        axis. The minimum over those samples is an UPPER bound on the true segment-to-box distance,
        so by itself the clearance is NOT conservative: a thin obstacle between two samples can be
        missed entirely (a unit-length axis with a 2 mm box at its midpoint reports +13.1 mm while
        the capsule actually intersects it).

        With `conservative_geometry` the sampling error is subtracted: the distance from a point to
        a closed convex set is 1-Lipschitz in that point, so along a segment of length L sampled at
        N equally spaced points the true minimum is at least (sampled minimum) - L/(2(N-1)). The
        result is then a rigorous LOWER bound on the segment-box distance, and after subtracting the
        capsule radius a lower bound on the capsule-box clearance.

        The returned nearest point and normal still come from the best SAMPLE, so they are an
        approximation of the true closest point; they are used for the repulsion direction and the
        distance Jacobian, not for the safety decision itself.
        """
        if self.cfg.collision_model == "points":
            return self._pair_distances_points()
        A, B = self._segments_world()
        pts = A[self._pi, None, :] + self._t[None, :, None] * (B - A)[self._pi, None, :]   # (P, S, 3)
        lo, hi = self.box_lo[self._pb][:, None, :], self.box_hi[self._pb][:, None, :]
        q = np.clip(pts, lo, hi)
        dist = np.linalg.norm(pts - q, axis=2)                                               # 0 inside
        k = np.argmin(dist, axis=1)
        idx = np.arange(len(self.pairs))
        seg, box = pts[idx, k], q[idx, k]
        centre = 0.5 * (self.box_lo[self._pb] + self.box_hi[self._pb])
        n = self._unit_away(seg, box, centre)
        r = self.cap_r[self._pi]
        d = dist[idx, k]
        use_conservative = self.cfg.conservative_geometry if conservative is None else conservative
        if use_conservative:
            seg_len = np.linalg.norm(B - A, axis=1)[self._pi]
            d = d - seg_len / (2.0 * (SEG_SAMPLES - 1))   # == segment_box_distance_bound per pair
        return d - r, seg - n * r[:, None], n

    def _pair_distances_points(self):
        R = self.d.xmat[self.link_body].reshape(-1, 3, 3)
        X = self.d.xpos[self.link_body]
        # broad phase: link bounding spheres vs boxes. Pairs farther than the observation cap keep that
        # lower bound (sphere distance) and their points are never transformed.
        C = np.einsum("lij,lj->li", R, self.sphere_c) + X
        sph = np.linalg.norm(C[self._pi] - np.clip(C[self._pi], self.box_lo[self._pb], self.box_hi[self._pb]), axis=1) - self.sphere_r[self._pi]
        d = np.maximum(sph, 0.0) + self.pt_margin
        rp = C[self._pi].copy(); bp = np.clip(C[self._pi], self.box_lo[self._pb], self.box_hi[self._pb])
        near = sph < self.cfg.clearance_cap + 0.05
        for li in np.unique(self._pi[near]):
            sl = self.pt_slices[li]
            W = self.pt_local[sl] @ R[li].T + X[li]
            for k in np.where(near & (self._pi == li))[0]:
                lo, hi = self.box_lo[self._pb[k]], self.box_hi[self._pb[k]]
                q = np.clip(W, lo, hi)
                dist = np.linalg.norm(W - q, axis=1)
                inside = dist == 0.0
                if inside.any():  # penetration depth (negative): distance to the nearest face
                    dist[inside] = -np.minimum(W[inside] - lo, hi - W[inside]).min(axis=1)
                j = int(np.argmin(dist))
                d[k], rp[k], bp[k] = dist[j], W[j], q[j]
        centre = 0.5 * (self.box_lo[self._pb] + self.box_hi[self._pb])
        return d - self.pt_margin, rp, self._unit_away(rp, bp, centre)

    def clearance(self, with_detail: bool = False, conservative: Optional[bool] = None):
        d, _, _ = self.pair_distances(conservative)
        i = int(np.argmin(d))
        return (float(d[i]), self.pairs[i]) if with_detail else float(d[i])

    def _substep_check(self) -> None:
        """Collision detection INSIDE a policy step (opt-in, see WallConfig.substep_collision_check).

        The legacy evaluator only looked at the state at the END of a 20 ms policy step, so the arm
        could pass through an obstacle and be back outside before the check ran. This checks the
        clearance after every physics substep and keeps the worst one, so a brief intersection is
        counted and the true minimum clearance is reported.
        """
        if not self.cfg.substep_collision_check:
            return
        d = self.clearance()
        if d < self.min_clearance_step:
            self.min_clearance_step = d
        if d < 0.0 and not self.collided:
            _, (ci, bi) = self.clearance(with_detail=True)
            self.last_pair = (self.capsules[ci].link, self.box_names[bi])
            self.substep_collision = True

    def repulsion_points(self, d0: float):
        """[(signed distance, point on the robot surface, unit normal away from the box, body id)] for pairs within d0."""
        d, s, n = self.pair_distances()
        return [(float(d[i]), s[i], n[i], int(self.cap_body[self._pi[i]])) for i in np.where(d < d0)[0]]

    def obs(self) -> np.ndarray:
        c = min(self.clearance(), self.cfg.clearance_cap) if hasattr(self, "pairs") else self.cfg.clearance_cap
        self.last_clearance = float(c)
        o = np.concatenate([super().obs(), [c]])
        if self.cfg.wall_in_obs and hasattr(self, "wall_i"):
            lo, hi = self.box_lo[self.wall_i], self.box_hi[self.wall_i]
            o = np.concatenate([o, 0.5 * (lo + hi), 0.5 * (hi - lo)])
        return o

    def set_wall(self, cx: float, cy: float, height: float, width: float, thickness: float = 0.04) -> None:
        c = np.array([cx, cy, height / 2]); half = np.array([width / 2, thickness / 2, height / 2])
        self.box_lo[self.wall_i], self.box_hi[self.wall_i] = c - half, c + half
        self.m.geom_pos[self.wall_geom], self.m.geom_size[self.wall_geom] = c, half   # viewer only

    def reset(self, seed: Optional[int] = None, goal=None):
        if seed is not None:
            self.rng = np.random.default_rng(seed)
        if self.sample_spec is not None:  # sampled mode: start on the robot side, goal behind the wall
            q_goal = self.goal_pool[self.rng.integers(len(self.goal_pool))]
            self._set_q(q_goal)
            goal_xyz = self.tcp()
            q0 = self.start_pool[self.rng.integers(len(self.start_pool))]
            self._set_q(q0)
            self.q_ref = q0.copy()
            self.goal = goal_xyz if goal is None else np.asarray(goal, float)
            self.t, self.succeeded, self.collided, self.succeeded_bonus = 0, False, False, False
            self.steps_after_contact = 0
            self.min_clearance_step, self.min_clearance_episode = float("inf"), float("inf")
            self.substep_collision = False
            self.q_goal = q_goal.copy()  # privileged: only the diagnostic joint_interp baseline reads it
            return self.obs(), {"goal": self.goal.copy(), "q_goal": q_goal.copy()}
        if self.cfg.wall_ranges is not None:
            return self._reset_random_wall(goal)
        qa, qb = (self.q_a, self.q_b) if self.rng.random() < 0.5 else (self.q_b, self.q_a)
        n = math.radians(self.cfg.noise_deg)
        q_goal = qb + self.rng.uniform(-n, n, 6)
        self._set_q(q_goal)
        goal_xyz = self.tcp()
        for _ in range(20):  # start pose must itself be collision-free
            q0 = qa + self.rng.uniform(-n, n, 6)
            self._set_q(q0)
            if self.clearance(conservative=False) > 0.01:
                break
        self.q_ref = q0.copy()
        self.goal = goal_xyz if goal is None else np.asarray(goal, float)
        self.t, self.succeeded, self.collided, self.succeeded_bonus = 0, False, False, False
        self.steps_after_contact = 0
        self.min_clearance_step, self.min_clearance_episode = float("inf"), float("inf")
        self.substep_collision = False
        self.q_goal = q_goal.copy()  # privileged: only the diagnostic joint_interp baseline reads it
        return self.obs(), {"goal": self.goal.copy(), "q_goal": q_goal}

    def _reset_random_wall(self, goal=None):
        """New wall every episode; start AND goal must be collision-free (else resample, wall included).

        The acceptance test uses the LEGACY (non-conservative) distance on purpose: the episode set
        must be identical for every evaluator, otherwise a legacy-vs-corrected comparison would
        compare different episodes instead of different detectors.
        """
        r, n = self.cfg.wall_ranges, math.radians(self.cfg.noise_deg)
        for _ in range(200):
            self.set_wall(*(self.rng.uniform(*r[k]) for k in ("cx", "cy", "height", "width")))
            qa, qb = (self.q_a, self.q_b) if self.rng.random() < 0.5 else (self.q_b, self.q_a)
            q_goal = qb + self.rng.uniform(-n, n, 6)
            self._set_q(q_goal)
            if self.clearance(conservative=False) <= 0.02:
                continue
            goal_xyz = self.tcp()
            q0 = qa + self.rng.uniform(-n, n, 6)
            self._set_q(q0)
            if self.clearance(conservative=False) > 0.02:
                break
        else:
            raise RuntimeError("no valid random wall episode in 200 tries")
        self.q_ref = q0.copy()
        self.goal = goal_xyz if goal is None else np.asarray(goal, float)
        self.t, self.succeeded, self.collided, self.succeeded_bonus = 0, False, False, False
        self.steps_after_contact = 0
        self.min_clearance_step, self.min_clearance_episode = float("inf"), float("inf")
        self.substep_collision = False
        self.q_goal = q_goal.copy()
        return self.obs(), {"goal": self.goal.copy(), "q_goal": q_goal}

    def progress_reward(self, d_prev: float, d_now: float) -> float:
        """The shaping term.

        Potential-based shaping must be  F = gamma*Phi(s') - Phi(s)  with  Phi(s) = -distance, i.e.
        `d_prev - gamma * d_now`. The legacy form `d_prev - d_now` is the gamma = 1 version: it is a
        useful shaping signal but it is NOT policy-invariant for gamma = 0.99, so invariance must
        not be claimed for it (audit P1-a).
        """
        if self.cfg.discount_consistent_shaping:
            return self.cfg.progress_weight * (d_prev - self.cfg.gamma * d_now)
        return self.cfg.progress_weight * (d_prev - d_now)

    def step(self, action):
        d_prev = float(np.linalg.norm(self.goal - self.tcp()))
        self.min_clearance_step = float("inf")   # worst clearance inside THIS policy step
        obs, _, term, trunc, info = super().step(action)
        a = np.clip(np.asarray(action, float), -1.0, 1.0)
        # progress reward (potential-based): bounded episode return, ~0 for standing still.
        # v1 used the base reward (-distance every step): ending the episode early by colliding
        # then beat living on (-10 once vs ~-0.5 per remaining step) and PPO learned to crash.
        reward = self.progress_reward(d_prev, info["dist"]) - 0.01 * float(a @ a)
        if self.cfg.limit_penalty:
            # the legacy wall reward replaced the base reward outright and dropped the base
            # joint-limit penalty, so nothing taught the policy to stay away from the limits
            reward -= self.cfg.limit_penalty * float(info["limit_hit"])
        if info["success"] and not self.succeeded_bonus:
            reward += 1.0
            self.succeeded_bonus = True
        c = self.last_clearance  # NOT obs[-1]: with the wall in the observation that is the wall half-height
        if self.cfg.substep_collision_check:
            # the end-of-step clearance can be positive again after a brief intersection inside the
            # step; the substep minimum is the honest number
            c = min(c, self.min_clearance_step)
        self.min_clearance_episode = min(self.min_clearance_episode, c)
        if c < self.cfg.shaping_margin:
            reward -= self.cfg.shaping_weight * (self.cfg.shaping_margin - c) / self.cfg.shaping_margin
        if c < 0.0 or self.substep_collision:
            self.collided = True
            reward -= self.cfg.collision_penalty
            if self.last_pair is None:
                _, (ci, bi) = self.clearance(with_detail=True)
                self.last_pair = (self.capsules[ci].link, self.box_names[bi])
            if self.cfg.terminate_on_contact:
                term = True
            else:
                # SIMULATION-ONLY: keep going past the envelope contact so the PHYSICAL outcome
                # can be measured (the censoring diagnostic). The episode is still cut short after
                # `post_contact_steps` extra steps, so a policy that drives through the wall does
                # not run forever.
                self.steps_after_contact = getattr(self, "steps_after_contact", 0) + 1
                if self.steps_after_contact >= self.cfg.post_contact_steps:
                    term = True
        info.update({"clearance": c, "collision": self.collided, "success": bool(info["success"] and not self.collided),
                     "min_clearance_episode": self.min_clearance_episode})
        return obs, reward, term, trunc, info
