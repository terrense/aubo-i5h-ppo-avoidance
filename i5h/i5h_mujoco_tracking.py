"""Sweep nominal i5H simulated servo bandwidths along one fixed joint reference."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import mujoco
import numpy as np

from i5h_reach_wall import DETOUR_SHIFT_RAD, DYNAMICS, JOINT_ORDER, TIMESTEP_S, UPSTREAM_COMMIT, make_i5h_env
from ex_mujoco_sim.servo import gains_from_inertia, servo_torque


PROJECT = Path(__file__).resolve().parent
BANDWIDTHS_HZ = (4, 8, 16)
DAMPING_RATIO = 0.9
MAX_REFERENCE_SPEED_RAD_S = 0.95
HOLD_S = 0.5
SAVE_STRIDE = 20
COLORS = ("#AD3D45", "#946416", "#13786B")


def reference_path(waypoints, dt):
    """Rest-to-rest quintic segments. The peak unit-segment speed is 1.875."""
    positions, velocities = [waypoints[0][None, :]], [np.zeros((1, 6))]
    durations = []
    for start, goal in zip(waypoints[:-1], waypoints[1:]):
        delta = goal - start
        steps = max(1, int(np.ceil(1.875 * np.max(np.abs(delta)) / (MAX_REFERENCE_SPEED_RAD_S * dt))))
        duration = steps * dt
        u = (np.arange(1, steps + 1) / steps)[:, None]
        positions.append(start + (10 * u**3 - 15 * u**4 + 6 * u**5) * delta)
        velocities.append((30 * u**2 - 60 * u**3 + 30 * u**4) * delta / duration)
        durations.append(duration)
    hold_steps = round(HOLD_S / dt)
    positions.append(np.tile(waypoints[-1], (hold_steps, 1)))
    velocities.append(np.zeros((hold_steps, 6)))
    return np.concatenate(positions), np.concatenate(velocities), durations


def tracking_trial(env, q_ref, dq_ref, reference_wrist, bandwidth_hz):
    """Integrate the same reference with the original inertia-scaled PD servo."""
    env._set_q(q_ref[0])
    mass = np.zeros((env.m.nv, env.m.nv))
    mujoco.mj_fullM(env.m, mass, env.d.qM)
    gains = gains_from_inertia(np.diag(mass)[env.dadr], bandwidth_hz, DAMPING_RATIO)
    measured = np.empty_like(q_ref)
    wrist = np.empty((len(q_ref), 3))
    clearance = np.empty(len(q_ref))
    clipped_steps = 0
    for i, (target, speed) in enumerate(zip(q_ref, dq_ref)):
        # Forward recomputes state-dependent site positions and bias at the current step.
        mujoco.mj_forward(env.m, env.d)
        measured[i], wrist[i], clearance[i] = env.q(), env.tcp(), env.clearance()
        if i + 1 < len(q_ref):
            torque = servo_torque(measured[i], env.d.qvel[env.dadr], target, speed,
                                  env.d.qfrc_bias[env.dadr], gains, env.tau_max)
            clipped_steps += int(np.any(np.abs(torque) >= env.tau_max - 1e-10))
            env.d.ctrl[:] = torque
            mujoco.mj_step(env.m, env.d)
    joint_error = np.rad2deg(np.abs(measured - q_ref))
    wrist_error = 1e3 * np.linalg.norm(wrist - reference_wrist, axis=1)
    if not (np.isfinite(measured).all() and np.isfinite(wrist_error).all() and np.isfinite(clearance).all()):
        raise ValueError(f"Nonfinite simulated tracking result at {bandwidth_hz} Hz")
    return {
        "bandwidth_hz": bandwidth_hz,
        "peak_wrist_error_mm": float(wrist_error.max()),
        "rms_wrist_error_mm": float(np.sqrt(np.mean(wrist_error**2))),
        "peak_absolute_joint_error_deg": float(joint_error.max()),
        "terminal_wrist_error_mm": float(wrist_error[-1]),
        "minimum_conservative_wall_clearance_mm": float(1e3 * clearance.min()),
        "torque_limited_physics_steps": clipped_steps,
    }, measured, wrist, wrist_error, 1e3 * clearance


def render(result, image):
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10.5, "axes.spines.top": False,
                         "axes.spines.right": False, "axes.edgecolor": "#A6B3BE", "text.color": "#1D2F40",
                         "axes.labelcolor": "#1D2F40", "axes.titlecolor": "#1D2F40"})
    fig, axes = plt.subplots(2, 2, figsize=(11.4, 6.8))
    fig.subplots_adjust(left=0.085, right=0.965, top=0.80, bottom=0.212, wspace=0.29, hspace=0.48)
    joint, error, clearance, summary = axes.ravel()
    reference = result["trace_reference"]
    time = np.asarray(reference["time_s"])
    joint.plot(time, np.rad2deg(np.asarray(reference["q_rad"])[:, 1]), color="#687A8A", linewidth=1.8,
               linestyle="--", label="Reference")
    curves = result["trials"]
    for trial, color in zip(curves, COLORS):
        hz = trial["bandwidth_hz"]
        trace = trial["trace"]
        label = f"{hz} Hz"
        joint.plot(time, np.rad2deg(np.asarray(trace["q_rad"])[:, 1]), color=color, linewidth=1.7, label=label)
        error.plot(time, trace["wrist_error_mm"], color=color, linewidth=1.7)
        clearance.plot(time, trace["wall_clearance_mm"], color=color, linewidth=1.7)
    summary.plot(BANDWIDTHS_HZ, [trial["peak_wrist_error_mm"] for trial in curves], "o-",
                 linewidth=1.9, color="#365A7C", label="Peak")
    summary.plot(BANDWIDTHS_HZ, [trial["rms_wrist_error_mm"] for trial in curves], "s--",
                 linewidth=1.8, color="#725D87", label="RMS")
    for axis in axes.ravel():
        axis.set_axisbelow(True)
        axis.grid(color="#E4EBF0", linewidth=0.8)
    for axis, title, ylabel in ((joint, "A   Shoulder pitch reference", "Joint 2 (degrees)"),
                                (error, "B   Wrist tracking error", "Distance (mm)"),
                                (clearance, "C   Wall clearance", "Clearance (mm)"),
                                (summary, "D   Error by bandwidth", "Wrist error (mm)")):
        axis.set_title(title, loc="left", fontsize=12, fontweight="bold", pad=8)
        axis.set_ylabel(ylabel)
    for axis in (joint, error, clearance):
        axis.set_xlim(0, time[-1])
        axis.set_xlabel("Simulated time (s)")
    clearance.axhline(0, color="#687A8A", linewidth=1, linestyle=":")
    clearance.set_ylim(bottom=min(0, clearance.get_ylim()[0]))
    summary.set(xlabel="Nominal servo bandwidth (Hz)", ylim=(0, None), xticks=BANDWIDTHS_HZ)
    summary.legend(loc="upper right", frameon=False)
    error.set_ylim(bottom=0)
    handles, labels = joint.get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=4, bbox_to_anchor=(0.5, 0.102), frameon=False)
    fig.text(0.077, 0.922, "Servo bandwidth sweep", fontsize=24, weight="bold")
    fig.text(0.077, 0.867, "AUBO i5H in MuJoCo  |  same fixed-wall reference  |  1 ms simulation step",
             fontsize=11.1, color="#4D6173")
    fig.text(0.077, 0.068, "Nominal URDF and ideal MuJoCo bias feedforward. No payload or command delay is modeled.",
             fontsize=9.4, color="#4D6173")
    fig.text(0.077, 0.037, "Clearance uses the fixed-wall capsule envelope. Each bandwidth is one deterministic simulation.",
             fontsize=9.4, color="#4D6173")
    fig.savefig(image, dpi=175)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=PROJECT / "logs/i5h-m4-tracking-smoke.json")
    parser.add_argument("--figure", type=Path, default=PROJECT / "figures/i5h-m4-tracking.png")
    args = parser.parse_args()
    env = make_i5h_env()
    env.reset(seed=1000)
    start, goal = env.q(), env.q_goal.copy()
    shift = np.asarray(DETOUR_SHIFT_RAD)
    points = np.array([start, start + shift, goal + shift, goal])
    q_ref, dq_ref, durations = reference_path(points, TIMESTEP_S)
    reference_state = mujoco.MjData(env.m)
    reference_wrist = np.empty((len(q_ref), 3))
    for i, pose in enumerate(q_ref):
        reference_state.qpos[env.qadr] = pose
        mujoco.mj_kinematics(env.m, reference_state)
        reference_wrist[i] = reference_state.site_xpos[env.site]
    if np.linalg.norm(reference_wrist[-1] - env.goal) > 1e-10:
        raise ValueError("The fixed-wall reference does not end at the verified i5H goal")
    sample = np.unique(np.r_[np.arange(0, len(q_ref), SAVE_STRIDE), len(q_ref) - 1])
    trials = []
    for bandwidth in BANDWIDTHS_HZ:
        metrics, actual, wrist, error, clearance = tracking_trial(env, q_ref, dq_ref, reference_wrist, bandwidth)
        metrics["trace"] = {"q_rad": actual[sample].round(9).tolist(),
                            "wrist_xyz_m": wrist[sample].round(9).tolist(),
                            "wrist_error_mm": error[sample].round(7).tolist(),
                            "wall_clearance_mm": clearance[sample].round(7).tolist()}
        trials.append(metrics)
        print(f"{bandwidth:2} Hz: wrist RMS {metrics['rms_wrist_error_mm']:.3f} mm, "
              f"peak {metrics['peak_wrist_error_mm']:.3f} mm, "
              f"minimum clearance {metrics['minimum_conservative_wall_clearance_mm']:.1f} mm")
    result = {
        "scope": "M4-style nominal servo-bandwidth smoke test, i5H simulation only",
        "upstream_commit": UPSTREAM_COMMIT, "official_urdf_sha256": env.urdf_sha256,
        "mujoco_version": mujoco.__version__, "scene": env.cfg.scene, "fixed_wall_seed": 1000,
        "dynamics": DYNAMICS, "joint_order": list(JOINT_ORDER), "simulated_torque_limits_nm": env.tau_max.tolist(),
        "physics_step_s": TIMESTEP_S, "trace_stride": SAVE_STRIDE, "bandwidths_hz": BANDWIDTHS_HZ,
        "damping_ratio": DAMPING_RATIO, "reference_peak_speed_rad_s": float(np.abs(dq_ref).max()),
        "reference_waypoints_rad": points.tolist(), "reference_segment_durations_s": durations,
        "final_hold_s": HOLD_S,
        "controller": "Inertia-scaled joint PD + ideal MuJoCo state-bias feedforward (gravity and velocity bias)",
        "assumptions": "Nominal inertials, no added load, no command latency, physical contact disabled. "
                       "Reported clearance is the fixed-wall conservative capsule metric.",
        "metrics_resolution": "All 1 ms physics states, including final hold. Figure trace is saved about every 20 ms.",
        "trace_reference": {"time_s": (sample * TIMESTEP_S).round(9).tolist(),
                            "q_rad": q_ref[sample].round(9).tolist(),
                            "wrist_xyz_m": reference_wrist[sample].round(9).tolist()},
        "trials": trials,
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.figure.parent.mkdir(parents=True, exist_ok=True)
    render(result, args.figure)
    args.out.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
