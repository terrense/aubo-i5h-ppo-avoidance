# EMBODIED-X · AUBO i5H

A research workspace for AUBO i5H obstacle avoidance, MuJoCo execution and a read-only ROS 2 interface to the physical manipulator. The active i5H work covers free reaching, fixed and varying walls, a window passage, PPO training, and a simulated vision dataset. The fixed D435i provides the overview. The D435 wrist mount is planned for the gripper assembly.

> 中文入口：[腕部相机与负载方案](docs/I5H_WRIST_D435.md) · [仿真实验与图表](docs/M4_MUJOCO.md) · [全量迁移清单](i5h/logs/full-i5h-simulation-rebuild.md)

## Current i5H evidence

| Area | Result | Evidence |
| --- | --- | --- |
| Physical i5H and ROS 2 | 80 stationary joint messages over 8 s. Rosbag and JSONL matched message by message. A separate run recorded 20 stationary joint and TCP pairs. | [ROS 2 log](i5h/logs/2026-12-05-i5h-ros2-002/verification.json) · [Joint and TCP reference](i5h/logs/2026-12-05-i5h-stationary-reference.json) |
| MuJoCo model | The vendor i5H URDF with seven collision meshes. The nominal plant runs at 1 ms and applies velocity policies at 20 ms. | [Plant and evaluation](docs/M4_MUJOCO.md) · [Static mesh audit](i5h/logs/2026-12-05-i5h-mujoco-official-collision.json) |
| Nominal servo tracking | Wrist tracking RMS on the same reference path was 2.04, 0.50 and 0.12 mm at 4, 8 and 16 Hz in the simulated plant. | [Bandwidth sweep](i5h/logs/i5h-m4-tracking-smoke.json) |
| Free reaching and fixed wall | Free-reaching DLS reached 6/6. On the fixed wall, DLS reached 0/6 with 6 collisions, APF reached 0/6 with zero detected collisions, and the known joint-waypoint follower reached 6/6 with zero. | [Free reaching](i5h/logs/i5h-reach.json) · [Fixed wall](i5h/logs/i5h-reach-wall-baselines.json) |
| Random and OOD walls | Six paired obstacle layouts, 12 mesh audits. Direct sampled paths intersected the wall. The sampled waypoint detours were contact-free. | [Pairs, geometry and rollouts](i5h/logs/i5h-random-ood-wall-baselines.json) |
| Window passage | Joint-goal RRT-Connect planned and completed 6/6 with zero detected window collisions. Median planning time was 0.495 s. | [Six-seed execution](i5h/logs/i5h-window-eval-1000-1005.json) |
| PPO commissioning | Fixed-wall and random-wall training produced saved checkpoints and round-trip evaluations. The 32,768-step fixed-wall pilot reached 0/6. The two 4,096-step random-wall pilots also reached 0/6 on their paired ID and OOD layouts. | [Fixed-wall pilot](i5h/logs/i5h-ppo-fixed-wall-seed11-32768/eval.json) · [Geometry observed](i5h/logs/i5h-ppo-wall-rand-seed11-4096/eval.json) · [State only](i5h/logs/i5h-ppo-wall-rand-blind-seed11-4096/eval.json) |
| Simulated vision | One successful i5H episode produced 300 overview RGB frames with feedback, servo targets and a language prompt. LeRobot read back all 300 frames, and a single-view SmolVLA preprocessing check passed. | [Episode and input audit](i5h/logs/i5h-sim-vla-dataset.json) · [Simulated camera views](i5h/figures/i5h-camera-views.png) |

Collision means the detector used in each experiment. The wall rollouts use a conservative capsule envelope. The window rollout uses a padded surface point cloud. The independent vendor-mesh audits accompany the logs. A known-waypoint witness has access to the goal joints and an existing detour. The physical i5H evidence covers stationary telemetry. [Detailed i5H results](paper/i5h-manuscript.md)

## MuJoCo figures

![i5H fixed-wall waypoint trajectory, wrist error and wall clearance](i5h/figures/i5h-fixed-wall-tracking.png)

![i5H simulation outcome counts by task and controller](i5h/figures/i5h-simulation-outcomes.png)

![i5H nominal wrist tracking versus servo bandwidth](i5h/figures/i5h-m4-tracking.png)

[Reproduction commands and figure sources](docs/M4_MUJOCO.md) · [Dated progress log](docs/PROGRESS.md)

## Paper and remaining experiments

The [i5H manuscript draft](paper/i5h-manuscript.md) links the measured evidence. Formal multi-seed policy results, the full MoveIt/OMPL matrix, tracking and payload sweeps, dynamics identification and stopping-filter experiments remain on the [rebuild checklist](i5h/logs/full-i5h-simulation-rebuild.md).

The original CR10A study is available at its [archived source commit](https://github.com/terrense/experiment_lab_embodied_intelligence_CR10A/tree/cbc94865cfc39563bccce768dcc931120321677c), with its own [manuscript](https://github.com/terrense/experiment_lab_embodied_intelligence_CR10A/blob/cbc94865cfc39563bccce768dcc931120321677c/paper/manuscript.md) and [PDF](https://github.com/terrense/experiment_lab_embodied_intelligence_CR10A/blob/cbc94865cfc39563bccce768dcc931120321677c/paper/manuscript.pdf).
