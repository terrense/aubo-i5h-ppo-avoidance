# AUBO i5H reproduction results

Research draft, 5 December 2026. This section reports AUBO i5H results from the current simulation and interface verification. The Embodied-X task and evaluator code is referenced at commit `cbc94865cfc39563bccce768dcc931120321677c`. Its archived CR10A results have a separate evidence record. [Migration inventory](../i5h/logs/cr10a-i5h-migration.md)

## Platform and protocol

The simulation uses the manufacturer's i5H URDF and seven collision meshes with MuJoCo 3.3.7. The plant uses nominal link inertias and a simulated position servo with a 1 ms physics step and a 20 ms policy interval. The free-reaching observation contains joint positions, joint velocities, wrist position, Cartesian goal and goal error. Fixed-wall and window tasks append obstacle clearance. Obstacle-aware policies on varying walls receive six additional wall parameters. The policy action is a six-dimensional normalized joint velocity, integrated into an absolute position reference by the simulated servo. Success uses a 20 mm wrist-position tolerance. [Plant and fixed-wall protocol](../i5h/logs/i5h-reach-wall-baselines.json) · [Free-reaching configuration](../i5h/logs/i5h-reach.json) · [Varying-wall protocol](../i5h/logs/i5h-random-ood-wall-baselines.json)

Fixed-wall and varying-wall rollouts detect wall intersection through a conservative link-capsule model. The window benchmark uses a padded mesh surface point cloud against four window panels. Independent contact checks with the official collision meshes audit selected sampled paths. Reported rollout collision rates use the evaluator for each task. [Official mesh verification](../i5h/logs/2026-12-05-i5h-mujoco-official-collision.json) · [Window evaluation](../i5h/logs/i5h-window-eval-1000-1005.json)

## Classical controllers and feasibility checks

Each entry reports completed episodes and episodes with a detected obstacle collision. Every row contains six episodes for each reported method. The fixed-wall layouts use the same nominal endpoints in forward or reverse direction. The window evaluation uses seeds 1000–1005 with a ±0.5° per-joint start and goal perturbation. The random-wall and OOD-wall sets use six paired layouts. The waypoint witnesses have access to the goal joint configuration and preselected intermediate waypoints. [Free reaching](../i5h/logs/i5h-reach.json) · [Fixed wall](../i5h/logs/i5h-reach-wall-baselines.json) · [Window](../i5h/logs/i5h-window-eval-1000-1005.json) · [Paired walls](../i5h/logs/i5h-random-ood-wall-baselines.json)

| Task | DLS completed / collision | APF completed / collision | Planning or waypoint feasibility |
|---|---:|---:|---|
| Free reaching | 6/6 · clear workspace | — | — |
| Fixed wall | 0/6 · 6/6 | 0/6 · 0/6 | Known waypoint witness 6/6 · 0/6 |
| Random wall | 0/6 · 6/6 | 1/6 · 0/6 | Known waypoint witness 6/6 · 0/6 |
| OOD wall | 0/6 · 6/6 | 0/6 · 0/6 | Known waypoint witness 6/6 · 0/6 |
| Window | 0/6 · 6/6 | 0/6 · 0/6 | RRT-Connect planned 6/6 and completed 6/6 · 0/6 |

For the fixed-wall nominal paths, the independent mesh checker found 70 contacting poses out of 116 along direct interpolation and zero out of 278 along the known detour. For the nominal window paths it found 62 contacting direct-interpolation poses and zero on the crossing witness. The window planner's median planning time was 0.495 s with a 4,000-check budget. These measurements establish solvability of the tested scenarios and distinguish planning from closed-loop execution. [Fixed-wall contact audit](../i5h/logs/i5h-reach-wall-baselines.json) · [Window contact and execution report](../i5h/logs/i5h-window-eval-1000-1005.json)

![Fixed-wall trajectory and clearance](../i5h/figures/i5h-fixed-wall-tracking.png)

![Observed completion and collisions](../i5h/figures/i5h-simulation-outcomes.png)

## Nominal servo tracking

We replayed the same time-parameterized joint detour with three simulated servo bandwidths. Wrist tracking RMS was 2.04, 0.50 and 0.12 mm for 4, 8 and 16 Hz, respectively. The comparison uses one rollout per condition, nominal inertias, ideal model bias feedforward, and no added load or delay. [Tracking log](../i5h/logs/i5h-m4-tracking-smoke.json)

![Simulated wrist tracking versus reference and bandwidth](../i5h/figures/i5h-m4-tracking.png)

## PPO commissioning

The fixed-wall runs use training seed 11. The demonstration-assisted branch initializes the policy using two simulated waypoint trajectories before continuing PPO. The table gives the saved-checkpoint evaluations. The available episode counts bound the conclusions to commissioning and failure analysis. [Training protocol and artifact index](../i5h/logs/phase-4-i5h.md)

| Fixed-wall training | Completed | Detected collisions | Median terminal wrist error |
|---|---:|---:|---:|
| PPO, 4,096 steps | 0/3 | 1/3 | 679 mm |
| PPO, 32,768 steps | 0/6 | 0/6 | 597 mm |
| Demonstration initialization + PPO, 4,096 steps | 0/6 | 0/6 | 198 mm |
| Demonstration initialization + PPO, 16,384 steps | 0/6 | 2/6 | 591 mm |

Two 4,096-step random-wall pilots used state-only or explicit wall geometry. Each completed 0/6 on each of the paired random and OOD layouts. The state-only pilot produced one collision on each distribution. The geometry-observed pilot produced zero collisions on the random layouts and two on the OOD layouts. These experiments establish the training and checkpoint read-back path. Claims about learning performance require additional seeds, longer runs and a fixed held-out protocol. [State-only pilot](../i5h/logs/i5h-ppo-wall-rand-blind-seed11-4096/eval.json) · [Geometry-observed pilot](../i5h/logs/i5h-ppo-wall-rand-seed11-4096/eval.json)

## Physical interface and simulated RGB dataset

The physical i5H provided 80 ROS 2 joint-state messages over eight seconds. The rosbag and JSONL matched message by message. A separate stationary run recorded 20 joint and TCP samples over 1.900 s, with a maximum per-axis span of about 1.35 μrad. These are stationary interface measurements. Physical policy execution, tracking under motion and hardware stopping behaviour remain future measurements. [ROS 2 recording audit](../i5h/logs/2026-12-05-i5h-ros2-002/verification.json) · [Stationary joint and TCP reference](../i5h/logs/2026-12-05-i5h-stationary-reference.json)

A successful simulated fixed-wall waypoint rollout supplied 300 fixed-view RGB frames at 50 Hz for a LeRobotDataset v3 episode. Each simulated frame pairs pre-action joint feedback with the absolute servo position reference at the end of the same control interval. The source trace also retains normalized velocity input and post-step joint feedback. Read-back verified pixels, labels, joint order and timing for all frames. A single-view SmolVLA preprocessing check produced a valid `1 × 3 × 512 × 512` image tensor. The evidence reaches dataset and input-pipeline verification. VLA training, policy evaluation and transfer require additional data and experiments. The physical D435i run logged stream statistics separately. [Dataset and preprocessing verification](../i5h/logs/i5h-sim-vla-dataset.json) · [Source trajectory semantics](../i5h/logs/i5h-wall-waypoint-rgb-source-seed1000/summary.json) · [D435i stream check](../i5h/logs/2026-12-05-d435i-stream.json)

## Evidence still needed for a paper-scale comparison

Freeze scene and split manifests across training, tuning and two untouched evaluation ranges. Repeat training with multiple seeds and report uncertainty and failure counts. Run the i5H implementation of the full MoveIt matrix, tracking and payload sensitivity, actuator-channel measurement, stopping-tail analysis, and safety-filter ablations. Audit contact with the independent mesh checker and state which experiments terminate on the conservative envelope. These gates separate the current reproducible i5H commissioning evidence from a formal replication of the original execution-aware safety study. [Full rebuild checklist](../i5h/logs/full-i5h-simulation-rebuild.md)
