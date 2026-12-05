# Proximal Policy Optimization for Wall Avoidance on an AUBO i5H

*Research draft · 5 December 2026*

## Abstract

We evaluated whether proximal policy optimization (PPO) could guide a bare-flange AUBO i5H around a wall to a Cartesian goal. In MuJoCo, the original fixed-wall policy and a reset-curriculum variant each trained for 65,536 environment steps. Both failed all 12 evaluation episodes: the detector registered zero collisions, and the wrist never reached the target region. Two policies trained on randomized walls also achieved zero successes on their paired random and enlarged-wall evaluations. RRT-Connect, given the target joint configuration, solved 12/12 fixed-wall, 12/12 random-wall and 11/12 enlarged-wall episodes without detected contact. This establishes that the tested tasks are feasible for a planner with that information. The PPO runs provide a failure analysis. Stationary measurements from the physical arm establish the state interface and kinematic agreement at two poses.

## Simulation and evaluation

The MuJoCo 3.3.7 model uses the manufacturer’s i5H URDF, seven collision meshes and a nominal position servo. Physics steps are 1 ms and the policy runs every 20 ms. PPO observes six joint angles and velocities, 3D wrist position, a Cartesian goal and its error vector, and minimum wall clearance. The random-wall policies additionally observe six wall geometry parameters. The action specifies six normalized joint velocities that the simulator integrates into a servo position reference. The wall detector uses a conservative link-capsule envelope. An independent check with the manufacturer’s meshes verifies sampled poses on selected paths. [Training code](train_i5h_ppo.py) · [Fixed-wall geometry and verification](logs/i5h-reach-wall-baselines.json)

The reward uses ten times the reduction in goal distance, less 0.01 times the squared action norm. First entry into the goal region adds 1. Clearance below 50 mm incurs a linear penalty. Detected collision subtracts 10 and terminates the episode. Success requires a terminal wrist position within 20 mm of the goal at the 300-step limit, with no obstacle contact detected during the episode. Collision counts and time to first entry are recorded separately. Checkpoint evaluation uses deterministic actions and freezes the training observation statistics.

All four PPO policies trained for 65,536 steps. The two fixed-wall checkpoints share training seed 11 and use the same reward, dynamics and evaluation starts. The curriculum changes training resets by sampling progressively longer remaining detours and increasingly restoring the original starts. The two random-wall checkpoints use training seeds 11 and 29. Each is evaluated on 12 random-wall layouts and their enlarged counterparts. Each pair retains its start and target configurations and horizontal wall center. Fixed-wall evaluations repeat two nominal directions across the 12 episode seeds. The counts describe these runs. [Curriculum run](logs/i5h-ppo-curriculum-v1/fixed-seed11-65536/eval.json) · [Paired evaluation protocol](logs/i5h-random-ood-wall-baselines.json)

## Simulation results

| PPO checkpoint | Evaluation wall | Success | Detected collision | Median terminal error |
|---|---|---:|---:|---:|
| Fixed, original resets, seed 11 | Fixed | 0/12 | 0/12 | 1,145.3 mm |
| Fixed, reset curriculum, seed 11 | Fixed | 0/12 | 0/12 | 1,043.6 mm |
| Random, seed 11 | Random | 0/12 | 1/12 | 757.6 mm |
| Random, seed 11 | Paired enlarged | 0/12 | 4/12 | 603.1 mm |
| Random, seed 29 | Random | 0/12 | 0/12 | 387.8 mm |
| Random, seed 29 | Paired enlarged | 0/12 | 2/12 | 467.0 mm |

Every PPO evaluation listed in the table failed. In fixed-wall evaluation, both policies stayed clear of the collision envelope throughout all 12 episodes and neither reached the 20 mm target region. RRT-Connect with privileged target joint angles achieved 12/12, 12/12 and 11/12 successes across the fixed, random and enlarged walls with zero detected collisions. Known waypoints also guided the fixed-wall arm to the target. The planning results serve as feasibility checks under their stated inputs. [Fixed baseline](logs/i5h-ppo-full-study-v1/fixed-seed11-65536/eval.json) · [Random seed 11](logs/i5h-ppo-full-study-v1/random-seed11-65536/eval.json) · [Random seed 29](logs/i5h-ppo-full-study-v1/random-seed29-65536-recovered/eval.json) · [Planner evaluations](logs/i5h-ppo-full-study-v1/classical-and-oracle-baselines.json)

![Figure 1. Successes and detected collisions out of 12 episodes per method and condition. Fixed-wall PPO shows the original reset policy. Random and enlarged walls share each training seed’s checkpoint. RRT-Connect receives the target joint configuration. Intervals apply to sampled layouts.](figures/i5h-ppo-vs-planning.png)

## Fixed-wall failure trace

The known route illustrates a reward conflict. During the initial lift, the wrist-to-goal distance rose from 549.4 mm to 596.8 mm. Its cumulative reward over the first 40 control steps was −0.687. The wrist first reached the target region at 3.60 s. The two PPO checkpoints ended outside that region on the matched rollout. The trace shows that a feasible maneuver can receive an early progress penalty. An isolated reward ablation is needed to determine whether this mechanism explains the training failures. [Matched rollout log](logs/i5h-ppo-curriculum-v1/matched-directions-trace-seed1000/summary.json)

![Figure 2. Matched fixed-wall rollouts for a known route and both PPO checkpoints. Panels show projected wrist path, goal distance, capsule clearance and cumulative reward. The shaded area is the wall projection.](figures/i5h-ppo-fixed-wall-diagnostics.png)

## Stationary measurements on the physical i5H

A stationary eight-second ROS 2 recording produced 80 joint-state messages, with message-by-message agreement between rosbag and JSONL. For two stationary poses, we also compared nominal forward kinematics with the controller’s reported tool center point at zero TCP offset. The median position discrepancies were 0.351 mm and 0.357 mm. These values describe agreement at the sampled poses. Dynamic tracking and PPO obstacle avoidance on hardware remain untested. [ROS 2 verification](logs/2026-12-05-i5h-ros2-002/verification.json) · [Two-pose model check](logs/2026-12-05-i5h-static-fk-comparison.md)

## Conclusion

At the tested budget, the two reset schedules failed to yield a successful fixed-wall PPO policy. The randomized policies likewise failed to complete the paired wall evaluations. Known routes and planning provide feasibility references. Further claims about learning or generalization require successful completions under a fixed evaluation protocol across independent training seeds and fresh layouts. Hardware evidence currently supports the stationary measurement interface.

**Algorithm reference.** Schulman et al., *Proximal Policy Optimization Algorithms*, 2017. [arXiv:1707.06347](https://arxiv.org/abs/1707.06347)
