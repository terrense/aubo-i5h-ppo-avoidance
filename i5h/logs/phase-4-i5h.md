# AUBO i5H experiment log index

5 December 2026. The active experiments use AUBO i5H. Short evaluations record individual failures alongside successes. Each record identifies the model, task and evaluation scope. For command lines and figure generation, see [MuJoCo reproduction](../../docs/M4_MUJOCO.md).

| Run | Logs |
| --- | --- |
| Nominal simulation geometry | [Seven-mesh static audit](2026-12-05-i5h-mujoco-official-collision.json) |
| Nominal servo tracking | [Fixed-reference bandwidth sweep and trace](i5h-m4-tracking-smoke.json) |
| Classical policies and planning | [Free reach](i5h-reach.json) · [Fixed wall](i5h-reach-wall-baselines.json) · [Random and OOD walls](i5h-random-ood-wall-baselines.json) · [Six window cases](i5h-window-eval-1000-1005.json) |
| Fixed-wall PPO | [4,096 steps](i5h-ppo-fixed-wall-seed11-4096/eval.json) · [32,768 steps](i5h-ppo-fixed-wall-seed11-32768/eval.json) |
| Fixed-wall PPO with demonstration initialization | [4,096 steps](i5h-ppo-fixed-wall-demo-seed11-4096/eval.json) · [16,384 steps](i5h-ppo-fixed-wall-demo-seed11-16384/eval.json) |
| Random-wall PPO and matched OOD evaluation | [Visible geometry, 28 observations](i5h-ppo-wall-rand-seed11-4096/eval.json) · [State only, 22 observations](i5h-ppo-wall-rand-blind-seed11-4096/eval.json) |
| Fixed-wall action and feedback streams | [DLS/APF](i5h-wall-traces-seed1000/summary.json) · [Waypoint follower](i5h-wall-waypoint-trace-seed1000/summary.json) · [RGB source with servo references](i5h-wall-waypoint-rgb-source-seed1000/summary.json) |
| ROS 2 stationary interface | [80 messages, bag/JSONL agreement](2026-12-05-i5h-ros2-002/verification.json) · [20 joint/TCP pairs](2026-12-05-i5h-stationary-reference.json) |
| Vision interface | [Physical overview D435i stream statistics](2026-12-05-d435i-stream.json) · [Simulated 300-frame LeRobot episode audit](i5h-sim-vla-dataset.json) · [SmolVLA feature mapping dry run](i5h-vla-io.json) |

The trajectory logs contain simulated actions and signed clearance in JSONL. The PPO logs contain training settings and saved-checkpoint evaluation, with separate geometry and state-only observations where applicable. ROS 2 evidence is stationary, and all reported i5H collision outcomes in this index are simulated. Machine-local paths and controller addresses have been removed from the exported JSON. The [i5H research draft](../../paper/i5h-manuscript.md) summarizes the results.
