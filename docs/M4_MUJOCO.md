# M4 and M5 · AUBO i5H in MuJoCo

The i5H load path uses the manufacturer URDF and seven pinned collision meshes with MuJoCo 3.3.7. The simulation uses nominal inertia and a position servo with a 1 ms physics step and a 20 ms policy interval. Six normalized velocity actions are integrated into a reference for the servo. Nominal FK agreed with the saved ROS TF at the same measured joint sample. Hardware trajectory tracking and payload sensitivity are separate experiments.

## Scene checks and execution

![Fixed-wall trajectory, wrist error and capsule clearance](../i5h/figures/i5h-fixed-wall-tracking.png)

The known-waypoint loop uses the goal configuration and three segments. In the nominal paths, the fixed-wall mesh audit detected contact on 70 of 116 direct samples and zero of 278 detour samples. The detour had about 51.3 mm minimum conservative clearance. The plotted rollout was executed with the simulated servo. Its first entry into the 20 mm goal radius was at 3.60 s. [Fixed-wall report](../i5h/logs/i5h-reach-wall-baselines.json) · [Timestamped rollout](../i5h/logs/i5h-wall-waypoint-rgb-source-seed1000/traces.jsonl)

![Completion and obstacle detections across i5H tasks](../i5h/figures/i5h-simulation-outcomes.png)

Fixed and varying wall metrics use conservative link capsules. The window metric uses a padded surface point cloud. Independent official mesh tests record contact for discrete sampled paths. The two contact detectors have different scopes. RRT-Connect completed all six perturbed window cases in this run. [Wall/OOD audit](../i5h/logs/i5h-random-ood-wall-baselines.json) · [Window results](../i5h/logs/i5h-window-eval-1000-1005.json)

## Nominal servo bandwidth sweep

![Reference and wrist tracking over three simulated servo bandwidths](../i5h/figures/i5h-m4-tracking.png)

Each bandwidth tracks the same time-parameterized joint reference. The model uses nominal inertia and ideal MuJoCo bias feedforward, with no added tool or command delay. At 4, 8 and 16 Hz, wrist RMS is 2.04, 0.50 and 0.12 mm, and peak wrist tracking error is 3.93, 0.95 and 0.23 mm, respectively. Metrics are computed over all 1 ms simulated physics states. This preliminary sweep contains one deterministic run per condition. [Bandwidth data](../i5h/logs/i5h-m4-tracking-smoke.json)

## Reproduce the i5H results

Run on Ubuntu or WSL from the repository root. The downloadable assets are pinned to the official AUBO description commit and checked before use. The baseline and planner modules are verified against the original Embodied-X revision. Use separate output filenames for each run.

```bash
run_dir="$(mktemp -d)"
python3 -m venv "$run_dir/venv"
source "$run_dir/venv/bin/activate"
python -m pip install torch==2.5.1 --index-url https://download.pytorch.org/whl/cpu
python -m pip install -r i5h/requirements-ppo.txt
python -B i5h/fetch_i5h_assets.py --out "$run_dir/models"
export AUBO_MODELS_DIR="$run_dir/models"
python -B i5h/i5h_reach.py --episodes 6 --seed 1000 --out "$run_dir/reach.json"
python -B i5h/i5h_reach_wall.py --episodes 6 --seed 1000 --out "$run_dir/fixed-wall.json"
python -B i5h/i5h_random_wall.py --episodes 6 --seed 1000 --out "$run_dir/random-ood.json"
python -B i5h/i5h_window.py --episodes 6 --seed 1000 --out "$run_dir/window.json"
python -B i5h/i5h_mujoco_tracking.py --out "$run_dir/tracking.json" --figure "$run_dir/tracking.png"
python -B i5h/train_i5h_ppo.py --task wall_rand --seed 11 --timesteps 4096 --eval-episodes 6 --out "$run_dir/ppo"
python -B i5h/render_i5h_results.py --out "$run_dir/figures"
```

The [simulation guide](../i5h/SIMULATION.md) also covers the model-only environment and a previously verified vendor asset cache. The complete MoveIt/OMPL and ros2_control execution sweep, identified actuator dynamics, and i5H stopping-filter tests are tracked in the [full rebuild checklist](../i5h/logs/full-i5h-simulation-rebuild.md). The [CR10A M4 report](https://github.com/terrense/experiment_lab_embodied_intelligence_CR10A/blob/cbc94865cfc39563bccce768dcc931120321677c/docs/M4_MUJOCO.md) is the archived protocol and comparison record.
