# Reproduce the i5H simulations

Run these commands from the repository root on Linux or WSL, using Python 3.10. The programs reuse the planning and simulation source in this same checkout. The committed history must contain the base revision `cbc94865cfc39563bccce768dcc931120321677c`, and the reused engine directories must match that revision. Use a normal clone or fetch sufficient history if working from a shallow checkout. All commands below use a new output directory outside the repository.

## Environment and vendor files

Create a virtual environment and install the simulation dependencies. The original smoke checks used Python 3.10, MuJoCo 3.3.7, NumPy 1.21.5 and PyYAML 5.4.1. For PPO, the verified environment additionally used Stable-Baselines3 2.4.1, Gymnasium 1.0.0 and CPU PyTorch 2.5.1.

```bash
run_dir=$(mktemp -d)
python3 -m venv "$run_dir/venv"
source "$run_dir/venv/bin/activate"
python -m pip install -r i5h/requirements-sim.txt

export AUBO_MODELS_DIR="$run_dir/aubo-models"
python -B i5h/fetch_i5h_assets.py --out "$AUBO_MODELS_DIR"
```

The asset tool retrieves the original i5H URDF, the collision-directory alias and seven STL meshes directly from AUBO revision `47fa5e02fa873f27f7e812d31f31e3f4cf5e56b1`. It verifies all nine files against pinned SHA-256 values. For a previously downloaded cache, set `AUBO_MODELS_DIR` to that directory and use `--check-existing "$AUBO_MODELS_DIR"` in place of `--out`.

## Small simulation runs

```bash
python -B i5h/check_i5h_mujoco.py --out "$run_dir/mesh-check.json"
python -B i5h/i5h_reach.py --episodes 1 --out "$run_dir/reach.json"
python -B i5h/i5h_reach_wall.py --episodes 1 --out "$run_dir/wall.json"
python -B i5h/i5h_random_wall.py --episodes 1 --out "$run_dir/random-ood.json"
python -B i5h/i5h_window.py --episodes 1 --out "$run_dir/window.json"
python -B i5h/record_i5h_wall_traces.py --policy waypoint --seed 1000 --out "$run_dir/trace"
```

The mesh check uses a synthetic neutral pose. The benchmark reports a terminal wrist error and the detected obstacle collisions for each method. Collision semantics are recorded with the report. The trace stores pre-action and post-action observations, normalized velocity commands, and the absolute servo position reference at the end of each interval.

For a CPU PPO check, install the tested CPU PyTorch build first. The following command runs a small training and saved-checkpoint read-back, suitable for verifying the entry point.

```bash
python -m pip install torch==2.5.1 --index-url https://download.pytorch.org/whl/cpu
python -m pip install -r i5h/requirements-ppo.txt
python -B i5h/train_i5h_ppo.py --task wall --timesteps 64 \
  --rollout-steps 32 --batch-size 16 --eval-episodes 1 --out "$run_dir/ppo"
```
