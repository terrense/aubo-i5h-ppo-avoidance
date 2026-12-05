"""Resolve the checked-out engine and local vendor-asset cache for the i5H simulations."""

import os
from pathlib import Path
import subprocess
import sys


UPSTREAM_COMMIT = "cbc94865cfc39563bccce768dcc931120321677c"
UPSTREAM_REPO = Path(__file__).resolve().parents[1]
ENGINE_PATHS = (
    "learning/ex_learning", "ros2_ws/src/ex_mujoco_sim",
    "ros2_ws/src/ex_planning_lab", "ros2_ws/src/ex_robot_state",
)
DEFAULT_MODELS_DIR = Path(os.environ.get("AUBO_MODELS_DIR") or UPSTREAM_REPO.parent / "aubo-models").resolve()


def git(*args: str) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        ["git", "-C", str(UPSTREAM_REPO), *args], capture_output=True,
        text=True, env={**os.environ, "GIT_OPTIONAL_LOCKS": "0"}, check=False,
    )


def configure_engine_imports() -> None:
    """Check the base commit and engine source content before importing any reused code."""
    ancestry = git("merge-base", "--is-ancestor", UPSTREAM_COMMIT, "HEAD")
    if ancestry.returncode:
        raise RuntimeError(f"The checkout must contain Embodied-X commit {UPSTREAM_COMMIT} in its history.")
    checks = (
        git("diff", "--no-ext-diff", "--name-only", UPSTREAM_COMMIT, "--", *ENGINE_PATHS),
        git("diff", "--no-ext-diff", "--cached", "--name-only", UPSTREAM_COMMIT, "--", *ENGINE_PATHS),
        git("ls-files", "--others", "--exclude-standard", "--", *ENGINE_PATHS),
    )
    if any(check.returncode for check in checks):
        raise RuntimeError("Could not verify the pinned engine directories with Git.")
    changed_paths = sorted({name for check in checks for name in check.stdout.splitlines() if name})
    if changed_paths:
        paths = "\n".join(changed_paths)
        raise RuntimeError(f"Engine files differ from the pinned base commit:\n{paths}")
    sys.dont_write_bytecode = True
    sys.path.insert(0, str(UPSTREAM_REPO / "learning"))
