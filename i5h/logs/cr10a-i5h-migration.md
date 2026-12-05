# Embodied-X migration to AUBO i5H

The active study uses AUBO i5H, with regenerated simulation traces and new stationary hardware observations. The original task and evaluation code is the compatibility baseline at [commit cbc9486](https://github.com/terrense/experiment_lab_embodied_intelligence_CR10A/tree/cbc94865cfc39563bccce768dcc931120321677c). The original results and manuscript at that revision describe CR10A.

The i5H migration now covers free reaching, the fixed wall, paired random and out-of-distribution walls, and an initial window benchmark. The original CR10A checkpoints and trajectory data were not used as i5H training samples. All reported i5H policy pilots generated their own MuJoCo experience. The demonstration-initialized fixed-wall pilot uses i5H simulation waypoints. [Current run index](phase-4-i5h.md)

The [full rebuild checklist](full-i5h-simulation-rebuild.md) specifies the remaining reproductions, including the full MoveIt/OMPL matrix, tracking and payload sweeps, dynamics identification and stopping-filter experiments. The [i5H draft](../../paper/i5h-manuscript.md) identifies evidence and limitations by experiment.
