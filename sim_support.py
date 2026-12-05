"""Portable location of the pinned AUBO model assets."""

import os
from pathlib import Path


ENGINE_SOURCE_COMMIT = "cbc94865cfc39563bccce768dcc931120321677c"
DEFAULT_MODELS_DIR = Path(os.environ.get("AUBO_MODELS_DIR") or Path(__file__).parent / "models").resolve()
