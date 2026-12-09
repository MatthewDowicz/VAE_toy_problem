"""Make ``ivar_vae`` importable when the package has not been installed.

Scripts import this module first. ``pip install -e .`` makes it a no-op.
"""

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

try:
    import ivar_vae  # noqa: F401
except ModuleNotFoundError:
    sys.path.insert(0, str(ROOT / "src"))
