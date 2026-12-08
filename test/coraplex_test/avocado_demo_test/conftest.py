"""
Makes the avocado demos importable, which live in a folder outside any package.
"""

from __future__ import annotations

import sys
from pathlib import Path

# The test modules import the demos while they are collected, before any fixture runs.
sys.path.append(
    str(
        Path(__file__).resolve().parents[3]
        / "coraplex"
        / "demos"
        / "coraplex_tracy_avocado_demo"
    )
)
