"""
Errors of starting a fine-tuning run.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

from krrood.exceptions import DataclassException


# %% run directory
@dataclass(kw_only=True)
class RunDirectoryExists(DataclassException):
    """
    Raised when a run would write into a directory that already exists, which may hold
    the checkpoints and the model of an earlier run.
    """

    run_directory: Path
    """
    The directory the run was given.
    """

    def error_message(self) -> str:
        return f"The run directory {self.run_directory} exists already."

    def suggest_correction(self) -> str:
        return "Give the run a directory that does not exist yet."
