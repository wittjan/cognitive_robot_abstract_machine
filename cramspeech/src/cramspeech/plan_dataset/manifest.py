"""
The manifest of an export: what was written to each file of records.

It lives apart from the exporter so that its classes keep their module name when the
exporter runs as a script, which the serialized manifest records.
"""

from __future__ import annotations

from dataclasses import dataclass


# %% manifest
@dataclass(frozen=True, kw_only=True)
class SplitSummary:
    """
    What was written to one file of records.
    """

    record_count: int
    """
    How many records the file holds.
    """

    maximum_token_count: int
    """
    The tokens of the longest record.
    """


@dataclass(frozen=True, kw_only=True)
class DatasetManifest:
    """
    What an export wrote.
    """

    train: SplitSummary
    """
    The training records.
    """

    test_out_of_distribution: SplitSummary
    """
    The records of maps that are no ProcTHOR houses.
    """
