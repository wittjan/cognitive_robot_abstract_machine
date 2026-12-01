"""
The manifest of an export: what was written to each file of records.

It lives apart from the exporter so that its classes keep their module name when the
exporter runs as a script, which the serialized manifest records.
"""

from __future__ import annotations

from dataclasses import dataclass
from enum import StrEnum


# %% files
class OutputFileName(StrEnum):
    """
    The files the exporter writes into its output directory.
    """

    TRAIN = "train.jsonl"
    """
    The records of the houses to train on.
    """

    VALIDATION = "validation.jsonl"
    """
    The records of the houses to choose checkpoints and settings with.
    """

    TEST = "test.jsonl"
    """
    The records of the houses to report results on.
    """

    TEST_OUT_OF_DISTRIBUTION = "test_out_of_distribution.jsonl"
    """
    The records of maps that are no ProcTHOR houses.
    """

    MANIFEST = "manifest.json"
    """
    What was written.
    """


# %% manifest
@dataclass(frozen=True, kw_only=True)
class SplitSummary:
    """
    What was written to one file of records.
    """

    map_count: int
    """
    How many maps the records come from.
    """

    skipped_duplicate_house_count: int
    """
    How many houses were skipped as copies of a house of this or an earlier file, so
    that no house is in two files.
    """

    record_count: int
    """
    How many records the file holds.
    """

    over_budget_record_count: int
    """
    How many verified records were left out because the model's context does not hold
    them.
    """

    mean_token_count: float
    """
    The tokens of the average record.
    """

    maximum_token_count: int
    """
    The tokens of the longest record.
    """

    command_kind_counts: dict[str, int]
    """
    How many commands of each kind the records hold, every kind listed.
    """

    situation_counts: dict[str, int]
    """
    How many records have each way the map differs from the truth, every way listed.
    """

    action_counts: dict[str, int]
    """
    How many steps of each action the plans hold, every action listed.
    """


@dataclass(frozen=True, kw_only=True)
class DatasetManifest:
    """
    What an export wrote.
    """

    train: SplitSummary
    """
    The records of the houses to train on.
    """

    validation: SplitSummary
    """
    The records of the houses to choose checkpoints and settings with.
    """

    test: SplitSummary
    """
    The records of the houses to report results on.
    """

    test_out_of_distribution: SplitSummary
    """
    The records of maps that are no ProcTHOR houses.
    """
