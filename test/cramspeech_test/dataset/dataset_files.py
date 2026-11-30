"""
The data files of the cramspeech tests.
"""

from __future__ import annotations

# %% Imports
from pathlib import Path

from krrood.patterns.path_enumeration import PathEnumeration


# %% Language model outputs
class ModelOutputFile(PathEnumeration):
    """
    Text a language model writes, kept next to the tests that script a model with it.
    """

    TWO_PLANS = Path(__file__).parent / "two_plans.json"
    """
    The plans the trained model wrote for a training instruction with two tasks:
    bringing an object, and counting objects and telling the count.
    """


# %% ProcTHOR houses
class HouseFile(PathEnumeration):
    """
    Houses in the JSON format of ProcTHOR-10k, one per line, kept next to the tests that
    build maps from them.
    """

    HANDMADE_HOUSES = Path(__file__).parent / "houses_in_procthor_format.jsonl"
    """
    Two small houses written for the tests, not taken from the dataset. The first has a
    toilet holding objects, objects in closed furniture and objects on the floor.
    """


# %% GPSR command plans
class CommandPlanFile(PathEnumeration):
    """
    Spoken GPSR commands with the plans that carry them out, kept next to the tests that
    verify the plans.
    """

    OFFICIAL_COMMAND_PLANS = Path(__file__).parent / "official_command_plans.json"
    """
    One instruction for every command template of the official RoboCup@Home command
    generator, worded as a person says it, with its plan, its goals and plans that break
    them, all on the map of the verifier tests.
    """
