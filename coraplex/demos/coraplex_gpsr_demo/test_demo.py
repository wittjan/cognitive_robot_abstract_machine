#!/usr/bin/env python
"""
The check CI runs on the GPSR demo: the HSR performs the plans the plan model wrote for
"Bring the milk from the sideboard to the dining table and ask the person in the kitchen
what their favorite drink is", read from a file so that CI needs no plan model.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
from cramspeech.inference.plan import InstructionPlans
from giskardpy.motion_statechart.tasks.drive_tasks import DifferentialDriveBaseGoal
from krrood.patterns.path_enumeration import PathEnumeration
from semantic_digital_twin.reasoning.predicates import SupportedBy
from semantic_digital_twin.semantic_annotations.semantic_annotations import DiningTable

from demo import InstructedDemonstration, SceneName

# %% the plans the check performs


class CheckFile(PathEnumeration):
    """
    The files the check reads.
    """

    PLANS = Path(__file__).resolve().parent / "milk_and_favorite_drink_plans.json"
    """
    The plan model's plans for bringing the milk to the dining table and asking the
    person in the kitchen for their favorite drink.
    """


# %% the check


def main() -> None:
    """
    Perform the plans and fail unless the milk then rests on the dining table and the HSR
    stands within its arm's reach of the person it asked.
    """
    plans = InstructionPlans.from_json(json.loads(CheckFile.PLANS.read_text()))
    demonstration = InstructedDemonstration(plans=plans, headless=True)
    world = demonstration.run()

    milk = world.get_semantic_annotation_by_name(SceneName.MILK)
    [dining_table] = world.get_semantic_annotations_by_type(DiningTable)
    assert SupportedBy(supported=milk.root, supporting=dining_table.root)()

    [robot] = world.get_semantic_annotations_by_type(demonstration.used_robot)
    [arm] = robot.all_arms
    person = world.get_semantic_annotation_by_name(SceneName.PERSON)
    distance_to_person = np.linalg.norm(
        robot.root.global_pose.position.to_np()[:2]
        - person.root.global_pose.position.to_np()[:2]
    )
    assert (
        distance_to_person
        <= arm.approximate_length() + DifferentialDriveBaseGoal.threshold
    )


if __name__ == "__main__":
    main()
