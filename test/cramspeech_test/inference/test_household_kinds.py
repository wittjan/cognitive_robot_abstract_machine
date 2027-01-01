"""
Whether the household knowledge, which loads without the semantic digital twin, knows
the kinds of objects as the classes of CRAM define them.
"""

from __future__ import annotations

from cramspeech.inference.world_reader import HouseholdItemType
from cramspeech.planning_core.household_knowledge import HouseholdKnowledge
from krrood.utils import recursive_subclasses
from semantic_digital_twin.semantic_annotations import semantic_annotations
from semantic_digital_twin.semantic_annotations.mixins import IsGraspable
from semantic_digital_twin.semantic_annotations.semantic_annotations import (
    Door,
    Furniture,
)


def test_knowledge_has_the_broader_kinds_of_every_class_of_objects() -> None:
    """
    Every class of objects the robot can pick up that belongs to a more general one is
    in the knowledge with the same more general kinds.
    """
    expected_kinds = {
        item_type.label: item_type.category_labels
        for annotation_class in recursive_subclasses(IsGraspable)
        if annotation_class.__module__ == semantic_annotations.__name__
        and not issubclass(annotation_class, (Door, Furniture))
        for item_type in [
            HouseholdItemType.from_annotation_class(annotation_class=annotation_class)
        ]
        if item_type.category_labels
    }
    broader_kinds = HouseholdKnowledge.from_resource().broader_kinds

    assert {
        label: broader_kinds.get(label) for label in expected_kinds
    } == expected_kinds
