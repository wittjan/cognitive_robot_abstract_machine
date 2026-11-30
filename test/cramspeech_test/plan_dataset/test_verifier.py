"""
Verifying plans against the truth of a map and against what its prompt shows.
"""

from __future__ import annotations

from cramspeech.plan_dataset.plan_language import (
    GiveStep,
    NavigateToLocationStep,
    PersonName,
    PickUpStep,
)
from cramspeech.plan_dataset.state import EpisodeContext
from cramspeech.plan_dataset.verifier import PlanVerifier, VerificationFailureKind


# %% preconditions
def test_giving_an_object_the_robot_does_not_hold_fails(
    house_context: EpisodeContext,
) -> None:
    """
    The robot starts with an empty hand, so giving an object before picking it up fails
    at the give.
    """
    give = GiveStep(
        object_name=house_context.visible_objects[0].identifier,
        person_name=PersonName.OPERATOR,
    )

    result = PlanVerifier().verify_plan(
        plan_text=give.render_call(),
        scene=house_context.scene,
        truth_state=house_context.truth_state,
        goals=(),
        revealed_entity_identifiers=house_context.revealed_entity_identifiers,
    )

    assert result.failure_kind is VerificationFailureKind.NOT_HOLDING_OBJECT
    assert result.failed_step_text == give.render_call()


def test_picking_up_an_object_away_from_its_place_fails(
    house_context: EpisodeContext,
) -> None:
    """
    The robot starts in a room, not at the place of the object.
    """
    pick_up = PickUpStep(object_name=house_context.visible_objects[0].identifier)

    result = PlanVerifier().verify_plan(
        plan_text=pick_up.render_call(),
        scene=house_context.scene,
        truth_state=house_context.truth_state,
        goals=(),
        revealed_entity_identifiers=house_context.revealed_entity_identifiers,
    )

    assert result.failure_kind is VerificationFailureKind.WRONG_LOCATION


# %% anti-clairvoyance
def test_naming_an_identifier_the_prompt_did_not_show_fails(
    house_context: EpisodeContext,
) -> None:
    """
    A navigation to a place that exists but is not among the revealed identifiers fails
    before it runs.
    """
    place_identifier = house_context.scene.furniture[0].identifier
    navigate = NavigateToLocationStep(location_name=place_identifier)

    result = PlanVerifier().verify_plan(
        plan_text=navigate.render_call(),
        scene=house_context.scene,
        truth_state=house_context.truth_state,
        goals=(),
        revealed_entity_identifiers=house_context.revealed_entity_identifiers
        - {place_identifier},
    )

    assert result.failure_kind is VerificationFailureKind.UNREVEALED_ENTITY
