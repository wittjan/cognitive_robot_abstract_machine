"""
Writing plans as text and reading them back.
"""

from __future__ import annotations

import sys

import pytest
from cramspeech.plan_dataset.exceptions import MalformedPlanStatement, UnknownPlanStep
from cramspeech.plan_dataset.plan_language import (
    CloseStep,
    CommandPlan,
    CountObjectsStep,
    CountPeopleStep,
    FindObjectStep,
    FindOutStep,
    FindPersonStep,
    FollowStep,
    GiveStep,
    GuideStep,
    InstructionPlan,
    NavigateToLocationStep,
    NavigateToPersonStep,
    ObjectSuperlative,
    OpenStep,
    PersonFeature,
    PersonName,
    PickUpStep,
    PlaceStep,
    PlanAction,
    PlanStep,
    SayStep,
    SayToken,
)


# %% round trip
@pytest.mark.parametrize(
    "step",
    [
        NavigateToLocationStep(location_name="fridge_1"),
        NavigateToPersonStep(person_name=PersonName.OPERATOR),
        PickUpStep(object_name="apple_1"),
        GiveStep(object_name="apple_1", person_name=PersonName.OPERATOR),
    ],
    ids=lambda step: type(step).__name__,
)
def test_a_step_is_read_back_from_its_call(step: PlanStep) -> None:
    """
    The call a step renders is the call that parses to the same step, although two steps
    share an action name.
    """
    assert PlanStep.parse_call(line=step.render_call()) == step


def test_commands_are_separated_by_a_blank_line() -> None:
    """
    An instruction with two commands is written with a blank line between them and read
    back as two command plans.
    """
    plan = InstructionPlan(
        commands=(
            CommandPlan(steps=(NavigateToLocationStep(location_name="fridge_1"),)),
            CommandPlan(steps=(PickUpStep(object_name="apple_1"),)),
        )
    )

    assert InstructionPlan.from_python_text(text=plan.to_python_text()) == plan


def test_a_call_no_step_makes_is_rejected() -> None:
    """
    ``pick_up`` takes an object, so a call that picks up a person is no step.
    """
    with pytest.raises(UnknownPlanStep):
        PlanStep.parse_call(line='pick_up(person="operator")')


@pytest.mark.parametrize(
    ("line", "expected_exception"),
    [
        ('dance(location="kitchen_1")', UnknownPlanStep),
        ('navigate(foo="kitchen_1")', MalformedPlanStatement),
        ("navigate(location=kitchen_1)", MalformedPlanStatement),
        ('give(object="apple_1")', MalformedPlanStatement),
        ('navigate(location="kitchen_1", object="apple_1")', MalformedPlanStatement),
    ],
)
def test_invalid_calls_raise_plan_exceptions(
    line: str, expected_exception: type[Exception]
) -> None:
    """
    Unknown actions or keywords, unquoted arguments and wrong argument counts raise a
    plan language exception instead of leaking raw parsing errors.
    """
    with pytest.raises(expected_exception):
        PlanStep.parse_call(line=line)


def test_empty_plan_text_is_rejected() -> None:
    """
    An empty string parses to no plan.
    """
    with pytest.raises(MalformedPlanStatement):
        InstructionPlan.from_python_text(text="")


def test_step_with_quotes_round_trips() -> None:
    """
    String values containing quotes stay valid Python and parse back unchanged.
    """
    step = PickUpStep(object_name='mug "special"')
    assert PlanStep.parse_call(line=step.render_call()) == step


@pytest.mark.parametrize("first_code_point", range(0, sys.maxunicode + 1, 4096))
def test_every_character_in_a_value_round_trips_through_plan_text(
    first_code_point: int,
) -> None:
    """
    A value holding any Unicode character, line separators included, reads back
    unchanged from the text of a plan of two commands.
    """
    characters = "".join(
        map(
            chr,
            range(first_code_point, min(first_code_point + 4096, sys.maxunicode + 1)),
        )
    )
    plan = InstructionPlan(
        commands=(
            CommandPlan(steps=(SayStep(text=characters), SayStep(text=characters))),
            CommandPlan(steps=(SayStep(text=characters),)),
        )
    )

    assert InstructionPlan.from_python_text(text=plan.to_python_text()) == plan


# %% phase 2 steps
@pytest.mark.parametrize(
    "step",
    [
        OpenStep(location_name="fridge_1"),
        CloseStep(location_name="fridge_1"),
        FindObjectStep(object_name="apple"),
        FindObjectStep(object_name="apple", superlative=ObjectSuperlative.BIGGEST),
        FindPersonStep(person_descriptor="waving person"),
        PlaceStep(object_name="apple_1", location_name="dining_table_1"),
        CountObjectsStep(object_name="mug"),
        CountPeopleStep(person_descriptor="sitting persons"),
        FindOutStep(person_name="alice", feature=PersonFeature.POSE),
        SayStep(text=SayToken.RESULT),
        SayStep(text="Do you like tea?"),
        FollowStep(person_name="alice"),
        FollowStep(person_name="alice", destination="kitchen_1"),
        GuideStep(person_name="alice", destination="bedroom_1"),
    ],
    ids=lambda step: step.render_call(),
)
def test_phase2_step_round_trips_through_python_text(step: PlanStep) -> None:
    """
    Every Phase 2 step renders to valid Python call syntax and parses back identically.
    """
    plan = InstructionPlan(commands=(CommandPlan(steps=(step,)),))
    rendered = plan.to_python_text()

    parsed_plan = InstructionPlan.from_python_text(text=rendered)

    assert parsed_plan == plan


def test_phase2_parses_typed_enum_values_and_covers_all_actions() -> None:
    """
    Closed keyword values parse as typed enum members and cover every action and step
    class.
    """
    find_step = PlanStep.parse_call(line='find(object="apple", superlative="thinnest")')
    find_out_step = PlanStep.parse_call(
        line='find_out(person="alice", feature="clothing")'
    )
    say_token_step = PlanStep.parse_call(line='say(text="<team_affiliation>")')
    say_literal_step = PlanStep.parse_call(line='say(text="What is your name?")')

    assert isinstance(find_step, FindObjectStep)
    assert isinstance(find_step.superlative, ObjectSuperlative)
    assert find_step.superlative is ObjectSuperlative.THINNEST
    assert isinstance(find_out_step, FindOutStep)
    assert isinstance(find_out_step.feature, PersonFeature)
    assert find_out_step.feature is PersonFeature.CLOTHING
    assert isinstance(say_token_step, SayStep)
    assert isinstance(say_token_step.text, SayToken)
    assert say_token_step.text is SayToken.TEAM_AFFILIATION
    assert isinstance(say_literal_step, SayStep)
    assert type(say_literal_step.text) is str
    registered_steps = set(PlanStep.parse_table.values())
    assert {step_class.action_name for step_class in registered_steps} == set(
        PlanAction
    )
    assert len(registered_steps) == 15


@pytest.mark.parametrize(
    "line",
    [
        'find(object="apple", superlative="fastest")',
        'find_out(person="alice", feature="age")',
        'open(location="fridge_1", object="apple")',
        'say(text="<result>", location="kitchen_1")',
    ],
)
def test_invalid_phase2_keyword_values_raise_malformed_statement(line: str) -> None:
    """
    Invalid enum arguments and extra keywords raise :class:`MalformedPlanStatement`.
    """
    with pytest.raises(MalformedPlanStatement):
        PlanStep.parse_call(line=line)


@pytest.mark.parametrize(
    "line",
    [
        'find(superlative="biggest", object="apple")',
        'place(location="table_1", object="apple_1")',
        'guide(destination="kitchen_1", person="alice")',
    ],
)
def test_non_canonical_first_keyword_raises_unknown_step(line: str) -> None:
    """
    Reversed keyword orders and optional-first calls raise :class:`UnknownPlanStep`.
    """
    with pytest.raises(UnknownPlanStep):
        PlanStep.parse_call(line=line)


# %% reading without raising
@pytest.mark.parametrize(
    "line",
    [
        'navigate(location="kitchen_1"',
        'navigate(location="kitchen_1", location="bedroom_1")',
        "navigate(location='kitchen_1')",
        'navigate(location="kitchen_1") trailing',
    ],
)
def test_a_line_that_is_no_plan_call_raises_malformed_statement(line: str) -> None:
    """
    Unbalanced parentheses, a repeated keyword, single quotes and trailing text raise
    :class:`MalformedPlanStatement`, never a raw :class:`SyntaxError`.
    """
    with pytest.raises(MalformedPlanStatement):
        PlanStep.parse_call(line=line)


@pytest.mark.parametrize(
    ("text", "expected_error"),
    [
        ('navigate(location="kitchen_1"', MalformedPlanStatement),
        ('navigate(location="kitchen_1")\n\n', MalformedPlanStatement),
        (
            'navigate(location="kitchen_1")\ndance(location="kitchen_1")',
            UnknownPlanStep,
        ),
    ],
)
def test_reading_text_outside_the_plan_language_returns_the_error(
    text: str, expected_error: type[Exception]
) -> None:
    """
    Reading plan text hands back the error :meth:`InstructionPlan.from_python_text`
    raises, so a caller can count unreadable text without catching.
    """
    assert type(InstructionPlan.read_python_text(text=text)) is expected_error


def test_reading_plan_text_returns_the_plan_it_writes() -> None:
    """
    Text in the plan language reads back as the plan that wrote it, quotes and escapes
    included.
    """
    plan = InstructionPlan(
        commands=(
            CommandPlan(steps=(NavigateToLocationStep(location_name="kitchen_1"),)),
            CommandPlan(steps=(SayStep(text='She said "hi"\\ tab\there'),)),
        )
    )

    assert InstructionPlan.read_python_text(text=plan.to_python_text()) == plan
