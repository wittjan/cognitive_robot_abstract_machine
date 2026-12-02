"""
Checks a plan symbolically: it runs each step on the truth of a map, requires every
precondition, and requires that the plan reached its goals using only what the prompt
revealed.
"""

from __future__ import annotations

from dataclasses import dataclass, field, replace
from enum import StrEnum
from functools import cached_property

from krrood.entity_query_language.verbalization.morphology import singular
from typing_extensions import Callable

from cramspeech.plan_dataset.plan_language import (
    CloseStep,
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
    OpenStep,
    PersonName,
    PickUpStep,
    PlaceStep,
    PlanKeyword,
    PlanStep,
    SayStep,
    SayToken,
)
from cramspeech.plan_dataset.scene import GeneralPurposeServiceRobotScene, SceneObject
from cramspeech.plan_dataset.state import (
    Color,
    DescriptorConnector,
    DescriptorObjectWord,
    DescriptorSynonym,
    GeneralPurposeServiceRobotState,
    PersonState,
)


# %% goals
@dataclass(frozen=True, kw_only=True)
class ExecutedStep:
    """
    One step executed during verification together with the robot pose and companion
    right after it ran.
    """

    step: PlanStep
    """
    The executed step with any discovered phrase resolved to its identifier.
    """

    robot_location: str
    """
    The identifier of the room or place the robot stood at right after the step.
    """

    person_beside_robot: str | None = None
    """
    The name of the person beside the robot right after the step, or none.
    """


@dataclass(frozen=True, kw_only=True)
class GoalSpecification:
    """
    A goal met once the plan carries out a step of one kind whose arguments and runtime
    context each match the goal's requirements.
    """

    action: type[PlanStep]
    """
    The kind of step to carry out.
    """

    accepted_arguments: dict[PlanKeyword, frozenset[str]]
    """
    The values each constrained argument may take. Other arguments may take any value.
    """

    robot_location: str | None = None
    """
    The location the robot must stand at when carrying out the step, or none.
    """

    person_beside_robot: str | None = None
    """
    The person who must stand beside the robot when carrying out the step, or none.
    """

    def is_satisfied(self, *, executed_steps: tuple[ExecutedStep, ...]) -> bool:
        """
        :param executed_steps: The executed step records produced by a plan.
        :return: Whether one executed record matches the step, arguments, location, and
            person beside the robot.
        """
        return any(
            type(record.step) is self.action
            and all(
                record.step.keyword_arguments().get(keyword) in values
                for keyword, values in self.accepted_arguments.items()
            )
            and (
                self.robot_location is None
                or record.robot_location == self.robot_location
            )
            and (
                self.person_beside_robot is None
                or record.person_beside_robot == self.person_beside_robot
            )
            for record in executed_steps
        )


# %% results
class VerificationFailureKind(StrEnum):
    """
    The ways a plan fails verification.
    """

    UNREVEALED_ENTITY = "unrevealed_entity"
    """
    A step names an identifier the prompt did not show.
    """

    UNKNOWN_ENTITY = "unknown_entity"
    """
    A step names a room, place or person that does not exist.
    """

    NOT_OPENABLE = "not_openable"
    """
    The robot opens or closes a place that is not an openable container.
    """

    WRONG_LOCATION = "wrong_location"
    """
    The robot is not where a step needs it to be.
    """

    HAND_NOT_EMPTY = "hand_not_empty"
    """
    The robot picks up an object or opens a container while holding another object.
    """

    NOT_HOLDING_OBJECT = "not_holding_object"
    """
    The robot places or gives an object it does not hold.
    """

    OBJECT_NOT_FOUND = "object_not_found"
    """
    The robot searches for or picks up an object that is absent.
    """

    PERSON_NOT_FOUND = "person_not_found"
    """
    The robot searches for or inspects a person or attribute that is absent.
    """

    CONTAINER_ALREADY_OPEN = "container_already_open"
    """
    The robot opens a container that is already open.
    """

    CONTAINER_CLOSED = "container_closed"
    """
    The robot accesses or closes a container that is closed.
    """

    CONTAINER_LEFT_OPEN = "container_left_open"
    """
    The plan leaves a container open that it was not asked to keep open.
    """

    MISSING_RESULT = "missing_result"
    """
    The robot speaks ``<result>`` before a count or find-out step produced one.
    """

    EMPTY_SPEECH = "empty_speech"
    """
    The robot invokes :class:`SayStep` with blank speech text.
    """

    OBJECT_NOT_DISCOVERED = "object_not_discovered"
    """
    The robot acts on an object phrase without first finding or seeing it.
    """

    OBJECT_MAPPED_ELSEWHERE = "object_mapped_elsewhere"
    """
    The robot picks up an object by its identifier where neither the map nor the plan
    itself put it, so it could only know the object is there by chance.
    """

    PERSON_NOT_DISCOVERED = "person_not_discovered"
    """
    The robot acts on a person phrase without first finding or knowing the person.
    """

    GOAL_NOT_SATISFIED = "goal_not_satisfied"
    """
    The plan carries out every step but misses a goal.
    """


@dataclass(frozen=True, kw_only=True)
class VerificationResult:
    """
    The outcome of verifying a plan.
    """

    failure_kind: VerificationFailureKind | None
    """
    Why the plan failed, or none if it verified.
    """

    failed_step_text: str | None
    """
    The call that failed, or none if the plan failed no step or verified.
    """

    @property
    def is_verified(self) -> bool:
        """
        Whether the plan verified.
        """
        return self.failure_kind is None


@dataclass(frozen=True, kw_only=True)
class VerificationSession:
    """
    Symbolic execution state tracked across the steps of one plan.
    """

    state: GeneralPurposeServiceRobotState
    """
    The current robot, object, container, and person state.
    """

    believed_object_locations: dict[str, str] = field(default_factory=dict)
    """
    Where the robot believes each object it knows by identifier lies: the place the
    map shows, or the place the plan put it.
    """

    discovered_objects_by_phrase: dict[str, tuple[str, ...]] = field(
        default_factory=dict
    )
    """
    Candidate object identifiers discovered by prior object searches, keyed by
    normalized query phrase.
    """

    discovered_people_by_phrase: dict[str, tuple[str, ...]] = field(
        default_factory=dict
    )
    """
    Candidate person names discovered by prior person searches, keyed by normalized
    descriptor phrase.
    """

    held_object_aliases: frozenset[str] = frozenset()
    """
    Normalized phrases and identifiers referring to the currently held object.
    """

    placed_objects_by_phrase: dict[str, str] = field(default_factory=dict)
    """
    Canonical identifier of the last object moved via a spoken phrase.
    """

    person_beside_robot: str | None = None
    """
    The name of the person currently beside the robot, or none.
    """


@dataclass(frozen=True, kw_only=True)
class StepOutcome:
    """
    The session after one step, or why the step could not run.
    """

    session: VerificationSession
    """
    The session after the step, which is the session before it if the step failed.
    """

    executed_step: PlanStep | None = None
    """
    The executed step with any discovered spoken phrase resolved to its identifier.
    """

    failure_kind: VerificationFailureKind | None = None
    """
    Why the step could not run, or none if it ran.
    """


# %% verifier
@dataclass(kw_only=True)
class PlanVerifier:
    """
    Runs plans on the truth of a map.
    """

    def verify_plan(
        self,
        *,
        plan_text: str,
        scene: GeneralPurposeServiceRobotScene,
        truth_state: GeneralPurposeServiceRobotState,
        map_state: GeneralPurposeServiceRobotState,
        goals: tuple[GoalSpecification, ...],
        revealed_entity_identifiers: frozenset[str],
    ) -> VerificationResult:
        """
        :param plan_text: The plan to verify.
        :param scene: The map the plan runs in.
        :param truth_state: What is true when the plan starts.
        :param map_state: What the map of the prompt shows when the plan starts.
        :param goals: What the plan must achieve.
        :param revealed_entity_identifiers: The identifiers the plan may name besides
            the operator.
        :return: Whether every step names only allowed or discovered entities, meets its
            preconditions, closes opened containers, and satisfies every goal.
        :raises MalformedPlanStatement: If a line is no call of the plan language.
        :raises UnknownPlanStep: If a call is no step of the plan language.
        """
        allowed_identifiers = revealed_entity_identifiers | {PersonName.OPERATOR}
        truth_entity_identifiers = self.all_scene_identifiers(
            scene=scene, state=truth_state
        )
        session = VerificationSession(
            state=truth_state,
            believed_object_locations=map_state.object_locations,
        )
        executed_steps: list[ExecutedStep] = []
        for step in InstructionPlan.from_python_text(text=plan_text).steps:
            if self.uses_unrevealed_entity(
                step=step,
                allowed_identifiers=allowed_identifiers,
                truth_entity_identifiers=truth_entity_identifiers,
            ):
                return self.reject(
                    step=step, failure_kind=VerificationFailureKind.UNREVEALED_ENTITY
                )
            outcome = self.step_handlers[type(step)](
                step=step,
                scene=scene,
                session=session,
                allowed_identifiers=allowed_identifiers,
            )
            if outcome.failure_kind is not None:
                return self.reject(step=step, failure_kind=outcome.failure_kind)
            session = outcome.session
            executed_steps.append(
                ExecutedStep(
                    step=outcome.executed_step or step,
                    robot_location=session.state.robot_location,
                    person_beside_robot=session.person_beside_robot,
                )
            )
        open_goal_locations = self.allowed_open_locations(goals=goals)
        unclosed_containers = (
            session.state.open_containers - truth_state.open_containers
        ) - open_goal_locations
        if unclosed_containers:
            unclosed_open_step = next(
                (
                    executed_record.step
                    for executed_record in reversed(executed_steps)
                    if isinstance(executed_record.step, OpenStep)
                    and executed_record.step.location_name in unclosed_containers
                ),
                None,
            )
            return VerificationResult(
                failure_kind=VerificationFailureKind.CONTAINER_LEFT_OPEN,
                failed_step_text=(
                    unclosed_open_step.render_call()
                    if unclosed_open_step is not None
                    else None
                ),
            )
        if not all(
            goal.is_satisfied(executed_steps=tuple(executed_steps)) for goal in goals
        ):
            return VerificationResult(
                failure_kind=VerificationFailureKind.GOAL_NOT_SATISFIED,
                failed_step_text=None,
            )
        return VerificationResult(failure_kind=None, failed_step_text=None)

    @staticmethod
    def all_scene_identifiers(
        *,
        scene: GeneralPurposeServiceRobotScene,
        state: GeneralPurposeServiceRobotState,
    ) -> frozenset[str]:
        """
        :param scene: The scene describing rooms, furniture, floors, and objects.
        :param state: The truth state containing objects and people.
        :return: Every concrete entity identifier known in the ground-truth episode.
        """
        held = (state.held_object,) if state.held_object is not None else ()
        return frozenset(
            (
                *scene.location_identifiers,
                *(scene_object.identifier for scene_object in scene.objects),
                *state.object_locations,
                *held,
                *(person.name for person in state.people),
            )
        )

    @staticmethod
    def allowed_open_locations(
        *, goals: tuple[GoalSpecification, ...]
    ) -> frozenset[str]:
        """
        :param goals: The goals the plan must satisfy.
        :return: Container identifiers that are explicitly intended to remain open.
        """
        allowed: set[str] = set()
        for goal in goals:
            if goal.action is OpenStep:
                allowed.update(
                    goal.accepted_arguments.get(PlanKeyword.LOCATION, frozenset())
                )
        return frozenset(allowed)

    @staticmethod
    def uses_unrevealed_entity(
        *,
        step: PlanStep,
        allowed_identifiers: frozenset[str],
        truth_entity_identifiers: frozenset[str],
    ) -> bool:
        """
        :param step: The plan step about to execute.
        :param allowed_identifiers: Entity identifiers disclosed in the prompt.
        :param truth_entity_identifiers: Every entity identifier in ground truth.
        :return: Whether the step names a hidden or unrevealed entity identifier.
        """
        arguments = step.keyword_arguments()
        for keyword in (PlanKeyword.LOCATION, PlanKeyword.DESTINATION):
            value = arguments.get(keyword)
            if value is not None and value not in allowed_identifiers:
                return True
        truth_lower = {identifier.casefold() for identifier in truth_entity_identifiers}
        allowed_lower = {identifier.casefold() for identifier in allowed_identifiers}
        object_value = arguments.get(PlanKeyword.OBJECT)
        if (
            object_value is not None
            and object_value.casefold() in truth_lower
            and object_value.casefold() not in allowed_lower
        ):
            return True
        person_value = arguments.get(PlanKeyword.PERSON)
        if (
            person_value is not None
            and person_value.casefold() in truth_lower
            and person_value.casefold() not in allowed_lower
        ):
            return True
        return False

    @staticmethod
    def reject(
        *, step: PlanStep, failure_kind: VerificationFailureKind
    ) -> VerificationResult:
        """
        :param step: The step that failed.
        :param failure_kind: Why it failed.
        :return: The result of a plan that fails at this step.
        """
        return VerificationResult(
            failure_kind=failure_kind, failed_step_text=step.render_call()
        )

    @cached_property
    def step_handlers(self) -> dict[type[PlanStep], Callable[..., StepOutcome]]:
        """
        The method that runs each kind of step.
        """
        return {
            NavigateToLocationStep: self.run_navigate_to_location,
            NavigateToPersonStep: self.run_navigate_to_person,
            OpenStep: self.run_container_change,
            CloseStep: self.run_container_change,
            FindObjectStep: self.run_find_object,
            FindPersonStep: self.run_find_person,
            PickUpStep: self.run_pick_up,
            PlaceStep: self.run_place,
            GiveStep: self.run_give,
            CountObjectsStep: self.run_count_objects,
            CountPeopleStep: self.run_count_people,
            FindOutStep: self.run_find_out,
            SayStep: self.run_say,
            FollowStep: self.run_escort,
            GuideStep: self.run_escort,
        }

    @staticmethod
    def location_rooms(*, scene: GeneralPurposeServiceRobotScene) -> dict[str, str]:
        """
        :param scene: The scene whose places and rooms are indexed.
        :return: Mapping from every location identifier to its enclosing room.
        """
        return {room.identifier: room.identifier for room in scene.rooms} | {
            place.identifier: place.room_identifier
            for place in (*scene.furniture, *scene.floors)
        }

    @classmethod
    def visible_objects_at_robot(
        cls,
        *,
        scene: GeneralPurposeServiceRobotScene,
        state: GeneralPurposeServiceRobotState,
    ) -> tuple[SceneObject, ...]:
        """
        :param scene: The scene defining rooms, openables, and object metadata.
        :param state: The current world state.
        :return: Objects currently visible from :attr:`state.robot_location`.
        """
        objects_by_identifier = {
            scene_object.identifier: scene_object for scene_object in scene.objects
        }
        room_identifiers = {room.identifier for room in scene.rooms}
        location_rooms = cls.location_rooms(scene=scene)
        robot_in_room = state.robot_location in room_identifiers
        visible: list[SceneObject] = []
        for object_identifier, place_identifier in state.object_locations.items():
            container_accessible = (
                place_identifier not in scene.openable_place_identifiers
                or place_identifier in state.open_containers
            )
            if not container_accessible:
                continue
            in_scope = (
                location_rooms.get(place_identifier) == state.robot_location
                if robot_in_room
                else place_identifier == state.robot_location
            )
            if not in_scope:
                continue
            scene_object = objects_by_identifier.get(object_identifier)
            if scene_object is None:
                scene_object = SceneObject(
                    identifier=object_identifier,
                    label=object_identifier.rsplit("_", 1)[0].replace("_", " "),
                    place_identifier=place_identifier,
                )
            visible.append(scene_object)
        return tuple(visible)

    @staticmethod
    def normalize_noun_phrase(*, phrase: str) -> str:
        """
        :param phrase: A spoken object phrase, color phrase, or label.
        :return: Lowercased space-normalized phrase without a leading article.
        """
        words = phrase.casefold().replace("-", " ").replace("_", " ").split()
        articles = (
            DescriptorConnector.THE.value,
            DescriptorConnector.A.value,
            DescriptorConnector.AN.value,
        )
        if words and words[0] in articles:
            words = words[1:]
        return " ".join(words)

    @classmethod
    def matches_object_query(
        cls,
        *,
        scene_object: SceneObject,
        query: str,
        state: GeneralPurposeServiceRobotState,
    ) -> bool:
        """
        :param scene_object: A visible scene object.
        :param query: A spoken label, category, color-noun phrase, or identifier.
        :param state: The world state holding optional object colors.
        :return: Whether the object matches the spoken query.
        """
        normalized = cls.normalize_noun_phrase(phrase=query)
        if not normalized:
            return False
        if normalized == scene_object.identifier.casefold():
            return True
        known_labels = {
            label.replace("_", " ").casefold()
            for label in (scene_object.label, *scene_object.category_labels)
        }
        singular_query = singular(normalized)
        if (
            normalized in DescriptorObjectWord
            or normalized in known_labels
            or singular_query in known_labels
        ):
            return True
        words = normalized.split()
        if len(words) < 2:
            return False
        first_word = words[0]
        if first_word not in Color and first_word != DescriptorSynonym.GREY:
            return False
        target_color = (
            Color.GRAY.value if first_word == DescriptorSynonym.GREY else first_word
        )
        actual_color = state.object_colors.get(scene_object.identifier)
        if actual_color is None:
            return False
        normalized_actual = (
            Color.GRAY.value
            if actual_color.casefold() == DescriptorSynonym.GREY
            else actual_color.casefold()
        )
        if normalized_actual != target_color:
            return False
        remaining_phrase = " ".join(words[1:])
        return (
            remaining_phrase in DescriptorObjectWord
            or remaining_phrase in known_labels
            or singular(remaining_phrase) in known_labels
        )

    @classmethod
    def match_objects_at_robot(
        cls,
        *,
        query: str,
        scene: GeneralPurposeServiceRobotScene,
        state: GeneralPurposeServiceRobotState,
    ) -> tuple[SceneObject, ...] | VerificationFailureKind:
        """
        :param query: The object query phrase or identifier.
        :param scene: The scene defining openables and object metadata.
        :param state: The current world state.
        :return: Matching visible objects, or ``CONTAINER_CLOSED`` if inside a closed
            container the robot stands at.
        """
        if (
            state.robot_location in scene.openable_place_identifiers
            and state.robot_location not in state.open_containers
        ):
            return VerificationFailureKind.CONTAINER_CLOSED
        visible = cls.visible_objects_at_robot(scene=scene, state=state)
        return tuple(
            scene_object
            for scene_object in visible
            if cls.matches_object_query(
                scene_object=scene_object, query=query, state=state
            )
        )

    @classmethod
    def people_at_robot(
        cls,
        *,
        scene: GeneralPurposeServiceRobotScene,
        state: GeneralPurposeServiceRobotState,
    ) -> tuple[PersonState, ...]:
        """
        :param scene: The scene mapping places to rooms.
        :param state: The current world state.
        :return: People visible or reachable from :attr:`state.robot_location`.
        """
        room_identifiers = {room.identifier for room in scene.rooms}
        location_rooms = cls.location_rooms(scene=scene)
        robot_in_room = state.robot_location in room_identifiers
        return tuple(
            person
            for person in state.people
            if person.location == state.robot_location
            or (
                robot_in_room
                and location_rooms.get(person.location) == state.robot_location
            )
        )

    @classmethod
    def match_people_at_robot(
        cls,
        *,
        descriptor: str,
        scene: GeneralPurposeServiceRobotScene,
        state: GeneralPurposeServiceRobotState,
    ) -> tuple[PersonState, ...]:
        """
        :param descriptor: Spoken person descriptor or person name.
        :param scene: The scene mapping places to rooms.
        :param state: The current world state.
        :return: Visible people at :attr:`state.robot_location` matching
            ``descriptor``.
        """
        return tuple(
            person
            for person in cls.people_at_robot(scene=scene, state=state)
            if person.matches_descriptor(descriptor=descriptor)
        )

    @staticmethod
    def resolve_object_argument(
        *,
        argument: str,
        allowed_identifiers: frozenset[str],
        session: VerificationSession,
        prefer_held: bool,
    ) -> str | VerificationFailureKind:
        """
        :param argument: The object identifier or spoken phrase in a step.
        :param allowed_identifiers: Entity identifiers disclosed in the prompt.
        :param session: The current execution session.
        :param prefer_held: Whether to prefer the held object's bound phrases.
        :return: The resolved canonical object identifier, or ``OBJECT_NOT_DISCOVERED``.
        """
        key = argument.casefold()
        if (
            prefer_held
            and session.state.held_object is not None
            and key in session.held_object_aliases
        ):
            return session.state.held_object
        discovered_candidates = session.discovered_objects_by_phrase.get(key, ())
        if discovered_candidates:
            if not prefer_held:
                at_robot = tuple(
                    candidate
                    for candidate in discovered_candidates
                    if session.state.object_locations.get(candidate)
                    == session.state.robot_location
                )
                placed = session.placed_objects_by_phrase.get(key)
                if placed is not None and placed in at_robot:
                    return placed
                if at_robot:
                    return at_robot[0]
            return discovered_candidates[0]
        if argument in allowed_identifiers:
            return argument
        return VerificationFailureKind.OBJECT_NOT_DISCOVERED

    @staticmethod
    def resolve_person_argument(
        *,
        argument: str,
        allowed_identifiers: frozenset[str],
        session: VerificationSession,
    ) -> PersonState | VerificationFailureKind:
        """
        :param argument: The person name or spoken descriptor in a step.
        :param allowed_identifiers: Entity identifiers disclosed in the prompt.
        :param session: The current execution session.
        :return: The matching :class:`PersonState`, or a failure kind when missing or
            undiscovered.
        """
        people_by_name = {person.name: person for person in session.state.people}
        key = argument.casefold()
        discovered_names = session.discovered_people_by_phrase.get(key, ())
        if discovered_names:
            for name in discovered_names:
                if name in people_by_name:
                    return people_by_name[name]
            return VerificationFailureKind.UNKNOWN_ENTITY
        if argument in allowed_identifiers and argument in people_by_name:
            return people_by_name[argument]
        if key in {name.casefold() for name in people_by_name}:
            return VerificationFailureKind.PERSON_NOT_DISCOVERED
        if argument in allowed_identifiers:
            return VerificationFailureKind.UNKNOWN_ENTITY
        return VerificationFailureKind.PERSON_NOT_DISCOVERED

    def run_navigate_to_location(
        self,
        *,
        step: NavigateToLocationStep,
        scene: GeneralPurposeServiceRobotScene,
        session: VerificationSession,
        allowed_identifiers: frozenset[str],
    ) -> StepOutcome:
        """
        :return: The session with the robot at the room or place, if it exists.
        """
        if step.location_name not in scene.location_identifiers:
            return StepOutcome(
                session=session, failure_kind=VerificationFailureKind.UNKNOWN_ENTITY
            )
        return StepOutcome(
            session=replace(
                session,
                state=replace(session.state, robot_location=step.location_name),
                person_beside_robot=None,
            ),
            executed_step=step,
        )

    def run_navigate_to_person(
        self,
        *,
        step: NavigateToPersonStep,
        scene: GeneralPurposeServiceRobotScene,
        session: VerificationSession,
        allowed_identifiers: frozenset[str],
    ) -> StepOutcome:
        """
        :return: The session with the robot where the person is, if known or
            discovered.
        """
        person_or_failure = self.resolve_person_argument(
            argument=step.person_name,
            allowed_identifiers=allowed_identifiers,
            session=session,
        )
        if isinstance(person_or_failure, VerificationFailureKind):
            return StepOutcome(session=session, failure_kind=person_or_failure)
        return StepOutcome(
            session=replace(
                session,
                state=replace(session.state, robot_location=person_or_failure.location),
                person_beside_robot=person_or_failure.name,
            ),
            executed_step=replace(step, person_name=person_or_failure.name),
        )

    def run_container_change(
        self,
        *,
        step: OpenStep | CloseStep,
        scene: GeneralPurposeServiceRobotScene,
        session: VerificationSession,
        allowed_identifiers: frozenset[str],
    ) -> StepOutcome:
        """
        :return: The session with the container opened or closed when preconditions
            hold.
        """
        state = session.state
        if step.location_name not in scene.location_identifiers:
            return StepOutcome(
                session=session, failure_kind=VerificationFailureKind.UNKNOWN_ENTITY
            )
        if step.location_name not in scene.openable_place_identifiers:
            return StepOutcome(
                session=session, failure_kind=VerificationFailureKind.NOT_OPENABLE
            )
        if step.location_name != state.robot_location:
            return StepOutcome(
                session=session, failure_kind=VerificationFailureKind.WRONG_LOCATION
            )
        should_open = isinstance(step, OpenStep)
        if should_open:
            if state.held_object is not None:
                return StepOutcome(
                    session=session, failure_kind=VerificationFailureKind.HAND_NOT_EMPTY
                )
            if step.location_name in state.open_containers:
                return StepOutcome(
                    session=session,
                    failure_kind=VerificationFailureKind.CONTAINER_ALREADY_OPEN,
                )
            open_containers = state.open_containers | {step.location_name}
        else:
            if step.location_name not in state.open_containers:
                return StepOutcome(
                    session=session,
                    failure_kind=VerificationFailureKind.CONTAINER_CLOSED,
                )
            open_containers = state.open_containers - {step.location_name}
        return StepOutcome(
            session=replace(
                session,
                state=replace(state, open_containers=open_containers),
                person_beside_robot=None,
            ),
            executed_step=step,
        )

    def run_find_object(
        self,
        *,
        step: FindObjectStep,
        scene: GeneralPurposeServiceRobotScene,
        session: VerificationSession,
        allowed_identifiers: frozenset[str],
    ) -> StepOutcome:
        """
        :return: The session recording discovered object candidates matching the query.
        """
        matches_or_failure = self.match_objects_at_robot(
            query=step.object_name, scene=scene, state=session.state
        )
        if isinstance(matches_or_failure, VerificationFailureKind):
            return StepOutcome(session=session, failure_kind=matches_or_failure)
        if not matches_or_failure:
            return StepOutcome(
                session=session, failure_kind=VerificationFailureKind.OBJECT_NOT_FOUND
            )
        first_match = matches_or_failure[0]
        matched_identifiers = tuple(
            matched.identifier for matched in matches_or_failure
        )
        updated_discovered = session.discovered_objects_by_phrase | {
            step.object_name.casefold(): matched_identifiers
        }
        target_location = session.state.object_locations[first_match.identifier]
        last_result = (
            first_match.label
            if step.superlative is not None
            else session.state.last_action_result
        )
        return StepOutcome(
            session=replace(
                session,
                state=replace(
                    session.state,
                    robot_location=target_location,
                    last_action_result=last_result,
                ),
                discovered_objects_by_phrase=updated_discovered,
                person_beside_robot=None,
            ),
            executed_step=replace(step, object_name=matched_identifiers[0]),
        )

    def run_find_person(
        self,
        *,
        step: FindPersonStep,
        scene: GeneralPurposeServiceRobotScene,
        session: VerificationSession,
        allowed_identifiers: frozenset[str],
    ) -> StepOutcome:
        """
        :return: The session recording discovered people matching the descriptor.
        """
        matches = self.match_people_at_robot(
            descriptor=step.person_descriptor, scene=scene, state=session.state
        )
        if not matches:
            return StepOutcome(
                session=session, failure_kind=VerificationFailureKind.PERSON_NOT_FOUND
            )
        matched = matches[0]
        matched_names = tuple(person.name for person in matches)
        updated_discovered = session.discovered_people_by_phrase | {
            step.person_descriptor.casefold(): matched_names
        }
        if matched.location_after_meeting is not None:
            updated_people = tuple(
                replace(
                    person,
                    location=matched.location_after_meeting,
                    location_after_meeting=None,
                )
                if person.name == matched.name
                else person
                for person in session.state.people
            )
            person_beside_robot = None
        else:
            updated_people = session.state.people
            person_beside_robot = matched.name
        return StepOutcome(
            session=replace(
                session,
                state=replace(
                    session.state,
                    robot_location=matched.location,
                    people=updated_people,
                ),
                discovered_people_by_phrase=updated_discovered,
                person_beside_robot=person_beside_robot,
            ),
            executed_step=replace(step, person_descriptor=matched_names[0]),
        )

    def run_pick_up(
        self,
        *,
        step: PickUpStep,
        scene: GeneralPurposeServiceRobotScene,
        session: VerificationSession,
        allowed_identifiers: frozenset[str],
    ) -> StepOutcome:
        """
        :return: The session with the object in the hand, if the hand is empty, the
            robot stands at the accessible object's place, and it found the object
            there or believes it there.
        """
        state = session.state
        if state.held_object is not None:
            return StepOutcome(
                session=session, failure_kind=VerificationFailureKind.HAND_NOT_EMPTY
            )
        object_or_failure = self.resolve_object_argument(
            argument=step.object_name,
            allowed_identifiers=allowed_identifiers,
            session=session,
            prefer_held=False,
        )
        if isinstance(object_or_failure, VerificationFailureKind):
            return StepOutcome(session=session, failure_kind=object_or_failure)
        if object_or_failure not in state.object_locations:
            return StepOutcome(
                session=session, failure_kind=VerificationFailureKind.OBJECT_NOT_FOUND
            )
        place_identifier = state.object_locations[object_or_failure]
        if place_identifier != state.robot_location:
            return StepOutcome(
                session=session, failure_kind=VerificationFailureKind.WRONG_LOCATION
            )
        if (
            place_identifier in scene.openable_place_identifiers
            and place_identifier not in state.open_containers
        ):
            return StepOutcome(
                session=session, failure_kind=VerificationFailureKind.CONTAINER_CLOSED
            )
        if (
            step.object_name.casefold() not in session.discovered_objects_by_phrase
            and session.believed_object_locations.get(object_or_failure)
            != place_identifier
        ):
            return StepOutcome(
                session=session,
                failure_kind=VerificationFailureKind.OBJECT_MAPPED_ELSEWHERE,
            )
        remaining_objects = {
            identifier: existing_place
            for identifier, existing_place in state.object_locations.items()
            if identifier != object_or_failure
        }
        aliases = frozenset({step.object_name.casefold(), object_or_failure.casefold()})
        return StepOutcome(
            session=replace(
                session,
                state=replace(
                    state,
                    held_object=object_or_failure,
                    object_locations=remaining_objects,
                ),
                held_object_aliases=aliases,
                person_beside_robot=None,
            ),
            executed_step=replace(step, object_name=object_or_failure),
        )

    def run_place(
        self,
        *,
        step: PlaceStep,
        scene: GeneralPurposeServiceRobotScene,
        session: VerificationSession,
        allowed_identifiers: frozenset[str],
    ) -> StepOutcome:
        """
        :return: The session with the held object placed at :attr:`step.location_name`.
        """
        state = session.state
        object_or_failure = self.resolve_object_argument(
            argument=step.object_name,
            allowed_identifiers=allowed_identifiers,
            session=session,
            prefer_held=True,
        )
        if isinstance(object_or_failure, VerificationFailureKind):
            return StepOutcome(session=session, failure_kind=object_or_failure)
        if state.held_object != object_or_failure:
            return StepOutcome(
                session=session, failure_kind=VerificationFailureKind.NOT_HOLDING_OBJECT
            )
        if step.location_name not in scene.location_identifiers:
            return StepOutcome(
                session=session, failure_kind=VerificationFailureKind.UNKNOWN_ENTITY
            )
        if step.location_name != state.robot_location:
            return StepOutcome(
                session=session, failure_kind=VerificationFailureKind.WRONG_LOCATION
            )
        if (
            step.location_name in scene.openable_place_identifiers
            and step.location_name not in state.open_containers
        ):
            return StepOutcome(
                session=session, failure_kind=VerificationFailureKind.CONTAINER_CLOSED
            )
        updated_placed = session.placed_objects_by_phrase | {
            alias: object_or_failure for alias in session.held_object_aliases
        }
        return StepOutcome(
            session=replace(
                session,
                state=replace(
                    state,
                    held_object=None,
                    object_locations=state.object_locations
                    | {object_or_failure: step.location_name},
                ),
                believed_object_locations=session.believed_object_locations
                | {object_or_failure: step.location_name},
                held_object_aliases=frozenset(),
                placed_objects_by_phrase=updated_placed,
                person_beside_robot=None,
            ),
            executed_step=replace(step, object_name=object_or_failure),
        )

    def run_give(
        self,
        *,
        step: GiveStep,
        scene: GeneralPurposeServiceRobotScene,
        session: VerificationSession,
        allowed_identifiers: frozenset[str],
    ) -> StepOutcome:
        """
        :return: The session with the object in the person's hands, if held and beside
            the person.
        """
        state = session.state
        object_or_failure = self.resolve_object_argument(
            argument=step.object_name,
            allowed_identifiers=allowed_identifiers,
            session=session,
            prefer_held=True,
        )
        if isinstance(object_or_failure, VerificationFailureKind):
            return StepOutcome(session=session, failure_kind=object_or_failure)
        if state.held_object != object_or_failure:
            return StepOutcome(
                session=session, failure_kind=VerificationFailureKind.NOT_HOLDING_OBJECT
            )
        person_or_failure = self.resolve_person_argument(
            argument=step.person_name,
            allowed_identifiers=allowed_identifiers,
            session=session,
        )
        if isinstance(person_or_failure, VerificationFailureKind):
            return StepOutcome(session=session, failure_kind=person_or_failure)
        if person_or_failure.location != state.robot_location:
            return StepOutcome(
                session=session, failure_kind=VerificationFailureKind.WRONG_LOCATION
            )
        updated_placed = session.placed_objects_by_phrase | {
            alias: object_or_failure for alias in session.held_object_aliases
        }
        return StepOutcome(
            session=replace(
                session,
                state=replace(
                    state,
                    held_object=None,
                    object_locations=state.object_locations
                    | {object_or_failure: person_or_failure.name},
                ),
                held_object_aliases=frozenset(),
                placed_objects_by_phrase=updated_placed,
                person_beside_robot=person_or_failure.name,
            ),
            executed_step=replace(
                step, object_name=object_or_failure, person_name=person_or_failure.name
            ),
        )

    def run_count_objects(
        self,
        *,
        step: CountObjectsStep,
        scene: GeneralPurposeServiceRobotScene,
        session: VerificationSession,
        allowed_identifiers: frozenset[str],
    ) -> StepOutcome:
        """
        :return: The session with :attr:`state.last_action_result` set to the matching
            object count.
        """
        matches_or_failure = self.match_objects_at_robot(
            query=step.object_name, scene=scene, state=session.state
        )
        if isinstance(matches_or_failure, VerificationFailureKind):
            return StepOutcome(session=session, failure_kind=matches_or_failure)
        return StepOutcome(
            session=replace(
                session,
                state=replace(
                    session.state, last_action_result=str(len(matches_or_failure))
                ),
            ),
            executed_step=step,
        )

    def run_count_people(
        self,
        *,
        step: CountPeopleStep,
        scene: GeneralPurposeServiceRobotScene,
        session: VerificationSession,
        allowed_identifiers: frozenset[str],
    ) -> StepOutcome:
        """
        :return: The session with :attr:`state.last_action_result` set to the matching
            person count.
        """
        matches = self.match_people_at_robot(
            descriptor=step.person_descriptor, scene=scene, state=session.state
        )
        return StepOutcome(
            session=replace(
                session,
                state=replace(session.state, last_action_result=str(len(matches))),
            ),
            executed_step=step,
        )

    def run_find_out(
        self,
        *,
        step: FindOutStep,
        scene: GeneralPurposeServiceRobotScene,
        session: VerificationSession,
        allowed_identifiers: frozenset[str],
    ) -> StepOutcome:
        """
        :return: The session with :attr:`state.last_action_result` set to the
            observed person feature.
        """
        person_or_failure = self.resolve_person_argument(
            argument=step.person_name,
            allowed_identifiers=allowed_identifiers,
            session=session,
        )
        if isinstance(person_or_failure, VerificationFailureKind):
            return StepOutcome(session=session, failure_kind=person_or_failure)
        if person_or_failure.location != session.state.robot_location:
            return StepOutcome(
                session=session, failure_kind=VerificationFailureKind.WRONG_LOCATION
            )
        value = person_or_failure.describe_feature(feature=step.feature)
        if value is None:
            return StepOutcome(
                session=session, failure_kind=VerificationFailureKind.PERSON_NOT_FOUND
            )
        return StepOutcome(
            session=replace(
                session,
                state=replace(session.state, last_action_result=value),
                person_beside_robot=person_or_failure.name,
            ),
            executed_step=replace(step, person_name=person_or_failure.name),
        )

    def run_say(
        self,
        *,
        step: SayStep,
        scene: GeneralPurposeServiceRobotScene,
        session: VerificationSession,
        allowed_identifiers: frozenset[str],
    ) -> StepOutcome:
        """
        :return: The session after speaking, consuming ``<result>`` if spoken.
        """
        if not step.text.strip():
            return StepOutcome(
                session=session, failure_kind=VerificationFailureKind.EMPTY_SPEECH
            )
        if step.text != SayToken.RESULT:
            return StepOutcome(session=session, executed_step=step)
        if session.state.last_action_result is None:
            return StepOutcome(
                session=session, failure_kind=VerificationFailureKind.MISSING_RESULT
            )
        return StepOutcome(
            session=replace(
                session, state=replace(session.state, last_action_result=None)
            ),
            executed_step=step,
        )

    def run_escort(
        self,
        *,
        step: FollowStep | GuideStep,
        scene: GeneralPurposeServiceRobotScene,
        session: VerificationSession,
        allowed_identifiers: frozenset[str],
    ) -> StepOutcome:
        """
        :return: The session after following or guiding a person, moving both to
            ``destination`` when provided.
        """
        state = session.state
        person_or_failure = self.resolve_person_argument(
            argument=step.person_name,
            allowed_identifiers=allowed_identifiers,
            session=session,
        )
        if isinstance(person_or_failure, VerificationFailureKind):
            return StepOutcome(session=session, failure_kind=person_or_failure)
        if person_or_failure.location != state.robot_location:
            return StepOutcome(
                session=session, failure_kind=VerificationFailureKind.WRONG_LOCATION
            )
        if step.destination is None:
            return StepOutcome(
                session=replace(session, person_beside_robot=person_or_failure.name),
                executed_step=replace(step, person_name=person_or_failure.name),
            )
        if step.destination not in scene.location_identifiers:
            return StepOutcome(
                session=session, failure_kind=VerificationFailureKind.UNKNOWN_ENTITY
            )
        updated_people = tuple(
            replace(person, location=step.destination)
            if person.name == person_or_failure.name
            else person
            for person in state.people
        )
        return StepOutcome(
            session=replace(
                session,
                state=replace(
                    state, robot_location=step.destination, people=updated_people
                ),
                person_beside_robot=person_or_failure.name,
            ),
            executed_step=replace(step, person_name=person_or_failure.name),
        )
