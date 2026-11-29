"""
Tests of finding people.
"""

from __future__ import annotations

# %% imports
from dataclasses import dataclass


from coraplex.datastructures.enums import PerceptionSource
from coraplex.perception import (
    Detection,
    HumanPerceptionTask,
    PerceptionInterface,
    PerceptionQuery,
)
from coraplex.robot_plans.actions.core.misc import DetectHumansAction
from cramph.data_types import ObservationStateValue
from krrood_spatial_math.spatial_types import HomogeneousTransformationMatrix, Pose
from semantic_digital_twin.semantic_annotations.semantic_annotations import Human
from semantic_digital_twin.specifications.kinematic_structure_entities import (
    BodySpecification,
)
from semantic_digital_twin.world import World
from .conftest import nodes_of_type
from .test_perception import build_perception_task
from ..plan_running import robot_executor, statechart_of


# %% helpers


@dataclass(kw_only=True)
class PerceptionSeeingPeople(PerceptionInterface):
    """
    Source that reports a person at each of :attr:`positions`.
    """

    positions: list[tuple[float, float]]
    """
    Where the people stand on the floor of the world.
    """

    def look_for(self, query: PerceptionQuery) -> list[Detection]:
        return [
            Detection(
                semantic_annotation=Human,
                pose=Pose.from_xyz_rpy(x, y, 1.0, reference_frame=query.world.root),
            )
            for x, y in self.positions
        ]


def stand_human(world: World, x: float, y: float) -> Human:
    """
    :return: A human the world holds, standing at ``x``, ``y``.
    """
    return Human.get_annotation_specification(
        "known", BodySpecification("known")
    ).spawn(world, parent_T_self=HomogeneousTransformationMatrix.from_xyz_rpy(x=x, y=y))


def human_positions(world: World) -> list[list[float]]:
    """
    :return: Where every human of the world stands on the floor.
    """
    return sorted(
        human.root.global_transform.position.to_np()[:2].round(3).tolist()
        for human in world.get_semantic_annotations_by_type(Human)
    )


def perceiving_task(
    world: World, robot, region, rclpy_node, positions: list[tuple[float, float]]
) -> HumanPerceptionTask:
    """
    :return: A built human perception task whose source sees people at ``positions``.
    """
    task = HumanPerceptionTask(
        region=region, robot=robot, answered_by=PerceptionSource.WORLD_MODEL
    )
    build_perception_task(task, world, rclpy_node)
    task.perception_source = PerceptionSeeingPeople(positions=positions)
    return task


# %% perceiving people


def test_a_person_the_world_does_not_hold_is_added(
    pr2_apartment_context, whole_scene_region, rclpy_node
) -> None:
    """
    Someone seen where the world holds no human is added as a new human.
    """
    world, robot, _ = pr2_apartment_context
    task = perceiving_task(world, robot, whole_scene_region, rclpy_node, [(1.0, 2.0)])

    task.on_start()

    assert task.on_tick() == ObservationStateValue.TRUE
    assert human_positions(world) == [[1.0, 2.0]]


def test_a_person_standing_at_a_held_human_is_that_human(
    pr2_apartment_context, whole_scene_region, rclpy_node
) -> None:
    """
    Someone seen right next to a human of the world is that human, not a second one.
    """
    world, robot, _ = pr2_apartment_context
    stand_human(world, 1.0, 2.0)
    task = perceiving_task(world, robot, whole_scene_region, rclpy_node, [(1.1, 2.0)])

    task.on_start()
    task.on_tick()

    assert human_positions(world) == [[1.0, 2.0]]


def test_seeing_no_one_fails(
    pr2_apartment_context, whole_scene_region, rclpy_node
) -> None:
    """
    Seeing no one fails the node, so the search can look somewhere else.
    """
    world, robot, _ = pr2_apartment_context
    task = perceiving_task(world, robot, whole_scene_region, rclpy_node, [])

    task.on_start()

    assert task.on_tick() == ObservationStateValue.FALSE


def test_the_real_robot_asks_robokudo_for_people(
    pr2_apartment_context, whole_scene_region
) -> None:
    """
    On the real robot the people are reported by RoboKudo.
    """
    _, _, extensions = pr2_apartment_context
    plan = DetectHumansAction(region=whole_scene_region)
    executor = robot_executor(extensions)

    executor.prepare(statechart_of(executor, plan))

    [task] = nodes_of_type(plan, HumanPerceptionTask)
    assert task.answered_by is PerceptionSource.ROBOKUDO
