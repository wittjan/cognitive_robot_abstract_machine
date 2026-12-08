"""
Tracy's two arms hand an avocado over by laying it on their table in MuJoCo.

Run it with a MuJoCo viewer, from inside this folder::

    python demo.py
"""

from __future__ import annotations

import sys
from pathlib import Path

# The demos share the modules of the folder above.
sys.path.append(str(Path(__file__).resolve().parents[1]))

from dataclasses import dataclass

from coraplex.plans.context_extensions import RobotAccess
from coraplex.robot_plans.actions.core.pick_up import PickUpAction
from coraplex.robot_plans.actions.core.placing import PlaceAction
from coraplex.robot_plans.actions.core.robot_body import ParkArmsAction
from cramph.composites import Sequence
from cramph.context import StatechartContext
from cramph.statechart import Statechart
from scene import AvocadoDemonstration
from semantic_digital_twin.semantic_annotations.semantic_annotations import Avocado

# %% the demonstration


@dataclass(kw_only=True)
class AvocadoHandoverDemonstration(AvocadoDemonstration):
    """
    The left arm lays the avocado down between the arms, and the right arm takes it from
    there to its own side.
    """

    ros_node_name: str = "avocado_handover_demo"
    """
    The name of the demonstration's ROS node.
    """

    def build_statechart(self, *, context: StatechartContext) -> Statechart:
        """
        Hand the avocado, as it came to rest on the table, from the left arm to the
        right one.
        """
        tracy = context.require_extension(extension_type=RobotAccess).robot
        [avocado] = context.world.get_semantic_annotations_by_type(
            semantic_annotation_type=Avocado
        )
        grasp = self.grasp_from_above(
            avocado=avocado,
            distance_from_base=float(avocado.root.inertial.center_of_mass.z),
        )
        actions = []
        for arm, target_y in (
            (tracy.left_arm, 0.0),
            (tracy.right_arm, -self.side_distance),
        ):
            actions += [
                PickUpAction(grasp_candidate=grasp, arm=arm),
                PlaceAction(
                    arm=arm,
                    graspable=avocado,
                    goal_pose=self.resting_pose_at(avocado=avocado, y=target_y),
                ),
                ParkArmsAction(arms=[arm]),
            ]
        statechart = Statechart(context=context)
        statechart.add_node(node=Sequence(nodes=actions))
        return statechart


if __name__ == "__main__":
    AvocadoHandoverDemonstration().run()
