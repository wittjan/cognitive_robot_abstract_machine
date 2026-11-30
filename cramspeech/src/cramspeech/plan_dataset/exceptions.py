"""
Errors of generating the dataset: maps that do not fit the scene.
"""

from __future__ import annotations

from dataclasses import dataclass

from krrood.exceptions import DataclassException


# %% ProcTHOR houses
@dataclass(kw_only=True)
class UnknownProcthorType(DataclassException):
    """
    Raised when a ProcTHOR house holds an object or room of a type that is neither
    mapped to an annotation nor listed as non-interactive.
    """

    type_name: str
    """
    The ProcTHOR type that has no mapping.
    """

    entity_identifier: str
    """
    The identifier of the object or room of that type.
    """

    def error_message(self) -> str:
        return (
            f"{self.entity_identifier} has the ProcTHOR type {self.type_name}, which "
            f"has no mapping."
        )

    def suggest_correction(self) -> str:
        return (
            f"Map {self.type_name} to an annotation class, or list it as a "
            f"non-interactive type if the robot never acts on it."
        )


# %% scene
@dataclass(kw_only=True)
class UnknownRoomKind(DataclassException):
    """
    Raised when a room of a world is none of the kinds a scene knows.
    """

    room_name: str
    """
    The name the room is annotated with.
    """

    def error_message(self) -> str:
        return f"The room {self.room_name} is of no known room kind."

    def suggest_correction(self) -> str:
        return "Add a member for this kind of room to RoomKind."


@dataclass(kw_only=True)
class UnresolvableRoomMembership(DataclassException):
    """
    Raised when the position of furniture lies inside no floor or inside several floors,
    so no single room holds it.
    """

    entity_name: str
    """
    The name of the body that stands in no single room.
    """

    matching_room_identifiers: tuple[str, ...]
    """
    The identifiers of the rooms whose floor holds the body, none or several.
    """

    def error_message(self) -> str:
        return (
            f"{self.entity_name} stands in {len(self.matching_room_identifiers)} "
            f"rooms: {', '.join(self.matching_room_identifiers)}."
        )

    def suggest_correction(self) -> str:
        return (
            "Check that the floors of the map cover its furniture without overlapping."
        )
