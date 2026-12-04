"""Partial order relation on partially labeled graphs."""

from __future__ import annotations
from collections.abc import Collection
from networkx.algorithms.planarity import PlanarEmbedding
from .bracelet import Bracelet


def restricted_faces[T](emb: PlanarEmbedding[T], nodes_to_keep: Collection[T]) -> list[Bracelet[T]]:
    emb.check_structure()
    return [
        Bracelet[T].from_iterable(face).restrict_beads(nodes_to_keep).collapsed()
        for face in emb.faces()  # type: ignore (TODO: PlanarEmbedding.faces is unknown?)
        if any(n in nodes_to_keep for n in face)
    ]
