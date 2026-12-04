"""Partial order relation on partially labeled graphs."""

from __future__ import annotations
from collections.abc import Collection
from networkx.algorithms.planarity import PlanarEmbedding
from .bracelet import Bracelet


def restricted_face_bracelets[T](
    emb: PlanarEmbedding[T],
    nodes_to_keep: Collection[T]
) -> list[Bracelet[T]]:
    """Return the list of restricted faces in an embedding.

    Each face's boundary walk in the planar embedding `emb` is turned into a :class:`Bracelet`
    for which cyclic rotations and reflections are treated as equivalent. Occurrences of nodes
    not in `nodes_to_keep` are removed from the boundary walk; then each maximal cyclic run
    of identical consecutive nodes is collapsed to one occurrence using :meth:`Bracelet.collapsed`.
    Returns one bracelet for each face containing at least one retained node;
    duplicate bracelets are retained.

    Parameters
    ----------
    emb: PlanarEmbedding[T]
        A planar embedding.
    nodes_to_keep: Collection[T]
        A collection of nodes to which to restrict the faces. May contain elements which are not
        nodes in the embedding.

    Returns
    -------
    list[Bracelet[T]]
        One :class:`Bracelet` per face boundary walk
        containing at least one node in `nodes_to_keep`.

    Examples
    --------
    >>> _, emb = nx.check_planarity(nx.complete_graph(4))
    >>> restricted_face_bracelets(emb, {0, 1, 2, 'a', 'b'})
    [Br(0, 1), Br(0, 2), Br(0, 2, 1), Br(1, 2)]
    >>> restricted_face_bracelets(emb, {0, 1})
    [Br(0, 1), Br(0), Br(0, 1), Br(1)]
    >>> restricted_face_bracelets(emb, {0})
    [Br(0), Br(0), Br(0)]
    """
    emb.check_structure()
    return [
        Bracelet[T].from_iterable(face).restrict_beads(nodes_to_keep).collapsed()
        for face in emb.faces()  # type: ignore (TODO: PlanarEmbedding.faces is unknown?)
        if any(n in nodes_to_keep for n in face)
    ]
