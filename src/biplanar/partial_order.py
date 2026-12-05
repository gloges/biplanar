"""Partial order relation on partially labeled graphs."""

from __future__ import annotations
from collections.abc import Collection
import networkx as nx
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
        Nodes to which to restrict the face boundaries.
        May contain elements which are not nodes in the embedding.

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


def _reduced_face_bracelet_config[T](
    emb: PlanarEmbedding[T],
    nodes_to_keep: Collection[T]
) -> dict[Bracelet[T], int]:
    """Return the reduced face configuration of an embedding.

    The face boundary walks in the embeddings are restricted to `nodes_to_keep` using
    :func:`restricted_face_bracelets`. Bracelets of size one or two are removed if they appear
    as a contiguous sub-bracelet of another bracelet.

    Parameters
    ----------
    emb: PlanarEmbedding[T]
        A planar embedding.
    nodes_to_keep: Collection[T]
        Nodes to which to restrict the face boundaries.
        May contain elements which are not nodes in the embedding.

    Returns
    -------
    dict[Bracelet[T], int]
        The reduced configuration, mapping each included bracelet to its multiplicity.

    Examples
    --------
    The planar embedding of `K_4` has four 3-node faces:

    >>> _, emb = nx.check_planarity(nx.complete_graph(4))
    >>> print(list(emb.faces()))
    [[0, 1, 3], [0, 3, 2], [0, 2, 1], [1, 2, 3]]

    Restricting to nodes `{0, 1, 2}`, the four faces give bracelets `Br(0, 1, 2)`, `Br(0, 1)`,
    `Br(0, 2)` and `Br(1, 2)`. Only the first is returned because the latter three have ≤2 nodes
    and each appear as a contiguous sub-bracelet within it:

    >>> _reduced_face_bracelet_config(emb, {0, 1, 2})
    {Br(0, 2, 1): 1}

    Restricting to nodes `{0, 1}`, the four faces give bracelets `Br(0, 1), `Br(0, 1)`, `Br(0)` and
    `Br(1)`. Only one of the first two is returned because the other three have ≤2 nodes
    and each appear as a contiguous sub-bracelet within it:

    >>> _reduced_face_bracelet_config(emb, {0, 1})
    {Br(0, 1): 1}

    Restricting to the node `{0}`, the four faces give bracelets `Br(0)`, `Br(0)`, `Br(0)` and
    `Br()`. Only one of the non-trivial bracelets is returned because the other three are
    either trivial or have ≤2 nodes and appear as a contiguous sub-bracelet within it:

    >>> _reduced_face_bracelet_config(emb, {0})
    {Br(0): 1}
    """
    # Collect separately the 1- and 2-node faces (for which at most one of each will be need)
    # On this initial scan through, 'faces' holds the (3+)-node faces and their multiplicity
    faces_1 = set[Bracelet[T]]()
    faces_2 = set[Bracelet[T]]()
    faces = dict[Bracelet[T], int]()
    for face in restricted_face_bracelets(emb, nodes_to_keep):
        if len(face) == 1:
            faces_1.add(face)
        elif len(face) == 2:
            faces_2.add(face)
        elif len(face) >= 3:
            faces[face] = faces.get(face, 0) + 1

    # Add in 1- and 2-node faces if they are relevant (i.e. not a contiuous sub-bracelet of another)
    faces.update({
        face2: 1
        for face2 in faces_2
        if not any(face.contains_contiguous(face2) for face in faces)
    })
    faces.update({
        face1: 1
        for face1 in faces_1
        if not any(face.contains_contiguous(face1) for face in faces)
    })
    return faces


def maximal_pl_duals[T](g: nx.Graph[T], name: str = "label") -> list[nx.Graph[T | int]]:
    """Return all maximal *pl*-dual graphs.

    The graphs are constructed in two steps:

    1) **Build distinct bracelet configurations.** For each planar embedding of `g`,
    convert its face boundary walks to bracelets restricted to the labeled nodes, then reduce
    the configuration by omitting 1- and 2-node bracelets that are contiguous sub-bracelets
    of longer ones. Keep only distinct configurations across embeddings.
    2) **Construct a graph from each configuration.** Retain the labeled nodes and their labels.
    For each bracelet, add a cycle of new unlabeled nodes, one per bracelet entry.
    Add edges between consecutive labeled nodes in each bracelet and connect each new unlabeled node
    to its corresponding labeled node.

    Parameters
    ----------
    g : nx.Graph[T]
        A partially-labeled graph.
    name : str, optional (default="label")
        Attribute name used to distinguish between labeled and unlabeled nodes.

    Returns
    -------
    list[nx.Graph[T | int]]
        The maximal *pl*-dual graphs of `g` with respect to the `name` attribute.
        if `g` is nonplanar, returns an empty list since it has no *pl*-dual graphs.
    """
    labeled_nodes = nx.get_node_attributes(g, name)
    unique_face_combos = {
        # https://github.com/microsoft/pyright/issues/11742
        frozendict(_reduced_face_bracelet_config(emb, labeled_nodes))  # type: ignore
        for emb in all_planar_embeddings(g)
    }

    def graph_from_faces(face_combo: frozendict[Bracelet[T], int]) -> nx.Graph[T | int]:
        start = 0
        graph = nx.Graph()
        graph.add_nodes_from(labeled_nodes)
        nx.set_node_attributes(graph, labeled_nodes, name)
        for face, k in face_combo.items():
            for _ in range(k):
                unlabeled_nodes = _get_next_available_ints(labeled_nodes, len(face), start)
                start = max(unlabeled_nodes) + 1
                for i, (n, u) in enumerate(zip(face, unlabeled_nodes)):
                    graph.add_edge(n, u)
                    graph.add_edge(n, face[i-1])
                    graph.add_edge(u, unlabeled_nodes[i-1])
        return graph

    return [graph_from_faces(face_combo) for face_combo in unique_face_combos]
