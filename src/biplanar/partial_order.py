"""Partial order relation on partially labeled graphs."""

from __future__ import annotations
from collections.abc import Collection, Iterable
from itertools import combinations
import networkx as nx
from networkx.algorithms.planarity import PlanarEmbedding
from tqdm import tqdm
from .bracelet import Bracelet
from .compose_union import compose_union, _get_next_available_ints
from .planar_embeddings import all_planar_embeddings


def restricted_face_bracelets[T](
    emb: PlanarEmbedding[T],
    nodes_to_keep: Collection[T]
) -> list[Bracelet[T]]:
    """Return the face-boundary bracelets restricted to the specified nodes.

    Each face's boundary in the planar embedding `emb` is turned into a :class:`Bracelet`
    for which cyclic rotations and reflections are treated as equivalent. Occurrences of nodes
    not in `nodes_to_keep` are removed from the boundary; then each maximal cyclic run
    of identical consecutive nodes is collapsed to one occurrence using :meth:`Bracelet.collapsed`.
    Returns one bracelet for each face containing at least one retained node;
    duplicate bracelets are retained.

    :meth:`PlanarEmbedding.faces()` constructs face-boundary walks by traversing edges,
    so isolated nodes do not appear in those walks.
    This function handles each isolated node separately, treating it as a degenerate one-node face.
    If the node is in `nodes_to_keep`, it contributes a length-1 bracelet.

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
        One :class:`Bracelet` per face boundary containing at least one node in `nodes_to_keep`.

    Examples
    --------
    >>> _, emb = nx.check_planarity(nx.complete_graph(4))
    >>> restricted_face_bracelets(emb, {0, 1, 2, 'a', 'b'})
    [Br(0, 1), Br(0, 2), Br(0, 2, 1), Br(1, 2)]
    >>> restricted_face_bracelets(emb, {0, 1})
    [Br(0, 1), Br(0), Br(0, 1), Br(1)]
    >>> restricted_face_bracelets(emb, {0})
    [Br(0), Br(0), Br(0)]

    Each disconnected node give rise to a single length-1 bracelet:

    >>> _, emb = nx.check_planarity(nx.empty_graph(3))
    >>> restricted_face_bracelets(emb, {0, 1, 2})
    [Br(0), Br(1), Br(2)]
    """
    emb.check_structure()
    face_bracelets = [
        Bracelet[T].from_iterable(face).restrict_beads(nodes_to_keep).collapsed()
        for face in emb.faces()  # type: ignore (TODO: PlanarEmbedding.faces is unknown?)
        if any(n in nodes_to_keep for n in face)
    ]
    face_bracelets.extend([Bracelet(n) for n in emb if n in nodes_to_keep and emb.degree[n] == 0])
    return face_bracelets


def _reduced_face_bracelet_config[T](
    emb: PlanarEmbedding[T],
    nodes_to_keep: Collection[T]
) -> dict[Bracelet[T], int]:
    """Return the reduced face configuration of an embedding.

    The face boundaries in the embedding are restricted to `nodes_to_keep` using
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

    Restricting to nodes `{0, 1}`, the four faces give bracelets `Br(0, 1)`, `Br(0, 1)`, `Br(0)` and
    `Br(1)`. Only one of the first two is returned because the other three have ≤2 nodes
    and each appear as a contiguous sub-bracelet within it:

    >>> _reduced_face_bracelet_config(emb, {0, 1})
    {Br(0, 1): 1}

    Restricting to the node `{0}`, the four faces give bracelets `Br(0)`, `Br(0)`, `Br(0)` and
    `Br()`. Only one of the non-trivial bracelets is returned because the other three are
    either trivial or have ≤2 nodes and appear as a contiguous sub-bracelet within it:

    >>> _reduced_face_bracelet_config(emb, {0})
    {Br(0): 1}

    >>> _, emb = nx.check_planarity(nx.empty_graph(3))
    >>> _reduced_face_bracelet_config(emb, {0, 1, 2})
    {Br(2): 1, Br(0): 1, Br(1): 1}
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


def compute_maximal_pl_duals[T](g: nx.Graph[T], name: str = "group") -> None:
    """Compute and save all maximal *pl*-dual graphs.

    The graphs are constructed in two steps:

    1) **Build distinct bracelet configurations.** For each planar embedding of `g`,
    convert its face boundaries to bracelets restricted to the labeled nodes, then reduce
    the configuration by omitting 1- and 2-node bracelets that are contiguous sub-bracelets
    of longer ones. Keep only distinct configurations across embeddings.
    2) **Construct a graph from each configuration.** Retain the labeled nodes and their labels.
    For each bracelet, add a cycle of new unlabeled nodes, one per bracelet entry.
    Add edges between consecutive labeled nodes in each bracelet and connect each new unlabeled node
    to its corresponding labeled node.

    After calling this method, the list of *pl*-dual graphs with respect to `name`
    can be accessed by `g.graph["duals"][name]`.

    Note that if `g` is nonplanar then it has no *pl*-duals.

    Parameters
    ----------
    g : nx.Graph[T]
        A partially labeled graph.
    name : str, optional (default="group")
        Attribute name used to distinguish between labeled and unlabeled nodes.

    Examples
    --------
    A path graph with three labeled nodes `0, 1, 2` has a unique embedding with a single face
    boundary, `Br(0, 1, 2, 1)`. The maximal *pl*-dual graph constructed from this adds a 4-cycle
    of unlabeled nodes, connected to the labeled nodes `0`, `1`, `2` and `1`:

    >>> g = nx.path_graph(3)
    >>> nx.set_node_attributes(g, dict(enumerate("ABC")), "group")
    >>> compute_maximal_pl_duals(g)
    >>> for g_dual in g.graph["duals"]["group"]:
    ...     print(nx.get_node_attributes(g_dual, "group"))
    ...     print(sorted(g_dual.edges))
    {0: 'A', 1: 'B', 2: 'C'}
    [(0, 1), (0, 3), (1, 2), (1, 4), (1, 6), (2, 5), (3, 4), (3, 6), (4, 5), (6, 5)]

    The star graph with four labeled nodes `1, 2, 3, 4` all joined to an unlabeled node `0`
    has six unique embeddings, each with a single face boundary, corresponding to different ways
    to arrange the leaves. These give rise to three distinct bracelet configurations.
    The maximal *pl*-dual graphs constructed from these add a 4-cycle
    of unlabeled nodes, connected to the labeled nodes in the appropriate order:

    >>> g = nx.star_graph(4)
    >>> nx.set_node_attributes(g, dict(enumerate("ABCD", start=1)), "group")
    >>> compute_maximal_pl_duals(g)
    >>> for g_dual in g.graph["duals"]["group"]:
    ...     print(nx.get_node_attributes(g_dual, "group"))
    ...     print(sorted(g_dual.edges))
    {1: 'A', 2: 'B', 3: 'C', 4: 'D'}
    [(0, 5), (0, 7), (1, 0), (1, 2), (1, 3), (2, 4), (2, 7), (3, 4), (3, 5), (4, 6), (5, 6), (7, 6)]
    {1: 'A', 2: 'B', 3: 'C', 4: 'D'}
    [(0, 5), (0, 7), (1, 0), (1, 2), (1, 4), (2, 3), (2, 7), (3, 4), (3, 6), (4, 5), (5, 6), (7, 6)]
    {1: 'A', 2: 'B', 3: 'C', 4: 'D'}
    [(0, 5), (0, 7), (1, 0), (1, 3), (1, 4), (2, 3), (2, 4), (2, 6), (3, 5), (4, 7), (5, 6), (7, 6)]

    The triangle graph with labeled nodes `0, 1, 2` has two face boundaries, both yielding
    the bracelet `Br(0, 1, 2)`. Since this bracelet occurs twice in the configuration, the maximal
    *pl*-dual graph has two 3-cycles of unlabeled nodes, each joined to the labeled triangle
    by corresponding edges:

    >>> g = nx.cycle_graph(3)
    >>> nx.set_node_attributes(g, dict(enumerate("ABC")), "group")
    >>> compute_maximal_pl_duals(g)
    >>> for g_dual in g.graph["duals"]["group"]:
    ...     print(nx.get_node_attributes(g_dual, "group"))
    ...     print(g_dual)
    {0: 'A', 1: 'B', 2: 'C'}
    Graph with 9 nodes and 15 edges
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
                    if n != face[i-1]:
                        graph.add_edge(n, face[i-1])
                    if u != unlabeled_nodes[i-1]:
                        graph.add_edge(u, unlabeled_nodes[i-1])
        return graph

    g.graph.setdefault("duals", {})[name] = [
        graph_from_faces(face_combo) for face_combo in unique_face_combos
    ]


def compute_maximal_labeled_edge_combos[T](g: nx.Graph[T], name: str = "group") -> None:
    """Compute and save all maximal combinations of edges between labeled nodes.

    A labeled edge combo is a set of edges between labeled nodes which can be added to `g` while
    retaining planarity. A combo is maximal if it is not a subset of any other labeled edge combo.

    After calling this method, the list of maximal labeled edge combos with respect to `name`
    can be accessed by `g.graph["addable-edges"][name]`.

    Parameters
    ----------
    g : nx.Graph[T]
        A partially labeled graph.
    name : str, optional (default="group")
        Attribute name used to distinguish between labeled and unlabeled nodes.

    Examples
    --------
    >>> g = nx.empty_graph(3)
    >>> nx.set_node_attributes(g, dict(enumerate("AABB")), "group")
    >>> compute_maximal_labeled_edge_combos(g)
    >>> g.graph["addable-edges"]["group"]
    {frozenset({frozenset({0, 1}), frozenset({0, 2}), frozenset({1, 2})})}

    In the following example the `0—1` and `0—2` edges are both possible but not simultaneously:

    >>> g = nx.complete_graph(5)
    >>> g.remove_edges_from([(0, 1), (0, 2)])
    >>> nx.set_node_attributes(g, dict(enumerate("AAA")), "group")
    >>> compute_maximal_labeled_edge_combos(g)
    >>> for combo in g.graph["addable-edges"]["group"]:
    ...     print(combo)
    frozenset({frozenset({0, 1}), frozenset({1, 2})})
    frozenset({frozenset({0, 2}), frozenset({1, 2})})
    """
    # Collect pairs of labeled nodes and extract those which are edges in the graph
    # (these will be in every maximal edge combo)
    edges = list(combinations(nx.get_node_attributes(g, name).keys(), r=2))
    edge_set_0 = []
    for i, (u, v) in reversed(list(enumerate(edges))):
        if g.has_edge(u, v):
            edge_set_0.append(frozenset({u, v}))
            edges.pop(i)

    g.graph.setdefault("addable-edges", {})[name] = set[frozenset[frozenset[T]]]()

    # Grow combos of compatible edges (store increasing sequences of indices into 'edges')
    # Check *all* edges to see if the combo is maximal, but only save to the set
    # of larger index combos if the sequence remains increasing (to avoid duplicates)
    index_combos = [()]
    while index_combos:
        index_combos_larger = []
        for index_combo in index_combos:
            is_maximal = True
            for i in range(len(edges)):
                if i in index_combo:
                    continue
                index_combo_new = (*index_combo, i)
                g_aug = g.copy()
                for j in index_combo_new:
                    g_aug.add_edge(*edges[j])
                if nx.is_planar(g_aug):
                    is_maximal = False
                    if not index_combo or i > max(index_combo):
                        index_combos_larger.append(index_combo_new)
            if is_maximal:
                g.graph["addable-edges"][name].add(
                    frozenset({*edge_set_0, *[frozenset(edges[i]) for i in index_combo]})
                )
        index_combos = index_combos_larger


def are_pl_dual(g: nx.Graph, h: nx.Graph, name: str = "group") -> bool:
    """Return whether the graphs' *composition-union* is planar.

    Parameters
    ----------
    g, h : nx.Graph
        Two partially labeled graphs.
    name : str, optional (default="group")
        Attribute name used to distinguish between labeled and unlabeled nodes.

    Returns
    -------
    bool
        `True` if the :func:`compose_union` of `g` and `h` with respect to `name` is planar;
        otherwise, `False`.
    """
    return nx.is_planar(compose_union(g, h, name))


def pl_poset_le(g: nx.Graph, h: nx.Graph, name: str = "group") -> bool:
    """Return whether `g ≾ h`.

    Here, `g ≾ h` means (i) if two labeled nodes are in the same connected component of `g`
    then they are in the same connected component of `h` and (ii) every partially labeled graph
    that is *pl*-dual to `h` is also *pl*-dual to `g`.
    It suffices to only check the *maximal* *pl*-duals of `h`.

    Parameters
    ----------
    g, h : nx.Graph
        Two partially labeled graphs.
    name : str, optional (default="group")
        Attribute name used to distinguish between labeled and unlabeled nodes.

    Returns
    -------
    bool
        `True` if the composition-union of `g` with every maximal *pl*-dual of `h` is planar;
        otherwise `False`.

    Examples
    --------
    >>> g = nx.cycle_graph([1, 2, 3])
    >>> h = nx.star_graph(3)
    >>> nx.set_node_attributes(g, dict(enumerate("ABC", start=1)), "group")
    >>> nx.set_node_attributes(h, dict(enumerate("ABC", start=1)), "group")
    >>> pl_poset_le(g, h), pl_poset_le(h, g)
    (True, False)
    >>> g = nx.cycle_graph([1, 2, 3, 4])
    >>> h = nx.star_graph(4)
    >>> nx.set_node_attributes(g, dict(enumerate("ABCD", start=1)), "group")
    >>> nx.set_node_attributes(h, dict(enumerate("ABCD", start=1)), "group")
    >>> pl_poset_le(g, h), pl_poset_le(h, g)
    (False, False)
    """
    if nx.get_node_attributes(g, name) != nx.get_node_attributes(h, name):
        raise ValueError(
            "labeled nodes are not the same: "
            f"{nx.get_node_attributes(g, name)} vs. {nx.get_node_attributes(h, name)}"
        )
    labeled = set(nx.get_node_attributes(g, name).keys())

    g_ccs = list(nx.connected_components(g))
    h_ccs = list(nx.connected_components(h))
    for g_cc in g_ccs:
        if not any(g_cc & labeled <= h_cc & labeled for h_cc in h_ccs):
            return False

    if "duals" not in h.graph or name not in h.graph["duals"]:
        compute_maximal_pl_duals(h, name)

    if "addable-edges" not in g.graph or name not in g.graph["addable-edges"]:
        compute_maximal_labeled_edge_combos(g, name)
    if "addable-edges" not in h.graph or name not in h.graph["addable-edges"]:
        compute_maximal_labeled_edge_combos(h, name)

    for addable_edges_h in h.graph["addable-edges"][name]:
        if not any(
            addable_edges_h <= addable_edges_g
            for addable_edges_g in g.graph["addable-edges"][name]
        ):
            return False

    return all(are_pl_dual(g, h_dual, name) for h_dual in h.graph["duals"][name])


def pl_poset_eq(g: nx.Graph, h: nx.Graph, name: str = "group") -> bool:
    """Return whether `g ≈ h`.

    Parameters
    ----------
    g, h : nx.Graph
        Two partially labeled graphs.
    name : str, optional (default="group")
        Attribute name used to distinguish between labeled and unlabeled nodes.

    Returns
    -------
    bool
        `True` if both `g ≾ h` and `h ≾ g`; otherwise `False`.
    """

    if "addable-edges" not in g.graph or name not in g.graph["addable-edges"]:
        compute_maximal_labeled_edge_combos(g, name)
    if "addable-edges" not in h.graph or name not in h.graph["addable-edges"]:
        compute_maximal_labeled_edge_combos(h, name)
    if g.graph["addable-edges"][name] != h.graph["addable-edges"][name]:
        return False

    return pl_poset_le(g, h, name) and pl_poset_le(h, g, name)  # pylint: disable=W1114


# pylint: disable=R0912:too-many-branches
def prune(g: nx.Graph, name: str = "group") -> None:
    """Prune `g` in-place while preserving its set of maximal *pl*-dual graphs.

    Removes planar connected components consisting entirely of unlabeled nodes,
    removes degree-1 unlabeled nodes, smooths degree-2 unlabeled nodes
    (replacing each such node with a direct edge between its two neighbors),
    and removes edges between neighbors of degree-3 unlabeled nodes.

    After calling this function on `g` the unlabeled nodes of `g` necessarily all have degree ≥3.

    Parameters
    ----------
    g : nx.Graph[T]
        A partially labeled graph.
    name : str, optional (default="group")
        Attribute name used to distinguish between labeled and unlabeled nodes.

    See Also
    --------
    :func:`maximal_pl_duals`

    Examples
    --------
    Unlabeled degree-2 nodes are smoothed and unlabeled degree-1 nodes are removed:

    >>> g = nx.cycle_graph(9)
    >>> g.add_edges_from([(1, 9), (2, 10), (10, 11), (11, 12)])
    >>> nx.set_node_attributes(g, {0: 'A', 1: 'B', 3: 'C', 7: 'D'}, "group")
    >>> prune(g)
    >>> print(g.nodes(data=True))
    [(0, {'group': 'A'}), (1, {'group': 'B'}), (3, {'group': 'C'}), (7, {'group': 'D'})]
    >>> print(g.edges)
    [(0, 1), (0, 7), (1, 3), (3, 7)]

    Only unlabeled connected components which are *planar* are removed:

    >>> g = nx.disjoint_union(nx.complete_graph(5), nx.complete_graph(4))
    >>> prune(g)
    >>> print(g)
    Graph with 5 nodes and 10 edges

    In the following example both the unlabeled `K4` attached to the labeled cut node `0`
    and the unlabeled `C4` attached to the unlabeled cut node `1` can be removed, and then
    the unlabeled node `1` smoothed:

    >>> g = nx.disjoint_union_all([nx.path_graph(3), nx.complete_graph(4), nx.cycle_graph(4)])
    >>> g.add_edges_from([(0, 3), (0, 4), (0, 5), (1, 7), (1, 8), (1, 9), (1, 10)])
    >>> nx.set_node_attributes(g, {0: 'A', 2: 'B'}, "group")
    >>> prune(g)
    >>> print(g.nodes, g.edges)
    [0, 2] [(0, 2)]

    >>> g = nx.complete_graph(4)
    >>> nx.set_node_attributes(g, {1: 'A', 2: 'A', 3: 'B'}, "group")
    >>> prune(g)
    >>> print(g.edges)
    [(0, 1), (0, 2), (0, 3)]
    """
    # Remove connected components which are entirely unlabeled and planar
    for cc in list(nx.connected_components(g)):
        if not any(name in g.nodes[n] for n in cc) and nx.is_planar(nx.subgraph(g, cc)):
            g.remove_nodes_from(cc)

    # Removing a cut node n from the graph, it splits into two or more connected components.
    # For each of these connected components if it contains only unlabeled nodes
    # and together with the cut node is planar then its nodes may be removed
    for n in list(g.nodes):
        if n not in g.nodes:
            continue
        g_less = g.copy()
        g_less.remove_node(n)
        for cc in nx.connected_components(g_less):
            if all(name not in g.nodes[n] for n in cc) and nx.is_planar(nx.subgraph(g, cc | {n})):
                g.remove_nodes_from(cc)

    # (Iteratively) remove degree-1, smooth degree-2 unlabeled nodes,
    # and remove edges between neighbors of degree-3 unlabeled nodes
    changed = True
    while changed:
        changed = False
        for n in list(g.nodes):
            if name in g.nodes[n]:
                continue
            if g.degree[n] == 1:
                g.remove_node(n)
                changed = True
            elif g.degree[n] == 2:
                nbr1, nbr2 = g.neighbors(n)
                g.add_edge(nbr1, nbr2)
                g.remove_node(n)
                changed = True
            elif g.degree[n] == 3:
                for nbr1, nbr2 in combinations(g.neighbors(n), 2):
                    if g.has_edge(nbr1, nbr2):
                        g.remove_edge(nbr1, nbr2)
                        changed = True


def unique_elements[T](
    graphs: Iterable[nx.Graph[T]],
    name: str = "group",
    *,
    progress: bool = False
) -> list[nx.Graph[T]]:
    """Return representatives for distinct partially labeled graph equivalence classes.

    Graphs are compared using :func:`pl_poset_eq`. Among equivalent graphs, those with fewer nodes
    are favored and if there is a tie then those with fewer edges are favored.

    Parameters
    ----------
    graphs : Iterable[nx.Graph[T]]
        Partially labeled graphs to filter.
    name : str, optional (default="group")
        Attribute name used to distinguish between labeled and unlabeled nodes.
    progress : bool, optional (default=False)
        Whether to display a progress bar while processing `graphs`.

    Returns
    -------
    list[nx.Graph[T]]
        Representatives of the equivalence classes represented by `graphs`.
        No pair of returned graphs satisfies `pl_poset_eq(g, h, name)`.
        Every graph in `graphs` is equivalent to at least one returned graph.

    Notes
    -----
    “Unique” here means unique up to *pl*-poset equivalence, not graph isomorphism.
    Each graph in `graphs` must have the `addable-edges` precomputed under `name` using
    :func:`compute_maximal_labeled_edge_combos`.
    """
    unique_graphs_by_combos = {}
    if progress:
        graphs = tqdm(graphs, ascii=True)
    for g in graphs:
        key = frozenset(g.graph["addable-edges"][name])
        equiv = [pl_poset_eq(g, gi, name) for gi in unique_graphs_by_combos.setdefault(key, [])]
        if not any(equiv):
            # 'g' is distinct from all those processed so far
            unique_graphs_by_combos[key].append(g)
            continue
        # 'g' is equivalent to a graph that has already been processed
        # Replace it if 'g' has (fewer nodes) or (the same number of nodes and fewer edges)
        i = equiv.index(True)
        g_equiv = unique_graphs_by_combos[key][i]
        if (len(g), g.number_of_edges()) < (len(g_equiv), g_equiv.number_of_edges()):
            unique_graphs_by_combos[key][i] = g
    return [g for unique_graphs in unique_graphs_by_combos.values() for g in unique_graphs]
