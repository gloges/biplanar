"""Generation of partially labeled graphs."""

from __future__ import annotations
from collections.abc import Collection, Iterable
from itertools import chain, combinations, product
from random import shuffle
from tqdm import tqdm
import networkx as nx
from networkx.algorithms.isomorphism import GraphMatcher
from .partial_order import (
    compute_maximal_labeled_edge_combos,
    compute_maximal_pl_duals,
    unique_elements
)


def powerset[T](iterable: Iterable[T], /) -> chain[tuple[T, ...]]:
    """Return all subsets.

    Examples
    --------
    >>> list(powerset([1, 2, 3]))
    [(), (1,), (2,), (3,), (1, 2), (1, 3), (2, 3), (1, 2, 3)]
    """
    s = list(iterable)
    return chain.from_iterable(combinations(s, r) for r in range(len(s) + 1))


def all_planar_graphs(n: int) -> list[nx.Graph[int]]:
    """Return all planar graphs on `n` nodes.

    The number of such graphs is OEIS sequence [A066537](https://oeis.org/A066537).

    Parameters
    ----------
    n : int
        Number of nodes.

    Returns
    -------
    list[nx.Graph[int]]
        Planar graphs with integer nodes `0` through `n-1`.

    Examples
    --------
    >>> [len(all_planar_graphs(n)) for n in range(6)]
    [1, 1, 2, 8, 64, 1023]
    """
    edges = list(combinations(range(n), r=2))
    g0 = nx.Graph(indices=[])
    g0.add_nodes_from(range(n))
    graphs_by_num_edges = [[g0]]

    for k in range(len(edges)):
        graphs_by_num_edges.append([])
        for g in graphs_by_num_edges[k]:
            i_start = max(g.graph['indices']) + 1 if g.graph['indices'] else 0
            for i, edge in enumerate(edges[i_start:], start=i_start):
                g_new = g.copy()
                g_new.add_edge(*edge)
                g_new.graph['indices'] = [*g.graph['indices'], i]
                if nx.is_planar(g_new):
                    graphs_by_num_edges[-1].append(g_new)

    return [g for graphs_k in graphs_by_num_edges for g in graphs_k]


def unlabeled_planar_graphs(n: int) -> list[nx.Graph[int]]:
    """Return all planar simple graphs on `n` nodes, up to isomorphism.

    The representatives of the isomorphism classes are selected from `networkx.graph_atlas_g()`,
    which contains graphs with up to seven nodes. Therefore this function only supports `n ≤ 7`.

    The number of such graphs is OEIS sequence [A005470](https://oeis.org/A005470).

    Parameters
    ----------
    n : int
        Number of nodes.

    Returns
    -------
    list[nx.Graph[int]]
        Planar graphs with integer nodes `0` through `n-1`.

    Raises
    ------
    ValueError
        If `n > 7`.

    Examples
    --------
    >>> [len(unlabeled_planar_graphs(n)) for n in range(8)]
    [1, 1, 2, 4, 11, 33, 142, 822]
    """
    if n > 7:
        raise ValueError("n > 7")
    return [
        g
        for g in nx.graph_atlas_g()
        if g.number_of_nodes() == n and nx.is_planar(g)
    ]


def unlabeled_planar_graphs_planar_complement(n: int) -> list[nx.Graph[int]]:
    """Return all planar simple graphs on `n` nodes with a planar complement, up to isomorphism.

    The representatives of the isomorphism classes are selected from `networkx.graph_atlas_g()`,
    which contains graphs with up to seven nodes. Therefore this function only supports `n ≤ 7`.

    The number of such graphs is OEIS sequence [A391132](https://oeis.org/A391132).

    Parameters
    ----------
    n : int
        Number of nodes.

    Returns
    -------
    list[nx.Graph[int]]
        Planar graphs with integer nodes `0` through `n-1` and planar complement.

    Raises
    ------
    ValueError
        If `n > 7`.

    Examples
    --------
    >>> [len(unlabeled_planar_graphs_planar_complement(n)) for n in range(8)]
    [1, 1, 2, 4, 11, 32, 128, 600]
    """
    if n > 7:
        raise ValueError("n > 7")
    return [
        g
        for g in nx.graph_atlas_g()
        if g.number_of_nodes() == n and nx.is_planar(g) and nx.is_planar(nx.complement(g))
    ]


def automorphism_orbits[T](g: nx.Graph[T]) -> set[frozenset[T]]:
    """Return the sets of nodes which are related by automorphisms of `g`.

    Parameters
    ----------
    g : nx.Graph[T]

    Returns
    -------
    set[frozenset[T]]
        The node orbits under the automorphism group of `g`.

    Examples
    --------
    >>> g = nx.disjoint_union(nx.complete_graph(4), nx.path_graph(5))
    >>> for orbit in automorphism_orbits(g):
    ...     print(sorted(orbit))
    [6]
    [0, 1, 2, 3]
    [4, 8]
    [5, 7]
    """
    orbit = {n: {n} for n in g}
    for isomorphism in GraphMatcher(g, g).isomorphisms_iter():
        for n, image in isomorphism.items():
            orbit[n].add(image)
    return {frozenset(orb) for orb in orbit.values()}


def _is_reduced(
    g: nx.Graph[int],
    node_orbits: Collection[Collection[int]],
    name: str = "group"
) -> bool:
    """Return whether the partially labeled graph `g` is reduced.

    A node is labeled when it has a `name` node attribute and unlabeled otherwise.

    `g` is *not* reduced if either of the following holds:

    - It fails a structural reduction condition:
        - An unlabeled node has degree at most 2.
        - Neighbors of an unlabeled degree-3 node are adjacent.
        - A connected component contains only unlabeled nodes.
        - Removing a node leaves an entirely unlabeled connected component.
    - The unlabeled nodes are not in canonical orbit order. Within each automorphism
    orbit of the subgraph induced by the unlabeled nodes, nodes are ordered by
    degree, then by the sorted neighbor sets excluding the paired orbit neighbor.

    The structural conditions imply that an equivalent graph with fewer unlabeled
    nodes or fewer edges exists. The orbit-canonicalization condition instead
    eliminates equivalent relabelings under automorphisms of the unlabeled subgraph.

    Parameters
    ----------
    g : nx.Graph[int]
        A partially labeled graph.
    node_orbits : Collection[Collection[int]]
        Pre-computed orbits of the unlabeled nodes under automorphism
        of the subgraph induced by the unlabeled nodes.
    name : str, optional (default="group")
        Attribute name used to distinguish between labeled and unlabeled nodes.

    Returns
    -------
    bool
        Returns `False` if any of the above conditions are met; otherwise, returns `True`.
    """
    if any(g.degree[n] <= 2 and name not in g.nodes[n] for n in g):
        return False

    for n in g:
        if g.degree[n] == 3 and name not in g.nodes[n]:
            if any(g.has_edge(u, v) for u, v in combinations(g.neighbors(n), 2)):
                return False

    g_ccs = list(nx.connected_components(g))

    for cc in g_ccs:
        if all(name not in g.nodes[n] for n in cc):
            return False

    for n in g:
        g_less = g.copy()
        g_less.remove_node(n)
        for cc in nx.connected_components(g_less):
            if all(name not in g.nodes[n] for n in cc):
                return False

    for orbit in node_orbits:
        orbit_sorted = sorted(orbit)
        for i, j in zip(orbit_sorted[:-1], orbit_sorted[1:]):
            if g.degree[i] > g.degree[j] or (
                g.degree[i] == g.degree[j]
                and sorted(set(g.neighbors(i)) - {j}) > sorted(set(g.neighbors(j)) - {i})
            ):
                return False

    return True


# pylint: disable=R0914:too-many-locals
def unique_partially_labeled_graphs(
    node_labels: Iterable[str],
    n_unlabeled_max: int,
    name: str = "group"
) -> list[nx.Graph[int]]:
    """Return one representative for each partially labeled graph equivalence class.

    The returned graphs contain labeled nodes `0` through `n_labeled - 1`, where
    `n_labeled = len(node_labels)`. Node `i` receives `node_labels[i]` as its `name` attribute.

    Generation includes only planar graphs with between zero and `n_unlabeled_max` unlabeled nodes.
    Representative graphs are chosen to have as few nodes and edges among equivalent graphs.

    Parameters
    ----------
    node_labels : Iterable[str]
        Labels for the nodes `0` through `n_labeled - 1`.
    n_unlabeled_max : int
        Maximum number of unlabeled nodes to include.
    name : str, optional (default="group")
        Node attribute used to store labels.

    Returns
    -------
    list[nx.Graph[int]]
        Planar partially labeled graphs representing distinct *pl*-poset equivalence classes.
        No pair of returned graphs satisfies `pl_poset_eq(g, h, name)`.
        Every generated graph is equivalent to exactly one returned graph.

    Notes
    -----
    "Unique" here means unique up to `pl_poset_eq`, not uniqueness up to graph isomorphism.

    Examples
    --------
    >>> [len(unique_partially_labeled_graphs("A", k)) for k in range(5)]
    [1, 1, 1, 1, 1]
    >>> [len(unique_partially_labeled_graphs("AA", k)) for k in range(5)]
    [2, 2, 2, 3, 3]
    >>> [len(unique_partially_labeled_graphs("AAA", k)) for k in range(4)]
    [8, 9, 17, 29]
    """
    node_labels = list(node_labels)
    n_labeled = len(node_labels)
    graphs_labeled = all_planar_graphs(n_labeled)
    for g in graphs_labeled:
        nx.set_node_attributes(g, dict(enumerate(node_labels)), name)

    graphs_unlabeled = [
        nx.relabel_nodes(g, {n: i for i, n in enumerate(g.nodes, start=n_labeled)})
        for n_unlabeled in range(n_unlabeled_max + 1)
        for g in unlabeled_planar_graphs(n_unlabeled)
    ]
    unlabeled_orbits = [automorphism_orbits(g) for g in graphs_unlabeled]

    graph_pairs = list(product(graphs_labeled, zip(graphs_unlabeled, unlabeled_orbits)))
    shuffle(graph_pairs)
    graph_pairs = tqdm(graph_pairs, ascii=True, desc="0 candidate graphs")
    graphs = []
    for g_labeled, (g_unlabeled, node_orbits) in graph_pairs:
        inter_edges = [
            (u, n_labeled + v)
            for u, v in product(range(n_labeled), range(len(g_unlabeled)))
        ]
        g0 = nx.union(g_labeled, g_unlabeled)
        g0.graph["indices"] = []
        g0_graphs = [g0]
        while g0_graphs:
            for g in g0_graphs:
                if _is_reduced(g, node_orbits, name):
                    graphs.append(g)
                    graph_pairs.set_description(f"{len(graphs)} candidate graphs")
            new_g0_graphs = []
            for g in g0_graphs:
                i_start = g.graph["indices"][-1] + 1 if g.graph["indices"] else 0
                for i, e in enumerate(inter_edges[i_start:], start=i_start):
                    g_new = g.copy()
                    g_new.add_edge(*e)
                    g_new.graph["indices"] = [*g.graph["indices"], i]
                    if nx.is_planar(g_new):
                        new_g0_graphs.append(g_new)
            g0_graphs = new_g0_graphs

    for g in tqdm(graphs, ascii=True, desc="precomputing maximal duals & edge combos"):
        compute_maximal_pl_duals(g)
        compute_maximal_labeled_edge_combos(g)

    return unique_elements(graphs, name, progress=True)
