"""Unions of partially labeled graphs."""

from __future__ import annotations
from collections.abc import Collection, Iterable
import networkx as nx


def _get_next_available_ints[T](unavailable: Collection[T], /, k: int, start: int = 0) -> list[int]:
    """Return the first `k` integers, starting from `start`, which are not in `unavailable`.

    Examples
    --------
    >>> _get_next_available_ints({1, 3, 4, 'a', 'b'}, 5)
    [0, 2, 5, 6, 7]
    """
    result = []
    n = start
    while len(result) < k:
        while n in unavailable:
            n += 1
        result.append(n)
        n += 1
    return result


def compose_union_all[T](graphs: Iterable[nx.Graph[T]], name: str = "label") -> nx.Graph[T | int]:
    """Return the *composition-union* of all graphs.

    A node is considered *labeled* if it has an attribute specified by `name` that is not `None`;
    otherwise, it is considered *unlabeled*. A labeled node in one graph may be absent
    or unlabeled in other graphs. When the same node ID is labeled in multiple graphs,
    its attribute values must agree.

    The *composition-union* is a hybrid operation which acts as composition on labeled nodes
    (*i.e.* merges labeled nodes with the same node ID) and as disjoint union on unlabeled nodes.
    Before composition, each graph is copied and its unlabeled nodes are relabeled
    with fresh integer IDs, unique across the graphs and distinct from the labeled nodes.

    None of the input graphs are modified.

    Parameters
    ----------
    graphs : Iterable
        A nonempty iterable of graphs to be combined.
    name : str, optional (default="label")
        Attribute name used to distinguish between labeled and unlabeled nodes.

    Returns
    -------
    nx.Graph[T | int]
        The *composition-union* of the graphs, as described above.

    Raises
    ------
    ValueError
        If the same node ID is labeled in multiple graphs with different attribute values,
        or if `graphs` is empty.

    See Also
    --------
    :func:`compose_union`

    Examples
    --------
    >>> graphs = [nx.cycle_graph(n) for n in range(3, 6)]
    >>> for g in graphs:
    ...     nx.set_node_attributes(g, {0: 'A', 1: 'B'}, "label")
    >>> g_union = compose_union_all(graphs)
    >>> print(g_union.nodes(data="label"))
    [(0, 'A'), (1, 'B'), (2, None), (3, None), (4, None), (5, None), (6, None), (7, None)]
    >>> sorted(g_union.edges)
    [(0, 1), (0, 2), (0, 4), (0, 7), (1, 2), (1, 3), (1, 5), (3, 4), (5, 6), (6, 7)]
    """
    graphs = list(graphs)
    if not graphs:
        raise ValueError("cannot apply compose_union_all to an empty iterable")

    # Scan through the graphs checking labeled nodes and collecting unlabeled nodes to be reindexed
    labeled = {}
    unlabeled = []
    for g in graphs:
        unlabeled.append([])
        for n, label in g.nodes(data=name):
            if label is None:
                # n is unlabeled
                unlabeled[-1].append(n)
            elif n not in labeled:
                # n is labeled and has not been seen before
                labeled[n] = label
            elif labeled[n] != label:
                raise ValueError(
                    f"the node {n!r} has different {name} attribute "
                    f"in at least two of the graphs: {labeled[n]} and {label}"
                )

    # Map the unlabeled nodes to unique integers (increment starting at 0, checking for collisions)
    # Create copies so that the input graphs are left unaltered
    graphs_reindexed = []
    index = 0
    for g, g_unlabeled_nodes in zip(graphs, unlabeled):
        mapping = {}
        for n in g_unlabeled_nodes:
            while index in labeled:
                index += 1
            mapping[n] = index
            index += 1
        graphs_reindexed.append(nx.relabel_nodes(g, mapping))
    return nx.compose_all(graphs_reindexed)


def compose_union[T](g: nx.Graph[T], h: nx.Graph[T], name: str = "label") -> nx.Graph[T | int]:
    """Return the *composition-union* of two graphs.

    See :func:`compose_union_all` for a description of this graph operation.
    """
    return compose_union_all([g, h], name)
