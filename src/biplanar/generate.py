"""Generation of partially labeled graphs."""

from __future__ import annotations
from itertools import combinations
import networkx as nx


def all_planar_graphs(n: int) -> list[nx.Graph[int]]:
    """Return all planar graphs on the nodes `0` through `n-1`.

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
