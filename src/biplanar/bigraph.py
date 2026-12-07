"""Bi-graphs."""

from __future__ import annotations
import networkx as nx


class BiGraph():
    """A **bi-graph** is an unordered pair of partially labeled graphs with identical labeled nodes.
    """

    _graph: tuple[nx.Graph[int], nx.Graph[int]]

    def __init__(self, incoming_graph_data_0, incoming_graph_data_1) -> None:
        self._graph = (nx.Graph(incoming_graph_data_0), nx.Graph(incoming_graph_data_1))

    @property
    def graphs(self) -> tuple[nx.Graph[int], nx.Graph[int]]:
        """The (unordered) pair of partially labeled graphs."""
        return self._graph
