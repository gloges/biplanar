"""Bi-graphs."""

from __future__ import annotations
from collections.abc import Collection, Generator, Iterable, Mapping
from itertools import permutations, product
from types import NotImplementedType
from typing import Self
from matplotlib import pyplot as plt
import networkx as nx
from .partial_order import pl_poset_eq, pl_poset_le, prune


def check_group_labels(groups: Iterable[str], /) -> None:
    """Validate that the group labels are single printable ASCII characters.

    Returns silently if the group labels are valid.

    Parameters
    ----------
    groups : Iterable[str]
        Iterable of group labels.

    Raises
    ------
    ValueError
        If any element of `groups` is not a single printable ASCII character.
    """
    for gr in list(groups):
        if len(gr) != 1 or not gr.isascii() or not gr.isprintable():
            raise ValueError(f"the group label {gr} is not a single printable ASCII character")


class BiGraph():
    """An unordered pair of partially labeled planar graphs with identical labeled nodes.

    Both graphs use the `"group"` attribute for labels and valid bi-graphs have matching labeled
    nodes and labels.
    """

    _graph: tuple[nx.Graph[int], nx.Graph[int]]
    _orbit: list[tuple[nx.Graph[int], nx.Graph[int]]]

    def __init__(
        self,
        incoming_graph_data_0: nx.Graph[int] | Iterable[tuple[int, int]] | None = None,
        incoming_graph_data_1: nx.Graph[int] | Iterable[tuple[int, int]] | None = None
    ) -> None:
        self._graph = (nx.Graph(incoming_graph_data_0), nx.Graph(incoming_graph_data_1))

    @classmethod
    def from_tsv_bytes(cls, data: bytes, /) -> Self:
        """Parse a bi-graph from its TSV byte representation.

        The input data must follow the format produced by :meth:`BiGraph.to_tsv_bytes`.
        A trailing newline is optional.

        Parameters
        ----------
        data : bytes
            A bi-graph encoding.

        Returns
        -------
        Self
            The bi-graph corresponding to the encoding.

        Raises
        ------
        ValueError
            If `data` is not formatted correctly or if the decoded bi-graph has invalid structure.

        See Also
        --------
        :meth:`BiGraph.to_tsv_bytes`

        Examples
        --------
        >>> bg = BiGraph.from_tsv_bytes(b'AAB\\tDhc\\tEhCG')
        >>> bg.group_labels
        ('A', 'A', 'B')
        >>> for g in bg.graphs:
        ...     print(g.edges)
        [(0, 1), (0, 4), (1, 2), (2, 3), (3, 4)]
        [(0, 1), (1, 2), (2, 3), (3, 4), (4, 5)]
        """
        group_bytes, g0_bytes, g1_bytes = data.split(b'\t')
        g = cls(nx.from_graph6_bytes(g0_bytes), nx.from_graph6_bytes(g1_bytes))
        g.set_group_labels(dict(enumerate(group_bytes.decode("ascii"))))
        g.check_structure()
        return g

    @property
    def graphs(self) -> tuple[nx.Graph[int], nx.Graph[int]]:
        """The pair of partially labeled graphs.

        The returned graphs are mutable;
        changes affect this bi-graph and may invalidate its structure.
        """
        return self._graph

    def copy(self) -> Self:
        """Return a copy of this bi-graph."""
        return type(self)(self._graph[0].copy(), self._graph[1].copy())

    def check_structure(self) -> None:
        """Validate the structure of this bi-graph.

        Returns silently if the structure is valid.

        Raises
        ------
        ValueError
            If any of the following conditions is not met:

            - For each graph the nodes are `{0, 1, ..., n-1}` for some `n`.
            The two graphs need not have the same numbers of nodes.
            - In each graph, if a node has a `"group"` attribute its value
            is a single printable ASCII character.
            - In each graph, nodes with a `"group"` attribute have indices `0` through `k-1`.
            - The two graphs have the same labeled nodes and matching group labels.
            - Each graph is planar.
        """
        for i, g in enumerate(self._graph):
            if set(g.nodes) != set(range(g.number_of_nodes())):
                raise ValueError(
                    f"the nodes of graph {i} ({g.nodes})" + " are not {0, 1, ..., n-1}"
                )

        labeled = [nx.get_node_attributes(g, "group") for g in self._graph]
        for i, labeled_i in enumerate(labeled):
            for n, gr in labeled_i.items():
                if (
                    not isinstance(gr, str)
                    or len(gr) != 1
                    or not gr.isascii()
                    or not gr.isprintable()
                ):
                    raise ValueError(
                        f"the group value {gr!r} of node {n!r} in graph {i} "
                        "is not a single printable ASCII character"
                    )
            if labeled_i.keys() != set(range(len(labeled_i))):
                raise ValueError(
                    f"the labeled nodes of graph {i} ({labeled_i.keys()})"
                    " are not {0, 1, ..., k-1}"
                )
        if labeled[0] != labeled[1]:
            raise ValueError(
                f"the labeled nodes of the two graphs are different:\n{labeled[0]} vs. {labeled[1]}"
            )

        for i, g in enumerate(self._graph):
            if not nx.is_planar(g):
                raise ValueError(f"graph {i} is not planar")

    def to_tsv_bytes(self) -> bytes:
        """Return an encoding of this bi-graph.

        The encoding contains three fields, separated by tabs and ending with a newline:
        the group labels concatenated in node order, followed by the headerless graph6
        encodings of the two graphs in sorted order.

        Returns
        -------
        bytes
            The encoding.

        Raises
        ------
        ValueError
            If this bi-graph does not have valid structure.

        See Also
        --------
        :meth:`BiGraph.from_tsv_bytes`

        Examples
        --------
        >>> g = BiGraph(nx.cycle_graph(5), nx.path_graph(6))
        >>> g.set_group_labels({0: 'A', 1: 'A', 2: 'B'})
        >>> g.to_tsv_bytes()
        b'AAB\\tDhc\\tEhCG\\n'

        The graph pair is unordered, so the graph6 fields are sorted
        and may not match the order of :meth:`BiGraph.graphs`:

        >>> g = BiGraph(nx.path_graph(6), nx.cycle_graph(5))
        >>> g.set_group_labels({0: 'A', 1: 'A', 2: 'B'})
        >>> g.to_tsv_bytes()
        b'AAB\\tDhc\\tEhCG\\n'
        """
        group_bytes = b"".join(gr.encode("ascii") for gr in self.group_labels)

        # Create copies with nodes added in order to ensure
        # that nx.to_graph6_bytes works as intended
        graph_bytes = []
        for g in self._graph:
            n = g.number_of_nodes()
            g2 = nx.Graph()
            g2.add_nodes_from(range(n))
            g2.add_edges_from(g.edges)
            graph_bytes.append(nx.to_graph6_bytes(g2, range(n), header=False))
        graph_bytes = sorted(graph_bytes)

        return group_bytes + b'\t' + graph_bytes[0].replace(b'\n', b'\t') + graph_bytes[1]

    # ~~==~~--~~==~~--~~==~~--~~==~~--~~==~~--~~==~~--~~==~~--~~==~~--~~==~~--~~==~~--~~==~~--~~==~~
    #   Printing & drawing
    # ~~==~~--~~==~~--~~==~~--~~==~~--~~==~~--~~==~~--~~==~~--~~==~~--~~==~~--~~==~~--~~==~~--~~==~~

    def print_details(self) -> None:
        """Print a compact summary for a valid bi-graph,
        or more detailed diagnostics when its structure is invalid.
        """
        try:
            # Accessing the common group labels requires valid structure
            labels = self.group_labels
            num_unlabeled_0 = self._graph[0].number_of_nodes() - len(labels)
            num_unlabeled_1 = self._graph[1].number_of_nodes() - len(labels)
            print(f"╭ Labeled nodes 0—{len(labels)-1}:", ''.join(labels))
            print(f"├ Graph 0 ( {nx.to_graph6_bytes(self._graph[0], header=False)[:-1].decode()} )")
            if not num_unlabeled_0:
                print("│   unlabeled nodes: None")
            elif num_unlabeled_0 == 1:
                print(f"│   unlabeled node: {len(labels)}")
            else:
                print(f"│   unlabeled nodes: {len(labels)}—{len(labels) + num_unlabeled_0 - 1}")
            print("│   edges:", self._graph[0].edges)
            print(f"├ Graph 1 ( {nx.to_graph6_bytes(self._graph[1], header=False)[:-1].decode()} )")
            if not num_unlabeled_1:
                print("│   unlabeled nodes: None")
            elif num_unlabeled_1 == 1:
                print(f"│   unlabeled node: {len(labels)}")
            else:
                print(f"│   unlabeled nodes: {len(labels)}—{len(labels) + num_unlabeled_1 - 1}")
            print("╰   edges:", self._graph[1].edges)

        except ValueError:
            # Invalid structure: print out more detailed info
            labeled_0 = nx.get_node_attributes(self._graph[0], "group")
            labeled_1 = nx.get_node_attributes(self._graph[1], "group")

            print("╭ Invalid structure!")
            print("├ Graph 0")
            print("│   labeled nodes:", labeled_0)
            print("│   unlabeled nodes:", [n for n in self._graph[0] if n not in labeled_0])
            print("│   edges:", self._graph[0].edges)
            print("│   planar:", nx.is_planar(self._graph[0]))
            print("├ Graph 1")
            print("│   labeled nodes:", labeled_1)
            print("│   unlabeled nodes:", [n for n in self._graph[1] if n not in labeled_1])
            print("│   edges:", self._graph[1].edges)
            print("╰   planar:", nx.is_planar(self._graph[1]))

    def draw(self) -> None:
        """Draw the two planar graphs side-by-side,
        coloring nodes by group and unlabeled nodes in gray.
        """
        all_group_labels = set().union(
            nx.get_node_attributes(self._graph[0], "group").values(),
            nx.get_node_attributes(self._graph[1], "group").values()
        )
        cmap: dict = {gr: f"C{i}" for i, gr in enumerate(sorted(all_group_labels))}
        cmap[None] = "0.5"
        _, axes = plt.subplots(1, 2, figsize=(8, 4))
        for g, ax in zip(self._graph, axes):
            nx.draw_planar(
                g,
                ax=ax,
                with_labels=True,
                node_color=[cmap[g.nodes[n].get("group")] for n in g]
            )
        plt.show()

    # ~~==~~--~~==~~--~~==~~--~~==~~--~~==~~--~~==~~--~~==~~--~~==~~--~~==~~--~~==~~--~~==~~--~~==~~
    #   Group labels
    # ~~==~~--~~==~~--~~==~~--~~==~~--~~==~~--~~==~~--~~==~~--~~==~~--~~==~~--~~==~~--~~==~~--~~==~~

    @property
    def group_labels(self) -> tuple[str]:
        """The tuple of `"group"` labels for the labeled nodes, in node-index order.

        This bi-graph must have valid structure in order for the group labels to be unambiguous.

        Raises
        ------
        ValueError
            If this bi-graph does not have valid structure.
        """
        self.check_structure()
        groups = nx.get_node_attributes(self._graph[0], "group")  # keys are 0,1,...,k-1
        return tuple(groups[k] for k in range(len(groups)))

    def set_group_labels(self, groups: Mapping[int, str], /) -> None:
        """Set node `"group"` attributes in both graphs.

        Parameters
        ----------
        groups: Mapping[int, str]
            Mapping from node to group labels.
            Each label must be a single printable ASCII character.

        Raises
        ------
        ValueError
            If any of the group labels is not a single printable ASCII character.

        Notes
        -----
        Setting labels can invalidate this bi-graph's structure.
        In particular, labeled nodes must be exactly `0` through `k-1` in both graphs,
        and the two graphs must have matching labels.
        """
        groups = dict(groups)
        check_group_labels(groups.values())
        for g in self._graph:
            nx.set_node_attributes(g, groups, "group")

    def remove_group_labels(self, nbunch: Collection[int] | None = None) -> None:
        """Remove node `"group"` attributes from nodes in the two graphs.

        Parameters
        ----------
        nbunch : Collection[int] or None, optional (default=None)
            Remove the `"group"` attribute only from the nodes in this collection.
            If `None`, remove from *all* nodes.

        Notes
        -----
        Removing labels can invalidate this bi-graph's structure.
        In particular, labeled nodes must be exactly `0` through `k-1` in both graphs,
        and the two graphs must have matching labels.
        """
        for g in self._graph:
            nx.remove_node_attributes(g, "group", nbunch=nbunch)

    @property
    def labeled_nodes(self) -> tuple[tuple[int, ...], tuple[int, ...]]:
        """The labeled nodes in each graph.

        This property does not validate the structure of this bi-graph.
        If this bi-graph *does* have valid structure, both tuples are the same sequence of integers:
        `0, 1, ..., k-1` for some `k`.
        """
        return (
            tuple(sorted(n for n in self._graph[0] if "group" in self._graph[0].nodes[n])),
            tuple(sorted(n for n in self._graph[1] if "group" in self._graph[1].nodes[n]))
        )

    def labeled_node_permutations(self) -> Generator[dict[int, int]]:
        """Yield all permutations of the labeled node indices that preserve group labels.

        Yields
        ------
        dict[int, int]
            A permutation of the labeled nodes.

        Raises
        ------
        ValueError
            If this bi-graph does not have valid structure.

        Examples
        --------
        >>> g = BiGraph(nx.cycle_graph(4), nx.path_graph(5))
        >>> g.set_group_labels(dict(enumerate("AABB")))
        >>> for perm in g.labeled_node_permutations():
        ...     print(perm)
        {0: 0, 1: 1, 2: 2, 3: 3}
        {0: 0, 1: 1, 2: 3, 3: 2}
        {0: 1, 1: 0, 2: 2, 3: 3}
        {0: 1, 1: 0, 2: 3, 3: 2}
        """
        groups_by_label: dict[str, list[int]] = {}
        for i, gr in enumerate(self.group_labels):
            groups_by_label.setdefault(gr, []).append(i)
        groups = list(groups_by_label.values())
        for group_perms in product(*[permutations(group) for group in groups]):
            yield {
                u: v
                for group, group_perm in zip(groups, group_perms)
                for u, v in zip(group, group_perm)
            }

    # ~~==~~--~~==~~--~~==~~--~~==~~--~~==~~--~~==~~--~~==~~--~~==~~--~~==~~--~~==~~--~~==~~--~~==~~
    #   Graph operations
    # ~~==~~--~~==~~--~~==~~--~~==~~--~~==~~--~~==~~--~~==~~--~~==~~--~~==~~--~~==~~--~~==~~--~~==~~

    def reindex_unlabeled(self) -> None:
        """Reindex unlabeled nodes in place to a consecutive sequence
        immediately after the largest labeled node.

        If there are no labeled nodes then the sequence begins at `0`.
        """
        for g, labeled in zip(self._graph, self.labeled_nodes):
            start = max(labeled, default=-1) + 1
            unlabeled = sorted(set(g).difference(labeled))
            mapping = {n: i for i, n in enumerate(unlabeled, start=start)}
            nx.relabel_nodes(g, mapping, copy=False)

    def prune(self) -> None:
        """Prune both partially labeled graphs using :func:`prune` and reindex unlabeled nodes."""
        for g in self._graph:
            prune(g)
        self.reindex_unlabeled()

    def add_labeled_nodes(self, groups: Iterable[str]) -> None:
        """Add one labeled node to each graph for each value in `groups`.

        The new nodes are labeled consecutively after the existing labeled nodes.
        Existing unlabeled nodes in both graphs are shifted to higher indices to make room;
        their incident edges are preserved.

        Parameters
        ----------
        groups: Iterable[str]
            An iterable of printable ASCII characters, one for each new labeled node.

        Raises
        ------
        ValueError
            If this bi-graph does not have valid structure
            or if any group label is not a single printable ASCII character.

        Examples
        --------
        >>> bg = BiGraph(nx.cycle_graph(5), nx.cycle_graph(3))
        >>> bg.set_group_labels({0: 'A', 1: 'B'})
        >>> print(bg.group_labels)
        ('A', 'B')
        >>> bg.add_labeled_nodes("ABC")
        >>> print(bg.group_labels)
        ('A', 'B', 'A', 'B', 'C')
        >>> print(bg.graphs[0].edges)
        [(0, 1), (0, 7), (1, 5), (5, 6), (6, 7)]
        >>> print(bg.graphs[1].edges)
        [(0, 1), (0, 5), (1, 5)]
        """
        groups = list(groups)
        check_group_labels(groups)
        first_new_labeled = len(self.group_labels)

        # Reindex unlabeled nodes (in place) and add in new labeled nodes
        for g in self._graph:
            nx.relabel_nodes(g, {n: n + len(groups) for n in g if n >= first_new_labeled}, False)
            g.add_nodes_from(
                [(i, {"group": group}) for i, group in enumerate(groups, start=first_new_labeled)]
            )
            g.graph.pop("duals", None)

    def has_edge(self, u: int, v: int) -> bool:
        """Return whether either graph contains an edge between `u` and `v`.

        Parameters
        ----------
        u, v : int
            Labeled nodes in this bi-graph.

        Returns
        -------
        bool
            `True` if the edge occurs in either graph; otherwise `False`.

        Raises
        ------
        ValueError
            If this bi-graph does not have valid structure
            or if `u` and `v` are not both labeled nodes.
        """
        num_labeled = len(self.group_labels)
        if not 0 <= u < num_labeled or not 0 <= v < num_labeled:
            raise ValueError(f"u = {u!r} and v = {v!r} are not both labeled nodes in the bi-graph")
        return any(g.has_edge(u, v) for g in self._graph)

    def add_edge(self, u: int, v: int) -> list[Self]:
        """Return copies of this bi-graph with an edge added between `u` and `v`.

        If the edge is already present in either graph, return a single unchanged copy of this
        bi-graph. Otherwise, try adding the `u—v` edge to each graph separately and return
        only those copies for which the modified graph remains planar.
        The original bi-graph is not modified.

        Parameters
        ----------
        u, v : int
            Two labeled nodes in this bi-graph.

        Returns
        -------
        list[Self]
            A single unchanged copy if the `u—v` edge is already present in this bi-graph.
            Otherwise, up to two copies, one for each graph in which adding the edge preserves
            planarity.

        Raises
        ------
        ValueError
            If this bi-graph does not have valid structure,
            if `u == v` or if `u` and `v` are not labeled nodes.

        Examples
        --------
        >>> g = BiGraph(nx.path_graph(4), nx.star_graph(3))
        >>> g.set_group_labels(dict(enumerate("AABB")))

        If the bi-graph already contains the edge then only a copy is returned:

        >>> for g_w_edge in g.add_edge(2, 3):
        ...     print(g_w_edge.graphs[0].edges, '   ', g_w_edge.graphs[1].edges)
        [(0, 1), (1, 2), (2, 3)]     [(0, 1), (0, 2), (0, 3)]

        If the edge is not present, adds it to each of the graphs:

        >>> for g_w_edge in g.add_edge(1, 3):
        ...     print(g_w_edge.graphs[0].edges, '   ', g_w_edge.graphs[1].edges)
        [(0, 1), (1, 2), (1, 3), (2, 3)]     [(0, 1), (0, 2), (0, 3)]
        [(0, 1), (1, 2), (2, 3)]     [(0, 1), (0, 2), (0, 3), (1, 3)]

        Bi-graphs with the edge added are returned only if they are planar:

        >>> g = BiGraph(nx.complete_graph(5), nx.path_graph(5))
        >>> g.graphs[0].remove_edge(0, 4)
        >>> g.set_group_labels(dict(enumerate("AABBC")))
        >>> len(g.add_edge(0, 4))
        1
        """
        if u == v:
            raise ValueError(f"u = v = {u!r} are not distinct")

        if self.has_edge(u, v):
            return [self.copy()]

        results = []
        for i in [0, 1]:
            g_aug = self.copy()
            g_aug.graphs[i].add_edge(u, v)
            if nx.is_planar(g_aug.graphs[i]):
                results.append(g_aug)
        return results

    # ~~==~~--~~==~~--~~==~~--~~==~~--~~==~~--~~==~~--~~==~~--~~==~~--~~==~~--~~==~~--~~==~~--~~==~~
    #   Partial order
    # ~~==~~--~~==~~--~~==~~--~~==~~--~~==~~--~~==~~--~~==~~--~~==~~--~~==~~--~~==~~--~~==~~--~~==~~

    def compute_orbit(self) -> None:
        """Compute and save all simultaneous reindexings of the labeled nodes."""
        self._orbit = [
            (
                nx.relabel_nodes(self._graph[0], node_perm),
                nx.relabel_nodes(self._graph[1], node_perm)
            )
            for node_perm in self.labeled_node_permutations()
        ]
        for g_a, g_b in self._orbit:
            g_a.graph.pop("duals", None)
            g_b.graph.pop("duals", None)

    def __le__(self, other: object) -> bool | NotImplementedType:
        if not isinstance(other, BiGraph):
            return NotImplemented

        if self.group_labels != other.group_labels:
            raise ValueError(
                "the two bi-graphs have different node groups: \n"
                f"{self.group_labels} vs. {other.group_labels}"
            )

        for g_a, g_b in self._orbit:
            if pl_poset_le(g_a, other._graph[0]) and pl_poset_le(g_b, other._graph[1]):
                return True
            if pl_poset_le(g_a, other._graph[1]) and pl_poset_le(g_b, other._graph[0]):
                return True

        return False

    def __eq__(self, other: object) -> bool | NotImplementedType:
        if not isinstance(other, BiGraph):
            return NotImplemented

        if self.group_labels != other.group_labels:
            raise ValueError(
                "the two bi-graphs have different node groups: \n"
                f"{self.group_labels} vs. {other.group_labels}"
            )

        for g_a, g_b in self._orbit:
            if pl_poset_eq(g_a, other._graph[0]) and pl_poset_eq(g_b, other._graph[1]):
                return True
            if pl_poset_eq(g_a, other._graph[1]) and pl_poset_eq(g_b, other._graph[0]):
                return True

        return False
