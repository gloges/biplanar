"""Generate all planar embeddings."""

from __future__ import annotations
from itertools import product
import networkx as nx
from tqdm import tqdm
from networkx.exception import NetworkXException
from networkx.algorithms.planarity import PlanarEmbedding


def add_edge_to_embedding[T](emb: PlanarEmbedding[T], u: T, v: T) -> list[PlanarEmbedding[T]]:
    """Add an edge to a planar embedding in all ways that preserve planarity.

    Parameters
    ----------
    emb : PlanarEmbedding[T]
        A planar embedding with valid structure.
    u, v : T
        Two non-adjacent nodes in the planar embedding `emb`.

    Returns
    -------
    list[PlanarEmbedding[T]]
        Planar embeddings formed from `emb` by adding an edge between `u` and `v`.

    Raises
    ------
    ValueError
        If `u` or `v` is not a node in `emb`, if `u == v`,
        or if `emb` already has an edge between `u` and `v`.
    NetworkXError
        If `emb` is not a valid planar embedding.

    Examples
    --------
    >>> _, emb = nx.check_planarity(nx.cycle_graph(5))
    >>> for emb_augmented in add_edge_to_embedding(emb, 0, 2):
    ...     print(list(emb_augmented.faces()))
    [[0, 1, 2, 3, 4], [0, 4, 3, 2], [0, 2, 1]]
    [[0, 1, 2], [0, 2, 3, 4], [0, 4, 3, 2, 1]]
    >>> _, emb = nx.check_planarity(nx.star_graph(5))
    >>> emb.add_node(6)
    >>> for emb_augmented in add_edge_to_embedding(emb, 0, 6):
    ...     print(list(emb_augmented.faces()))
    [[0, 1, 0, 5, 0, 4, 0, 3, 0, 6, 0, 2]]
    [[0, 1, 0, 5, 0, 4, 0, 6, 0, 3, 0, 2]]
    [[0, 1, 0, 5, 0, 6, 0, 4, 0, 3, 0, 2]]
    [[0, 1, 0, 6, 0, 5, 0, 4, 0, 3, 0, 2]]
    [[0, 1, 0, 5, 0, 4, 0, 3, 0, 2, 0, 6]]
    """
    if u not in emb:
        raise ValueError(f"u = {u!r} is not a node in the embedding")
    if v not in emb:
        raise ValueError(f"v = {v!r} is not a node in the embedding")
    if u == v:
        raise ValueError(f"u = v = {u!r} are not distinct nodes")
    if emb.has_edge(u, v):
        raise ValueError(f"the edge ({u!r}, {v!r}) already exists in the embedding")
    emb.check_structure()

    # Collect neighbors to serve as 'ccw' reference
    u_nbrs = emb.neighbors(u) if emb.out_degree[u] else [None]
    v_nbrs = emb.neighbors(v) if emb.out_degree[v] else [None]

    results = []
    for u_ref, v_ref in product(u_nbrs, v_nbrs):
        emb_new = emb.copy()
        emb_new.add_half_edge(u, v, ccw=u_ref)
        emb_new.add_half_edge(v, u, ccw=v_ref)
        try:
            emb_new.check_structure()
            results.append(emb_new)
        except NetworkXException:
            # The new embedding is not planar
            pass
    return results


def all_planar_embeddings[T](g: nx.Graph[T], *, progress: bool = False) -> list[PlanarEmbedding[T]]:
    """Return all planar embeddings of a graph.

    Does not raise an error if `g` is not planar, simply returns an empty list.

    If `g` is planar and 3-connected then it has a unique planar embedding, obtained from
    :meth:`nx.check_planarity`. Otherwise, this method uses brute-force to construct planar
    embeddings by adding edges one-by-one, prioritizing edges between low-degree nodes
    and checking planarity at each step. The brute-force path may need to produce factorially
    many embeddings and should be used with caution even for moderately sized graphs.

    Parameters
    ----------
    g : networkx graph
        A simple, undirected graph.
    progress : bool, optional (default=False)
        Whether to monitor the brute-force construction with a progress bar.

    Returns
    -------
    list[PlanarEmbedding]
        If `g` is not planar, `[]`.
        Otherwise, the planar embeddings of `g`, including reflections if they are distinct.

    Examples
    --------
    >>> for emb in all_planar_embeddings(nx.complete_graph(4)):
    ...     print(list(emb.faces()))
    [[0, 1, 3], [0, 3, 2], [0, 2, 1], [1, 2, 3]]
    [[0, 1, 2], [0, 2, 3], [0, 3, 1], [1, 3, 2]]
    >>> for emb in all_planar_embeddings(nx.star_graph(4)):
    ...     print(list(emb.faces()))
    [[0, 1, 0, 3, 0, 4, 0, 2]]
    [[0, 1, 0, 4, 0, 3, 0, 2]]
    [[0, 1, 0, 3, 0, 2, 0, 4]]
    [[0, 1, 0, 4, 0, 2, 0, 3]]
    [[0, 1, 0, 2, 0, 4, 0, 3]]
    [[0, 1, 0, 2, 0, 3, 0, 4]]
    >>> all_planar_embeddings(nx.complete_bipartite_graph(3, 3))
    []

    Another example with a unique embedding, up to reflection:

    >>> g = nx.Graph(
    ...     [(0, 1), (0, 5), (0, 4), (1, 2), (1, 3), (1, 5), (2, 3), (2, 4), (3, 5), (4, 5)]
    ... )
    >>> for emb in all_planar_embeddings(g):
    ...     print(list(emb.faces()))
    [[0, 1, 5], [0, 5, 4], [0, 4, 2, 1], [1, 2, 3], [1, 3, 5], [5, 3, 2, 4]]
    [[0, 1, 2, 4], [0, 4, 5], [0, 5, 1], [1, 5, 3], [1, 3, 2], [5, 4, 2, 3]]
    """
    if not nx.is_planar(g):
        return []

    if nx.node_connectivity(g) >= 3:
        # 'g' has a unique planar embedding, up to reflection
        _, emb = nx.check_planarity(g)
        emb = PlanarEmbedding(emb)
        emb_reflect = emb.copy()
        nx.set_edge_attributes(emb_reflect, nx.get_edge_attributes(emb, "cw"), "ccw")
        nx.set_edge_attributes(emb_reflect, nx.get_edge_attributes(emb, "ccw"), "cw")
        return [emb, emb_reflect]

    # Seed with an embedding which has the nodes of 'g' but no edges
    emb0: PlanarEmbedding[T] = PlanarEmbedding()
    emb0.add_nodes_from(g)
    embeddings = [emb0]

    # Add edges to the embeddings one-by-one, prioritizing those between low-degree nodes
    sorted_edges = sorted(g.edges, key=lambda e: g.degree[e[0]] * g.degree[e[1]])
    edge_iter = tqdm(sorted_edges, ascii=True) if progress else sorted_edges
    for u, v in edge_iter:
        if isinstance(edge_iter, tqdm):
            edge_iter.set_description(
                f"adding edge ({u!r}, {v!r}) to {len(embeddings):,} partial embeddings"
            )
        embeddings = [emb_new for emb in embeddings for emb_new in add_edge_to_embedding(emb, u, v)]
    return embeddings
