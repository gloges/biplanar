"""Generate all planar embeddings."""

from __future__ import annotations
from itertools import product
from networkx.exception import NetworkXException
from networkx.algorithms.planarity import PlanarEmbedding


def _add_edge[T](emb: PlanarEmbedding[T], u: T, v: T) -> list[PlanarEmbedding[T]]:
    """Add an edge to a planar embedding in all ways that preserve planarity."""
    if u not in emb:
        raise ValueError(f"u = {u!r} is not a node in the embedding")
    if v not in emb:
        raise ValueError(f"v = {v!r} is not a node in the embedding")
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
