"""Generate and extend path bi-graphs."""

from collections.abc import Iterable, Sequence
from itertools import product
from tqdm import tqdm
import networkx as nx
from .bigraph import BiGraph


def load_path_bigraphs(folder: str, seq: Sequence[int], *, full: bool = False) -> list[BiGraph]:
    """Load path bi-graphs from a TSV file.

    Parameters
    ----------
    folder : str
        Base directory containing the `length-N` or `length-N-full` data subdirectories.
    seq : Sequence[int]
        Sequence of inflation sizes for the path. The sequence length selects the `length-N`
        or `length-N-full` directory and its integer values are concatenated to form the filename.

        For example, `seq=[1, 5]` with `full=False` resolves to `<folder>/length-2/15.tsv`.
    full : bool, optional (default = False)
        If `True`, select the file from the `length-N-full` subdirectory; otherwise, `length-N`.

    Returns
    -------
    list[BiGraph]
        One bi-graph for each TSV line in the selected file.
    """
    bgs = []
    filepath = folder + f"/length-{len(seq)}" + ("-full/" if full else "/")
    filepath += "".join(str(s) for s in seq) + ".tsv"
    with open(filepath, "r") as file_in:
        for line in file_in.readlines():
            bgs.append(BiGraph.from_tsv_bytes(bytes(line, encoding="ascii")))
    return bgs


def save_path_bigraphs(
    folder: str,
    seq: Sequence[int],
    bigraphs: Iterable[BiGraph],
    *,
    full: bool = False
) -> None:
    """Save path bi-graphs to a TSV file.

    Each bi-graph is encoded with :meth:`BiGraph.to_tsv_bytes`.
    The resulting byte encodings are sorted lexicographically and written to the selected file,
    one encoding per line.

    Parameters
    ----------
    folder : str
        Base directory containing the `length-N` or `length-N-full` data subdirectories.
    seq : Sequence[int]
        Sequence of inflation sizes for the path. The sequence length selects the `length-N`
        or `length-N-full` directory and its integer values are concatenated to form the filename.

        For example, `seq=[1, 5, 3]` with `full=False` resolves to `<folder>/length-3/153.tsv`.
    bigraphs : Iterable[BiGraph]
        Bi-graphs to save.
    full : bool, optional (default = False)
        If `True`, write to a file in the `length-N-full` subdirectory; otherwise, `length-N`.
    """
    filepath = folder + f"/length-{len(seq)}" + ("-full/" if full else "/")
    filepath += "".join(str(s) for s in seq) + ".tsv"
    with open(filepath, "wb") as file_out:
        file_out.writelines(sorted([bg.to_tsv_bytes() for bg in bigraphs]))


def minimal_elements(bigraphs: Iterable[BiGraph], /, *, progress: bool = True) -> list[BiGraph]:
    """Return the minimal bi-graphs in `bigraphs`.

    Parameters
    ----------
    bigraphs : Iterable[BiGraph]
        Bi-graphs to compare under the `<=` partial order.
    progress : bool, optional (default=True)
        Whether to display a progress bar.

    Returns
    -------
    list[BiGraph]
        The anti-chain of minimal elements of `bigraphs`.
    """
    min_els = []
    bigraphs = sorted(bigraphs, key=lambda bg: sum(len(g) for g in bg.graphs))
    bigraphs_iter = tqdm(bigraphs, ascii=True) if progress else bigraphs
    for bg in bigraphs_iter:
        if not any(bg2 <= bg for bg2 in min_els):
            min_els = [bg2 for bg2 in min_els if not bg <= bg2]
            min_els.append(bg)
            if isinstance(bigraphs_iter, tqdm):
                bigraphs_iter.set_description(f"{len(min_els)} minimal elements")
    return min_els


# pylint: disable=R0914:too-many-locals
def length_3_path_bigraph(folder: str, p: int, q: int, r: int) -> list[BiGraph]:
    """Return the minimal `P(pqr)` path bi-graphs.

    Compose compatible `P(pq)` and `P(qr)` bi-graphs by identifying their shared `q`-node
    subgraphs. Remove labels from these central nodes, then filter the composites to their
    minimal elements under the partial order. The returned bi-graphs are not pruned,
    so they retain the `q` unlabeled central nodes in each graph.

    Parameters
    ----------
    folder : str
        Base directory containing the path bi-graph data.
        Data are loaded from `<folder>/length-2/<p><q>.tsv` and `<folder>/length-2/<q><r>.tsv`.
    p, q, r : int
        Inflation sizes for the three nodes in the path; `q` is the shared central size.

    Returns
    -------
    list[BiGraph]
        Minimal `P(pqr)` path bi-graphs formed from compatible `P(pq)` and `P(qr)` path bi-graphs.
    """
    bgs_a = {}
    bgs_b = {}
    for bg in load_path_bigraphs(folder, [p, q]):
        bg.set_group_labels(dict(enumerate(q * 'M', start=p)))
        degrees = []
        for g in bg.graphs:
            degrees.append(tuple(sorted(d for _, d in nx.subgraph(g, range(p, p + q)).degree)))
            nx.relabel_nodes(g, {p + i: p + r + i for i in range(q)}, copy=False)
        bgs_a.setdefault(tuple(sorted(degrees)), []).append(bg)
    print(f"Loaded P({p}{q}) bi-graphs: {sum(len(xx) for xx in bgs_a.values())}", flush=True)

    for bg in load_path_bigraphs(folder, [q, r]):
        bg.set_group_labels(dict(enumerate(q * 'M')))
        degrees = []
        for g in bg.graphs:
            degrees.append(tuple(sorted(d for _, d in nx.subgraph(g, range(q)).degree)))
            nx.relabel_nodes(g, {i: p + r + q + i for i in range(q)}, copy=False)
            nx.relabel_nodes(g, {q + i: p + i for i in range(r)}, copy=False)
            nx.relabel_nodes(g, {p + r + q + i: p + r + i for i in range(q)}, copy=False)
        bgs_b.setdefault(tuple(sorted(degrees)), []).append(bg)
    print(f"Loaded P({q}{r}) bi-graphs: {sum(len(xx) for xx in bgs_b.values())}", flush=True)

    print(f"Combining by common K{q} subgraphs...")
    bgs_ab = []
    for i, key in enumerate(bgs_a.keys() & bgs_b.keys()):
        bg_pair_iter = tqdm(
            product(bgs_a[key], bgs_b[key]),
            total=len(bgs_a[key]) * len(bgs_b[key]),
            ascii=True,
            desc=f"{i+1:4}/{len(bgs_a)} ({len(bgs_ab)} minimal elements)"
        )
        for bg_a, bg_b in bg_pair_iter:
            g0_a, g1_a = bg_a.graphs
            for g0_b, g1_b in (bg_b.graphs, reversed(bg_b.graphs)):
                subgraph_a = nx.subgraph(g0_a, range(p + r, p + q + r))
                subgraph_b = nx.subgraph(g0_b, range(p + r, p + q + r))
                for iso in nx.isomorphism.GraphMatcher(subgraph_a, subgraph_b).isomorphisms_iter():
                    bg_ab = BiGraph(
                        nx.compose(nx.relabel_nodes(g0_a, iso), g0_b),
                        nx.compose(nx.relabel_nodes(g1_a, iso), g1_b)
                    )
                    if not all(nx.is_planar(g) for g in bg_ab.graphs):
                        continue
                    bg_ab.remove_group_labels(range(p + r, p + q + r))
                    bg_pruned = bg_ab.copy()
                    bg_pruned.prune()
                    bg_pruned.compute_orbit()
                    if any(bg2_pruned <= bg_pruned for _, bg2_pruned in bgs_ab):
                        continue
                    bgs_ab = [
                        (bg2, bg2_pruned)
                        for bg2, bg2_pruned in bgs_ab
                        if not bg_pruned <= bg2_pruned
                    ]
                    bgs_ab.append((bg_ab, bg_pruned))
                    bg_pair_iter.set_description(
                        f"{i+1:4}/{len(bgs_a)} ({len(bgs_ab)} minimal elements)"
                    )
    return [bg for bg, _ in bgs_ab]
