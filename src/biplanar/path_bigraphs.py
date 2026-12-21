"""Generate and extend path bi-graphs."""

from collections.abc import Iterable, Sequence
from tqdm import tqdm
from .bigraph import BiGraph


def load_path_bigraphs(folder: str, seq: Sequence[int]) -> list[BiGraph]:
    """Load path bi-graphs from a TSV file.

    Parameters
    ----------
    folder : str
        Base directory containing the `length-N` data subdirectories.
    seq : Sequence[int]
        Sequence of inflation sizes for the path. The sequence length selects the `length-N`
        directory and its integer values are concatenated to form the filename.

        For example, `seq=[1, 5]` resolves to `<folder>/length-2/15.tsv`.

    Returns
    -------
    list[BiGraph]
        One bi-graph for each TSV line in the selected file.
    """
    bgs = []
    filepath = folder + f"/length-{len(seq)}/" + "".join(str(s) for s in seq) + ".tsv"
    with open(filepath, "r") as file_in:
        for line in file_in.readlines():
            bgs.append(BiGraph.from_tsv_bytes(bytes(line, encoding="ascii")))
    return bgs


def minimal_elements(bigraphs: Iterable[BiGraph], /, *, progress: bool = True) -> list[BiGraph]:
    """Filter bi-graphs down to their minimal elements."""
    min_els = []
    bigraphs_iter = tqdm(bigraphs, ascii=True) if progress else bigraphs
    for bg in bigraphs_iter:
        if not any(bg2 <= bg for bg2 in min_els):
            min_els = [bg2 for bg2 in min_els if not bg <= bg2]
            min_els.append(bg)
            if isinstance(bigraphs_iter, tqdm):
                bigraphs_iter.set_description(f"{len(min_els)} minimal elements")
    return min_els
