"""Generate and extend path bi-graphs."""

from collections.abc import Sequence
from .bigraph import BiGraph


def load_path_bigraphs(folder: str, seq: Sequence[int]) -> list[BiGraph]:
    """Load path bi-graphs."""
    bgs = []
    filepath = folder + f"/length-{len(seq)}/" + "".join(str(s) for s in seq) + ".tsv"
    with open(filepath, "r") as file_in:
        for line in file_in.readlines():
            bgs.append(BiGraph.from_tsv_bytes(bytes(line, encoding="ascii")))
    return bgs
