"""Combinatorial bracelets."""

from collections.abc import Hashable, Iterable
from typing import Self


class Bracelet[T: Hashable](tuple[T, ...]):
    """A **bracelet** is a cyclic arrangement of beads, considered up to rotations and reflections.
    """

    def __new__(cls, *beads: T) -> Self:
        return super().__new__(cls, beads)

    @classmethod
    def from_iterable(cls, beads: Iterable[T]) -> Self:
        """Create a bracelet from an interable of beads.

        Each item yielded by `beads` becomes one bead, in iteration order.
        This is equivalent to `cls(*beads)`.

        Parameters
        ----------
        beads : iterable
            A source of beads.

        Returns
        -------
        Self
            A bracelet containing the items from `beads`.
        """
        return cls(*beads)

    def __repr__(self) -> str:
        return "Br(" + ", ".join(repr(b) for b in self) + ')'
