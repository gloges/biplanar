"""Combinatorial bracelets."""

from collections.abc import Generator, Hashable, Iterable
from itertools import product
from typing import Self


class Bracelet[T: Hashable](tuple[T, ...]):
    """A **bracelet** is a cyclic arrangement of beads, considered up to rotations and reflections.

    Examples
    --------
    >>> Bracelet(0, 1, 2) == Bracelet(2, 0, 1)
    True
    >>> Bracelet(0, 1, 2, 0, 3, 3) == Bracelet(3, 0, 2, 1, 0, 3)
    True
    >>> Bracelet(0, 1, 2, 2) == Bracelet(1, 0, 2, 2)
    True
    >>> Bracelet(0, 1, 2, 3) == Bracelet(1, 0, 2, 3)
    False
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

        Examples
        --------
        >>> Bracelet.from_iterable(range(5)) == Bracelet(0, 1, 2, 3, 4)
        True
        """
        return cls(*beads)

    def __repr__(self) -> str:
        return "Br(" + ", ".join(repr(b) for b in self) + ')'

    # ~~==~~--~~==~~--~~==~~--~~==~~--~~==~~--~~==~~--~~==~~--~~==~~--~~==~~--~~==~~--~~==~~--~~==~~
    #   Representatives
    # ~~==~~--~~==~~--~~==~~--~~==~~--~~==~~--~~==~~--~~==~~--~~==~~--~~==~~--~~==~~--~~==~~--~~==~~

    def representatives(self) -> Generator[tuple[T, ...]]:
        """Yield the distinct representative tuples of this bracelet.

        A representative tuple results from cutting open the bracelet and writing the beads
        as a tuple in one of the two orientations. Equivalently, it is a cyclic rotation
        of the defining tuple or of its reversal.

        Yields
        ------
        tuple[T, ...]
            A distinct tuple representing this bracelet.

        Notes
        -----
        The tuple order is not canonical: equivalent bracelets may yield their representative
        tuples in different orders. Bracelets of size `n` which have rotational or reflectional
        symmetry yield fewer than the maximum possible `2n` representatives.

        Examples
        --------
        For a bracelet with `n ≥ 3` pairwise distinct beads there are `2n` representatives:

        >>> list(Bracelet(0, 1, 2).representatives())
        [(0, 1, 2), (1, 2, 0), (2, 0, 1), (2, 1, 0), (1, 0, 2), (0, 2, 1)]

        Symmetries reduce the size of the dihedral orbit:

        >>> list(Bracelet(0, 0, 1, 1).representatives())
        [(0, 0, 1, 1), (0, 1, 1, 0), (1, 1, 0, 0), (1, 0, 0, 1)]

        The empty bracelet has one representative, the empty tuple:

        >>> list(Bracelet().representatives())
        [()]
        """
        if not self:
            yield ()
            return
        seen_reps = set()
        for self_oriented, offset in product([self, tuple(reversed(self))], range(len(self))):
            rep = tuple(self_oriented)[offset:] + tuple(self_oriented)[:offset]
            if rep not in seen_reps:
                seen_reps.add(rep)
                yield rep

    # ~~==~~--~~==~~--~~==~~--~~==~~--~~==~~--~~==~~--~~==~~--~~==~~--~~==~~--~~==~~--~~==~~--~~==~~
    #   (In)equalities
    # ~~==~~--~~==~~--~~==~~--~~==~~--~~==~~--~~==~~--~~==~~--~~==~~--~~==~~--~~==~~--~~==~~--~~==~~

    def __le__(self, other: object) -> bool:
        if not isinstance(other, Bracelet):
            raise TypeError(
                f"'<=' not supported between instances of "
                f"'{type(self).__name__}' and '{type(other).__name__}'"
            )
        raise NotImplementedError()

    def __lt__(self, other: object) -> bool:
        if not isinstance(other, Bracelet):
            raise TypeError(
                f"'<' not supported between instances of "
                f"'{type(self).__name__}' and '{type(other).__name__}'"
            )
        return len(self) < len(other) and self <= other

    def __ge__(self, other: object) -> bool:
        if not isinstance(other, Bracelet):
            raise TypeError(
                f"'>=' not supported between instances of "
                f"'{type(self).__name__}' and '{type(other).__name__}'"
            )
        return other <= self

    def __gt__(self, other: object) -> bool:
        if not isinstance(other, Bracelet):
            raise TypeError(
                f"'>' not supported between instances of "
                f"'{type(self).__name__}' and '{type(other).__name__}'"
            )
        return other < self

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, Bracelet):
            return False
        if len(self) != len(other):
            return False
        return any(rep == tuple(other) for rep in self.representatives())

    def __ne__(self, other: object) -> bool:
        return not self == other
