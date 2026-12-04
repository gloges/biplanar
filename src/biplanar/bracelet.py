"""Combinatorial bracelets."""

from collections.abc import Collection, Generator, Hashable, Iterable
from itertools import product
from types import NotImplementedType
from typing import Self


class Bracelet[T: Hashable](tuple[T, ...]):
    """A **bracelet** is a cyclic arrangement of beads, considered up to rotations and reflections.

    Equivalently, a bracelet of size `n` is an orbit of `n`-tuples under the action of the dihedral
    group `Dihₙ` whose elements cyclically permute and/or reverse the elements of the tuples.

    ### Tuple operations

    Iteration, indexing and slicing fall back on the tuple which defines a bracelet,
    so their results can differ even for equivalent bracelets. Similarly, tuple concatenation (`+`)
    is inherited and depends on the defining tuple representative. Other inherited tuple
    operations such as `len`, membership and `count` are invariant under bracelet equivalence.

    ### Partial order

    There is a natural partial order on bracelets where `br_1` is *less than or equal to*
    `br_2` when `br_1` appears as a cyclic subsequence of `br_2`. That is, `br_1 ≤ br_2`
    *if and only if* `br_1` can be obtained from `br_2` by removing beads.
    This gives rise to a poset with bottom element the empty bracelet.

    ### n-fold covers

    Multiplying a bracelet by an integer `n` on either the left or the right returns
    its `n`-fold cover, obtained by traversing `n` times around the bracelet.
    Multiplying by `n` and by `-n` results in the same cover since bracelets have no orientation.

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
    >>> Bracelet() <= Bracelet(0, 1) <= Bracelet(1, 3, 0, 2) <= Bracelet(0, 1, 1, 2, 0, 3)
    True
    >>> 2 * Bracelet(0, 1, 2)
    Br(0, 1, 2, 0, 1, 2)
    >>> Bracelet(0, 1, 2) * -3
    Br(0, 1, 2, 0, 1, 2, 0, 1, 2)
    >>> 0 * Bracelet(0, 1, 2)
    Br()
    """

    _cached_hash: int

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

    def __hash__(self) -> int:
        """Return a hash consistent with bracelet equality."""
        try:
            return self._cached_hash
        except AttributeError:
            self._cached_hash = hash(frozenset(self.representatives()))
            return self._cached_hash

    # ~~==~~--~~==~~--~~==~~--~~==~~--~~==~~--~~==~~--~~==~~--~~==~~--~~==~~--~~==~~--~~==~~--~~==~~
    #   (In)equalities
    # ~~==~~--~~==~~--~~==~~--~~==~~--~~==~~--~~==~~--~~==~~--~~==~~--~~==~~--~~==~~--~~==~~--~~==~~

    def __le__(self, other: object) -> bool:
        """Return whether this bracelet is a sub-bracelet of another.

        See Also
        --------
        :meth:`Bracelet.contains_contiguous`: Sub-bracelet relation which requires contiguous beads.
        """
        if not isinstance(other, Bracelet):
            raise TypeError(
                f"'<=' not supported between instances of "
                f"'{type(self).__name__}' and '{type(other).__name__}'"
            )
        if not self:
            return True
        if len(self) > len(other):
            return False
        # For each representative, greedily collect each next required bead as it appears
        rep_progress = {rep: 0 for rep in self.representatives()}
        for i, b in enumerate(other):
            for rep, index in rep_progress.items():
                if rep[index] == b:
                    rep_progress[rep] += 1
                    if rep_progress[rep] == len(self):
                        # This rep has collected all of its beads in the correct order
                        return True
            # Remove reps for which there don't remain enough beads to succeed
            rep_progress = {
                rep: index
                for rep, index in rep_progress.items()
                if len(self) - index < len(other) - i
            }
        return False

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

    def contains_contiguous[U](self, other: Bracelet[U]) -> bool:
        """Return whether this bracelet contains another as a *contiguous* cyclic subsequence.

        This is a *stronger* notion than the sub-bracelet relation given by :meth:`Bracelet.__le__`:
        `br_2.contains_contiguous(br_1)` implies `br_1 <= br_2` but not conversely.

        See Also
        --------
        :meth:`Bracelet.__le__`: Sub-bracelet relation which does not require contiguous beads.

        Examples
        --------
        >>> Bracelet(0, 1, 2).contains_contiguous(Bracelet(0, 2))
        True
        >>> Bracelet(0, 1, 2, 3).contains_contiguous(Bracelet(0, 2))
        False
        >>> Bracelet(0, 1, 2).contains_contiguous(Bracelet())
        True
        """
        if not other:
            return True
        if len(self) < len(other):
            return False
        rep_progress = {rep: 0 for rep in other.representatives()}
        for i, b in enumerate(2 * self):  # Use double-cover to correctly treat periodicity
            for rep, index in rep_progress.items():
                if rep[index] == b:
                    rep_progress[rep] += 1
                    if rep_progress[rep] == len(other):
                        # This rep has collected all of its beads in the correct order
                        return True
                else:
                    rep_progress[rep] = 0
            # Remove reps for which there don't remain enough beads to succeed
            rep_progress = {
                rep: index
                for rep, index in rep_progress.items()
                if len(self) + index - i > 0
            }
        return False

    # ~~==~~--~~==~~--~~==~~--~~==~~--~~==~~--~~==~~--~~==~~--~~==~~--~~==~~--~~==~~--~~==~~--~~==~~
    #   n-fold cover
    # ~~==~~--~~==~~--~~==~~--~~==~~--~~==~~--~~==~~--~~==~~--~~==~~--~~==~~--~~==~~--~~==~~--~~==~~

    def __mul__(self, other: object) -> Self | NotImplementedType:
        if not isinstance(other, int):
            return NotImplemented
        return type(self).from_iterable(abs(other) * tuple(self))

    def __rmul__(self, other: object) -> Self | NotImplementedType:
        if not isinstance(other, int):
            return NotImplemented
        return type(self).from_iterable(abs(other) * tuple(self))

    # ~~==~~--~~==~~--~~==~~--~~==~~--~~==~~--~~==~~--~~==~~--~~==~~--~~==~~--~~==~~--~~==~~--~~==~~
    #   Remove beads
    # ~~==~~--~~==~~--~~==~~--~~==~~--~~==~~--~~==~~--~~==~~--~~==~~--~~==~~--~~==~~--~~==~~--~~==~~

    def without_bead(self, bead_to_remove: T, /) -> Self:
        """Return the bracelet with all instances of a bead removed.

        The relative order of all retained beads is preserved.

        Parameters
        ----------
        bead_to_remove : T
            A bead to remove from the bracelet.

        Returns
        -------
        Self
            The bracelet with `bead_to_remove` removed, if present.

        See Also
        --------
        :meth:`Bracelet.without_beads`,
        :meth:`Bracelet.restrict_beads`,
        :meth:`Bracelet.collapsed

        Examples
        --------
        >>> b = Bracelet(0, 1, 2, 0, 3, 1, 4)
        >>> b.without_bead(0)
        Br(1, 2, 3, 1, 4)
        >>> b.without_bead(5)
        Br(0, 1, 2, 0, 3, 1, 4)
        """
        return type(self).from_iterable(b for b in self if b != bead_to_remove)

    def without_beads(self, beads_to_remove: Collection[T], /) -> Self:
        """Return the bracelet with beads removed.

        The relative order of all retained beads is preserved.

        Parameters
        ----------
        beads_to_remove : Container[T]
            Beads to remove from the bracelet.

        Returns
        -------
        Self
            The bracelet with beads from `beads_to_remove` removed, if present.

        See Also
        --------
        :meth:`Bracelet.without_bead`,
        :meth:`Bracelet.restrict_beads`,
        :meth:`Bracelet.collapsed

        Examples
        --------
        >>> Bracelet(0, 1, 1, 2, 0, 3, 4, 3, 0, 5).without_beads([1, 3])
        Br(0, 2, 0, 4, 0, 5)
        >>> Bracelet(5, 2, 3, 0, 4, 1).without_beads(Bracelet(0, 1, 1, 6))
        Br(5, 2, 3, 4)
        """
        return type(self).from_iterable(b for b in self if b not in beads_to_remove)

    def restrict_beads(self, beads_to_keep: Collection[T], /) -> Self:
        """Return the bracelet restricted to a subset of the beads.

        The relative order of all retained beads is preserved.

        Parameters
        ----------
        beads_to_keep : Container[T]
            Beads to *not* remove from the bracelet.

        Returns
        -------
        Self
            The bracelet with all beads not in `beads_to_keep` removed.

        See Also
        --------
        :meth:`Bracelet.without_bead`,
        :meth:`Bracelet.without_beads`,
        :meth:`Bracelet.collapsed`

        Examples
        --------
        >>> Bracelet(0, 1, 1, 2, 0, 3, 4, 3, 0, 5).restrict_beads([1, 3])
        Br(1, 1, 3, 3)
        >>> Bracelet(5, 2, 3, 0, 4, 1).restrict_beads(Bracelet(0, 1, 1, 6))
        Br(0, 1)
        """
        return type(self).from_iterable(b for b in self if b in beads_to_keep)

    def collapsed(self) -> Self:
        """Return this bracelet with each maximal cyclic run of identical beads reduced to one bead.

        Returns
        -------
        Self
            The bracelet with consecutive repetitions removed.

        See Also
        --------
        :meth:`Bracelet.without_bead`,
        :meth:`Bracelet.without_beads,
        :meth:`Bracelet.restrict_beads`

        Examples
        --------
        >> > Bracelet(0, 1, 1, 2, 3, 3, 3).collapsed()
        Br(0, 1, 2, 3)
        >> > Bracelet(0, 0, 1, 2, 0, 0).collapsed()
        Br(1, 2, 0)
        >> > Bracelet(0, 0, 0, 0).collapsed()
        Br(0)
        """
        # If all beads are identical then exactly one should be retained
        if len(set(self)) == 1:
            return type(self)(self[0])

        # Otherwise iterate through the beads and only keep those which are distinct
        # from their (cyclic) predecessor
        return type(self).from_iterable(b for i, b in enumerate(self) if b != self[i-1])
