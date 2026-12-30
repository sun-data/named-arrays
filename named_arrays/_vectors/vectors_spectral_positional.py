from __future__ import annotations
from typing import Type, TypeVar, Sequence
import dataclasses
import numpy as np
import named_arrays as na

__all__ = [
    "AbstractSpectralPositionalVectorArray",
    "SpectralPositionalVectorArray",
    "AbstractImplicitSpectralPositionalVectorArray",
    "AbstractParameterizedSpectralPositionalVectorArray",
    "AbstractSpectralPositionalVectorSpace",
    "SpectralPositionalVectorLinearSpace",
]

PositionT = TypeVar("PositionT", bound=na.ArrayLike)
WavelengthT = TypeVar("WavelengthT", bound=na.ScalarLike)


@dataclasses.dataclass(eq=False, repr=False)
class AbstractSpectralPositionalVectorArray(
    na.AbstractPositionalVectorArray,
    na.AbstractSpectralVectorArray,
):

    @property
    def type_abstract(self) -> Type[na.AbstractArray]:
        return AbstractSpectralPositionalVectorArray

    @property
    def type_explicit(self) -> Type[SpectralPositionalVectorArray]:
        return SpectralPositionalVectorArray

    @property
    def type_matrix(self) -> Type[na.SpectralPositionalMatrixArray]:
        return na.SpectralPositionalMatrixArray

    @property
    def spectral_positional(self) -> "SpectralPositionalVectorArray":
        """
        This vector as a plain :class:`SpectralPositionalVectorArray`,
        exposing only its wavelength and position.

        The same property on other wavelength-and-position vectors, such as
        :class:`~named_arrays.AbstractDopplerPositionalVectorArray`, projects
        onto this representation, so a caller can accept either type and
        normalize it with a single property access.
        """
        return SpectralPositionalVectorArray(
            wavelength=self.wavelength,
            position=self.position,
        )

    def volume_cell(self, axis: None | str | Sequence[str]) -> na.AbstractScalar:
        """
        The volume of each voxel of the logically-rectangular grid formed by
        this array: the wavelength bin width times the area of each position
        cell.

        The wavelength and position axes are determined from `axis` by which
        component of this array they belong to, so their order does not matter.

        The volumes of a grid are positive whichever way round the grid is:
        whichever of the two position axes the arrays are stored along first,
        and whether the wavelength and the position increase or decrease
        along their axes.
        The area which :meth:`Cartesian2dVectorArray.volume_cell` gives has a
        sign instead, set by the order its two axes are given in.

        A voxel which is folded back over its neighbors has a volume of the
        opposite sign to theirs, so that the volumes still add up to what the
        grid covers.
        The sign is chosen once for each grid for that reason, and not for
        each voxel.

        Which way round a grid is, is the way most of its voxels are.
        It is not the sign of the total, which a few large voxels the other
        way round, such as those across the seam of a grid of longitudes that
        wraps, would decide for all of the others.
        A grid with as many voxels one way round as the other is left as it
        is.

        Parameters
        ----------
        axis
            The grid axes: the axis of changing wavelength together with the two
            axes of changing position.
            If :obj:`None`, all the axes of this array are used.
        """
        axis = na.axis_normalized(self, axis)

        shape_wavelength = na.shape(self.wavelength)
        shape_position = na.shape(self.position)

        # split `axis` by which component each axis belongs to, ordering each
        # group by the component's own axes so the result does not depend on the
        # order in which the axes were given.
        axis_wavelength = tuple(a for a in shape_wavelength if a in axis)
        axis_position = tuple(
            a for a in shape_position if a in axis and a not in shape_wavelength
        )

        volume_wavelength = self.wavelength.volume_cell(axis_wavelength)
        volume_position = na.as_named_array(self.position.volume_cell(axis_position))

        # if the position varies with wavelength, its cell area spans the
        # wavelength edges; collapse it onto the wavelength cell centers so it
        # aligns with the wavelength bin widths.
        for a in axis_wavelength:
            if a in na.shape(volume_position):
                volume_position = volume_position.cell_centers(a)

        volume = volume_wavelength * volume_position

        # The area has the sign of the order which the position axes are
        # stored in, since that is the order they were given in above, so the
        # same grid stored the other way round would have the opposite sign.
        # Which way round each grid is comes from a count of its voxels each
        # way round, which leaves out those whose volume is not finite.  A
        # grid whose voxels are all alike along an axis, such as a linear
        # space, can have one volume for all of them, which then does not
        # have that axis to count along.
        shape_volume = na.shape(volume)
        axis_volume = tuple(
            a for a in axis_wavelength + axis_position if a in shape_volume
        )
        finite = np.isfinite(volume)
        num_negative = finite & (volume < 0)
        num_positive = finite & (volume > 0)
        if axis_volume:
            num_negative = np.sum(num_negative, axis=axis_volume)
            num_positive = np.sum(num_positive, axis=axis_volume)
        sign = np.where(num_negative > num_positive, -1, 1)

        return volume * sign


@dataclasses.dataclass(eq=False, repr=False)
class SpectralPositionalVectorArray(
    AbstractSpectralPositionalVectorArray,
    na.PositionalVectorArray[PositionT],
    na.SpectralVectorArray[WavelengthT],
):
    pass


@dataclasses.dataclass(eq=False, repr=False)
class AbstractImplicitSpectralPositionalVectorArray(
    AbstractSpectralPositionalVectorArray,
    na.AbstractImplicitPositionalVectorArray,
    na.AbstractImplicitSpectralVectorArray,
):
    pass


@dataclasses.dataclass(eq=False, repr=False)
class AbstractParameterizedSpectralPositionalVectorArray(
    AbstractImplicitSpectralPositionalVectorArray,
    na.AbstractParameterizedVectorArray,
):
    pass


@dataclasses.dataclass(eq=False, repr=False)
class AbstractSpectralPositionalVectorSpace(
    AbstractParameterizedSpectralPositionalVectorArray,
    na.AbstractVectorSpace,
):
    pass


@dataclasses.dataclass(eq=False, repr=False)
class SpectralPositionalVectorLinearSpace(
    AbstractSpectralPositionalVectorSpace,
    na.AbstractVectorLinearSpace,
):
    pass
