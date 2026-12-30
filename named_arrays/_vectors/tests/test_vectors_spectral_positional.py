from typing import Mapping
import pytest
import numpy as np
import astropy.units as u
import named_arrays as na
from ..cartesian.tests import test_vectors_cartesian

_num_x = test_vectors_cartesian._num_x
_num_y = test_vectors_cartesian._num_y
_num_z = test_vectors_cartesian._num_z
_num_distribution = test_vectors_cartesian._num_distribution


def _spectral_positional_arrays() -> list[na.SpectralPositionalVectorArray]:
    return [
        # a separable 3d grid: wavelength along "y", position along "x" and "z".
        na.SpectralPositionalVectorArray(
            wavelength=na.linspace(400, 600, axis="y", num=_num_y) * u.nm,
            position=na.Cartesian2dVectorArray(
                x=na.linspace(1, 2, axis="x", num=_num_x),
                y=na.linspace(3, 4, axis="z", num=_num_z),
            ) * u.mm,
        ),
        # a 3d grid whose position also varies with wavelength.
        na.SpectralPositionalVectorArray(
            wavelength=na.linspace(400, 600, axis="y", num=_num_y) * u.nm,
            position=na.Cartesian2dVectorArray(
                x=na.linspace(1, 2, axis="x", num=_num_x)
                + na.linspace(0, 0.1, axis="y", num=_num_y),
                y=na.linspace(3, 4, axis="z", num=_num_z),
            ) * u.mm,
        ),
    ]


def _spectral_positional_arrays_2() -> list[na.SpectralPositionalVectorArray]:
    return [
        na.SpectralPositionalVectorArray(
            wavelength=400 * u.nm,
            position=na.Cartesian2dVectorArray(3, 4) * u.m,
        ),
        na.SpectralPositionalVectorArray(
            wavelength=na.NormalUncertainScalarArray(400 * u.nm, width=1 * u.nm),
            position=na.Cartesian2dVectorArray(
                x=na.NormalUncertainScalarArray(3, width=1) * u.m,
                y=na.NormalUncertainScalarArray(4, width=1) * u.m,
            )
        )
    ]


def _spectral_positional_items() -> list[na.AbstractArray | Mapping[str, int | slice | na.AbstractArray]]:
    return [
        dict(y=0),
        dict(y=slice(0, 1)),
        dict(y=na.ScalarArrayRange(0, 2, axis='y')),
    ]


class AbstractTestAbstractSpectralPositionalVectorArray(
    test_vectors_cartesian.AbstractTestAbstractCartesianVectorArray,
):

    @pytest.mark.parametrize(
        argnames='item',
        argvalues=_spectral_positional_items()
    )
    def test__getitem__(
            self,
            array: na.AbstractSpectralVectorArray,
            item: Mapping[str, int | slice | na.AbstractArray] | na.AbstractArray
    ):
        super().test__getitem__(array=array, item=item)

    def test_volume_cell(self, array: na.AbstractSpectralPositionalVectorArray):
        axis = tuple(na.shape(array))
        result = array.volume_cell(axis)

        # the volume is a scalar with one fewer cell along each grid axis
        assert isinstance(na.as_named_array(result), na.AbstractScalar)
        for ax in na.shape(array):
            assert na.shape(result)[ax] == na.shape(array)[ax] - 1
        assert np.all(result > 0 * na.unit_normalized(result))

        # the wavelength and position axes are inferred from the array, so the
        # order in which they are given does not matter
        assert np.all(result == array.volume_cell(tuple(reversed(axis))))

    def test_volume_cell_stored_order(
        self, array: na.AbstractSpectralPositionalVectorArray
    ):
        axis = tuple(na.shape(array))
        expected = array.volume_cell(axis)

        # the same grid, with the arrays of its position stored along their
        # axes in the opposite order
        array = array.explicit
        position = array.position
        shape = dict(reversed(na.shape(position).items()))
        array_stored = na.SpectralPositionalVectorArray(
            wavelength=array.wavelength,
            position=na.Cartesian2dVectorArray(
                x=na.broadcast_to(position.x, shape),
                y=na.broadcast_to(position.y, shape),
            ),
        )
        assert tuple(na.shape(array_stored.position)) == tuple(shape)

        assert np.allclose(array_stored.volume_cell(axis), expected)

    @pytest.mark.parametrize("axis_reversed", ["x", "y", "z"])
    def test_volume_cell_reversed(
        self,
        array: na.AbstractSpectralPositionalVectorArray,
        axis_reversed: str,
    ):
        axis = tuple(na.shape(array))
        expected = array.volume_cell(axis)

        # the same grid, with its wavelength or its position running the other
        # way along one of its axes
        reverse = {axis_reversed: slice(None, None, -1)}
        result = array.explicit[reverse].volume_cell(axis)

        assert np.allclose(result, expected[reverse])

    def test_spectral_positional(
        self, array: na.AbstractSpectralPositionalVectorArray
    ):
        result = array.spectral_positional
        assert isinstance(result, na.SpectralPositionalVectorArray)
        assert np.all(result.wavelength == array.wavelength)
        assert np.all(result.position == array.position)

    @pytest.mark.parametrize('array_2', _spectral_positional_arrays_2())
    class TestUfuncBinary(
        test_vectors_cartesian.AbstractTestAbstractCartesianVectorArray.TestUfuncBinary
    ):
        pass

    @pytest.mark.parametrize('array_2', _spectral_positional_arrays_2())
    class TestMatmul(
        test_vectors_cartesian.AbstractTestAbstractCartesianVectorArray.TestMatmul,
    ):
        pass

    class TestArrayFunctions(
        test_vectors_cartesian.AbstractTestAbstractCartesianVectorArray.TestArrayFunctions,
    ):

        @pytest.mark.parametrize("array_2", _spectral_positional_arrays_2())
        class TestStackLikeFunctions(
            test_vectors_cartesian.AbstractTestAbstractCartesianVectorArray.TestArrayFunctions.TestStackLikeFunctions,
        ):
            pass

        @pytest.mark.parametrize("array_2", _spectral_positional_arrays_2())
        class TestAsArrayLikeFunctions(
            test_vectors_cartesian.AbstractTestAbstractCartesianVectorArray.TestArrayFunctions.TestAsArrayLikeFunctions,
        ):
            pass

        @pytest.mark.parametrize(
            argnames='where',
            argvalues=[
                np._NoValue,
                True,
                na.ScalarArray(True),
            ]
        )
        class TestReductionFunctions(
            test_vectors_cartesian.AbstractTestAbstractCartesianVectorArray.TestArrayFunctions.TestReductionFunctions,
        ):
            pass

        @pytest.mark.parametrize(
            argnames='q',
            argvalues=[
                .25,
                25 * u.percent,
                na.ScalarLinearSpace(.25, .75, axis='q', num=3, endpoint=True),
            ]
        )
        class TestPercentileLikeFunctions(
            test_vectors_cartesian.AbstractTestAbstractCartesianVectorArray.TestArrayFunctions
            .TestPercentileLikeFunctions,
        ):
            pass

    class TestNamedArrayFunctions(
        test_vectors_cartesian.AbstractTestAbstractCartesianVectorArray.TestNamedArrayFunctions,
    ):
        @pytest.mark.skip
        class TestPltPlotLikeFunctions(
            test_vectors_cartesian.AbstractTestAbstractCartesianVectorArray.TestNamedArrayFunctions
            .TestPltPlotLikeFunctions,
        ):
            pass


@pytest.mark.parametrize(
    argnames="wavelength",
    argvalues=[
        na.linspace(500, 600, axis="w", num=3) * u.nm,
        na.ScalarLinearSpace(500 * u.nm, 600 * u.nm, axis="w", num=3),
    ],
)
@pytest.mark.parametrize("descending", [False, True])
def test_volume_cell_linear_space(
    wavelength: na.AbstractScalar,
    descending: bool,
):
    # a grid whose position is a linear space, which has one area for all of
    # its cells, so that the volume does not have the axes of the position,
    # and has no axes at all if the wavelength is a linear space as well
    start, stop = 0 * u.mm, 4 * u.mm
    if descending:
        start, stop = stop, start
    array = na.SpectralPositionalVectorArray(
        wavelength=wavelength,
        position=na.Cartesian2dVectorLinearSpace(
            start=na.Cartesian2dVectorArray(start, 0 * u.mm),
            stop=na.Cartesian2dVectorArray(stop, 2 * u.mm),
            axis=na.Cartesian2dVectorArray("x", "y"),
            num=na.Cartesian2dVectorArray(5, 3),
        ),
    )

    result = array.volume_cell(("w", "x", "y"))

    assert "x" not in na.shape(result)
    assert np.allclose(result, 50 * u.nm * u.mm**2)


@pytest.mark.parametrize("y_first", [False, True])
@pytest.mark.parametrize("axis_reversed", [None, "w", "x", "y"])
def test_volume_cell_folded(y_first: bool, axis_reversed: None | str):
    # a grid whose position steps backward along "x" for one cell, stored
    # with either of its position axes first
    x = na.ScalarArray(np.array([0, 1, 2, 1.5, 3, 4]), axes="x") * u.mm
    y = na.linspace(0, 2, axis="y", num=3) * u.mm
    shape = dict(y=3, x=6) if y_first else dict(x=6, y=3)
    array = na.SpectralPositionalVectorArray(
        wavelength=na.linspace(500, 600, axis="w", num=3) * u.nm,
        position=na.Cartesian2dVectorArray(
            x=na.broadcast_to(x, shape),
            y=na.broadcast_to(y, shape),
        ),
    )
    assert tuple(na.shape(array.position)) == tuple(shape)

    # the volume of the voxels along "x", which is negative where the grid is
    # folded back, so that the total is the volume which the grid covers
    expected = na.ScalarArray(np.array([50, 50, -25, 75, 50]), axes="x")
    expected = expected * u.nm * u.mm**2

    # the same grid, running the other way along one of its axes
    if axis_reversed is not None:
        reverse = {axis_reversed: slice(None, None, -1)}
        array = array[reverse]
        expected = expected[reverse]

    result = array.volume_cell(("w", "x", "y"))

    assert np.allclose(result, expected)
    assert np.allclose(result.sum(), 100 * u.nm * 4 * u.mm * 2 * u.mm)


@pytest.mark.parametrize("y_first", [False, True])
@pytest.mark.parametrize("axis_reversed", [None, "w", "x", "y"])
def test_volume_cell_seam(y_first: bool, axis_reversed: None | str):
    # a grid of longitudes which wraps from 350 back to 0, so that the one
    # line of cells across the seam outweighs all of the others
    longitude = np.concatenate([np.arange(300, 351, 10), np.arange(0, 61, 10)])
    x = na.ScalarArray(longitude, axes="x") * u.deg
    y = na.linspace(-30, 30, axis="y", num=7) * u.deg
    shape = dict(y=7, x=13) if y_first else dict(x=13, y=7)
    array = na.SpectralPositionalVectorArray(
        wavelength=na.linspace(500, 600, axis="w", num=3) * u.nm,
        position=na.Cartesian2dVectorArray(
            x=na.broadcast_to(x, shape),
            y=na.broadcast_to(y, shape),
        ),
    )

    # the volume of the voxels along "x", which is negative across the seam
    expected = np.full(12, 5000)
    expected[5] = -175000
    expected = na.ScalarArray(expected, axes="x") * u.nm * u.deg**2

    # the same grid, running the other way along one of its axes
    if axis_reversed is not None:
        reverse = {axis_reversed: slice(None, None, -1)}
        array = array[reverse]
        expected = expected[reverse]

    result = array.volume_cell(("w", "x", "y"))

    assert np.allclose(result, expected)


@pytest.mark.parametrize("y_first", [False, True])
def test_volume_cell_infinite(y_first: bool):
    # a grid which is at infinity outside of a wedge, so that only one voxel
    # has a finite volume and the three which are infinite outnumber it
    shape = dict(y=4, x=4) if y_first else dict(x=4, y=4)
    x = na.broadcast_to(na.linspace(0, 3, axis="x", num=4), shape).explicit
    y = na.broadcast_to(na.linspace(1, 4, axis="y", num=4), shape).explicit
    y = y.copy()
    y[dict(x=slice(None, 2), y=slice(2, None))] = -np.inf
    y[dict(x=slice(2, None), y=slice(1, None))] = -np.inf
    array = na.SpectralPositionalVectorArray(
        wavelength=na.linspace(500, 600, axis="w", num=2) * u.nm,
        position=na.Cartesian2dVectorArray(x, y) * u.mm,
    )

    with np.errstate(invalid="ignore"):
        result = array.volume_cell(("w", "x", "y"))

    finite = np.isfinite(result)

    assert finite.sum() == 1
    assert np.isinf(result).sum() == 3
    assert np.allclose(result[finite], 100 * u.nm * u.mm**2)


@pytest.mark.parametrize("array", _spectral_positional_arrays())
class TestSpectralPositionalVectorArray(
    AbstractTestAbstractSpectralPositionalVectorArray,
    test_vectors_cartesian.AbstractTestAbstractExplicitCartesianVectorArray,
):
    @pytest.mark.parametrize(
        argnames="item",
        argvalues=[
            dict(y=0),
            dict(y=slice(None)),
        ],
    )
    @pytest.mark.parametrize(
        argnames="value",
        argvalues=[
            700 * u.nm,
        ]
    )
    def test__setitem__(
            self,
            array: na.ScalarArray,
            item: dict[str, int | slice | na.ScalarArray] | na.ScalarArray,
            value: float | na.ScalarArray
    ):
        super().test__setitem__(array=array, item=item, value=value)


class AbstractTestAbstractImplicitSpectralPositionalVectorArray(
    AbstractTestAbstractSpectralPositionalVectorArray,
    test_vectors_cartesian.AbstractTestAbstractImplicitCartesianVectorArray,
):
    pass


class AbstractTestAbstractParameterizedSpectralPositionalVectorArray(
    AbstractTestAbstractImplicitSpectralPositionalVectorArray,
    test_vectors_cartesian.AbstractTestAbstractParameterizedCartesianVectorArray,
):
    pass


class AbstractTestAbstractSpectralPositionalVectorSpace(
    AbstractTestAbstractParameterizedSpectralPositionalVectorArray,
    test_vectors_cartesian.AbstractTestAbstractCartesianVectorSpace,
):
    pass


def _spectral_positional_linear_spaces() -> list[na.SpectralPositionalVectorLinearSpace]:
    return [
        na.SpectralPositionalVectorLinearSpace(
            start=na.SpectralPositionalVectorArray(
                wavelength=400 * u.nm,
                position=na.Cartesian2dVectorArray(1, 3) * u.mm,
            ),
            stop=na.SpectralPositionalVectorArray(
                wavelength=600 * u.nm,
                position=na.Cartesian2dVectorArray(2, 4) * u.mm,
            ),
            axis=na.SpectralPositionalVectorArray(
                wavelength="y",
                position=na.Cartesian2dVectorArray("x", "z"),
            ),
            num=na.SpectralPositionalVectorArray(
                wavelength=_num_y,
                position=na.Cartesian2dVectorArray(_num_x, _num_z),
            ),
        )
    ]


@pytest.mark.parametrize("array", _spectral_positional_linear_spaces())
class TestSpectralPositionalVectorLinearSpace(
    AbstractTestAbstractSpectralPositionalVectorSpace,
    test_vectors_cartesian.AbstractTestAbstractCartesianVectorLinearSpace,
):
    pass
