from __future__ import annotations
from typing import Mapping, Type, Sequence, Callable
import pytest
import numpy as np
import matplotlib
import scipy.stats
import astropy.units as u
import astropy.visualization
import named_arrays as na
from ... import tests

__all__ = [
    'AbstractTestAbstractScalar',
    'AbstractTestAbstractScalarArray',
    'TestScalarArray',
    'TestScalarArrayCreation',
    'AbstractTestAbstractParameterizedScalarArray',
]

_num_x = tests.test_core.num_x
_num_y = tests.test_core.num_y
_num_distribution = tests.test_core.num_distribution


def _scalar_arrays():
    arrays_numeric = [
        na.ScalarArray(4),
        na.ScalarArray(5.),
        na.ScalarArray(10 * (np.random.random((_num_y, )) - 0.5), axes=('y', )),
        na.ScalarArray(10 * (np.random.random((_num_x, _num_y)) - 0.5), axes=('x', 'y')),
    ]
    units = [1, u.mm]
    arrays_numeric = [na.ScalarArray(array.ndarray * unit, array.axes) for array in arrays_numeric for unit in units]
    arrays_bool = [
        na.ScalarArray(np.random.choice([True, False], size=_num_y), axes=('y', )),
        na.ScalarArray(np.random.choice([True, False], size=(_num_x, _num_y)), axes=('x', 'y'))
    ]
    arrays_bool[0][dict(y=0)] = True
    arrays_bool[1][dict(x=0, y=0)] = True
    return arrays_numeric + arrays_bool


def _scalar_arrays_2():
    arrays_numeric = [
        6,
        na.ScalarArray(8),
        na.ScalarArray(10 * (np.random.random((_num_y,)) - 0.5), axes = ('y', )),
        na.ScalarArray(10 * (np.random.random((_num_y, _num_x)) - 0.5), axes=('y', 'x')),
    ]
    units = [1, u.m]
    arrays_numeric = [array * unit for array in arrays_numeric for unit in units]
    arrays_bool = [
        na.ScalarArray(np.random.choice([True, False], size=_num_y), axes=('y', )),
        na.ScalarArray(np.random.choice([True, False], size=(_num_y, _num_x)), axes=('y', 'x'))
    ]
    return [None] + arrays_numeric + arrays_bool


def _scalar_arrays_2_plot():
    """A subset of :func:`_scalar_arrays_2` used as coordinates in plotting tests."""
    return [
        None,
        6,
        na.ScalarArray(8) * u.m,
        na.ScalarArray(10 * (np.random.random((_num_y,)) - 0.5), axes=('y', )) * u.m,
        na.ScalarArray(10 * (np.random.random((_num_y, _num_x)) - 0.5), axes=('y', 'x')),
    ]


@pytest.mark.parametrize('value', _scalar_arrays_2())
def test_as_named_array(value: bool | int | float | complex | str | u.Quantity | na.AbstractArray):
    result = na.as_named_array(value)
    assert isinstance(result, na.AbstractArray)


class AbstractTestAbstractScalar(
    tests.test_core.AbstractTestAbstractArray,
):

    def test_dtype(self, array: na.AbstractScalar):
        assert array.dtype == array.explicit.dtype
        assert isinstance(array.dtype, np.dtype)

    def test_unit(self, array: na.AbstractScalar):
        assert array.unit == array.explicit.unit
        unit = array.unit
        if unit is not None:
            assert isinstance(unit, u.UnitBase)

    def test_unit_normalized(self, array: na.AbstractScalar):
        assert array.unit_normalized == array.explicit.unit_normalized
        if array.unit is None:
            assert array.unit_normalized == u.dimensionless_unscaled
        else:
            assert array.unit_normalized == array.unit

    @pytest.mark.parametrize('dtype', [int, float])
    def test_astype(self, array: na.AbstractScalar, dtype: Type):
        super().test_astype(array=array, dtype=dtype)
        array_new = array.astype(dtype)
        assert array_new.dtype == dtype

    @pytest.mark.parametrize('unit', [u.m, u.s])
    def test_to(self, array: na.AbstractScalar, unit: None | u.UnitBase):
        super().test_to(array=array, unit=unit)
        if isinstance(array.unit, u.UnitBase) and array.unit.is_equivalent(unit):
            array_new = array.to(unit)
            assert array_new.unit == unit
        else:
            with pytest.raises(u.UnitConversionError):
                array.to(unit)

    def test_length(self, array: na.AbstractScalar):
        super().test_length(array=array)
        if not np.issubdtype(array.dtype, np.number):
            with pytest.raises(ValueError):
                array.length
            return

        length = array.length
        assert isinstance(length, (int, float, np.ndarray, na.AbstractScalar))
        assert np.all(length >= 0)

    @pytest.mark.parametrize(
        argnames="axis",
        argvalues=[
            None,
            "x",
            "y",
            ("y", ),
            ("x", "y"),
        ]
    )
    def test_volume_cell(
            self,
            array: na.AbstractArray,
            axis: None | str | Sequence[str],
    ):
        axis_ = na.axis_normalized(array, axis)

        if not set(axis_).issubset(array.axes):
            with pytest.raises(ValueError):
                array.volume_cell(axis)
            return

        if len(axis_) != 1:
            with pytest.raises(ValueError):
                array.volume_cell(axis)
            return

        result = array.volume_cell(axis)
        shape_result = na.shape(result)

        for ax in array.shape:
            if ax in shape_result:
                if ax in axis_:
                    assert shape_result[ax] == array.shape[ax] - 1
                else:
                    assert shape_result[ax] == array.shape[ax]

        assert isinstance(na.as_named_array(result), na.AbstractScalar)

    def test_mean_trimmed(
            self,
            array: na.AbstractArray,
    ):
        assert np.array_equal(array.mean_trimmed(), na.mean_trimmed(array))

    def test__bool__(self, array: na.AbstractScalarArray):
        if array.shape or array.unit is not None:
            with pytest.raises(
                expected_exception=ValueError,
                match=r"(Quantity truthiness is ambiguous, .*)"
                      r"|(The truth value of an array with more than one element is ambiguous. .*)"
            ):
                bool(array)
            return

        result = bool(array)
        assert isinstance(result, bool)

    class TestMatmul(
        tests.test_core.AbstractTestAbstractArray.TestMatmul,
    ):

        def test_matmul(
                self,
                array: None | bool | int | float | complex | str | na.AbstractArray,
                array_2: None | bool | int | float | complex | str | na.AbstractArray,
        ):
            result = np.matmul(array, array_2)

            if array is None or array_2 is None:
                assert result is None
                return

            result_expected = np.multiply(array, array_2)

            out = 0 * array * array_2
            result_out = np.matmul(array, array_2, out=out)

            assert np.all(result == result_expected)
            assert np.all(result == result_out)
            assert result_out is out

    class TestArrayFunctions(
        tests.test_core.AbstractTestAbstractArray.TestArrayFunctions,
    ):

        @pytest.mark.parametrize(
            argnames="kth",
            argvalues=[
                2,
            ]
        )
        @pytest.mark.parametrize(
            argnames="axis",
            argvalues=["y",],
        )
        def test_partition(
            self,
            array: na.AbstractScalar,
            kth: int | Sequence[int],
            axis: str,
        ):
            if axis not in array.shape:
                with pytest.raises(ValueError):
                    np.partition(
                        a=array,
                        kth=kth,
                        axis=axis,
                    )
                return

            result = np.partition(
                a=array,
                kth=kth,
                axis=axis,
            )

            if isinstance(kth, int):
                kth = [kth]

            for k in kth:
                result_lower = result[{axis: slice(None, k)}].mean(axis)
                result_upper = result[{axis: slice(k, None)}].mean(axis)
                assert np.all(result_lower <= result_upper)

    class TestNamedArrayFunctions(
        tests.test_core.AbstractTestAbstractArray.TestNamedArrayFunctions,
    ):

        @pytest.mark.parametrize(
            argnames="x2",
            argvalues=[
                na.ScalarArray(
                    ndarray=np.linspace(-3, 3, 2 * _num_y).reshape(_num_y, 2) * u.s,
                    axes=("y", "z"),
                ),
                na.ScalarArray(np.linspace(-1, 1, _num_y), axes="y"),
                na.ScalarArray(np.array([[2.0, -1.0]]), axes=("y", "z")),
                na.UncertainScalarArray(
                    nominal=na.ScalarArray(
                        ndarray=np.linspace(-1, 1, 2 * _num_y).reshape(_num_y, 2),
                        axes=("y", "z"),
                    ),
                    distribution=na.ScalarArray(
                        ndarray=np.linspace(-2, 2, _num_distribution * _num_y * 2).reshape(
                            _num_distribution, _num_y, 2
                        ),
                        axes=("_distribution", "y", "z"),
                    ),
                ),
            ],
        )
        @pytest.mark.parametrize(
            argnames="axis",
            argvalues=[
                "y",
                ("x", "y"),
            ],
        )
        class TestVecdot:
            def test_vecdot(
                self,
                array: na.AbstractScalar,
                x2: na.AbstractScalar,
                axis: str | tuple[str, ...],
            ) -> None:
                axes = (axis,) if isinstance(axis, str) else axis
                if not set(axes).issubset(na.shape_broadcasted(array, x2)):
                    with pytest.raises(ValueError, match="is not an axis of either"):
                        na.vecdot(array, x2, axis=axis)
                    return

                result = na.vecdot(array, x2, axis=axis)
                expected = (np.conj(array) * x2).sum(axis)

                assert type(result) is type(expected.explicit)
                assert na.shape(result) == na.shape(expected)
                assert na.unit(result) == na.unit(expected)
                assert np.allclose(result, expected)

        @pytest.mark.parametrize(
            argnames="bins",
            argvalues=[
                dict(hist_x=11),
                na.linspace(-1, 1, axis="hist", num=11),
            ],
        )
        class TestHistogram(
            tests.test_core.AbstractTestAbstractArray.TestNamedArrayFunctions.TestHistogram,
        ):
            pass

        @pytest.mark.parametrize(
            argnames="bins,min,max",
            argvalues=[
                (
                    dict(hx=11, hy=12),
                    -100,
                    100,
                ),
                (
                    dict(hx=11, hy=12),
                    None,
                    None,
                ),
                (
                    na.Cartesian2dVectorArray(
                        x=na.linspace(-100, 100, axis="hx", num=11),
                        y=na.linspace(-100, 100, axis="hy", num=11),
                    ),
                    None,
                    None,
                )
            ]
        )
        @pytest.mark.parametrize(
            argnames="axis",
            argvalues=[
                None,
                "y",
            ]
        )
        @pytest.mark.parametrize(
            argnames="weights",
            argvalues=[
                None,
            ]
        )
        class TestHistogram2d:
            def test_histogram2d(
                self,
                array: na.AbstractScalar,
                bins: dict[str, int] | na.AbstractCartesian2dVectorArray,
                axis: None | str | Sequence[str],
                min: None | na.AbstractScalarArray | na.AbstractCartesian2dVectorArray,
                max: None | na.AbstractScalarArray | na.AbstractCartesian2dVectorArray,
                weights: None | na.AbstractScalarArray,
            ):
                if not array.shape:
                    return

                if isinstance(bins, na.AbstractCartesian2dVectorArray):
                    bins = bins * array.unit_normalized
                if min is not None:
                    min = min * array.unit_normalized
                if max is not None:
                    max = max * array.unit_normalized

                result = na.histogram2d(
                    x=array,
                    y=array,
                    bins=bins,
                    axis=axis,
                    min=min,
                    max=max,
                    weights=weights,
                )

                assert np.all(result.outputs >= 0)
                assert result.outputs.sum() > 0

                unit = array.unit_normalized
                unit_weights = na.unit_normalized(weights)
                assert result.inputs.x.unit_normalized.is_equivalent(unit)
                assert result.inputs.y.unit_normalized.is_equivalent(unit)
                assert result.outputs.unit_normalized.is_equivalent(unit_weights)

        @pytest.mark.parametrize(
            argnames="edges",
            argvalues=[
                None,
                na.linspace(-1, 1, axis="y", num=_num_y + 1)
            ]
        )
        @pytest.mark.parametrize(
            argnames="ax",
            argvalues=[
                None,
                na.plt.subplots(axis_rows="x", nrows=_num_x)[1],
            ],
        )
        @pytest.mark.parametrize(
            argnames="axis",
            argvalues=[
                None,
                "y",
            ],
        )
        class TestPltStairs:
            def test_plt_stairs(
                self,
                array: na.AbstractScalar,
                edges: None | na.AbstractScalar,
                ax: None | matplotlib.axes.Axes,
                axis: bool | str,
            ):
                if edges is None:
                    args = (array, )
                else:
                    args = (edges, array)

                kwargs = dict(
                    ax=ax,
                    axis=axis,
                )

                if axis is None:
                    if len(na.shape(array)) != 1:
                        with pytest.raises(ValueError):
                            na.plt.stairs(*args, **kwargs)
                        return
                else:
                    if axis not in na.shape(array):
                        with pytest.raises(ValueError):
                            na.plt.stairs(*args, **kwargs)
                        return

                with astropy.visualization.quantity_support():
                    result = na.plt.stairs(*args, **kwargs)

                assert isinstance(result, na.AbstractArray)
                assert result.dtype == matplotlib.artist.Artist


class AbstractTestAbstractScalarArray(
    AbstractTestAbstractScalar,
):

    def test_ndarray(self, array: na.AbstractScalarArray):
        assert isinstance(array.ndarray, (int, float, complex, str, np.ndarray))

    def test_to_xarray(self, array: na.AbstractScalarArray):
        xarray = array.to_xarray
        assert np.all(xarray.data == array.ndarray)
        assert set(xarray.dims) == set(array.axes)

    @pytest.mark.parametrize("size", [1, 3])
    def test_filter_median(self, array: na.AbstractScalarArray, size: int):
        shape_kernel = {axis: size for axis in array.shape}
        result = array.filter_median(shape_kernel)
        assert isinstance(result, na.ScalarArray)
        assert result.shape == array.shape
        assert result.unit == array.unit
        if size == 1:
            assert np.all(result == array)

    def test_from_xarray(self, array: na.AbstractScalarArray):
        xarray = array.to_xarray
        scalar_array = na.ScalarArray.from_xarray(xarray)
        assert np.all(scalar_array.ndarray == array.ndarray)
        assert set(scalar_array.axes) == set(array.axes)

    def test_axes(self, array: na.AbstractScalarArray):
        super().test_axes(array)
        assert len(array.axes) == np.ndim(array.ndarray)

    def test_size(self, array: na.AbstractScalarArray):
        super().test_size(array)
        assert array.size == np.size(array.ndarray)

    @pytest.mark.parametrize('index', [1, ~0])
    def test_change_axis_index(self, array: na.ScalarArray, index: int):
        axis = 'x'
        if axis in array.axes:
            result = array.change_axis_index(axis, index)
            assert result.axes.index(axis) == (index % array.ndim)
        else:
            with pytest.raises(KeyError):
                array.change_axis_index(axis, index)

    @pytest.mark.parametrize(
        argnames='item',
        argvalues=[
            dict(y=0),
            dict(y=np.int64(0)),
            dict(y=slice(0,1)),
            dict(y=na.ScalarArray(np.array([0, 1]), axes=('y', ))),
            na.ScalarLinearSpace(0, 1, axis='y', num=_num_y) > 0.5,
        ]
    )
    def test__getitem__(
            self,
            array: na.AbstractScalarArray,
            item: Mapping[str, int | slice | na.AbstractArray] | na.AbstractArray
    ):
        super().test__getitem__(array=array, item=item)

        if isinstance(item, dict):
            result = array[item]
            item_expected = [Ellipsis]
            for axis in item:
                if axis in array.axes:
                    if isinstance(item[axis], na.AbstractArray):
                        item_expected.append(item[axis].ndarray)
                    else:
                        item_expected.append(item[axis])
            item_expected = tuple(item_expected)
        else:
            if array.shape:
                result = array[item]
                item_expected = (Ellipsis, item.ndarray)
            else:
                with pytest.raises(ValueError):
                    array[item]
                return

        assert isinstance(result, na.AbstractArray)

        if len(item_expected) > 1:
            result_expected = array.ndarray[item_expected]
        else:
            result_expected = array

        if 'y' in result.axes:
            result = result.change_axis_index('y', ~0)
        assert np.all(result.ndarray == result_expected)

    @pytest.mark.parametrize(
        argnames='item',
        argvalues=[
            dict(
                y=na.UncertainScalarArray(
                    nominal=na.ScalarArray(np.array([0, 1]), axes=('y',)),
                    distribution=na.ScalarArray(
                        ndarray=np.array([[0, ], [1, ]]),
                        axes=('y', na.UncertainScalarArray.axis_distribution),
                    )
                ),
                _distribution=na.UncertainScalarArray(
                    nominal=None,
                    distribution=na.ScalarArray(
                        ndarray=np.array([[0], [0]]),
                        axes=('y', na.UncertainScalarArray.axis_distribution),
                    )
                )
            ),
            na.UniformUncertainScalarArray(
                nominal=na.ScalarLinearSpace(0, 1, axis='y', num=_num_y),
                width=.1,
                num_distribution=_num_distribution,
            ) > 0.5,
        ]
    )
    def test__getitem__uncertain(
            self,
            array: na.AbstractScalarArray,
            item: dict[str, na.UncertainScalarArray] | na.UncertainScalarArray
    ):

        if isinstance(item, dict):

            num_distribution = item[na.UncertainScalarArray.axis_distribution].distribution.max().ndarray + 1
            shape_distribution = na.broadcast_shapes(
                array.shape,
                {na.UncertainScalarArray.axis_distribution: num_distribution}
            )

            result_expected = na.UncertainScalarArray(
                nominal=array[{ax: item[ax].nominal for ax in item}],
                distribution=array.broadcast_to(shape_distribution)[{ax: item[ax].distribution for ax in item}],
            )
        else:
            if not set(item.shape).issubset(array.shape):
                with pytest.raises(
                    expected_exception=ValueError,
                    match="the axes in item, .*, must be a subset of the axes in (the )?array, .*"
                ):
                    array[item]
                return

            result_expected = array[item.nominal & np.all(item.distribution, axis=item.axis_distribution)]

        result = array[item]

        assert np.all(result == result_expected)

    def test__mul__(self, array: na.AbstractScalarArray):
        unit = u.mm
        result = array * unit
        result_ndarray = array.ndarray * unit
        assert np.all(result.ndarray == result_ndarray)

    def test__lshift__(self, array: na.AbstractScalarArray):
        unit = u.mm
        result = array << unit
        result_ndarray = array.ndarray << unit
        assert np.all(result.ndarray == result_ndarray)

    def test__truediv__(self, array: na.AbstractScalarArray):
        unit = u.mm
        result = array / unit
        result_ndarray = array.ndarray / unit
        assert np.all(result.ndarray == result_ndarray)

    class TestUfuncUnary(
        AbstractTestAbstractScalar.TestUfuncUnary,
    ):

        def test_ufunc_unary(
                self,
                ufunc: np.ufunc,
                array: na.AbstractScalarArray,
        ):
            super().test_ufunc_unary(ufunc, array)

            kwargs = dict()
            kwargs_ndarray = dict()

            unit = array.unit_normalized
            if ufunc in [np.log, np.log2, np.log10, np.sqrt]:
                kwargs["where"] = array > 0
            elif ufunc in [np.log1p]:
                kwargs["where"] = array >= (-1 * unit)
            elif ufunc in [np.arcsin, np.arccos, np.arctanh]:
                kwargs["where"] = ((-1 * unit) < array) & (array < (1 * unit))
            elif ufunc in [np.arccosh]:
                kwargs["where"] = array >= (1 * unit)
            elif ufunc in [np.reciprocal]:
                kwargs["where"] = array != 0

            if "where" in kwargs:
                kwargs_ndarray["where"] = kwargs["where"].ndarray
                kwargs["out"] = None
                kwargs_ndarray["out"] = None

            try:
                ufunc(array.ndarray, **kwargs_ndarray)
            except (ValueError, TypeError) as e:
                with pytest.raises(type(e)):
                    ufunc(array, **kwargs)
                return

            result = ufunc(array, **kwargs)
            result_ndarray = ufunc(array.ndarray, **kwargs_ndarray)

            if ufunc.nout == 1:
                out = 0 * np.nan_to_num(result)
            else:
                out = tuple(0 * np.nan_to_num(r) for r in result)

            result_out = ufunc(array, **(kwargs | {"out": out}))

            if ufunc.nout == 1:
                out = (out, )
                result_ndarray = (result_ndarray, )
                result = (result, )
                result_out = (result_out, )

            for i in range(ufunc.nout):
                assert np.all(result[i].ndarray == result_ndarray[i], **kwargs_ndarray)
                assert np.all(result[i] == result_out[i], **kwargs)
                assert result_out[i] is out[i]

    @pytest.mark.parametrize('array_2', _scalar_arrays_2())
    class TestUfuncBinary(
        AbstractTestAbstractScalar.TestUfuncBinary,
    ):

        def check_ufunc_binary(
                self,
                ufunc: np.ufunc,
                array: None | bool | int | float | complex | str | na.AbstractScalarArray,
                array_2: None | bool | int | float | complex | str | na.AbstractScalarArray,
        ):
            super().check_ufunc_binary(ufunc, array, array_2)

            if array is None or array_2 is None:
                assert ufunc(array, array_2) is None
                return

            array_ndarray = array.ndarray if isinstance(array, na.AbstractArray) else array
            array_2_ndarray = array_2.ndarray if isinstance(array_2, na.AbstractArray) else array_2
            array_2_ndarray = np.transpose(array_2_ndarray)

            kwargs = dict()
            kwargs_ndarray = dict()

            unit_2 = na.unit_normalized(array_2)
            if ufunc in [np.power, np.float_power]:
                kwargs["where"] = (array_2 >= (1 * unit_2)) & (array >= 0)
            elif ufunc in [np.divide, np.floor_divide, np.remainder, np.fmod, np.divmod]:
                kwargs["where"] = array_2 != 0

            shape = na.shape_broadcasted(array, array_2)
            shape = {ax: shape[ax] for ax in sorted(shape)}
            if "where" in kwargs:
                kwargs["where"] = na.broadcast_to(kwargs["where"], shape)
                kwargs_ndarray["where"] = kwargs["where"].ndarray
                kwargs["out"] =  None
                kwargs_ndarray["out"] = None

            try:
                ufunc(array_ndarray, array_2_ndarray, **kwargs_ndarray)
            except (ValueError, TypeError) as e:
                with pytest.raises(type(e)):
                    ufunc(array, array_2, **kwargs)
                return

            result = ufunc(array, array_2, **kwargs)
            result_ndarray = ufunc(array_ndarray, array_2_ndarray, **kwargs_ndarray)

            if ufunc.nout == 1:
                out = 0 * np.nan_to_num(result)
            else:
                out = tuple(0 * np.nan_to_num(r) for r in result)

            result_out = ufunc(array, array_2, **(kwargs | {"out": out}))

            if ufunc.nout == 1:
                out = (out,)
                result_ndarray = (result_ndarray,)
                result = (result,)
                result_out = (result_out,)

            for i in range(ufunc.nout):
                assert np.all(result[i].broadcast_to(shape).ndarray == result_ndarray[i], **kwargs_ndarray)
                assert np.all(result[i] == result_out[i], **kwargs)
                assert result_out[i] is out[i]

    @pytest.mark.parametrize('array_2', _scalar_arrays_2())
    class TestMatmul(
        AbstractTestAbstractScalar.TestMatmul,
    ):
        pass

    class TestArrayFunctions(
        AbstractTestAbstractScalar.TestArrayFunctions,
    ):

        @pytest.mark.parametrize("array_2", _scalar_arrays_2())
        class TestStackLikeFunctions(
            AbstractTestAbstractScalar.TestArrayFunctions.TestStackLikeFunctions,
        ):
            pass

        @pytest.mark.parametrize("array_2", _scalar_arrays_2())
        class TestAsArrayLikeFunctions(
            AbstractTestAbstractScalar.TestArrayFunctions.TestAsArrayLikeFunctions,
        ):

            def test_asarray_like_functions(
                    self,
                    func: Callable,
                    array: None | float | u.Quantity | na.AbstractArray,
                    array_2: None | float | u.Quantity | na.AbstractArray,
            ):
                a = array
                like = array_2

                result = func(a, like=like)

                assert isinstance(result, na.ScalarArray)
                assert isinstance(result.ndarray, np.ndarray)

                if a is not None:
                    assert np.all(result.value == na.value(a))

                super().test_asarray_like_functions(
                    func=func,
                    array=array,
                    array_2=array_2,
                )

        class TestSingleArgumentFunctions(
            AbstractTestAbstractScalar.TestArrayFunctions.TestSingleArgumentFunctions,
        ):
            def test_single_argument_functions(
                self,
                func: Callable,
                array: na.AbstractScalarArray,
            ):
                result = func(array)
                assert np.all(result.ndarray == func(array.ndarray))

        @pytest.mark.parametrize(
            argnames='where',
            argvalues=[
                np._NoValue,
                True,
                na.ScalarArray(True),
                (na.ScalarLinearSpace(-1, 1, 'x', _num_x) >= 0) | (na.ScalarLinearSpace(-1, 1, 'y', _num_y) >= 0),
            ]
        )
        class TestReductionFunctions(
            AbstractTestAbstractScalar.TestArrayFunctions.TestReductionFunctions
        ):

            def test_reduction_functions(
                    self,
                    func: Callable,
                    array: na.AbstractScalarArray,
                    axis: None | str | Sequence[str],
                    dtype: None | type | np.dtype,
                    keepdims: bool,
                    where: bool | na.AbstractArray,
            ):
                super().test_reduction_functions(
                    func=func,
                    array=array,
                    axis=axis,
                    dtype=dtype,
                    keepdims=keepdims,
                    where=where,
                )

                kwargs = dict(
                    axis=axis,
                    keepdims=keepdims,
                    where=where,
                )

                axis_normalized = na.axis_normalized(array, axis=axis)

                if axis is not None:
                    if not set(axis_normalized).issubset(array.axes):
                        with pytest.raises(
                                ValueError, match=r"the `axis` argument must be `None` or a subset of"):
                            func(array, axis=axis)
                        return

                kwargs_ndarray = dict(
                    axis=tuple(array.axes.index(ax) for ax in axis_normalized),
                    keepdims=keepdims,
                    where=where.ndarray if isinstance(where, na.AbstractArray) else where,
                )

                if dtype is not np._NoValue:
                    kwargs["dtype"] = kwargs_ndarray["dtype"] = dtype

                if func in [np.min, np.nanmin, np.max, np.nanmax]:
                    kwargs["initial"] = kwargs_ndarray["initial"] = 0

                try:
                    result_ndarray = func(array.ndarray, **kwargs_ndarray)
                except (ValueError, TypeError, u.UnitsError) as e:
                    with pytest.raises(type(e)):
                        func(array, **kwargs)
                    return

                result = func(array, **kwargs)

                out = 0 * result
                result_out = func(array, out=out, **kwargs)

                assert np.all(result.ndarray == result_ndarray)
                assert np.allclose(result, result_out)
                assert result_out is out

        class TestCumulativeReductionFunctions(
            AbstractTestAbstractScalar.TestArrayFunctions.TestCumulativeReductionFunctions
        ):

            def test_cumulative_reduction_functions(
                    self,
                    func: Callable,
                    array: na.AbstractScalarArray,
                    axis: None | str | Sequence[str],
                    dtype: None | type | np.dtype,
            ):
                super().test_cumulative_reduction_functions(
                    func=func,
                    array=array,
                    axis=axis,
                    dtype=dtype,

                )

                kwargs = dict(
                    axis=axis,
                )

                axis_normalized = na.axis_normalized(array, axis=axis)

                if len(axis_normalized) != 1:
                    with pytest.raises(ValueError):
                        func(array, axis=axis)
                    return

                axis_normalized = axis_normalized[0]

                if axis_normalized not in array.shape:
                    with pytest.raises(ValueError):
                        func(array, axis=axis)
                    return

                kwargs_ndarray = dict(
                    axis=array.axes.index(axis_normalized),
                )

                if dtype is not np._NoValue:
                    kwargs["dtype"] = kwargs_ndarray["dtype"] = dtype

                try:
                    result_ndarray = func(array.ndarray, **kwargs_ndarray)
                except (ValueError, TypeError, u.UnitsError) as e:
                    with pytest.raises(type(e)):
                        func(array, **kwargs)
                    return

                result = func(array, **kwargs)

                out = 0 * result
                result_out = func(array, out=out, **kwargs)

                assert np.all(result.ndarray == result_ndarray)
                assert np.allclose(result, result_out)
                assert result_out is out

        class TestPercentileLikeFunctions(
            AbstractTestAbstractScalar.TestArrayFunctions.TestPercentileLikeFunctions
        ):

            @pytest.mark.parametrize(
                argnames='q',
                argvalues=[
                    .25,
                    25 * u.percent,
                    na.ScalarLinearSpace(.25, .75, axis='q', num=3, endpoint=True),
                ]
            )
            def test_percentile_like_functions(
                    self,
                    func: Callable,
                    array: na.AbstractScalarArray,
                    q: float | u.Quantity | na.AbstractArray,
                    axis: None | str | Sequence[str],
                    keepdims: bool,
            ):
                super().test_percentile_like_functions(
                    func=func,
                    array=array.explicit,
                    q=q,
                    axis=axis,
                    keepdims=keepdims,
                )

                kwargs = dict(
                    q=q,
                    axis=axis,
                    keepdims=keepdims,
                )

                q_normalized = q if isinstance(q, na.AbstractArray) else na.ScalarArray(q)
                axis_normalized = na.axis_normalized(array, axis)

                if axis is not None:
                    if not set(axis_normalized).issubset(array.axes):
                        with pytest.raises(
                                ValueError, match=r"the `axis` argument must be `None` or a subset of"):
                            func(array, **kwargs)
                        return

                kwargs_ndarray = dict(
                    q=q_normalized.ndarray,
                    axis=tuple(array.axes.index(ax) for ax in axis_normalized),
                    keepdims=keepdims,
                )

                try:
                    result_ndarray = func(array.ndarray, **kwargs_ndarray)
                except (ValueError, TypeError) as e:
                    with pytest.raises(type(e)):
                        func(array, **kwargs)
                    return

                result = func(array, **kwargs)

                out = 0 * result
                result_out = func(array, out=out, **kwargs)

                assert np.all(result.ndarray == result_ndarray)
                assert np.allclose(result, result_out)
                assert result_out is out

            @pytest.mark.parametrize(
                argnames="q",
                argvalues=[
                    na.UncertainScalarArray(
                        nominal=25 * u.percent,
                        distribution=na.ScalarNormalRandomSample(
                            center=25 * u.percent,
                            width=1 * u.percent,
                            shape_random=dict(_distribution=_num_distribution)
                        )
                    ),
                    na.NormalUncertainScalarArray(
                        nominal=na.ScalarLinearSpace(25 * u.percent, 75 * u.percent, axis='y', num=_num_y),
                        width=1 * u.percent,
                        num_distribution=_num_distribution,
                    )
                ]
            )
            def test_percentile_like_functions_q_uncertain(
                    self,
                    func: Callable,
                    array: na.AbstractScalarArray,
                    q: float | u.Quantity | na.AbstractArray,
                    axis: None | str | Sequence[str],
                    keepdims: bool,
            ):
                from named_arrays._scalars.uncertainties.tests.test_uncertainties import (
                    AbstractTestAbstractUncertainScalarArray
                )
                other = AbstractTestAbstractUncertainScalarArray.TestArrayFunctions.TestPercentileLikeFunctions()
                other.test_percentile_like_functions(
                    func=func,
                    array=array,
                    q=q,
                    axis=axis,
                    keepdims=keepdims,
                )

        class TestFFTLikeFunctions(
            AbstractTestAbstractScalar.TestArrayFunctions.TestFFTLikeFunctions
        ):

            def test_fft_like_functions(
                    self,
                    func: Callable,
                    array: na.AbstractScalarArray,
                    axis: tuple[str, str],
            ):
                super().test_fft_like_functions(
                    func=func,
                    array=array,
                    axis=axis,
                )

                if axis[0] not in array.axes:
                    with pytest.raises(ValueError):
                        func(a=array, axis=axis)
                    return

                result = func(
                    a=array,
                    axis=axis,
                )
                result_expected = func(
                    a=array.ndarray,
                    axis=array.axes.index(axis[0])
                )

                assert isinstance(result, na.AbstractArray)
                assert axis[1] in result.axes
                assert axis[0] not in result.axes

                assert np.all(result.ndarray == result_expected)

        class TestFFTNLikeFunctions(
            AbstractTestAbstractScalar.TestArrayFunctions.TestFFTNLikeFunctions
        ):

            def test_fftn_like_functions(
                    self,
                    func: Callable,
                    array: na.AbstractScalarArray,
                    axes: dict[str, str],
                    s: None | dict[str, int],
            ):
                super().test_fftn_like_functions(
                    func=func,
                    array=array,
                    axes=axes,
                    s=s,
                )

                shape = array.shape

                if not all(ax in shape for ax in axes):
                    with pytest.raises(ValueError):
                        func(a=array, axes=axes, s=s)
                    return

                if func in [np.fft.rfft2, np.fft.irfft2, np.fft.rfftn, np.fft.irfftn]:
                    if not shape:
                        with pytest.raises(IndexError):
                            func(a=array, axes=axes, s=s)
                        return

                if s is not None and axes.keys() != s.keys():
                    with pytest.raises(ValueError):
                        func(a=array, axes=axes, s=s)
                    return

                if s is None:
                    s_normalized = {ax: shape[ax] for ax in axes}
                else:
                    s_normalized = {ax: s[ax] for ax in axes}

                result = func(
                    a=array,
                    axes=axes,
                    s=s,
                )
                result_expected = func(
                    a=array.ndarray,
                    s=s_normalized.values(),
                    axes=[array.axes.index(ax) for ax in axes],
                )

                assert isinstance(result, na.AbstractArray)
                assert all(axes[ax] in result.axes for ax in axes)
                assert all(ax not in result.axes for ax in axes)

                assert np.all(result.ndarray == result_expected)

        class TestEmathFunctions(
            AbstractTestAbstractScalar.TestArrayFunctions.TestEmathFunctions,
        ):
            def test_emath_functions(
                self,
                func: Callable,
                array: na.AbstractScalarArray,
            ):
                result = func(array)
                result_expected = func(array.ndarray)
                assert np.all(result.ndarray == result_expected)
                assert result.axes == array.axes

        @pytest.mark.parametrize('axis', [None, 'x', 'y', ('x', 'y')])
        def test_sort(self, array: na.AbstractScalarArray, axis: None | str | Sequence[str]):

            super().test_sort(array=array, axis=axis)

            axis_normalized = na.axis_normalized(array, axis)

            if axis is not None:
                if not set(axis_normalized).issubset(array.axes):
                    with pytest.raises(
                            expected_exception=ValueError,
                            match="`axis`, .* is not a subset of `a.axes`, .*"
                    ):
                        np.sort(array, axis=axis)
                    return
            else:
                if not array.shape:
                    result = np.sort(a=array, axis=axis)
                    assert np.all(result == array)
                return

            axis_flattened = na.flatten_axes(axis_normalized)
            array_normalized = array.combine_axes(
                axes=axis_normalized,
                axis_new=axis_flattened,
            )

            result = np.sort(a=array, axis=axis)
            result_ndarray = np.sort(
                a=array_normalized.ndarray,
                axis=array_normalized.axes.index(axis_flattened) if axis is not None else axis,
            )

            assert np.all(result.ndarray == result_ndarray)

        def test_nonzero(self, array: na.AbstractScalarArray):

            super().test_nonzero(array)

            result = np.nonzero(array)

            if not array.shape:
                assert result == dict()
                return

            expected = np.nonzero(array.ndarray)

            for i, ax in enumerate(array.axes):
                assert np.all(result[ax].ndarray == expected[i])
                assert len(result[ax].axes) == 1
                assert result[ax].axes[0] == array.axes_flattened

        @pytest.mark.parametrize('copy', [False, True])
        def test_nan_to_num(self, array: na.AbstractScalarArray, copy: bool):

            super().test_nan_to_num(array=array, copy=copy)

            if not copy and not isinstance(array, na.AbstractExplicitArray):
                with pytest.raises(ValueError, match="can't write to an array .*"):
                    np.nan_to_num(array, copy=copy)
                return

            try:
                expected = np.nan_to_num(array.ndarray, copy=copy)
            except ValueError as e:
                match = "Unable to avoid copy"
                if e.args[0].startswith(match):
                    with pytest.raises(ValueError, match=match):
                        np.nan_to_num(array, copy=copy)
                    return

            result = np.nan_to_num(array, copy=copy)

            if not copy:
                assert result is array

            assert np.all(result.ndarray == expected)

        @pytest.mark.parametrize('v', _scalar_arrays_2())
        @pytest.mark.parametrize('mode', ['full', 'same', 'valid'])
        def test_convolve(self, array: na.AbstractArray, v: na.AbstractArray, mode: str):
            super().test_convolve(array=array, v=v, mode=mode)

            shape_broadcasted = na.shape_broadcasted(array, v)

            if v is None:
                assert np.convolve(array, v, mode=mode) == na.ScalarArray(None)
                return

            if len(shape_broadcasted) > 1:
                with pytest.raises(ValueError, match=r"\'a\' and \'v\' must broadcast to .*"):
                    np.convolve(array, v, mode=mode)
                return

            result = np.convolve(array, v, mode=mode)
            result_expected = np.convolve(
                array.ndarray,
                v.ndarray if isinstance(v, na.AbstractArray) else v,
                mode=mode,
            )

            assert result.axes == tuple(shape_broadcasted.keys())
            assert np.all(result.ndarray == result_expected)

    class TestNamedArrayFunctions(
        AbstractTestAbstractScalar.TestNamedArrayFunctions
    ):
        def test_nominal(self, array: na.AbstractScalarArray):
            result = na.nominal(array)
            assert np.all(result == array)

        def test_mean_trimmed(
                self,
                array: na.AbstractArray,
                q: float | Sequence[float] = 0.25,
                axis: None | str | Sequence[str] = None,
        ):
            result = na.mean_trimmed(
                a=array,
                q=q,
                axis=axis,
            )
            result_expected = scipy.stats.trim_mean(
                a=array.ndarray,
                proportiontocut=q,
                axis=axis,
            )

            assert np.allclose(result.value.ndarray, result_expected)

        class TestInterp(
            AbstractTestAbstractScalar.TestNamedArrayFunctions.TestInterp,
        ):
            def test_interp(
                    self,
                    array: na.AbstractScalarArray,
                    slope: float | na.AbstractArray,
            ):
                if np.issubdtype(array.dtype, bool):
                    return
                super().test_interp(array=array, slope=slope)

        @pytest.mark.parametrize(
            argnames="array_2",
            argvalues=_scalar_arrays_2_plot(),
        )
        @pytest.mark.parametrize(
            argnames="where, alpha",
            argvalues=[
                (
                    np._NoValue,
                    np._NoValue
                ),
                (
                    True,
                    na.linspace(0, 1, axis="x", num=_num_x, centers=True),
                ),
                (
                    na.linspace(0, 1, axis="x", num=_num_x) > 0.5,
                    0.5,
                )
            ]
        )
        class TestPltPlotLikeFunctions(
            AbstractTestAbstractScalar.TestNamedArrayFunctions.TestPltPlotLikeFunctions,
        ):
            pass

        @pytest.mark.parametrize(
            argnames="array_2",
            argvalues=_scalar_arrays_2_plot(),
        )
        @pytest.mark.parametrize(
            argnames="s,c,where",
            argvalues=[
                (
                    None,
                    None,
                    None,
                ),
                (
                    5,
                    na.ScalarArray(
                        ndarray=np.array([.5, .5, .5, 1]),
                        axes="rgba",
                    ),
                    na.linspace(0, 1, axis="x", num=_num_x) > 0.5,
                ),
                (
                    na.linspace(1, 2, axis="x", num=_num_x, endpoint=False, centers=True),
                    5,
                    True,
                )
            ],
        )
        class TestPltScatter(
            AbstractTestAbstractScalar.TestNamedArrayFunctions.TestPltScatter,
        ):
            pass

        @pytest.mark.parametrize("axis_x", ["x"])
        @pytest.mark.parametrize("axis_y", ["y"])
        class TestPltImshow:

            @pytest.mark.parametrize("axis_rgb", [None, "rgb"])
            def test_imshow(
                self,
                array: na.AbstractScalarArray,
                axis_x: str,
                axis_y: str,
                axis_rgb: None | str
            ):
                kwargs = dict(
                    X=array,
                    axis_x=axis_x,
                    axis_y=axis_y,
                    axis_rgb=axis_rgb,
                )

                if axis_x not in array.shape or axis_y not in array.shape:
                    with pytest.raises(ValueError):
                        na.plt.imshow(**kwargs)
                    return

                if axis_rgb is not None:
                    with pytest.raises(ValueError):
                        na.plt.imshow(**kwargs)
                    return

                result = na.plt.imshow(**kwargs)
                assert isinstance(result, na.ScalarArray)
                assert result.dtype == matplotlib.image.AxesImage

        class TestPltText:

            def test_plt_text(self, array):
                result = na.plt.text(
                    x=array,
                    y=array,
                    s="test label",
                )
                assert isinstance(result, na.ScalarArray)

        class TestPltBraceVertical:

            @pytest.mark.parametrize("kind", ["left", "right"])
            @pytest.mark.parametrize("label", [None, "label"])
            def test_plt_brace_vertical(
                self,
                array: na.AbstractScalarArray,
                kind: str,
                label: None | str,
            ) -> None:
                with astropy.visualization.quantity_support():
                    result = na.plt.brace_vertical(
                        x=array.value,
                        width=0.1,
                        ymin=0.1,
                        ymax=0.9,
                        label=label,
                        kind=kind,
                    )
                assert isinstance(result, na.ScalarArray)

        @pytest.mark.parametrize(
            argnames="function",
            argvalues=[
                lambda x: a * x ** 3
                for a in [
                    2,
                    na.linspace(1, 2, num=6, axis="a"),
                    na.Cartesian2dVectorArray(2, 3),
                ]
            ]
        )
        class TestJacobian(
            AbstractTestAbstractScalar.TestNamedArrayFunctions.TestJacobian,
        ):
            pass

        @pytest.mark.parametrize(
            argnames="func",
            argvalues=[
                na.optimize.root_secant,
                na.optimize.root_newton,
            ],
        )
        @pytest.mark.parametrize(
            argnames="function",
            argvalues=[
                lambda x: np.square(na.value(x) - shift_horizontal) + shift_vertical
                for shift_horizontal in [
                    20,
                    na.linspace(19, 20, axis="c", num=6),
                ]
                for shift_vertical in [-1]
            ]
        )
        class TestOptimizeRoot(
            AbstractTestAbstractScalar.TestNamedArrayFunctions.TestOptimizeRoot,
        ):
            pass

        @pytest.mark.skip
        class TestOptimizeMinimum(
            AbstractTestAbstractScalar.TestNamedArrayFunctions.TestOptimizeMinimum,
        ):
            pass

        @pytest.mark.parametrize(
            argnames="func",
            argvalues=[
                na.optimize.minimum_brent,
            ],
        )
        @pytest.mark.parametrize(
            argnames="function,expected",
            argvalues=[
                (
                    lambda x, p=profile, s=shift_horizontal: p(na.value(x) - s) + 1,
                    shift_horizontal,
                )
                for profile in [
                    np.square,
                    np.abs,
                ]
                for shift_horizontal in [
                    20,
                    na.linspace(19, 20, axis="c", num=6),
                ]
            ]
        )
        class TestOptimizeMinimumBrent(
            AbstractTestAbstractScalar.TestNamedArrayFunctions.TestOptimizeMinimumBrent,
        ):
            pass


@pytest.mark.parametrize(
    argnames="edges_x",
    argvalues=[
        na.linspace(-2, 2, axis="bx", num=17),
        na.ScalarArray(np.sort(np.random.default_rng(2).uniform(-2, 2, 13)), axes="bx"),
        na.linspace(-2, 2, axis="bx", num=17) + na.linspace(0, 0.3, axis="p", num=3),
        na.ScalarArray(
            np.sort(np.random.default_rng(2).uniform(-2, 2, (3, 13)), axis=~0),
            axes=("p", "bx"),
        ),
    ],
    ids=["uniform", "irregular", "uniform-per-slice", "irregular-per-slice"],
)
@pytest.mark.parametrize(
    argnames="weights",
    argvalues=[None, "real", "complex"],
)
@pytest.mark.parametrize("unit", [None, u.mm])
@pytest.mark.parametrize("density", [False, True])
def test_histogramdd_matches_numpy(
    edges_x: na.AbstractScalarArray,
    weights: None | str,
    unit: None | u.UnitBase,
    density: bool,
):
    """
    The histogram of every orthogonal index equals a separate
    :func:`numpy.histogramdd` of that index, including points on the edges,
    outside the edges, and not a number.
    """
    rng = np.random.default_rng(1)
    shape = dict(p=3, n=400, q=2)
    x = na.ScalarArray(rng.normal(0, 1, tuple(shape.values())), axes=tuple(shape))
    y = na.ScalarArray(rng.normal(0, 1, tuple(shape.values())), axes=tuple(shape))
    x.ndarray[0, :4, 0] = na.value(edges_x[dict(p=0)] if "p" in edges_x.shape else edges_x).ndarray[-1]
    x.ndarray[0, 4:8, 0] = na.value(edges_x[dict(p=0)] if "p" in edges_x.shape else edges_x).ndarray[3]
    x.ndarray[1, :4, 0] = np.nan
    x.ndarray[1, 4:8, 0] = 50
    edges_y = na.linspace(-3, 3, axis="by", num=9)
    if weights is None:
        w = None
    else:
        w = na.ScalarArray(rng.random(tuple(shape.values())), axes=tuple(shape))
        if weights == "complex":
            w = w + 0.5j * w
    if unit is not None:
        x = x * unit
        y = y * unit
        edges_x = edges_x * unit
        edges_y = (edges_y / 10) * (10 * unit)
        if w is not None:
            w = w * u.photon

    hist, _ = na.histogramdd(
        x,
        y,
        bins=[edges_x, edges_y],
        axis=("n", "q"),
        weights=w,
        density=density,
    )

    for i in range(shape["p"]):
        edges_x_i = edges_x[dict(p=i)] if "p" in edges_x.shape else edges_x
        expected, _ = np.histogramdd(
            sample=[
                na.value(x[dict(p=i)]).ndarray.reshape(-1),
                na.value(y[dict(p=i)]).ndarray.reshape(-1),
            ],
            bins=[na.value(edges_x_i).ndarray, na.value(edges_y).ndarray],
            weights=None if w is None else np.real(na.value(w[dict(p=i)]).ndarray).reshape(-1),
            density=density,
        )
        if w is not None and weights == "complex":
            expected = expected * (1 + 0.5j) if not density else expected
        result = na.value(hist[dict(p=i)]).ndarray_aligned(("bx", "by"))
        assert np.allclose(result, expected, rtol=1e-12, atol=0)

    unit_expected = na.unit_normalized(w)
    if density and unit is not None:
        unit_expected = unit_expected / (unit * unit)
    assert na.unit_normalized(hist) == unit_expected


def test_histogramdd_edges_with_two_axes():
    """Edges with more than one axis besides the orthogonal axes are an error."""
    x = na.ScalarArray(np.linspace(-1, 1, 11), axes="n")
    edges = na.linspace(-1, 1, axis="bx", num=5) + na.linspace(0, 0.1, axis="c", num=2)
    with pytest.raises(ValueError, match="exactly one axis"):
        na.histogramdd(x, bins=[edges], axis="n")


@pytest.mark.parametrize('array', _scalar_arrays())
class TestScalarArray(
    AbstractTestAbstractScalarArray,
    tests.test_core.AbstractTestAbstractExplicitArray,
):

    @pytest.mark.parametrize(
        argnames="item",
        argvalues=[
            dict(y=0),
            dict(x=0, y=0),
            dict(foo=None),
            dict(y=slice(None)),
            dict(y=na.ScalarArrayRange(0, _num_y, axis='y')),
            dict(x=na.ScalarArrayRange(0, _num_x, axis='x'), y=na.ScalarArrayRange(0, _num_y, axis='y')),
            na.ScalarArray.ones(shape=dict(y=_num_y), dtype=bool),
        ],
    )
    @pytest.mark.parametrize(
        argnames="value",
        argvalues=[
            0,
            na.ScalarUniformRandomSample(-5, 5, dict(y=_num_y)),
        ]
    )
    def test__setitem__(
            self,
            array: na.ScalarArray,
            item: dict[str, int | slice | na.ScalarArray] | na.ScalarArray,
            value: float | na.ScalarArray
    ):
        super().test__setitem__(array=array, item=item, value=value)

    class TestNamedArrayFunctions(
        AbstractTestAbstractScalarArray.TestNamedArrayFunctions,
    ):
        class TestPltImshow(
            AbstractTestAbstractScalarArray.TestNamedArrayFunctions.TestPltImshow,
        ):
            @pytest.mark.parametrize("axis_rgb", ["rgb"])
            def test_imshow_rgb(
                    self,
                    array: na.AbstractScalarArray,
                    axis_x: str,
                    axis_y: str,
                    axis_rgb: None | str
            ):
                array = array.broadcast_to(array.shape | {axis_rgb: 3})

                kwargs = dict(
                    X=array,
                    axis_x=axis_x,
                    axis_y=axis_y,
                    axis_rgb=axis_rgb,
                )

                if axis_x not in array.shape or axis_y not in array.shape:
                    with pytest.raises(ValueError):
                        na.plt.imshow(**kwargs)
                    return

                result = na.plt.imshow(**kwargs)
                assert isinstance(result, na.ScalarArray)
                assert result.dtype == matplotlib.image.AxesImage


@pytest.mark.parametrize("type_array", [na.ScalarArray])
class TestScalarArrayCreation(
    tests.test_core.AbstractTestAbstractExplicitArrayCreation,
):

    @pytest.mark.parametrize("like", [None] + _scalar_arrays())
    class TestFromScalarArray(
        tests.test_core.AbstractTestAbstractExplicitArrayCreation.TestFromScalarArray
    ):

        def test_from_scalar_array(
                self,
                type_array: type[na.AbstractExplicitArray],
                a: None | float | u.Quantity | na.AbstractScalar,
                like: None | na.AbstractArray
        ):
            if isinstance(a, na.AbstractArray):
                if not isinstance(a, na.AbstractScalarArray):
                    with pytest.raises(TypeError):
                        type_array.from_scalar_array(a=a, like=like)
                    return

                super().test_from_scalar_array(
                    type_array=type_array,
                    a=a,
                    like=like,
                )

    @pytest.mark.parametrize('shape', [dict(x=3), dict(x=4, y=5)])
    @pytest.mark.parametrize('dtype', [int, float, complex])
    class TestNumpyArrayCreationFunctions:

        def test_empty(
                self,
                type_array: type[na.AbstractArray],
                shape: dict[str, int],
                dtype: None | type | np.dtype | str,
        ):
            result = type_array.empty(shape, dtype=dtype)
            assert result.shape == shape
            assert result.dtype == dtype

        def test_zeros(
                self,
                type_array: type[na.AbstractArray],
                shape: dict[str, int],
                dtype: None | type | np.dtype | str
        ):
            result = type_array.zeros(shape, dtype=dtype)
            assert result.shape == shape
            assert np.all(result == 0)
            assert result.dtype == dtype

        def test_ones(
                self,
                type_array: type[na.AbstractArray],
                shape: dict[str, int],
                dtype: None | type | np.dtype | str
        ):
            result = type_array.ones(shape, dtype=dtype)
            assert result.shape == shape
            assert np.all(result == 1)
            assert result.dtype == dtype

        @pytest.mark.parametrize("fill_value", [0, 1, 3.14])
        def test_full(
                self,
                type_array: type[na.AbstractArray],
                shape: dict[str, int],
                dtype: None | type | np.dtype | str,
                fill_value: float,
        ):
            result = type_array.full(shape, fill_value=fill_value, dtype=dtype)
            assert result.shape == shape
            assert np.all(result == np.array(fill_value).astype(dtype))
            assert result.dtype == dtype


class AbstractTestAbstractImplicitScalarArray(
    AbstractTestAbstractScalarArray,
    tests.test_core.AbstractTestAbstractImplicitArray,
):
    pass


class AbstractTestAbstractScalarRandomSample(
    AbstractTestAbstractImplicitScalarArray,
    tests.test_core.AbstractTestAbstractRandomSample,
):
    pass



def _scalar_uniform_random_samples() -> list[na.ScalarUniformRandomSample]:
    start = na.ScalarArray(np.random.random(_num_x), axes=('x', ))
    stop = na.ScalarArray(10 * np.random.random(_num_x) + 1, axes=('x', ))
    shape_random = dict(y=_num_y)
    return [
        na.ScalarUniformRandomSample(0, 10, shape_random=shape_random),
        na.ScalarUniformRandomSample(0 * u.mm, 10 * u.mm, shape_random=shape_random),
        na.ScalarUniformRandomSample(start, stop, shape_random=shape_random),
        na.ScalarUniformRandomSample(start << u.mm, 10 * u.mm, shape_random=shape_random),
    ]


@pytest.mark.parametrize('array', _scalar_uniform_random_samples())
class TestScalarUniformRandomSample(
    AbstractTestAbstractScalarRandomSample,
    tests.test_core.AbstractTestAbstractUniformRandomSample,
):
    pass



def _scalar_normal_random_samples() -> list[na.ScalarNormalRandomSample]:
    center = na.ScalarArray(np.random.random(_num_x), axes=('x', ))
    width = na.ScalarArray(10 * np.random.random(_num_x) + 1, axes=('x', ))
    shape_random = dict(y=_num_y)
    return [
        na.ScalarNormalRandomSample(0, 10, shape_random=shape_random),
        na.ScalarNormalRandomSample(0 * u.mm, 10 * u.mm, shape_random=shape_random),
        na.ScalarNormalRandomSample(center, width, shape_random=shape_random),
        na.ScalarNormalRandomSample(center << u.mm, 10 * u.mm, shape_random=shape_random),
    ]


@pytest.mark.parametrize('array', _scalar_normal_random_samples())
class TestScalarNormalRandomSample(
    AbstractTestAbstractScalarRandomSample,
    tests.test_core.AbstractTestAbstractNormalRandomSample,
):
    pass


def _scalar_poisson_random_samples() -> list[na.ScalarPoissonRandomSample]:
    centers = [
        4,
        na.ScalarArray(np.random.randint(1, 5, _num_x), axes=('x', )),
    ]
    units = [None, u.mm]
    shapes_random = [dict(y=_num_y)]
    return [
        na.ScalarPoissonRandomSample(
            center=center << unit if unit is not None else center,
            shape_random=shape_random,
        ) for center in centers for unit in units for shape_random in shapes_random
    ]


@pytest.mark.parametrize('array', _scalar_poisson_random_samples())
class TestScalarPoissonRandomSample(
    AbstractTestAbstractScalarRandomSample,
    tests.test_core.AbstractTestAbstractPoissonRandomSample,
):
    pass


class AbstractTestAbstractParameterizedScalarArray(
    AbstractTestAbstractImplicitScalarArray,
    tests.test_core.AbstractTestAbstractParameterizedArray,
):
    pass


def _scalar_array_ranges() -> list[na.ScalarArrayRange]:
    starts = [0, ]
    steps = [1, 2.5, ]
    return [
        na.ScalarArrayRange(
            start=start,
            stop=start + step * _num_y,
            axis='y',
            step=step,
        ) for start in starts for step in steps
    ]


@pytest.mark.parametrize('array', _scalar_array_ranges())
class TestScalarArrayRange(
    AbstractTestAbstractParameterizedScalarArray,
    tests.test_core.AbstractTestAbstractArrayRange,
):
    pass


class AbstractTestAbstractScalarSpace(
    AbstractTestAbstractParameterizedScalarArray,
    tests.test_core.AbstractTestAbstractSpace,
):
    pass



def _scalar_linear_spaces():
    start = na.ScalarArray(np.random.random(_num_x), axes=('x', ))
    stop = na.ScalarArray(10 * np.random.random(_num_x) + 1, axes=('x', ))
    return [
        na.ScalarLinearSpace(0, 10, axis='y', num=_num_y, endpoint=False, centers=False),
        na.ScalarLinearSpace(0 * u.mm, 10 * u.mm, axis='y', num=_num_y, endpoint=True, centers=True),
        na.ScalarLinearSpace(start, stop, axis='y', num=_num_y, endpoint=True, centers=True),
        na.ScalarLinearSpace(start << u.mm, 10 * u.mm, axis='y', num=_num_y, endpoint=False, centers=False),
    ]


@pytest.mark.parametrize('array', _scalar_linear_spaces())
class TestScalarLinearSpace(
    AbstractTestAbstractScalarSpace,
    AbstractTestAbstractScalarArray,
    tests.test_core.AbstractTestAbstractLinearSpace,
    tests.test_core.AbstractTestAbstractArray,
):

    @pytest.mark.parametrize(
        argnames="axis",
        argvalues=[
            None,
            "y",
            "x",
        ]
    )
    def test_volume_cell(
        self,
        array: na.ScalarLinearSpace,
        axis: None | str | Sequence[str],
    ):
        super().test_volume_cell(array=array, axis=axis)

        axis_ = na.axis_normalized(array, axis)
        if len(axis_) != 1:
            with pytest.raises(ValueError):
                array.volume_cell(axis)
            return

        if not set(axis_).issubset(array.shape):
            with pytest.raises(ValueError):
                array.volume_cell(axis)
            return

        assert np.allclose(array.volume_cell(axis), array.explicit.volume_cell(axis))



def _scalar_stratified_random_spaces():
    start = na.ScalarArray(np.random.random(_num_x), axes=('x', ))
    stop = na.ScalarArray(10 * np.random.random(_num_x) + 1, axes=('x', ))
    return [
        na.ScalarStratifiedRandomSpace(0, 10, axis='y', num=_num_y, endpoint=False, seed=None),
        na.ScalarStratifiedRandomSpace(0 * u.mm, 10 * u.mm, axis='y', num=_num_y, endpoint=True, seed=None),
        na.ScalarStratifiedRandomSpace(start, stop, axis='y', num=_num_y, endpoint=True, seed=None),
        na.ScalarStratifiedRandomSpace(start << u.mm, 10 * u.mm, axis='y', num=_num_y, endpoint=False, seed=None),
    ]


@pytest.mark.parametrize('array', _scalar_stratified_random_spaces())
class TestStratifiedRandomSpace(
    AbstractTestAbstractScalarSpace,
    tests.test_core.AbstractTestAbstractStratifiedRandomSpace,
):
    pass


def _scalar_logarithmic_spaces():
    start_exponent = na.ScalarArray(np.random.random(_num_x), axes=('x', ))
    stop_exponent = na.ScalarArray(np.random.random(_num_x) + 2, axes=('x', ))
    return [
        na.ScalarLogarithmicSpace(0, 2, base=2, axis='y', num=_num_y, endpoint=False),
        na.ScalarLogarithmicSpace(0, 2, base=2, axis='y', num=_num_y, endpoint=True),
        na.ScalarLogarithmicSpace(start_exponent, stop_exponent, base=2, axis='y', num=_num_y, endpoint=True),
        na.ScalarLogarithmicSpace(start_exponent, 2, base=2, axis='y', num=_num_y, endpoint=False),
    ]


@pytest.mark.parametrize('array', _scalar_logarithmic_spaces())
class TestScalarLogarithmicSpace(
    AbstractTestAbstractScalarSpace,
    tests.test_core.AbstractTestAbstractLogarithmicSpace,
):
    pass


def _scalar_geometric_spaces():
    start = na.ScalarArray(np.random.random(_num_x), axes=('x', ))
    stop = na.ScalarArray(10 * np.random.random(_num_x) + 1, axes=('x', ))
    return [
        na.ScalarGeometricSpace(1, 10, axis='y', num=_num_y, endpoint=False),
        na.ScalarGeometricSpace(1 * u.mm, 10 * u.mm, axis='y', num=_num_y, endpoint=True),
        na.ScalarGeometricSpace(start, stop, axis='y', num=_num_y, endpoint=True),
        na.ScalarGeometricSpace(start << u.mm, 10 * u.mm, axis='y', num=_num_y, endpoint=False),
    ]


@pytest.mark.parametrize('array', _scalar_geometric_spaces())
class TestScalarGeometricSpace(
    AbstractTestAbstractScalarSpace,
    tests.test_core.AbstractTestAbstractGeometricSpace,
):
    pass


def _gradient_fixture() -> na.ScalarArray:
    """A two-dimensional array to differentiate in the tests below."""
    return na.ScalarArray(np.arange(20.0).reshape(4, 5), axes=("y", "x"))


@pytest.mark.parametrize("reverse", [False, True])
def test_matmul_zero_preserves_named_axes(reverse: bool):
    scale = na.ScalarArray([1., 2.] * u.pix / u.nm, axes="field")
    delta = na.ScalarArray([0.] * u.nm, axes="wavelength")
    left, right = (delta, scale) if reverse else (scale, delta)
    result = np.matmul(left, right)
    expected = np.multiply(left, right)
    assert result.shape == expected.shape
    assert result.axes == expected.axes
    assert result.unit == expected.unit
    assert np.array_equal(result, expected)


def test_matmul_zero_scalar_preserves_other_axes():
    array = na.ScalarArray(np.arange(3), axes="x")
    result = na.ScalarArray(0) @ array
    assert result.shape == array.shape
    assert np.all(result == 0)


def test_gradient_lone_spacing_must_be_constant_along_the_axes():
    """
    A lone spacing stands for every axis only where it is constant along them.

    One which runs along a gradient axis gives the coordinates there and says
    nothing about the others, so it cannot be repeated for all of them. This
    is the rule :func:`numpy.gradient` applies to a spacing of more than one
    dimension, written in terms of axis names.
    """
    f = _gradient_fixture()
    coordinates = na.arange(0, 4, axis="y") * u.mm

    # one axis, where the spacing is that axis's own coordinates
    assert na.shape(np.gradient(f, coordinates, axis="y")) == na.shape(f)

    with pytest.raises(TypeError, match="constant along each of them"):
        np.gradient(f, coordinates, axis=("y", "x"))


def test_gradient_lone_spacing_constant_along_the_axes():
    """A gap carrying no gradient axis may stand for all of them."""
    f = _gradient_fixture()

    # a constant gap which differs from one row of `_other` to the next, so
    # it cannot be expressed as the single number `numpy.gradient` takes
    gap = na.ScalarArray(np.array([1.0, 2.0]), axes=("_other",)) * u.mm

    result = np.gradient(f, gap, axis=("y", "x"))

    assert len(result) == 2
    for r, ax in zip(result, ("y", "x")):
        for i, g in enumerate((1.0, 2.0)):
            expected = np.gradient(f, g * u.mm, axis=ax)
            assert np.allclose(r[{"_other": i}], expected)


@pytest.mark.parametrize(
    argnames="spacings",
    argvalues=[
        (),
        (na.ScalarArray(np.array([1.0, 1.0]), axes=("_other",)) * u.mm,),
    ],
    ids=["no spacing", "varying spacing"],
)
def test_gradient_repeated_axis(spacings: tuple):
    """Naming an axis twice is refused, however the spacing is given."""
    f = _gradient_fixture()

    with pytest.raises(ValueError, match="must not name the same axis twice"):
        np.gradient(f, *spacings, axis=("y", "y"))


def test_gradient_integer_values():
    """
    Integer values are promoted, so that the differences do not overflow.

    A narrow integer type wraps around silently, which would corrupt the
    one-sided differences at the two ends without any warning.
    """
    values = np.array([0, 100, -100, 120], dtype=np.int8)
    f = na.ScalarArray(values, axes=("y",))

    # a gap varying along another axis, which forces the elementwise path
    gap = na.ScalarArray(np.array([1.0, 1.0]), axes=("_other",)) * u.mm

    result = np.gradient(f, gap, axis="y")
    expected = np.gradient(values.astype(float), 1.0)

    assert np.allclose(result[{"_other": 0}].ndarray.to_value(1 / u.mm), expected)


def test_gradient_spacing_wrong_length():
    """Coordinates along an axis need one value for each sample there."""
    f = _gradient_fixture()

    # length one along `y`, which broadcasts against `f` but cannot be the
    # coordinates of its four samples
    coordinates = na.ScalarArray(np.ones((2, 1)), axes=("_other", "y")) * u.mm

    with pytest.raises(ValueError, match="one value per sample"):
        np.gradient(f, coordinates, axis="y")


def _grid_searchsorted() -> na.ScalarArray:
    """A grid of four wavelengths, sorted, for the searching tests."""
    return na.ScalarArray(
        ndarray=np.array([0.0, 1.0, 2.0, 3.0]) * u.mm,
        axes=("w",),
    )


def test_searchsorted_matches_numpy():
    """One grid and one set of values is exactly what numpy already does."""
    a = _grid_searchsorted()
    v = na.ScalarArray(
        ndarray=np.array([-1.0, 0.0, 1.5, 3.0, 9.0]) * u.mm,
        axes=("line",),
    )

    for side in ("left", "right"):
        result = na.searchsorted(a, v, axis="w", side=side)
        expected = np.searchsorted(a.ndarray, v.ndarray, side=side)
        assert result.axes == ("line",)
        assert np.all(result.ndarray == expected)


def test_searchsorted_batch_axes():
    """
    Every axis of `a` but the sorted one is searched independently, which
    :func:`numpy.searchsorted` cannot do at all, so the oracle is a loop over
    the batch.
    """
    a = na.ScalarArray(
        ndarray=np.array([[0.0, 1.0, 2.0, 3.0], [10.0, 20.0, 30.0, 40.0]]) * u.mm,
        axes=("batch", "w"),
    )
    v = na.ScalarArray(
        ndarray=np.array([1.5, 25.0]) * u.mm,
        axes=("line",),
    )

    result = na.searchsorted(a, v, axis="w")

    assert na.shape(result) == dict(batch=2, line=2)

    for b in range(a.shape["batch"]):
        expected = np.searchsorted(a.ndarray[b], v.ndarray)
        assert np.all(result[dict(batch=b)].ndarray == expected)


def test_searchsorted_converts_units():
    """The values are converted into the unit of the grid, not compared raw."""
    a = _grid_searchsorted()
    v = na.ScalarArray(
        ndarray=np.array([1500.0]) * u.um,
        axes=("line",),
    )

    result = na.searchsorted(a, v, axis="w")

    assert np.all(result.ndarray == 2)


def test_searchsorted_sorter():
    """An unsorted grid is searched through the permutation which sorts it."""
    a = na.ScalarArray(
        ndarray=np.array([3.0, 1.0, 2.0, 0.0]) * u.mm,
        axes=("w",),
    )
    sorter = na.ScalarArray(
        ndarray=np.argsort(a.ndarray),
        axes=("w",),
    )
    v = na.ScalarArray(
        ndarray=np.array([0.5, 1.5, 2.5]) * u.mm,
        axes=("line",),
    )

    result = na.searchsorted(a, v, axis="w", sorter=sorter)
    expected = np.searchsorted(a.ndarray, v.ndarray, sorter=sorter.ndarray)

    assert np.all(result.ndarray == expected)

    # it is the answer the sorted grid gives
    sorted_a = na.ScalarArray(np.sort(a.ndarray), axes=("w",))
    assert np.all(result == na.searchsorted(sorted_a, v, axis="w"))

    # and not the one the unsorted grid gives, so the sorter is really used
    assert np.any(result.ndarray != na.searchsorted(a, v, axis="w").ndarray)


def test_searchsorted_axis_none_needs_one_axis():
    """With no axis named, there has to be only one to choose."""
    a = na.ScalarArray(np.zeros((2, 4)) * u.mm, axes=("batch", "w"))

    with pytest.raises(ValueError, match="`a` must have only one axis"):
        na.searchsorted(a, 0 * u.mm)


def test_searchsorted_axis_must_be_an_axis():
    """A named axis has to be one the grid actually has."""
    a = _grid_searchsorted()

    with pytest.raises(ValueError, match="must be a member of `a`"):
        na.searchsorted(a, 0 * u.mm, axis="not_an_axis")


def test_digitize_matches_numpy():
    """Both senses of `right`, against numpy on the same one-axis data."""
    bins = _grid_searchsorted()
    x = na.ScalarArray(
        ndarray=np.array([-1.0, 0.0, 1.5, 3.0, 9.0]) * u.mm,
        axes=("line",),
    )

    for right in (False, True):
        result = na.digitize(x, bins, axis="w", right=right)
        expected = np.digitize(x.ndarray, bins.ndarray, right=right)
        assert np.all(result.ndarray == expected)


def test_digitize_decreasing_bins():
    """
    :func:`numpy.digitize` takes bins which decrease as well as increase, and
    so does this, where :func:`named_arrays.searchsorted` does not.
    """
    bins = na.ScalarArray(
        ndarray=np.array([3.0, 2.0, 1.0, 0.0]) * u.mm,
        axes=("w",),
    )
    x = na.ScalarArray(
        ndarray=np.array([1.5]) * u.mm,
        axes=("line",),
    )

    result = na.digitize(x, bins, axis="w")
    expected = np.digitize(x.ndarray, bins.ndarray)

    assert np.all(result.ndarray == expected)


def test_digitize_batch_axes():
    """Each set of bins is used on its own, as `searchsorted` does."""
    bins = na.ScalarArray(
        ndarray=np.array([[0.0, 1.0, 2.0, 3.0], [10.0, 20.0, 30.0, 40.0]]) * u.mm,
        axes=("batch", "w"),
    )
    x = na.ScalarArray(
        ndarray=np.array([1.5, 25.0]) * u.mm,
        axes=("line",),
    )

    result = na.digitize(x, bins, axis="w")

    assert na.shape(result) == dict(batch=2, line=2)

    for b in range(bins.shape["batch"]):
        expected = np.digitize(x.ndarray, bins.ndarray[b])
        assert np.all(result[dict(batch=b)].ndarray == expected)


def test_digitize_axis_none_needs_one_axis():
    """The error names `bins`, since that is the argument at fault here."""
    bins = na.ScalarArray(np.zeros((2, 4)) * u.mm, axes=("batch", "w"))

    with pytest.raises(ValueError, match="`bins` must have only one axis"):
        na.digitize(0 * u.mm, bins)


def test_unique_matches_numpy():
    """The distinct values, in increasing order, along the new axis."""
    a = na.ScalarArray(
        ndarray=np.array([[100.0, 200.0, 200.0], [300.0, 100.0, 200.0]]) * u.AA,
        axes=("x", "y"),
    )

    result = na.unique(a, axis_new="wavelength")

    assert result.axes == ("wavelength",)
    assert np.all(result.ndarray == np.unique(a.ndarray))


def test_unique_counts():
    """How often each distinct value appears, along the same new axis."""
    a = na.ScalarArray(
        ndarray=np.array([[100.0, 200.0, 200.0], [300.0, 100.0, 200.0]]) * u.AA,
        axes=("x", "y"),
    )

    values, counts = na.unique(a, axis_new="wavelength", return_counts=True)

    assert counts.axes == ("wavelength",)
    assert np.all(counts.ndarray == np.array([2, 3, 1]))
    assert counts.ndarray.sum() == a.ndarray.size
    assert np.all(values.ndarray == np.unique(a.ndarray))


def test_unique_inverse_rebuilds_the_array():
    """
    The inverse keeps the axes of the array, so gathering the distinct values
    with it gives the array back.
    """
    a = na.ScalarArray(
        ndarray=np.array([[100.0, 200.0, 200.0], [300.0, 100.0, 200.0]]) * u.AA,
        axes=("x", "y"),
    )

    values, inverse = na.unique(a, axis_new="wavelength", return_inverse=True)

    assert inverse.axes == a.axes
    assert np.all(values[dict(wavelength=inverse)] == a)


def test_unique_inverse_and_counts():
    """Both extras come back in the order the signature lists them."""
    a = na.ScalarArray(
        ndarray=np.array([100.0, 200.0, 200.0]) * u.AA,
        axes=("x",),
    )

    values, inverse, counts = na.unique(
        a,
        axis_new="wavelength",
        return_inverse=True,
        return_counts=True,
    )

    assert np.all(values.ndarray == np.array([100.0, 200.0]) * u.AA)
    assert np.all(inverse.ndarray == np.array([0, 1, 1]))
    assert np.all(counts.ndarray == np.array([1, 2]))


def test_unique_equal_nan():
    """The NaNs collapse into one, or stay apart, as numpy does it."""
    a = na.ScalarArray(
        ndarray=np.array([1.0, np.nan, np.nan]) * u.AA,
        axes=("x",),
    )

    collapsed = na.unique(a, axis_new="wavelength", equal_nan=True)
    apart = na.unique(a, axis_new="wavelength", equal_nan=False)

    assert collapsed.shape == dict(wavelength=2)
    assert apart.shape == dict(wavelength=3)


def test_unique_axis_new_must_be_new():
    """The new axis cannot be one the array already has."""
    a = na.ScalarArray(
        ndarray=np.array([1.0, 2.0]) * u.AA,
        axes=("x",),
    )

    with pytest.raises(ValueError, match="must not be an axis of `a` already"):
        na.unique(a, axis_new="x")


def test_searchsorted_axis_none_uses_the_only_axis():
    """With one axis there is nothing to choose, and naming it changes nothing."""
    a = _grid_searchsorted()
    v = na.ScalarArray(
        ndarray=np.array([1.5]) * u.mm,
        axes=("line",),
    )

    assert np.all(na.searchsorted(a, v) == na.searchsorted(a, v, axis="w"))


def test_digitize_axis_none_uses_the_only_axis():
    """The same default, for the bins rather than the grid."""
    bins = _grid_searchsorted()
    x = na.ScalarArray(
        ndarray=np.array([1.5]) * u.mm,
        axes=("line",),
    )

    assert np.all(na.digitize(x, bins) == na.digitize(x, bins, axis="w"))


def test_setitem_invalid_item():
    a = na.ScalarArray(np.zeros((_num_x, _num_y)), axes=("x", "y"))
    with pytest.raises(TypeError, match="`item` must be an instance of"):
        a[(0, 1)] = 1


_rng_vecdot = np.random.default_rng(271828)


@pytest.mark.parametrize(
    argnames="x1,x2,axis",
    argvalues=[
        # a stack of matrix products, one for each element along `x`
        (
            na.ScalarArray(_rng_vecdot.normal(size=(3, 4, 5)) * u.mm, ("x", "y", "a")),
            na.ScalarArray(_rng_vecdot.normal(size=(4, 3, 6)), ("y", "x", "b")),
            "y",
        ),
        # several axes at once
        (
            na.ScalarArray(_rng_vecdot.normal(size=(5, 4, 2)), ("a", "y", "z")),
            na.ScalarArray(_rng_vecdot.normal(size=(2, 4, 6)) * u.s, ("z", "y", "b")),
            ("y", "z"),
        ),
        # an axis of one element in both arrays is kept
        (
            na.ScalarArray(_rng_vecdot.normal(size=(5, 4, 1)), ("a", "y", "w")),
            na.ScalarArray(_rng_vecdot.normal(size=(1, 4, 6)), ("w", "y", "b")),
            "y",
        ),
        # the first array is conjugated
        (
            na.ScalarArray(_rng_vecdot.normal(size=(5, 4)) * (1 + 2j), ("a", "y")),
            na.ScalarArray(_rng_vecdot.normal(size=(4, 6)) * (3 - 1j), ("y", "b")),
            "y",
        ),
        # booleans are counted, not combined logically
        (
            na.ScalarArray(_rng_vecdot.random((5, 4)) > 0.3, ("a", "y")),
            na.ScalarArray(_rng_vecdot.random((4, 6)) > 0.3, ("y", "b")),
            "y",
        ),
        # booleans take the type of the other array
        (
            na.ScalarArray(_rng_vecdot.random((5, 4)) > 0.3, ("a", "y")),
            na.ScalarArray(_rng_vecdot.random((4, 6)).astype(np.float32), ("y", "b")),
            "y",
        ),
        # small integers are summed in the default integer, as by np.sum()
        (
            na.ScalarArray(np.full((2, 3), 40000, dtype=np.int32), ("a", "y")),
            na.ScalarArray(np.full((3, 2), 40000, dtype=np.int32), ("y", "b")),
            "y",
        ),
        (
            na.ScalarArray(np.full((2, 300), 10, dtype=np.uint8), ("a", "y")),
            na.ScalarArray(np.full((300, 2), 10, dtype=np.uint8), ("y", "b")),
            "y",
        ),
        # only one array has axes the other lacks
        (
            na.ScalarArray(_rng_vecdot.normal(size=(4,)), ("y",)),
            na.ScalarArray(_rng_vecdot.normal(size=(4, 6, 3)), ("y", "b", "c")),
            "y",
        ),
        (
            na.ScalarArray(_rng_vecdot.normal(size=(2, 4, 6)), ("x", "y", "a")),
            na.ScalarArray(_rng_vecdot.normal(size=(4, 2)), ("y", "x")),
            "y",
        ),
        # neither array has axes the other lacks
        (
            na.ScalarArray(_rng_vecdot.normal(size=(3, 4)), ("x", "y")),
            na.ScalarArray(_rng_vecdot.normal(size=(4, 3)), ("y", "x")),
            "y",
        ),
        # an axis of one element broadcasts against one of none
        (
            na.ScalarArray(np.ones((0, 2)), ("a", "p")),
            na.ScalarArray(np.ones((1, 3)), ("a", "q")),
            "a",
        ),
        (
            na.ScalarArray(np.ones((1, 4, 2)), ("a", "y", "p")),
            na.ScalarArray(np.ones((0, 4, 3)), ("a", "y", "q")),
            "y",
        ),
        # no axes at all
        (
            na.ScalarArray(_rng_vecdot.random((5, 4)) > 0.3, ("a", "y")),
            na.ScalarArray(_rng_vecdot.random((4, 6)) > 0.3, ("y", "b")),
            (),
        ),
    ],
)
class TestVecdot:
    """
    :func:`named_arrays.vecdot` along the paths which the fixtures of
    :class:`AbstractTestAbstractScalar` do not reach.
    """

    def test_vecdot(
        self,
        x1: na.ScalarArray,
        x2: na.ScalarArray,
        axis: str | tuple[str, ...],
    ) -> None:
        result = na.vecdot(x1, x2, axis=axis)
        expected = (np.conj(x1) if np.iscomplexobj(x1.ndarray) else x1) * x2
        expected = expected.sum(axis)

        assert na.shape(result) == na.shape(expected)
        assert result.dtype == expected.dtype
        assert na.unit(result) == na.unit(expected)
        assert np.allclose(result, expected)


def test_vecdot_uncertain_complex() -> None:
    """The nominal value and the distribution are both conjugated."""
    x1 = na.UncertainScalarArray(
        nominal=na.ScalarArray(np.array([1 + 2j, 3 - 1j, -2 + 1j]), "y"),
        distribution=na.ScalarArray(
            ndarray=np.array([[1 + 1j, 3, -2j], [1 + 3j, 2 - 1j, -2 + 2j]]),
            axes=("_distribution", "y"),
        ),
    )
    x2 = na.ScalarArray(np.array([[2, 1j], [-1, 1], [1 - 1j, 3]]), ("y", "b"))
    result = na.vecdot(x1, x2, axis="y")
    expected = (np.conj(x1) * x2).sum("y")
    assert type(result) is na.UncertainScalarArray
    assert np.allclose(result.nominal, expected.nominal)
    assert np.allclose(result.distribution, expected.distribution)


_x1_vecdot = na.ScalarArray(_rng_vecdot.normal(size=(2, 3)), ("a", "y"))
_x2_vecdot = na.ScalarArray(_rng_vecdot.normal(size=(3, 4)), ("y", "b"))


def test_vecdot_axis_iterable() -> None:
    """`axis` may be any iterable of names, read only once."""
    result = na.vecdot(_x1_vecdot, _x2_vecdot, axis=(a for a in ["y"]))
    expected = (_x1_vecdot * _x2_vecdot).sum("y")
    assert na.shape(result) == na.shape(expected)
    assert np.allclose(result, expected)


def test_vecdot_axis_none() -> None:
    """If `axis` is :obj:`None`, the sum is over every axis of both arrays."""
    result = na.vecdot(_x1_vecdot, _x2_vecdot, axis=None)
    expected = (_x1_vecdot * _x2_vecdot).sum()
    assert na.shape(result) == dict()
    assert np.allclose(result, expected)


def test_vecdot_axis_repeated() -> None:
    """An axis named twice in `axis` is an error, as for :func:`numpy.sum`."""
    with pytest.raises(ValueError, match="must not repeat an axis"):
        na.vecdot(_x1_vecdot, _x2_vecdot, axis=("y", "y"))


def test_vecdot_scalars() -> None:
    """Two numbers which aren't named arrays are multiplied."""
    result = na.vecdot(2.0, 3.0)
    assert isinstance(result, na.ScalarArray)
    assert result.ndarray == 6.0


def test_vecdot_vectors_unsupported() -> None:
    """Vectors are not supported, rather than contracted in some sense."""
    x = na.ScalarArray(np.ones((3, 4)), ("y", "b"))
    with pytest.raises(TypeError, match="returned `NotImplemented` for function `vecdot`"):
        na.vecdot(na.Cartesian2dVectorArray(x, x), x, axis="y")
