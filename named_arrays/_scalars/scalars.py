from __future__ import annotations
from typing import Mapping, TYPE_CHECKING, TypeVar, Generic, ClassVar, Type, Sequence, Callable, Collection, Any, Union, overload
from typing import Self
import abc
import dataclasses
import functools
import numpy as np
import numpy.typing as npt
import astropy.units as u
import named_arrays as na

if TYPE_CHECKING:
    import xarray as xr

__all__ = [
    "ScalarStartT",
    "ScalarStopT",
    "ScalarTypeError",
    "as_named_array",
    "AbstractScalar",
    "AbstractScalarArray",
    "ScalarLike",
    "AbstractExplicitScalarArray",
    "ScalarArray",
    "AbstractImplicitScalarArray",
    "AbstractScalarRandomSample",
    "ScalarUniformRandomSample",
    "ScalarNormalRandomSample",
    "ScalarPoissonRandomSample",
    "AbstractParameterizedScalarArray",
    "ScalarArrayRange",
    "AbstractScalarSpace",
    "ScalarLinearSpace",
    "ScalarStratifiedRandomSpace",
    "ScalarLogarithmicSpace",
    "ScalarGeometricSpace",
]

NDArrayT = TypeVar('NDArrayT', bound=npt.ArrayLike, covariant=True)
StartT = TypeVar('StartT', bound='ScalarLike')
StopT = TypeVar('StopT', bound='ScalarLike')
ScalarStartT = TypeVar('ScalarStartT', bound='ScalarLike')
ScalarStopT = TypeVar('ScalarStopT', bound='ScalarLike')
CenterT = TypeVar('CenterT', bound='ScalarLike')
WidthT = TypeVar('WidthT', bound='ScalarLike')
StartExponentT = TypeVar('StartExponentT', bound='ScalarLike')
StopExponentT = TypeVar('StopExponentT', bound='ScalarLike')
BaseT = TypeVar('BaseT', bound='ScalarLike')


class ScalarTypeError(TypeError):
    pass


def _normalize(a: float | u.Quantity | na.AbstractScalarArray) -> na.AbstractScalarArray:

    if isinstance(a, na.AbstractArray):
        if isinstance(a, na.AbstractScalarArray):
            result = a
        else:
            raise ScalarTypeError
    else:
        result = na.ScalarArray(a)

    return result


def _gather_unnamed_axes(
    item: dict[str, Any],
    item_advanced: dict[str, Any],
    shape: dict[str, int],
) -> dict[str, int]:
    """
    Index along every axis of an array which an index array varies along,
    but which the item does not name.

    An index array which varies along such an axis, like the indices of each
    sample returned by :func:`numpy.argsort` for an uncertain array, picks out
    different elements at each position along it. Indexing that axis with its
    own positions gathers along it, instead of repeating it in the result.

    Parameters
    ----------
    item
        The item used to index the array, updated in place.
    item_advanced
        The integer and array-valued entries of `item`, updated in place.
    shape
        The shape of the indexed array.

    Returns
    -------
    The broadcasted shape of the integer and array-valued entries of `item`.
    """
    shape_advanced = na.shape_broadcasted(*item_advanced.values())
    for axis in tuple(shape_advanced):
        if axis in shape and axis not in item:
            index = na.ScalarArrayRange(start=0, stop=shape[axis], axis=axis)
            item[axis] = item_advanced[axis] = index
            shape_advanced = na.broadcast_shapes(shape_advanced, index.shape)
    return shape_advanced


def as_named_array(value: bool | int | float | complex | str | u.Quantity | na.AbstractArray):
    """
    Cast the argument to an instance of :class:`named_arrays.AbstractArray`.

    If the argument is not an instance of :class:`named_arrays.AbstractArray`,
    wrap it in an instance of :class:`named_arrays.ScalarArray`,
    otherwise do nothing.

    Parameters
    ----------
    value
        The array-like value to cast.
    """
    if not hasattr(value, "__named_array_function__"):
        return ScalarArray(value)
    else:
        return value


@functools.cache
def _array_function_dispatch() -> tuple[dict[Callable, Callable], dict[Callable, Callable]]:
    """
    The handlers of the :mod:`numpy` functions which scalar arrays support,
    built on first use since :mod:`named_arrays._scalars.scalar_array_functions`
    imports this module.

    Returns
    -------
    A dictionary mapping each function in a category of
    :mod:`~named_arrays._scalars.scalar_array_functions` to the handler of that
    category, and the ``HANDLED_FUNCTIONS`` of that module.
    """
    from named_arrays._core import _array_function_handlers
    from . import scalar_array_functions as f
    handlers = _array_function_handlers([
        (f.SINGLE_ARG_FUNCTIONS, f.array_function_single_arg),
        (f.ARRAY_CREATION_LIKE_FUNCTIONS, f.array_function_array_creation_like),
        (f.SEQUENCE_FUNCTIONS, f.array_function_sequence),
        (f.DEFAULT_FUNCTIONS, f.array_function_default),
        (f.CUMULATIVE_REDUCE_FUNCTIONS, f.array_function_cumulative_reduce),
        (f.PERCENTILE_LIKE_FUNCTIONS, f.array_function_percentile_like),
        (f.ARG_REDUCE_FUNCTIONS, f.array_function_arg_reduce),
        (f.FFT_LIKE_FUNCTIONS, f.array_function_fft_like),
        (f.FFTN_LIKE_FUNCTIONS, f.array_function_fftn_like),
        (f.EMATH_FUNCTIONS, f.array_function_emath),
    ])
    return handlers, f.HANDLED_FUNCTIONS


@dataclasses.dataclass(eq=False, repr=False)
class AbstractScalar(
    na.AbstractArray,
):
    """An interface representing a physical scalar."""

    @property
    @abc.abstractmethod
    def dtype(self: Self) -> np.dtype:
        """
        Data type of the array. Equivalent to :attr:`numpy.ndarray.dtype`
        """

    @property
    def unit(self: Self) -> None | u.UnitBase:
        """
        Unit associated with the array.

        If :attr:`ndarray` is an instance of :class:`astropy.units.Quantity`, return :attr:`astropy.units.Quantity.unit`,
        otherwise return :class:`None`.
        """
        return na.unit(self)

    @property
    def unit_normalized(self: Self) -> u.UnitBase:
        """
        Similar to :attr:`unit` but returns :attr:`astropy.units.dimensionless_unscaled` if :attr:`ndarray` is not an
        instance of :class:`astropy.units.Quantity`.
        """
        return na.unit_normalized(self)

    @property
    def length(self) -> AbstractScalar:
        if np.issubdtype(self.dtype, np.number):
            return np.abs(self)
        else:
            raise ValueError('Can only compute length of numeric arrays')

    def volume_cell(self, axis: None | str | Sequence[str]) -> na.AbstractScalar:
        if axis is None:
            if self.ndim != 1:
                raise ValueError(
                    f"If {axis=}, then {self.ndim=} must be one dimensional"
                )
            axis = self.axes[0]
        elif not isinstance(axis, str):
            axis, = axis

        return np.diff(self, axis=axis)

    def __array_matmul__(
            self: Self,
            x1: na.ArrayLike,
            x2: na.ArrayLike,
            out: None | AbstractScalar = None,
            **kwargs,
    ) -> na.AbstractExplicitArray:
        result = super().__array_matmul__(x1=x1, x2=x2, out=out, **kwargs)
        if result is not NotImplemented:
            return result

        if out is None:
            if np.all(x1 == 0) or np.all(x2 == 0):
                unit_1 = na.unit(x1, unit_dimensionless=1)
                unit_2 = na.unit(x2, unit_dimensionless=1)
                shape = na.broadcast_shapes(na.shape(x1), na.shape(x2))
                return na.broadcast_to(0 * unit_1 * unit_2, shape)

        return np.multiply(
            x1,
            x2,
            out=out,
            **kwargs,
        )

    def mean_trimmed(
        self,
        q: float = .25,
        axis: None | str | Sequence[str] = None,
    ) -> Self:
        """
        Compute the trimmed mean along the specified axes.

        Parameters
        ----------
        q
            The fraction of the largest and smallest elements to remove.
            Must be between 0 and 1/2.
            If the specified fraction does not result in an integer number of elements,
            the number of elements to trim is rounded down.
        axis
            The axis or axes along which to compute the trimmed mean.

        See Also
        --------
        :func:`mean_trimmed` functional version of this method.
        """
        return na.mean_trimmed(
            a=self,
            q=q,
            axis=axis,
        )


@dataclasses.dataclass(eq=False, repr=False)
class AbstractScalarArray(
    AbstractScalar,
    Generic[NDArrayT],
):
    """
    An interface representing a physical scalar array.
    """

    __named_array_priority__: ClassVar[int] = 1

    @property
    def type_abstract(self: Self) -> Type[AbstractScalarArray]:
        return AbstractScalarArray

    @property
    def type_explicit(self: Self) -> Type[ScalarArray]:
        return ScalarArray

    @property
    @abc.abstractmethod
    def ndarray(self: Self) -> bool | int | float | complex | str | np.ndarray | u.Quantity:
        """
        Underlying data that is wrapped by this class.

        This is usually an instance of :class:`numpy.ndarray` or :class:`astropy.units.Quantity`, but it can also be a
        built-in python type such as a :class:`int`, :class:`float`, or :class:`bool`
        """

    @property
    def to_xarray(self: Self) -> xr.DataArray:
        """
        Cast :class:`ScalarArray` to a :class:`xarray.DataArray`.  Useful for saving to netcdf/zarr or using Dask.
        """
        import xarray as xr
        return xr.DataArray(self.ndarray, dims=self.axes)

    @property
    def value(self: Self) -> ScalarArray:
        return self.type_explicit(
            ndarray=na.value(self.ndarray),
            axes=self.axes,
        )

    def astype(
            self: Self,
            dtype: str | np.dtype | Type,
            order: str = 'K',
            casting='unsafe',
            subok: bool = True,
            copy: bool = True,
    ) -> ScalarArray:
        return ScalarArray(
            ndarray=np.asanyarray(self.ndarray).astype(
                dtype=dtype,
                order=order,
                casting=casting,
                subok=subok,
                copy=copy,
            ),
            axes=self.axes,
        )

    def to(
        self: Self,
        unit: u.Unit,
        equivalencies: None | list[tuple[u.Unit, u.Unit]] = [],
        copy: bool = True,
    ) -> ScalarArray:
        ndarray = self.ndarray
        if not isinstance(ndarray, u.Quantity):
            ndarray = ndarray << u.dimensionless_unscaled
        return ScalarArray(
            ndarray=ndarray.to(
                unit=unit,
                equivalencies=equivalencies,
                copy=copy,
            ),
            axes=self.axes,
        )

    def to_value(
        self: Self,
        unit: u.UnitBase,
        equivalencies: None | list[tuple[u.Unit, u.Unit]] = [],
    ) -> Self:
        ndarray = self.ndarray
        if not isinstance(ndarray, u.Quantity):
            ndarray = ndarray << u.dimensionless_unscaled
        return ScalarArray(
            ndarray=ndarray.to_value(
                unit=unit,
                equivalencies=equivalencies,
            ),
            axes=self.axes,
        )

    def ndarray_aligned(self: Self, axes: Sequence[str]) -> np.ndarray:
        """
        Align :attr:`ndarray` to a particular sequence of axes.

        Parameters
        ----------
        axes
            New sequence of axes to align :attr:`ndarray` to.

        Returns
        -------
        An instance of :class:`numpy.ndarray` with the axes aligned.
        """
        axes = tuple(axes)
        axes_self = self.axes

        ndarray = self.ndarray
        if not hasattr(ndarray, "__array_function__"):
            ndarray = np.asanyarray(ndarray)

        if axes == axes_self:
            return ndarray

        destination = []
        for axis_name in axes_self:
            if axis_name not in axes:
                raise ValueError(
                    f"`axes` is missing axes present in the input array. "
                    f"`axes` is {axes} but `self.axes` is {self.axes}"
                )
            destination.append(axes.index(axis_name))

        # Put the axes of this array in the order they have in `axes`,
        # then insert a unit-length axis for each axis this array doesn't have.
        # This avoids :func:`numpy.moveaxis`, whose argument normalization
        # costs more than the rest of this method for a small array.
        destination_sorted = sorted(destination)
        if destination != destination_sorted:
            ndarray = ndarray.transpose(sorted(range(len(destination)), key=destination.__getitem__))
        shape = [1] * len(axes)
        for index, size in zip(destination_sorted, ndarray.shape):
            shape[index] = size
        return ndarray.reshape(shape)

    def add_axes(self: Self, axes: str | Sequence[str]) -> ScalarArray:
        if isinstance(axes, str):
            axes = [axes]
        shape_new = {axis: 1 for axis in axes}
        shape = shape_new | self.shape
        return ScalarArray(
            ndarray=self.ndarray_aligned(shape),
            axes=tuple(shape.keys()),
        )

    def change_axis_index(self: Self, axis: str, index: int) -> ScalarArray:
        """
        Change the position of an axis in this array.

        Parameters
        ----------
        axis
            The name of the logical axis to modify.
        index
            The new index of the logical axis.
        """
        shape = self.shape
        size_axis = shape.pop(axis)
        keys = list(shape.keys())
        values = list(shape.values())
        index = index % len(self.shape) + 1
        keys.insert(index, axis)
        values.insert(index, size_axis)
        shape_new = {k: v for k, v in zip(keys, values)}
        return ScalarArray(
            ndarray=self.ndarray_aligned(shape_new),
            axes=tuple(keys),
        )

    def combine_axes(
            self: Self,
            axes: None | Sequence[str] = None,
            axis_new: None | str = None,
    ) -> ScalarArray:

        if axes is None:
            axes = self.axes

        if axis_new is None:
            axis_new = na.flatten_axes(axes)

        axes_new = list(self.axes)
        shape_new = self.shape
        for axis in axes:
            axes_new.append(axes_new.pop(axes_new.index(axis)))
            shape_new[axis] = shape_new.pop(axis)

        source = []
        destination = []
        for axis in axes:
            source.append(self.axes.index(axis))
            destination.append(axes_new.index(axis))

        for axis in axes:
            axes_new.remove(axis)
            shape_new.pop(axis)
        axes_new.append(axis_new)
        shape_new[axis_new] = -1

        return ScalarArray(
            ndarray=np.moveaxis(self.ndarray, source=source, destination=destination).reshape(tuple(shape_new.values())),
            axes=tuple(axes_new),
        )

    def to_string_array(
            self,
            format_value: str = "%.2f",
            format_unit: str = "latex_inline",
            pad_unit: str = r"$\,$"
    ):
        a = format_value

        unit = self.unit
        if unit is not None:
            a = f"{a}{pad_unit}{unit:{format_unit}}"

        return np.strings.mod(
            a=a,
            values=self.value,
        )

    def _getitem(
            self: Self,
            item: Mapping[str, int | slice | na.AbstractArray] | na.AbstractArray,
    ):

        if isinstance(item, AbstractScalarArray):

            if not set(item.shape).issubset(self.axes):
                raise ValueError(
                    f"the axes in item, {item.axes}, must be a subset of the axes in the array, {self.axes}")

            # Skip :func:`numpy.moveaxis` when it would not move anything,
            # unless it is needed to convert a Python scalar to an array.
            value = self.ndarray
            source = [self.axes.index(axis) for axis in item.axes]
            destination = list(range(len(item.axes)))
            if source != destination or not isinstance(value, np.ndarray):
                value = np.moveaxis(value, source=source, destination=destination)

            if item.shape:
                axis_new = item.axes_flattened
            else:
                axis_new = "boolean"

            value = value[item.ndarray]
            if value.ndim != 1:
                value = np.moveaxis(value, 0, ~0)

            return ScalarArray(
                ndarray=value,
                axes=tuple(axis for axis in self.axes if axis not in item.axes) + (axis_new, )
            )

        elif isinstance(item, dict):

            axes = self.axes

            item = {ax: item[ax] for ax in item if ax in axes}

            if not item:
                if not axes:
                    ndarray = self.ndarray
                    if isinstance(ndarray, np.ndarray):
                        return self.replace(ndarray=self.ndarray[()])
                    else:
                        return self
                else:
                    return self

            item_advanced = dict()      # type: typ.Dict[str, AbstractScalarArray]
            for axis in item:
                item_axis = item[axis]
                if isinstance(item_axis, na.AbstractArray):
                    if isinstance(item_axis, AbstractScalarArray):
                        item_advanced[axis] = item_axis
                    else:
                        return NotImplemented
                elif np.issubdtype(type(item_axis), np.integer):
                    item_advanced[axis] = item_axis

            shape_advanced = _gather_unnamed_axes(item, item_advanced, self.shape)

            # `item` names at least one axis of this array here,
            # so :attr:`ndarray` is an array and indexing it needs no conversion.
            ndarray_organized = self.ndarray
            source = tuple(axes.index(ax) for ax in item_advanced)
            destination = tuple(range(len(item_advanced)))
            if source != destination:
                ndarray_organized = np.moveaxis(
                    ndarray_organized,
                    source=source,
                    destination=destination,
                )

            axes_basic = tuple(ax for ax in axes if ax not in item_advanced)
            axes_self = tuple(item_advanced) + axes_basic
            axes_value = tuple(shape_advanced) + axes_basic

            index = [slice(None)] * self.ndim   # type: list[int | slice | AbstractScalar]
            for ax in item:
                item_axis = item[ax]
                if item_axis is None:
                    continue
                if isinstance(item_axis, na.AbstractScalarArray):
                    item_axis = item_axis.ndarray_aligned(shape_advanced)
                index[axes_self.index(ax)] = item_axis

            return ScalarArray(
                ndarray=ndarray_organized[tuple(index)],
                axes=axes_value,
            )

        else:
            return NotImplemented

    def _getitem_reversed(
            self: Self,
            array: na.AbstractArray,
            item: Mapping[str, int | slice | na.AbstractArray] | na.AbstractArray,
    ):
        return NotImplemented

    def __bool__(self: Self) -> bool:
        return super().__bool__() and self.ndarray.__bool__()

    def __mul__(self: Self, other: na.ArrayLike | u.Unit) -> ScalarArray:
        if isinstance(other, u.UnitBase):
            return ScalarArray(
                ndarray=self.ndarray * other,
                axes=self.axes,
            )
        else:
            return super().__mul__(other)

    def __lshift__(self: Self, other: na.ArrayLike | u.UnitBase) -> ScalarArray:
        if isinstance(other, u.UnitBase):
            return ScalarArray(
                ndarray=self.ndarray << other,
                axes=self.axes
            )
        else:
            return super().__lshift__(other)

    def __truediv__(self: Self, other: na.ArrayLike | u.UnitBase) -> ScalarArray:
        if isinstance(other, u.UnitBase):
            return ScalarArray(
                ndarray=self.ndarray / other,
                axes=self.axes
            )
        else:
            return super().__truediv__(other)

    def __array_ufunc__(
            self,
            ufunc: np.ufunc,
            method: str,
            *inputs,
            **kwargs,
    ) -> None | ScalarArray | tuple[ScalarArray, ...]:

        # A fast path for the most common case, a plain call of a ufunc
        # whose array operands are all instances of :class:`ScalarArray`.
        if method == "__call__" and not kwargs and ufunc is not np.matmul:
            shapes = []
            for inp in inputs:
                if type(inp) is ScalarArray:
                    shapes.append(inp.shape)
                elif inp is None or isinstance(inp, na.AbstractArray):
                    break
            else:
                axes = tuple(na.broadcast_shapes(*shapes))
                result_ndarray = ufunc(*[
                    inp.ndarray_aligned(axes) if type(inp) is ScalarArray else inp
                    for inp in inputs
                ])
                if ufunc.nout == 1:
                    return ScalarArray(result_ndarray, axes=axes)
                return tuple(ScalarArray(r, axes=axes) for r in result_ndarray)

        result = super().__array_ufunc__(
            ufunc,
            method,
            *inputs,
            **kwargs,
        )
        if result is not NotImplemented:
            return result

        if ufunc is np.matmul:
            return NotImplemented

        nout = ufunc.nout

        kwargs_ndarray = kwargs.copy()

        if "out" in kwargs_ndarray:
            out = kwargs_ndarray["out"]
            out_normalized = list()
            for o in out:
                if o is not None:
                    if isinstance(o, ScalarArray):
                        if isinstance(o.ndarray, np.ndarray):
                            o = o.ndarray
                        else:
                            o = None
                    else:
                        return NotImplemented
                out_normalized.append(o)
            kwargs_ndarray["out"] = tuple(out_normalized)
        else:
            out = (None, ) * nout

        out_arrays = tuple(o for o in out if o is not None)
        if out_arrays:
            shape = out_arrays[0].shape
            if any(o.shape != shape for o in out_arrays[1:]):
                raise ValueError(
                    f"all the `out` arrays should have the same shape, got {tuple(o.shape for o in out_arrays)}"
                )
        else:
            shape = na.shape_broadcasted(*inputs)

        if 'where' in kwargs_ndarray:
            if isinstance(kwargs_ndarray['where'], na.AbstractArray):
                if isinstance(kwargs_ndarray['where'], na.AbstractScalarArray):
                    kwargs_ndarray['where'] = kwargs_ndarray['where'].ndarray_aligned(shape)
                else:
                    return NotImplemented

        inputs_ndarray = []
        for inp in inputs:
            if isinstance(inp, na.AbstractArray):
                if isinstance(inp, AbstractScalarArray):
                    inp = inp.ndarray_aligned(shape)
                else:
                    return NotImplemented
            elif inp is None:
                return None
            inputs_ndarray.append(inp)

        result_ndarray = getattr(ufunc, method)(*inputs_ndarray, **kwargs_ndarray)
        if nout == 1:
            result_ndarray = (result_ndarray, )
        result = list(ScalarArray(result_ndarray[i], axes=tuple(shape.keys())) for i in range(nout))

        for i in range(nout):
            if out[i] is not None:
                out[i].ndarray = result[i].ndarray
                result[i] = out[i]

        if nout == 1:
            result = result[0]
        else:
            result = tuple(result)
        return result


    def __array_function__(
            self: Self,
            func: Callable,
            types: Collection,
            args: tuple,
            kwargs: dict[str, Any],
    ):
        result = super().__array_function__(func=func, types=types, args=args, kwargs=kwargs)
        if result is not NotImplemented:
            return result

        handlers, handled = _array_function_dispatch()

        if func in handlers:
            return handlers[func](func, *args, **kwargs)

        if func in handled:
            return handled[func](*args, **kwargs)

        return NotImplemented

    def __named_array_function__(self, func, *args, **kwargs):
        result = super().__named_array_function__(func, *args, **kwargs)
        if result is not NotImplemented:
            return result

        from . import scalar_named_array_functions

        if func in scalar_named_array_functions.ASARRAY_LIKE_FUNCTIONS:
            return scalar_named_array_functions.asarray_like(func=func, *args, **kwargs)

        if func in scalar_named_array_functions.RANDOM_FUNCTIONS:
            return scalar_named_array_functions.random(func=func, *args, **kwargs)

        if func in scalar_named_array_functions.PLT_PLOT_LIKE_FUNCTIONS:
            return scalar_named_array_functions.plt_plot_like(func, *args, **kwargs)

        if func in scalar_named_array_functions.PLT_AXES_SETTERS:
            return scalar_named_array_functions.plt_axes_setter(func, *args, **kwargs)

        if func in scalar_named_array_functions.PLT_AXES_GETTERS:
            return scalar_named_array_functions.plt_axes_getter(func, *args, **kwargs)

        if func in scalar_named_array_functions.PLT_GET_LIM:
            return scalar_named_array_functions.plt_get_lim(func, *args, **kwargs)

        if func in scalar_named_array_functions.PLT_AXES_ATTRIBUTES:
            return scalar_named_array_functions.plt_axes_attribute(func, *args, **kwargs)

        if func in scalar_named_array_functions.NDFILTER_FUNCTIONS:
            return scalar_named_array_functions.ndfilter(func, *args, **kwargs)

        if func in scalar_named_array_functions.DESPIKE_FUNCTIONS:
            return scalar_named_array_functions.despike(func, *args, **kwargs)

        if func in scalar_named_array_functions.HANDLED_FUNCTIONS:
            return scalar_named_array_functions.HANDLED_FUNCTIONS[func](*args, **kwargs)

        return NotImplemented

    def matrix_multiply(
            self: Self,
            other: AbstractScalar,
            axis_rows: str,
            axis_columns: str,
    ) -> ScalarArray:

        shape = self.shape_broadcasted(other)
        shape_rows = shape.pop(axis_rows)
        shape_columns = shape.pop(axis_columns)
        shape = {**shape, axis_rows: shape_rows, axis_columns: shape_columns}

        data_self = self.ndarray_aligned(shape)
        data_other = other.ndarray_aligned(shape)

        return ScalarArray(
            ndarray=np.matmul(data_self, data_other),
            axes=list(shape.keys()),
        )

    def matrix_determinant(
            self: Self,
            axis_rows: str,
            axis_columns: str
    ) -> ScalarArray:
        shape = self.shape
        if shape[axis_rows] != shape[axis_columns]:
            raise ValueError('Matrix must be square')

        if shape[axis_rows] == 2:
            a = self[{axis_rows: 0, axis_columns: 0}]
            b = self[{axis_rows: 0, axis_columns: 1}]
            c = self[{axis_rows: 1, axis_columns: 0}]
            d = self[{axis_rows: 1, axis_columns: 1}]
            return a * d - b * c

        elif shape[axis_rows] == 3:
            a = self[{axis_rows: 0, axis_columns: 0}]
            b = self[{axis_rows: 0, axis_columns: 1}]
            c = self[{axis_rows: 0, axis_columns: 2}]
            d = self[{axis_rows: 1, axis_columns: 0}]
            e = self[{axis_rows: 1, axis_columns: 1}]
            f = self[{axis_rows: 1, axis_columns: 2}]
            g = self[{axis_rows: 2, axis_columns: 0}]
            h = self[{axis_rows: 2, axis_columns: 1}]
            i = self[{axis_rows: 2, axis_columns: 2}]
            return (a * e * i) + (b * f * g) + (c * d * h) - (c * e * g) - (b * d * i) - (a * f * h)

        else:
            value = np.moveaxis(
                a=self.ndarray,
                source=[self.axis_names.index(axis_rows), self.axis_names.index(axis_columns)],
                destination=[~1, ~0],
            )

            axes_new = list(self.axes)
            axes_new.remove(axis_rows)
            axes_new.remove(axis_columns)

            return ScalarArray(
                ndarray=np.linalg.det(value),
                axes=tuple(axes_new),
            )

    def matrix_inverse(
            self: Self,
            axis_rows: str,
            axis_columns: str,
    ) -> ScalarArray:

        axis_rows_inverse = axis_columns
        axis_columns_inverse = axis_rows

        index_axis_rows = self.axes.index(axis_rows)
        index_axis_columns = self.axes.index(axis_columns)
        value = np.moveaxis(
            a=self.ndarray,
            source=[index_axis_rows, index_axis_columns],
            destination=[~1, ~0],
        )

        axes_new = list(self.axes)
        axes_new.remove(axis_rows)
        axes_new.remove(axis_columns)
        axes_new.append(axis_rows_inverse)
        axes_new.append(axis_columns_inverse)

        return ScalarArray(
            ndarray=np.linalg.inv(value),
            axes=tuple(axes_new),
        )

    def filter_median(
            self: Self,
            shape_kernel: dict[str, int],
            mode: str = 'reflect',
    ):

        import scipy.ndimage
        shape = self.shape
        shape_kernel_final = {axis: shape_kernel[axis] if axis in shape_kernel else 1 for axis in shape}

        inp = self.ndarray
        if isinstance(inp, u.Quantity):
            inp = inp.value
        result = ScalarArray(
            ndarray=scipy.ndimage.median_filter(
                input=inp,
                size=tuple(shape_kernel_final.values()),
                mode=mode,
            ),
            axes=self.axes,
        )
        if isinstance(self.ndarray, u.Quantity):
            result = result << self.unit

        return result


ScalarLike = Union[na.QuantityLike, AbstractScalar]


@dataclasses.dataclass(eq=False, repr=False)
class AbstractExplicitScalarArray(
    AbstractScalar,
    na.AbstractExplicitArray,
):
    """An interface describing an explicit physical scalar."""


@dataclasses.dataclass(eq=False, repr=False)
class ScalarArray(
    AbstractScalarArray,
    AbstractExplicitScalarArray,
    Generic[NDArrayT],
):
    """
    An array representing a scalar quantity (like pressure or temperature) with names for each of its `N` axes.

    A :class:`ScalarArray` is defined by a :class:`numpy.ndarray` and a :class:`tuple` of axis names.

    .. jupyter-execute::

        import numpy as np
        import named_arrays as na

        x = np.array([1, 2, 3])
        x = na.ScalarArray(x, axes=('position_x', ))
        print(x)

    They can also be defined using a :class:`astropy.units.Quantity`, or ascribed units after creation.

    .. jupyter-execute::

        import astropy.units as u

        x = x * u.cm

        print(x)

    What happens when we do math with instances of :class:`ScalarArray`?

    .. jupyter-execute::

        y = np.array([4, 5, 6]) * u.mm

        y = na.ScalarArray(y, axes=('position_y', ))
        print(y**2)

        radius = np.sqrt(x**2 + y**2)
        print(radius)
        print(radius.shape)

    Note how when performing mathematical operations on two instances of :class:`ScalarArray` with different axes, the
    arrays are automatically broadcast over every axis. There is no need to insert extra dimensions for alignment like
    you would normally do with instances of :class:`numpy.ndarray`.

    We can also use reduction operators (mean, sum, etc) on instances of :class:`ScalarArray` by using the axis name
    instead of the axis index.

    .. jupyter-execute::

        print(radius.mean())
        print(radius.mean(axis='position_x'))
    """

    # The operators declared on `AbstractArray` can only promise the widest
    # array type. The result of an operation is the explicit array of the
    # highest family involved, so the result is `Self` unless a higher family
    # absorbs it. Declarations only; the implementation is inherited.
    if TYPE_CHECKING:  # pragma: nocover

        @overload
        def __add__(self, other: na.AbstractFunctionArray) -> na.AbstractFunctionArray: ...

        @overload
        def __add__(self, other: na.AbstractVectorArray) -> na.AbstractVectorArray: ...

        @overload
        def __add__(self, other: na.AbstractUncertainScalarArray) -> na.AbstractUncertainScalarArray: ...

        @overload
        def __add__(self, other: na.ArrayLike) -> Self: ...

        @overload
        def __sub__(self, other: na.AbstractFunctionArray) -> na.AbstractFunctionArray: ...

        @overload
        def __sub__(self, other: na.AbstractVectorArray) -> na.AbstractVectorArray: ...

        @overload
        def __sub__(self, other: na.AbstractUncertainScalarArray) -> na.AbstractUncertainScalarArray: ...

        @overload
        def __sub__(self, other: na.ArrayLike) -> Self: ...

        @overload
        def __floordiv__(self, other: na.AbstractFunctionArray) -> na.AbstractFunctionArray: ...

        @overload
        def __floordiv__(self, other: na.AbstractVectorArray) -> na.AbstractVectorArray: ...

        @overload
        def __floordiv__(self, other: na.AbstractUncertainScalarArray) -> na.AbstractUncertainScalarArray: ...

        @overload
        def __floordiv__(self, other: na.ArrayLike) -> Self: ...

        @overload
        def __mod__(self, other: na.AbstractFunctionArray) -> na.AbstractFunctionArray: ...

        @overload
        def __mod__(self, other: na.AbstractVectorArray) -> na.AbstractVectorArray: ...

        @overload
        def __mod__(self, other: na.AbstractUncertainScalarArray) -> na.AbstractUncertainScalarArray: ...

        @overload
        def __mod__(self, other: na.ArrayLike) -> Self: ...

        @overload
        def __pow__(self, other: na.AbstractFunctionArray) -> na.AbstractFunctionArray: ...

        @overload
        def __pow__(self, other: na.AbstractVectorArray) -> na.AbstractVectorArray: ...

        @overload
        def __pow__(self, other: na.AbstractUncertainScalarArray) -> na.AbstractUncertainScalarArray: ...

        @overload
        def __pow__(self, other: na.ArrayLike) -> Self: ...

        @overload
        def __radd__(self, other: na.AbstractFunctionArray) -> na.AbstractFunctionArray: ...

        @overload
        def __radd__(self, other: na.AbstractVectorArray) -> na.AbstractVectorArray: ...

        @overload
        def __radd__(self, other: na.AbstractUncertainScalarArray) -> na.AbstractUncertainScalarArray: ...

        @overload
        def __radd__(self, other: na.ArrayLike) -> Self: ...

        @overload
        def __rsub__(self, other: na.AbstractFunctionArray) -> na.AbstractFunctionArray: ...

        @overload
        def __rsub__(self, other: na.AbstractVectorArray) -> na.AbstractVectorArray: ...

        @overload
        def __rsub__(self, other: na.AbstractUncertainScalarArray) -> na.AbstractUncertainScalarArray: ...

        @overload
        def __rsub__(self, other: na.ArrayLike) -> Self: ...

        @overload
        def __rmul__(self, other: na.AbstractFunctionArray) -> na.AbstractFunctionArray: ...

        @overload
        def __rmul__(self, other: na.AbstractVectorArray) -> na.AbstractVectorArray: ...

        @overload
        def __rmul__(self, other: na.AbstractUncertainScalarArray) -> na.AbstractUncertainScalarArray: ...

        @overload
        def __rmul__(self, other: na.ArrayLike) -> Self: ...

        @overload
        def __rtruediv__(self, other: na.AbstractFunctionArray) -> na.AbstractFunctionArray: ...

        @overload
        def __rtruediv__(self, other: na.AbstractVectorArray) -> na.AbstractVectorArray: ...

        @overload
        def __rtruediv__(self, other: na.AbstractUncertainScalarArray) -> na.AbstractUncertainScalarArray: ...

        @overload
        def __rtruediv__(self, other: na.ArrayLike) -> Self: ...

        @overload
        def __rfloordiv__(self, other: na.AbstractFunctionArray) -> na.AbstractFunctionArray: ...

        @overload
        def __rfloordiv__(self, other: na.AbstractVectorArray) -> na.AbstractVectorArray: ...

        @overload
        def __rfloordiv__(self, other: na.AbstractUncertainScalarArray) -> na.AbstractUncertainScalarArray: ...

        @overload
        def __rfloordiv__(self, other: na.ArrayLike) -> Self: ...

        @overload
        def __rmod__(self, other: na.AbstractFunctionArray) -> na.AbstractFunctionArray: ...

        @overload
        def __rmod__(self, other: na.AbstractVectorArray) -> na.AbstractVectorArray: ...

        @overload
        def __rmod__(self, other: na.AbstractUncertainScalarArray) -> na.AbstractUncertainScalarArray: ...

        @overload
        def __rmod__(self, other: na.ArrayLike) -> Self: ...

        @overload
        def __rpow__(self, other: na.AbstractFunctionArray) -> na.AbstractFunctionArray: ...

        @overload
        def __rpow__(self, other: na.AbstractVectorArray) -> na.AbstractVectorArray: ...

        @overload
        def __rpow__(self, other: na.AbstractUncertainScalarArray) -> na.AbstractUncertainScalarArray: ...

        @overload
        def __rpow__(self, other: na.ArrayLike) -> Self: ...

        @overload
        def __lt__(self, other: na.AbstractFunctionArray) -> na.AbstractFunctionArray: ...

        @overload
        def __lt__(self, other: na.AbstractVectorArray) -> na.AbstractVectorArray: ...

        @overload
        def __lt__(self, other: na.AbstractUncertainScalarArray) -> na.AbstractUncertainScalarArray: ...

        @overload
        def __lt__(self, other: na.ArrayLike) -> Self: ...

        @overload
        def __le__(self, other: na.AbstractFunctionArray) -> na.AbstractFunctionArray: ...

        @overload
        def __le__(self, other: na.AbstractVectorArray) -> na.AbstractVectorArray: ...

        @overload
        def __le__(self, other: na.AbstractUncertainScalarArray) -> na.AbstractUncertainScalarArray: ...

        @overload
        def __le__(self, other: na.ArrayLike) -> Self: ...

        @overload
        def __gt__(self, other: na.AbstractFunctionArray) -> na.AbstractFunctionArray: ...

        @overload
        def __gt__(self, other: na.AbstractVectorArray) -> na.AbstractVectorArray: ...

        @overload
        def __gt__(self, other: na.AbstractUncertainScalarArray) -> na.AbstractUncertainScalarArray: ...

        @overload
        def __gt__(self, other: na.ArrayLike) -> Self: ...

        @overload
        def __ge__(self, other: na.AbstractFunctionArray) -> na.AbstractFunctionArray: ...

        @overload
        def __ge__(self, other: na.AbstractVectorArray) -> na.AbstractVectorArray: ...

        @overload
        def __ge__(self, other: na.AbstractUncertainScalarArray) -> na.AbstractUncertainScalarArray: ...

        @overload
        def __ge__(self, other: na.ArrayLike) -> Self: ...

        @overload
        def __mul__(self, other: na.AbstractFunctionArray) -> na.AbstractFunctionArray: ...

        @overload
        def __mul__(self, other: na.AbstractVectorArray) -> na.AbstractVectorArray: ...

        @overload
        def __mul__(self, other: na.AbstractUncertainScalarArray) -> na.AbstractUncertainScalarArray: ...

        @overload
        def __mul__(self, other: na.ArrayLike | u.UnitBase) -> Self: ...

        @overload
        def __truediv__(self, other: na.AbstractFunctionArray) -> na.AbstractFunctionArray: ...

        @overload
        def __truediv__(self, other: na.AbstractVectorArray) -> na.AbstractVectorArray: ...

        @overload
        def __truediv__(self, other: na.AbstractUncertainScalarArray) -> na.AbstractUncertainScalarArray: ...

        @overload
        def __truediv__(self, other: na.ArrayLike | u.UnitBase) -> Self: ...

        @overload
        def __lshift__(self, other: na.AbstractFunctionArray) -> na.AbstractFunctionArray: ...

        @overload
        def __lshift__(self, other: na.AbstractVectorArray) -> na.AbstractVectorArray: ...

        @overload
        def __lshift__(self, other: na.AbstractUncertainScalarArray) -> na.AbstractUncertainScalarArray: ...

        @overload
        def __lshift__(self, other: na.ArrayLike | u.UnitBase) -> Self: ...

        def __neg__(self) -> Self: ...

        def __pos__(self) -> Self: ...

        def __abs__(self) -> Self: ...


    ndarray: None | NDArrayT = 0
    """
    Underlying data that is wrapped by this class.

    This is usually an instance of :class:`numpy.ndarray` or :class:`astropy.units.Quantity`, but it can also be a
    built-in python type such as a :class:`int`, :class:`float`, or :class:`bool`
    """

    axes: None | str | tuple[str, ...] = None
    """
    A :class:`tuple` of :class:`str` representing the names of each dimension of this array.

    Must have the same length as the number of dimensions of this array.
    """

    def __post_init__(self: Self):
        if self.axes is None:
            self.axes = tuple()
        if isinstance(self.axes, str):
            self.axes = (self.axes, )
        if getattr(self.ndarray, 'ndim', 0) != len(self.axes):  # pragma: nocover
            raise ValueError(
                f'The number of axis names, {self.axes}, '
                f'must match the number of dimensions, {np.ndim(self.ndarray)}.'
            )
        if len(self.axes) != len(set(self.axes)):
            raise ValueError(f'Each axis name must be unique, got {self.axes}.')

    @classmethod
    def from_scalar_array(
            cls: type[Self],
            a: float | u.Quantity | na.AbstractScalarArray,
            like: None | Self = None,
    ) -> Self:

        self = super().from_scalar_array(a=a, like=like)

        if isinstance(a, na.AbstractArray):
            if isinstance(a, na.AbstractScalarArray):
                self.ndarray = a.ndarray
                self.axes = a.axes
            else:
                raise TypeError(
                    f"If `a` is an instance of `{na.AbstractArray.__name__}`, it must be an instance of "
                    f"`{na.AbstractScalarArray.__name__}`, got `{type(a).__name__}`."
                )
        else:
            self.ndarray = a
            self.axes = tuple()

        return self

    @classmethod
    def from_xarray(cls, dataarray: xr.DataArray) -> Self:
        """
        Convert :class:`xarray.DataArray` into a :class:`ScalarArray`
        """
        return cls(dataarray.data, axes=dataarray.dims)

    @classmethod
    def empty(cls: Type[Self], shape: dict[str, int], dtype: Type | np.dtype = float) -> Self:
        """
        Create a new empty array

        Parameters
        ----------
        shape
            shape of the new array
        dtype
            data type of the new array

        Returns
        -------
            A new empty array with the specified shape and data type
        """
        return cls(
            ndarray=np.empty(shape=tuple(shape.values()), dtype=dtype),
            axes=tuple(shape.keys()),
        )

    @classmethod
    def zeros(cls: Type[Self], shape: dict[str, int], dtype: Type | np.dtype = float) -> Self:
        """
        Create a new array of zeros

        Parameters
        ----------
        shape
            shape of the new array
        dtype
            data type of the new array

        Returns
        -------
            A new array of zeros with the specified shape and data type
        """
        return cls(
            ndarray=np.zeros(shape=tuple(shape.values()), dtype=dtype),
            axes=tuple(shape.keys()),
        )

    @classmethod
    def ones(cls: Type[Self], shape: dict[str, int], dtype: Type | np.dtype = float) -> Self:
        """
        Create a new array of ones

        Parameters
        ----------
        shape
            shape of the new array
        dtype
            data type of the new array

        Returns
        -------
            A new array of ones with the specified shape and data type
        """
        return cls(
            ndarray=np.ones(shape=tuple(shape.values()), dtype=dtype),
            axes=tuple(shape.keys()),
        )

    @classmethod
    def full(
        cls: Type[Self],
        shape: dict[str, int],
        fill_value: float | u.Quantity,
        dtype: None | Type | np.dtype = None,
    ) -> Self:
        """
        Create a new array filled with `fill_value`.

        Parameters
        ----------
        shape
            shape of the new array
        fill_value
            value with which to fill the new array
        dtype
            data type of the new array

        Returns
        -------
            A new array of the specified shape filled with `fill_value`
        """
        return cls(
            ndarray=np.full(shape=tuple(shape.values()), fill_value=fill_value, dtype=dtype),
            axes=tuple(shape.keys()),
        )

    @property
    def shape(self: Self) -> dict[str, int]:
        try:
            return dict(zip(self.axes, self.ndarray.shape, strict=True))
        except AttributeError:
            return dict()

    @property
    def ndim(self: Self) -> int:
        return np.ndim(self.ndarray)

    @property
    def size(self: Self) -> int:
        return np.size(self.ndarray)

    @property
    def dtype(self: Self) -> np.dtype:
        return na.get_dtype(self.ndarray)

    @property
    def explicit(self: Self) -> Self:
        return self

    def __setitem__(
            self: Self,
            item: Mapping[str, int | slice | na.AbstractArray] | na.AbstractArray,
            value: int | float | u.Quantity | AbstractScalarArray,
    ) -> None:

        shape_self = self.shape

        if isinstance(value, na.AbstractArray):
            if isinstance(value, na.AbstractScalarArray):
                value = value.explicit
            else:
                raise TypeError(
                    f"if `value` is an instance of `AbstractArray`, it must be an instance of `AbstractScalarArray`, "
                    f"got {type(value)}"
                )
        else:
            value = ScalarArray(value)

        if isinstance(item, AbstractScalarArray):

            item = item.explicit
            shape_item = item.shape

            if not set(item.shape).issubset(shape_self):
                raise ValueError(
                    f"if `item` is an instance of `{na.AbstractArray.__name__}`, "
                    f"`item.axes`, {item.axes}, should be a subset of `self.axes`, {self.axes}"
                )

            if shape_item:
                axis_new = item.axes_flattened
            else:
                axis_new = "boolean"

            axes_untouched = tuple(ax for ax in shape_self if ax not in shape_item)
            axes_value = (axis_new, ) + axes_untouched
            axes_self = tuple(shape_item) + axes_untouched

            self.ndarray_aligned(axes_self)[item.ndarray] = value.ndarray_aligned(axes_value)

        elif isinstance(item, dict):

            if not set(item).issubset(shape_self):
                raise ValueError(
                    f"{item.keys()=} must be a subset of {self.axes=}"
                )

            item = dict(item)
            item_advanced = dict()  # type: typ.Dict[str, AbstractScalarArray]
            for axis in item:
                item_axis = item[axis]
                if isinstance(item_axis, na.AbstractUncertainScalarArray):
                    from .uncertainties import uncertainties
                    item_axis = item[axis] = uncertainties._certain(item_axis)
                if isinstance(item_axis, na.AbstractArray):
                    if isinstance(item_axis, AbstractScalarArray):
                        item_advanced[axis] = item_axis
                    else:  #pragma: nocover
                        raise TypeError(
                            "if `item[axis]` is an instance of `AbstractArray`, "
                            "it must be an instance of `AbstractScalarArray`, "
                            f"got {type(item[axis])=}."
                        )
                elif isinstance(item_axis, int):
                    item_advanced[axis] = item_axis

            shape_advanced = _gather_unnamed_axes(item, item_advanced, shape_self)

            axes_basic = tuple(ax for ax in shape_self if ax not in item_advanced)
            axes_self = tuple(item_advanced) + axes_basic
            axes_value = tuple(shape_advanced) + axes_basic

            index = [slice(None)] * len(axes_self)   # type: list[Union[int, slice, AbstractScalar]]
            for axis in item:
                item_axis = item[axis]
                if isinstance(item_axis, na.AbstractScalarArray):
                    item_axis = item_axis.ndarray_aligned(shape_advanced)
                index[axes_self.index(axis)] = item_axis

            if value.shape:
                value = value.ndarray_aligned(axes_value)
            else:
                value = value.ndarray

            self.ndarray_aligned(axes_self)[tuple(index)] = value

        elif isinstance(item, na.AbstractUncertainScalarArray):
            from .uncertainties import uncertainties
            self[uncertainties._certain(item)] = value

        else:
            raise TypeError(
                f"`item` must be an instance of `{AbstractScalarArray.__name__}`, "
                f"`{na.AbstractUncertainScalarArray.__name__}`, or `{dict.__name__}`, "
                f"got `{type(item)}`."
            )


@dataclasses.dataclass(eq=False, repr=False)
class AbstractImplicitScalarArray(
    AbstractScalarArray,
    na.AbstractImplicitArray,
):

    @property
    def ndarray(self: Self) -> na.QuantityLike:
        return self.explicit.ndarray

    @property
    def dtype(self: Self) -> np.dtype:
        return self.explicit.dtype

    def _attr_normalized(self, name: str) -> ScalarArray:

        attr = getattr(self, name)

        if isinstance(attr, na.AbstractArray):
            if isinstance(attr, na.AbstractScalarArray):
                result = attr
            else:
                raise TypeError(
                    f"if `{name}` is an instance of `AbstractArray`, it must be an instance of `AbstractScalarArray`, "
                    f"got {type(attr)}"
                )
        else:
            result = ScalarArray(attr)

        return result


@dataclasses.dataclass(eq=False, repr=False)
class AbstractScalarRandomSample(
    AbstractImplicitScalarArray,
    na.AbstractRandomSample,
):
    pass


@dataclasses.dataclass(eq=False, repr=False)
class ScalarUniformRandomSample(
    AbstractScalarRandomSample,
    na.AbstractUniformRandomSample[ScalarStartT, ScalarStopT],
):
    def volume_cell(self, axis: None | str | Sequence[str]) -> na.AbstractScalar:
        axis = na.axis_normalized(self, axis)
        if len(axis) != 1:
            raise ValueError(
                f"{axis=} must have exactly one element for scalars."
            )
        axis, = axis

        shape_random = self.shape_random
        if axis in shape_random:
            result = (self.stop - self.start) / shape_random[axis]
        else:
            result = super().volume_cell(axis)

        return result


@dataclasses.dataclass(eq=False, repr=False)
class ScalarNormalRandomSample(
    AbstractScalarRandomSample,
    na.AbstractNormalRandomSample[CenterT, WidthT],
):
    pass


@dataclasses.dataclass(eq=False, repr=False)
class ScalarPoissonRandomSample(
    AbstractScalarRandomSample,
    na.AbstractPoissonRandomSample[CenterT],
):
    pass


@dataclasses.dataclass(eq=False, repr=False)
class AbstractParameterizedScalarArray(
    AbstractImplicitScalarArray,
    na.AbstractParameterizedArray,
):
    pass


@dataclasses.dataclass(eq=False, repr=False)
class ScalarArrayRange(
    AbstractParameterizedScalarArray,
    na.AbstractArrayRange[ScalarStartT, ScalarStopT],
):
    """
    An :class:`AbstractScalarArray` over the range [:attr:`start`, :attr:`stop`) incremented by :attr:`step`.
    An analog to :func:`numpy.arange`.

    :class:`ScalarArrayRange` can be used to create a :class:`ScalarArray` of integers.

    .. jupyter-execute::

        import named_arrays as na
        x = na.ScalarArrayRange(1, 8, axis = "x")
        print(x.explicit)
        print(x.shape)

    Note above that ``x`` does not include :attr:`stop`, and won't in almost all cases.  :class:`ScalarArrayRange` can be used to
    create an increasing :class:`ScalarArray` of floats, even with non integer steps.

    .. jupyter-execute::

        x = na.ScalarArrayRange(-0.5, 3, "x", 0.25)
        print(x.explicit)

    For the above, and more complicated uses, it is recommended to use :class:`ScalarLinearSpace` instead.  See numpy
    documentation of :func:`numpy.arange` for more info.
    """
    pass


@dataclasses.dataclass(eq=False, repr=False)
class AbstractScalarSpace(
    AbstractParameterizedScalarArray,
    na.AbstractSpace,
):
    pass


@dataclasses.dataclass(eq=False, repr=False)
class ScalarLinearSpace(
    AbstractScalarSpace,
    na.AbstractLinearSpace[StartT, StopT, str, int],
):
    """
    An evenly spaced :class:`ScalarArray` ranging from start to stop with num elements.

    Most often, instances of :class:`ScalarArray` won't be formed directly from a :class:`numpy.ndarray`, but through
    more useful routines like :class:`ScalarLinearSpace`, a named_arrays equivalent to :func:`numpy.linspace`.
    For example, one can quickly create an evenly spaced coordinate (or axis) array with units.

    .. jupyter-execute::

        import named_arrays as na
        import astropy.units as u

        photon_energy = na.ScalarLinearSpace(1, 10, axis="energy", num=10) * u.keV
        print(photon_energy.shape)
        print(photon_energy)

    Then easily convert that into a wavelength.

    .. jupyter-execute::

        wavelength = (1240 * u.eV * u.nm / photon_energy).to(u.nm)
        print(wavelength)
    """

    def volume_cell(self, axis: None | str | Sequence[str]) -> na.AbstractScalar:
        axis = na.axis_normalized(self, axis)
        if len(axis) != 1:
            raise ValueError(
                f"{axis=} must have exactly one element for scalars."
            )
        axis, = axis

        if axis == self.axis:
            result = self.step

        else:
            result = super().volume_cell(axis)

        return result

    # def index(
    #         self: ScalarLinearSpaceT,
    #         value: ScalarLinearSpaceT,
    #         axis: None | str | Sequence[str] = None,
    # ) -> dict[str, ScalarArrayT]:
    #     result = super().index(
    #         value=value,
    #         axis=[a for a in axis if a != self.axis],
    #     )
    #     result[self.axis] = (value - self.start) / self.step
    #
    #     return result
    #
    # def index_nearest(self, value: AbstractScalarT) -> typ.Dict[str, AbstractScalarT]:
    #     return {self.axis: np.rint((value - self.start) / self.step).astype(int)}
    #
    # def index_below(self, value: AbstractScalarT) -> typ.Dict[str, AbstractScalarT]:
    #     return {self.axis: (value - self.start) // self.step}


@dataclasses.dataclass(eq=False, repr=False)
class ScalarStratifiedRandomSpace(
    ScalarLinearSpace[StartT, StopT],
    na.AbstractStratifiedRandomSpace[StartT, StopT, str, int],
):
    # The linear space listed first is a dataclass whose ``centers`` field
    # would otherwise take precedence over the default of
    # :class:`~named_arrays.AbstractStratifiedRandomSpace`.
    centers: bool = True


@dataclasses.dataclass(eq=False, repr=False)
class ScalarLogarithmicSpace(
    AbstractScalarSpace,
    na.AbstractLogarithmicSpace[StartExponentT, StopExponentT, BaseT, str, int],
):
    pass


@dataclasses.dataclass(eq=False, repr=False)
class ScalarGeometricSpace(
    AbstractScalarSpace,
    na.AbstractGeometricSpace[StartT, StopT, str, int],
):
    pass
