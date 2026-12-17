from typing import Callable, Sequence, Any, Literal, TYPE_CHECKING
import collections
import math
import numpy as np
import numpy.typing as npt
import numexpr
import astropy.units as u
import astroscrappy
import named_arrays as na
from . import scalars
from ..geometry._point_in_polygon import _point_in_polygon_quantity

if TYPE_CHECKING:
    import matplotlib.animation
    import matplotlib.artist
    import matplotlib.axes
    import matplotlib.colors
    import matplotlib.figure
    import mpl_toolkits.mplot3d.art3d

__all__ = [
    "ASARRAY_LIKE_FUNCTIONS",
    "RANDOM_FUNCTIONS",
    "PLT_PLOT_LIKE_FUNCTIONS",
    "PLT_AXES_SETTERS",
    "PLT_AXES_GETTERS",
    "PLT_AXES_ATTRIBUTES",
    "HANDLED_FUNCTIONS",
    "random",
    "jacobian",
    "colorsynth_rgb",
]

ASARRAY_LIKE_FUNCTIONS = (
    na.asarray,
    na.asanyarray,
)
RANDOM_FUNCTIONS = (
    na.random.uniform,
    na.random.normal,
    na.random.poisson,
)
PLT_PLOT_LIKE_FUNCTIONS = (
    na.plt.plot,
    na.plt.line_collection,
    na.plt.fill,
)
PLT_AXES_SETTERS = (
    na.plt.set_xlabel,
    na.plt.set_ylabel,
    na.plt.set_xlim,
    na.plt.set_ylim,
    na.plt.set_title,
    na.plt.set_xscale,
    na.plt.set_yscale,
    na.plt.set_aspect,
    na.plt.axhline,
    na.plt.axvline,
    na.plt.axvspan,
    na.plt.axhspan,
)
PLT_AXES_GETTERS = (
    na.plt.get_xlabel,
    na.plt.get_ylabel,
    na.plt.get_title,
    na.plt.get_xscale,
    na.plt.get_yscale,
    na.plt.get_aspect,
    na.plt.twinx,
    na.plt.twiny,
    na.plt.invert_xaxis,
    na.plt.invert_yaxis,
)
PLT_GET_LIM = (
    na.plt.get_xlim,
    na.plt.get_ylim,
)
PLT_AXES_ATTRIBUTES = (
    na.plt.transAxes,
    na.plt.transData,
)
NDFILTER_FUNCTIONS = (
    na.ndfilters.mean_filter,
    na.ndfilters.trimmed_mean_filter,
    na.ndfilters.variance_filter,
)
DESPIKE_FUNCTIONS = (
    na.despike,
    na.despike_mask,
)
HANDLED_FUNCTIONS = dict()


def _implements(function: Callable):
    """Register a __named_array_function__ implementation for AbstractScalarArray objects."""
    def decorator(func):
        HANDLED_FUNCTIONS[function] = func
        return func
    return decorator


def asarray_like(
        func: Callable,
        a: None | float | u.Quantity | na.AbstractScalarArray,
        dtype: None | type | np.dtype = None,
        order: None | str = None,
        *,
        like: None | na.AbstractScalarArray = None,
) -> None | na.ScalarArray:

    func_numpy = getattr(np, func.__name__)

    if isinstance(a, na.AbstractArray):
        if isinstance(a, na.AbstractScalarArray):
            a_ndarray = a.ndarray
            a_axes = a.axes
        else:
            return NotImplemented
    else:
        a_ndarray = a
        a_axes = None

    if isinstance(like, na.AbstractArray):
        if isinstance(like, na.AbstractScalarArray):
            like_ndarray = like.ndarray
            type_like = like.type_explicit
        else:
            return NotImplemented
    else:
        like_ndarray = like
        type_like = na.ScalarArray

    if isinstance(like_ndarray, u.Quantity):
        like_ndarray = like_ndarray.value
    like_ndarray = func_numpy(like_ndarray)

    return type_like(
        ndarray=func_numpy(
            a=a_ndarray,
            dtype=dtype,
            order=order,
            like=like_ndarray,
        ),
        axes=a_axes,
    )


@_implements(na.arange)
def arange(
        start: float | complex | u.Quantity | na.AbstractArray,
        stop: float | complex | u.Quantity | na.AbstractArray,
        axis: str | na.AbstractArray,
        step: int | na.AbstractArray = 1,
) -> na.ScalarArray:

    start = scalars._normalize(start)
    stop = scalars._normalize(stop)
    step = scalars._normalize(step)

    if start.size > 1:
        raise ValueError(f"`start` must have only one element, got shape {start.shape}")

    if stop.size > 1:
        raise ValueError(f"`stop` must have only one element, got shape {stop.shape}")

    if step.size > 1:
        raise ValueError(f"`step` must have only one element, got shape {step.shape}")

    start = start.ndarray
    stop = stop.ndarray
    step = step.ndarray

    # `numpy.arange` cannot count in a physical unit, so the arguments are
    # expressed in the unit of the first one which has one, and the result is
    # given that unit afterwards.
    unit = None
    for arg in (start, stop, step):
        unit = na.unit(arg)
        if unit is not None:
            break

    if unit is not None:
        start = u.Quantity(start).to_value(unit)
        stop = u.Quantity(stop).to_value(unit)
        step = u.Quantity(step).to_value(unit)

    result = np.arange(start, stop, step)

    if unit is not None:
        result = result << unit

    return na.ScalarArray(
        ndarray=result,
        axes=(axis,),
    )


@_implements(na.unit)
def unit(
        a: na.AbstractScalarArray,
        unit_dimensionless: None | float | u.UnitBase = None,
        squeeze: bool = True,
) -> None | u.UnitBase:
    return na.unit(
        a=a.ndarray,
        unit_dimensionless=unit_dimensionless,
    )


@_implements(na.unit_normalized)
def unit_normalized(
        a: na.AbstractScalarArray,
        unit_dimensionless: float | u.UnitBase = u.dimensionless_unscaled,
        squeeze: bool = True,
) -> u.UnitBase:
    result = na.unit(
        a=a,
        unit_dimensionless=unit_dimensionless,
    )
    return result


@_implements(na.broadcast_to)
def broadcast_to(
    array: na.AbstractScalarArray,
    shape: dict[str, int],
    append: bool = False,
) -> na.AbstractExplicitArray:
    if append:
        shape = na.broadcast_shapes(array.shape, shape)
    return na.ScalarArray(
        ndarray=np.broadcast_to(
            array.ndarray_aligned(shape),
            shape=tuple(shape.values()),
            subok=True,
        ),
        axes=tuple(shape.keys()),
    )


@_implements(na.debroadcast)
def debroadcast(
    array: na.AbstractScalarArray,
    axes: None | str | Sequence[str] = None,
) -> na.AbstractExplicitArray:
    return na._named_array_functions._debroadcast(array, axes)


@_implements(na.interp)
def interp(
        x: float | u.Quantity | na.AbstractScalarArray,
        xp:  na.AbstractScalarArray,
        fp: na.AbstractScalarArray,
        axis: None | str = None,
        left: None | float | u.Quantity | na.AbstractScalarArray = None,
        right: None | float | u.Quantity | na.AbstractScalarArray = None,
        period: None | float | u.Quantity | na.AbstractScalarArray = None,
):
    try:
        x = scalars._normalize(x)
        xp = scalars._normalize(xp)
        fp = scalars._normalize(fp)
        left = scalars._normalize(left) if left is not None else left
        right = scalars._normalize(right) if right is not None else right
        period = scalars._normalize(period) if period is not None else period
    except na.ScalarTypeError:
        return NotImplemented

    if axis is None:
        if xp.ndim != 1:
            raise ValueError("if `axis` is `None`, `xp` must have only one axis")
        axis = next(iter(xp.shape))

    shape = na.shape_broadcasted(
        # x,
        xp[{axis: 0}],
        fp[{axis: 0}],
        left,
        right,
        period,
    )

    x = na.broadcast_to(x, na.broadcast_shapes(x.shape, shape))
    xp = na.broadcast_to(xp, na.broadcast_shapes(xp.shape, shape))
    fp = na.broadcast_to(fp, na.broadcast_shapes(fp.shape, shape))
    left = na.broadcast_to(left, shape) if left is not None else left
    right = na.broadcast_to(right, shape) if right is not None else right
    period = na.broadcast_to(period, shape) if period is not None else period

    result = np.empty_like(x.value, dtype=fp.dtype)
    if fp.unit is not None:
        result = result << fp.unit

    for index in na.ndindex(shape):
        x_index = x[index]
        xp_index = xp[index]
        fp_index = fp[index]
        left_index = left[index].ndarray if left is not None else left
        right_index = right[index].ndarray if right is not None else right
        period_index = period[index].ndarray if period is not None else period

        shape_index = na.shape_broadcasted(xp_index, fp_index)

        result[index] = result.type_explicit(
            ndarray=np.interp(
                x=x_index.ndarray,
                xp=xp_index.ndarray_aligned(shape_index),
                fp=fp_index.ndarray_aligned(shape_index),
                left=left_index,
                right=right_index,
                period=period_index,
            ),
            axes=x_index.axes,
        )

    return result


def _axis_sorted(
    a: na.AbstractScalarArray,
    axis: None | str,
    name: str,
) -> str:
    """
    The axis of `a` which it is sorted along, defaulting to its only axis.

    Parameters
    ----------
    a
        The sorted array.
    axis
        The axis named by the caller, or :obj:`None` to take the only one.
    name
        The name of `a` in the signature of the caller, for the error.
    """
    if axis is None:
        if a.ndim != 1:
            raise ValueError(
                f"if `axis` is `None`, `{name}` must have only one axis, "
                f"got {a.axes}"
            )
        return next(iter(a.shape))

    if axis not in a.shape:
        raise ValueError(f"{axis=} must be a member of `{name}`'s axes, {a.axes}")

    return axis


@_implements(na.searchsorted)
def searchsorted(
    a: na.AbstractScalarArray,
    v: float | u.Quantity | na.AbstractScalarArray,
    axis: None | str = None,
    side: Literal["left", "right"] = "left",
    sorter: None | na.AbstractScalarArray = None,
) -> na.ScalarArray:
    try:
        a = scalars._normalize(a)
        v = scalars._normalize(v)
        sorter = scalars._normalize(sorter) if sorter is not None else sorter
    except na.ScalarTypeError:
        return NotImplemented

    axis = _axis_sorted(a, axis, name="a")

    # every axis of `a` except the sorted one is a batch axis, searched
    # independently of the rest, which `numpy.searchsorted` cannot do at all
    shape = na.shape_broadcasted(
        a[{axis: 0}],
        sorter[{axis: 0}] if sorter is not None else None,
    )

    a = na.broadcast_to(a, na.broadcast_shapes(a.shape, shape))
    v = na.broadcast_to(v, na.broadcast_shapes(v.shape, shape))
    if sorter is not None:
        sorter = na.broadcast_to(sorter, na.broadcast_shapes(sorter.shape, shape))

    result = np.empty_like(v.value, dtype=np.intp)

    for index in na.ndindex(shape):
        v_index = v[index]
        result[index] = result.type_explicit(
            ndarray=np.searchsorted(
                a=a[index].ndarray,
                v=v_index.ndarray,
                side=side,
                sorter=sorter[index].ndarray if sorter is not None else None,
            ),
            axes=v_index.axes,
        )

    return result


@_implements(na.digitize)
def digitize(
    x: float | u.Quantity | na.AbstractScalarArray,
    bins: na.AbstractScalarArray,
    axis: None | str = None,
    right: bool = False,
) -> na.ScalarArray:
    try:
        x = scalars._normalize(x)
        bins = scalars._normalize(bins)
    except na.ScalarTypeError:
        return NotImplemented

    axis = _axis_sorted(bins, axis, name="bins")

    shape = na.shape_broadcasted(bins[{axis: 0}])

    bins = na.broadcast_to(bins, na.broadcast_shapes(bins.shape, shape))
    x = na.broadcast_to(x, na.broadcast_shapes(x.shape, shape))

    result = np.empty_like(x.value, dtype=np.intp)

    for index in na.ndindex(shape):
        x_index = x[index]
        result[index] = result.type_explicit(
            ndarray=np.digitize(
                x=x_index.ndarray,
                bins=bins[index].ndarray,
                right=right,
            ),
            axes=x_index.axes,
        )

    return result


@_implements(na.unique)
def unique(
    a: na.AbstractScalarArray,
    axis_new: str,
    return_inverse: bool = False,
    return_counts: bool = False,
    equal_nan: bool = True,
) -> na.ScalarArray | tuple[na.ScalarArray, ...]:
    try:
        a = scalars._normalize(a)
    except na.ScalarTypeError:  # pragma: nocover
        return NotImplemented

    if axis_new in a.shape:
        raise ValueError(
            f"{axis_new=} is the new axis of the distinct values, so it must "
            f"not be an axis of `a` already, {a.axes}"
        )

    result = np.unique(
        a.ndarray,
        return_inverse=return_inverse,
        return_counts=return_counts,
        equal_nan=equal_nan,
    )

    if not (return_inverse or return_counts):
        result = (result,)

    values = a.type_explicit(
        ndarray=result[0],
        axes=(axis_new,),
    )

    extra = []
    if return_inverse:
        extra.append(
            na.ScalarArray(
                ndarray=result[1],
                axes=a.axes,
            )
        )
    if return_counts:
        extra.append(
            na.ScalarArray(
                ndarray=result[-1],
                axes=(axis_new,),
            )
        )

    if extra:
        return (values, *extra)

    return values


@_implements(na.histogram)
def histogram(
    a: na.AbstractScalarArray,
    bins: dict[str, int] | na.AbstractScalarArray,
    axis: None | str | Sequence[str] = None,
    min: None | na.AbstractScalarArray = None,
    max: None | na.AbstractScalarArray = None,
    density: bool = False,
    weights: None | na.AbstractScalarArray = None,
) -> na.FunctionArray[na.AbstractScalarArray, na.ScalarArray]:

    if isinstance(bins, na.AbstractArray):
        bins = (bins, )

    hist, edges = na.histogramdd(
        a,
        bins=bins,
        axis=axis,
        min=min,
        max=max,
        density=density,
        weights=weights,
    )
    edges = edges[0]

    return na.FunctionArray(
        inputs=edges,
        outputs=hist,
    )


@_implements(na.histogram2d)
def histogram2d(
    x: na.AbstractScalarArray,
    y: na.AbstractScalarArray,
    bins: dict[str, int] | na.AbstractCartesian2dVectorArray,
    axis: None | str | Sequence[str] = None,
    min: None | na.AbstractScalarArray | na.AbstractCartesian2dVectorArray = None,
    max: None | na.AbstractScalarArray | na.AbstractCartesian2dVectorArray = None,
    density: bool = False,
    weights: None | na.AbstractScalarArray = None,
) -> na.FunctionArray[na.Cartesian2dVectorArray, na.ScalarArray]:
    try:
        x = scalars._normalize(x)
        y = scalars._normalize(y)
        weights = scalars._normalize(weights) if weights is not None else weights
    except scalars.ScalarTypeError:  # pragma: nocover
        return NotImplemented

    shape = na.shape_broadcasted(x, y, weights)

    x = na.broadcast_to(x, shape)
    y = na.broadcast_to(y, shape)
    weights = na.broadcast_to(weights, shape) if weights is not None else weights

    if axis is None:
        axis = tuple(shape)
    elif isinstance(axis, str):
        axis = (axis, )

    shape_orthogonal = {a: shape[a] for a in shape if a not in axis}

    if isinstance(bins, na.AbstractCartesian2dVectorArray):

        axis_x = set(bins.x.shape) - set(shape_orthogonal)
        if len(axis_x) != 1:  # pragma: nocover
            raise ValueError(
                f"if `bins` is a vector, `bins.x` must have exactly one new axis, "
                f"got {axis_x}"
            )

        axis_y = set(bins.y.shape) - set(shape_orthogonal)
        if len(axis_y) != 1:  # pragma: nocover
            raise ValueError(
                f"if `bins` is a vector, `bins.y` must have exactly one new axis, "
                f"got {axis_y}"
            )

        if axis_x == axis_y:  # pragma: nocover
            raise ValueError(
                f"if `bins` is a vector, `bins.x` and `bins.y` must be separable "
                f"along the new axes, found non-separable axis {axis_x}."
            )

        edges = bins

    elif isinstance(bins, dict):

        a = na.Cartesian2dVectorArray(x, y)

        if min is None:
            min = a.min(axis)
        elif not isinstance(min, na.AbstractCartesian2dVectorArray):
            min = na.Cartesian2dVectorArray(min, min)

        if max is None:
            max = a.max(axis)
        elif not isinstance(max, na.AbstractCartesian2dVectorArray):
            max = na.Cartesian2dVectorArray(max, max)

        if len(bins) != 2:  # pragma: nocover
            raise ValueError(
                f"if `bins` is a dictionary, it must have exactly two keys, "
                f"got {bins=}."
            )

        axis_x, axis_y = tuple(bins)

        edges = na.Cartesian2dVectorLinearSpace(
            start=min,
            stop=max,
            axis=na.Cartesian2dVectorArray(
                x=axis_x,
                y=axis_y,
            ),
            num=na.Cartesian2dVectorArray(
                x=bins[axis_x] + 1,
                y=bins[axis_y] + 1,
            ),
        )

    else:  # pragma: nocover
        return NotImplemented

    shape_edges_x = na.broadcast_shapes(shape_orthogonal, edges.x.shape)
    shape_edges_y = na.broadcast_shapes(shape_orthogonal, edges.y.shape)

    edges_broadcasted = edges.explicit.replace(
        x=edges.x.broadcast_to(shape_edges_x),
        y=edges.y.broadcast_to(shape_edges_y),
    )

    shape_edges = edges.shape
    shape_hist = {
        ax: shape_edges[ax] - 1
        for ax in shape_edges
        if ax not in shape_orthogonal
    }
    shape_hist = na.broadcast_shapes(shape_orthogonal, shape_hist)

    hist = na.ScalarArray.empty(shape_hist)

    unit_weights = na.unit(weights)
    hist = hist if unit_weights is None else hist << unit_weights

    for i in na.ndindex(shape_orthogonal):
        edges_x_i = edges_broadcasted.x[i]
        edges_y_i = edges_broadcasted.y[i]
        hist_i, _, _ = np.histogram2d(
            x=x[i].ndarray_aligned(axis).reshape(-1),
            y=y[i].ndarray_aligned(axis).reshape(-1),
            bins=(
                edges_x_i.ndarray,
                edges_y_i.ndarray,
            ),
            density=density,
            weights=weights[i].ndarray_aligned(axis).reshape(-1) if weights is not None else weights,
        )

        hist[i] = na.ScalarArray(
            ndarray=hist_i,
            axes=edges_x_i.axes + edges_y_i.axes,
        )

    return na.FunctionArray(
        inputs=edges,
        outputs=hist,
    )


@_implements(na.histogramdd)
def histogramdd(
    *sample: na.AbstractScalarArray,
    bins: dict[str, int] | na.AbstractScalarArray | Sequence[na.AbstractScalarArray],
    axis: None | str | Sequence[str] = None,
    min: None | na.AbstractScalarArray | Sequence[na.AbstractScalarArray] = None,
    max: None | na.AbstractScalarArray | Sequence[na.AbstractScalarArray] = None,
    density: bool = False,
    weights: None | na.AbstractScalarArray = None,
) -> tuple[na.AbstractScalarArray, tuple[na.AbstractScalarArray, ...]]:

    try:
        sample = [scalars._normalize(s) for s in sample]
        weights = scalars._normalize(weights) if weights is not None else weights
    except scalars.ScalarTypeError:  # pragma: nocover
        return NotImplemented

    shape = na.shape_broadcasted(*sample, weights)

    sample = [s.broadcast_to(shape) for s in sample]
    weights = na.broadcast_to(weights, shape) if weights is not None else weights

    if axis is None:
        axis = tuple(shape)
    elif isinstance(axis, str):
        axis = (axis,)

    if isinstance(bins, dict):

        if min is None:
            min = [s.min(axis) for s in sample]
        elif not isinstance(min, collections.abc.Sequence):
            min = [min] * len(sample)

        if max is None:
            max = [s.max(axis) for s in sample]
        elif not isinstance(max, collections.abc.Sequence):
            max = [max] * len(sample)

        try:
            max = [scalars._normalize(m) for m in max]
            min = [scalars._normalize(m) for m in min]
        except scalars.ScalarTypeError:  # pragma: nocover
            return NotImplemented

        if len(bins) != len(sample):  # pragma: nocover
            raise ValueError(
                f"if {bins=} is a dictionary, it must have the same number of"
                f"elements as {len(sample)=}."
            )

        bins = [
            na.linspace(start, stop, axis=ax, num=bins[ax])
            for start, stop, ax in zip(min, max, bins)
        ]

    try:
        bins = [scalars._normalize(b) for b in bins]
    except scalars.ScalarTypeError:  # pragma: nocover
        return NotImplemented

    shape_orthogonal = {a: shape[a] for a in shape if a not in axis}

    bins_broadcasted = [
        b.broadcast_to(na.broadcast_shapes(shape_orthogonal, b.shape))
        for b in bins
    ]

    for b in bins:
        if len(set(b.axes) - set(shape_orthogonal)) != 1:
            raise ValueError(
                f"the edges of every dimension must have exactly one axis besides "
                f"the orthogonal axes {tuple(shape_orthogonal)}, got {b.axes}"
            )

    return _histogramdd_vectorized(
        sample=sample,
        bins=bins,
        bins_broadcasted=bins_broadcasted,
        axis=tuple(axis),
        shape=shape,
        shape_orthogonal=shape_orthogonal,
        weights=weights,
        density=density,
    )


def _bin_index(edges: np.ndarray, values: np.ndarray) -> np.ndarray:
    """
    The bin of every value: the ``i`` with ``edges[i] <= value < edges[i + 1]``.

    `edges` holds one row of edges for every row of `values`. Equivalent to
    ``np.searchsorted(edges[r], values[r], side="right") - 1`` for every row
    ``r``, but uniform edges are located arithmetically in one pass, with
    the same rounding correction :func:`numpy.histogram` applies, instead of
    by a binary search of every value.
    """
    num = edges.shape[~0] - 1
    width = np.diff(edges, axis=~0)
    uniform = num > 0 and np.allclose(width, width[:, :1], rtol=1e-10, atol=0)
    if not uniform:
        return np.stack(
            [np.searchsorted(e, v, side="right") - 1 for e, v in zip(edges, values)]
        )

    with np.errstate(invalid="ignore", divide="ignore", over="ignore"):
        index = np.floor((values - edges[:, :1]) / width[:, :1])
        index = np.nan_to_num(index, nan=-1, posinf=num, neginf=-1)
        index = np.clip(index, -1, num).astype(np.intp)
        # correct for rounding in the division above, exactly as numpy does
        above = np.take_along_axis(edges, np.clip(index + 1, 0, num), axis=~0)
        below = np.take_along_axis(edges, np.clip(index, 0, num), axis=~0)
        index = np.where((values >= above) & (index < num), index + 1, index)
        index = np.where((values < below) & (index >= 0), index - 1, index)
    return index


def _histogramdd_vectorized(
    sample: list[na.AbstractScalarArray],
    bins: list[na.AbstractScalarArray],
    bins_broadcasted: list[na.AbstractScalarArray],
    axis: tuple[str, ...],
    shape: dict[str, int],
    shape_orthogonal: dict[str, int],
    weights: None | na.AbstractScalarArray,
    density: bool,
) -> tuple[na.ScalarArray, tuple[na.AbstractScalarArray, ...]]:
    """
    Histogram every orthogonal index of `sample` with one call to
    :func:`numpy.bincount`.

    Reproduces the binning of :func:`numpy.histogramdd`: every bin is
    half-open on the right except the last, which also contains its right
    edge, and points outside the edges (or not a number) are dropped.
    The edges may vary along the orthogonal axes. A density is normalized
    within every orthogonal index, by the total weight of the points inside
    the edges and the volume of every bin, so its unit is the unit of the
    weights divided by the units of the sample.
    """
    unit_weights = na.unit(weights)
    axes_orthogonal = tuple(shape_orthogonal)
    axes_aligned = axes_orthogonal + axis

    num_orthogonal = int(np.prod([shape[a] for a in axes_orthogonal], dtype=int))
    num_point = int(np.prod([shape[a] for a in axis], dtype=int))
    shape_aligned = (num_orthogonal, num_point)

    index = np.zeros(shape_aligned, dtype=np.intp)
    inside = np.ones(shape_aligned, dtype=bool)
    num_bins = []
    axes_hist = []
    widths = []
    unit_volume = None
    for s, b in zip(sample, bins_broadcasted):
        unit_sample = na.unit(s)
        (axis_hist,) = set(b.axes) - set(axes_orthogonal)
        num = b.shape[axis_hist] - 1
        edges = b.ndarray_aligned(axes_orthogonal + (axis_hist,))
        edges = edges.reshape(num_orthogonal, num + 1)
        values = s.ndarray_aligned(axes_aligned).reshape(shape_aligned)
        if isinstance(edges, u.Quantity):
            edges = edges.to_value(unit_sample if unit_sample is not None else u.dimensionless_unscaled)
        if isinstance(values, u.Quantity):
            values = values.value
        edges = np.asarray(edges)
        first = edges[:, :1]
        last = edges[:, ~0:]
        with np.errstate(invalid="ignore"):
            inside &= (values >= first) & (values <= last)
            index_dimension = _bin_index(edges, values)
            index_dimension = np.where(values == last, num - 1, index_dimension)
        index_dimension = np.clip(index_dimension, 0, max(num - 1, 0))
        index = index * num + index_dimension
        num_bins.append(num)
        axes_hist.append(axis_hist)
        widths.append(np.diff(edges, axis=~0))
        if unit_sample is not None:
            unit_volume = unit_sample if unit_volume is None else unit_volume * unit_sample

    size_hist = int(np.prod(num_bins, dtype=int))
    index = index + np.arange(num_orthogonal)[:, np.newaxis] * size_hist
    index = index[inside]
    minlength = num_orthogonal * size_hist

    if weights is None:
        counts = np.bincount(index, minlength=minlength).astype(float)
    else:
        w = weights.ndarray_aligned(axes_aligned).reshape(shape_aligned)
        if isinstance(w, u.Quantity):
            w = w.value
        w = np.asarray(w)[inside]
        if np.iscomplexobj(w):
            counts = np.bincount(index, weights=w.real, minlength=minlength) + 1j * np.bincount(
                index, weights=w.imag, minlength=minlength
            )
        else:
            counts = np.bincount(index, weights=w, minlength=minlength)

    counts = counts.reshape((num_orthogonal,) + tuple(num_bins))

    if density:
        # as numpy: divide by the total weight inside the edges and by the
        # width of every bin along every dimension
        total = counts.reshape(num_orthogonal, size_hist).sum(axis=~0)
        counts = counts / total.reshape((num_orthogonal,) + len(num_bins) * (1,))
        for d, width in enumerate(widths):
            shape_width = [num_orthogonal] + len(num_bins) * [1]
            shape_width[d + 1] = num_bins[d]
            counts = counts / width.reshape(shape_width)

    shape_result = tuple(shape[a] for a in axes_orthogonal) + tuple(num_bins)
    hist = na.ScalarArray(
        ndarray=counts.reshape(shape_result),
        axes=axes_orthogonal + tuple(axes_hist),
    )
    if unit_weights is not None:
        hist = hist << unit_weights
    if density and unit_volume is not None:
        hist = hist / unit_volume

    return hist, tuple(bins)


@_implements(na.convolve)
def convolve(
    array: na.AbstractScalarArray,
    kernel: na.AbstractScalarArray,
    axis: None | str | Sequence[str] = None,
    where: bool | na.AbstractScalarArray = True,
    mode: str = "truncate",
) -> na.ScalarArray:

    import ndfilters
    try:
        array = scalars._normalize(array).explicit
        kernel = scalars._normalize(kernel).explicit
        where = scalars._normalize(where).explicit
    except scalars.ScalarTypeError:  # pragma: nocover
        return NotImplemented

    shape_array = array.shape
    shape_kernel = kernel.shape
    shape_where = na.shape(where)

    if axis is None:
        axis = tuple(shape_kernel)
    elif isinstance(axis, str):
        axis = (axis,)

    if not set(axis).issubset(shape_array):  # pragma: nocover
        raise ValueError(
            f"{axis=} must be a subset of {array.axes=}"
        )

    if not set(axis).issubset(shape_kernel):  # pragma: nocover
        raise ValueError(
            f"{axis=} must be a subset of {kernel.axes=}"
        )

    shape_kernel_ortho = {
        ax: shape_kernel[ax]
        for ax in shape_kernel if ax not in axis
    }

    shape = na.broadcast_shapes(
        shape_array,
        shape_kernel_ortho,
        shape_where,
    )

    axes = tuple(shape)

    result = ndfilters.convolve(
        array=array.ndarray_aligned(axes),
        kernel=kernel.ndarray_aligned(axes),
        axis=[axes.index(ax) for ax in axis],
        where=where.ndarray_aligned(axes),
        mode=mode,
    )

    result = array.replace(
        ndarray=result,
        axes=axes,
    )

    return result


@_implements(na.vecdot)
def vecdot(
    x1: float | u.Quantity | na.AbstractScalarArray,
    x2: float | u.Quantity | na.AbstractScalarArray,
    axis: tuple[str, ...],
) -> na.ScalarArray:

    try:
        x1 = scalars._normalize(x1).explicit
        x2 = scalars._normalize(x2).explicit
    except scalars.ScalarTypeError:  # pragma: nocover
        return NotImplemented

    shape1 = x1.shape
    shape2 = x2.shape

    # An axis of one element broadcasts against the other array, so it is
    # an axis of the other array alone.
    x1 = x1[{a: 0 for a, n in shape1.items() if n == 1 and shape2.get(a, 1) != 1}]
    x2 = x2[{a: 0 for a, n in shape2.items() if n == 1 and shape1.get(a, 1) != 1}]

    # An axis of only one array is summed over in that array alone.
    axis1 = tuple(a for a in axis if a in x1.shape and a not in x2.shape)
    axis2 = tuple(a for a in axis if a in x2.shape and a not in x1.shape)
    if axis1:
        x1 = x1.sum(axis1)
    if axis2:
        x2 = x2.sum(axis2)

    # Conjugation commutes with the sums, so it is applied to what is left.
    if np.iscomplexobj(x1.ndarray):
        x1 = np.conj(x1)

    shape1 = x1.shape
    shape2 = x2.shape
    axis = [a for a in axis if a in shape1 and a in shape2]
    batch = [a for a in shape1 if a in shape2 and a not in axis]
    outer1 = [a for a in shape1 if a not in shape2]
    outer2 = [a for a in shape2 if a not in shape1]

    # BLAS multiplies only floating-point and complex matrices. The integer
    # matrix product of numpy is many times slower than the product and sum,
    # and it would accumulate in the type of the arrays, where the sum
    # promotes small integers and counts booleans.
    dtype = np.result_type(x1.ndarray, x2.ndarray)
    if not axis or not np.issubdtype(dtype, np.inexact):
        return (x1 * x2).sum(tuple(axis))

    # Otherwise it is a stack of matrix products, one for each element along
    # the axes the arrays share but do not sum over.
    num_batch = [shape1[a] for a in batch]
    num_outer1 = [shape1[a] for a in outer1]
    num_outer2 = [shape2[a] for a in outer2]
    num_axis = math.prod(shape1[a] for a in axis)

    a1 = x1.ndarray_aligned(batch + outer1 + axis)
    a2 = x2.ndarray_aligned(batch + axis + outer2)
    a1 = a1.reshape(math.prod(num_batch), math.prod(num_outer1), num_axis)
    a2 = a2.reshape(math.prod(num_batch), num_axis, math.prod(num_outer2))

    result = np.matmul(a1, a2)

    return na.ScalarArray(
        ndarray=result.reshape(num_batch + num_outer1 + num_outer2),
        axes=tuple(batch + outer1 + outer2),
    )


def random(
        func: Callable,
        *args: float | u.Quantity | na.AbstractScalarArray,
        shape_random: None | dict[str, int] = None,
        seed: None | int = None,
        **kwargs: float | u.Quantity | na.AbstractScalarArray,
) -> na.ScalarArray:

    try:
        args = tuple(scalars._normalize(arg) for arg in args)
        kwargs = {k: scalars._normalize(kwargs[k]) for k in kwargs}
    except na.ScalarTypeError:
        return NotImplemented

    if shape_random is None:
        shape_random = dict()

    shape_base = na.shape_broadcasted(*args, *kwargs.values())
    shape = na.broadcast_shapes(shape_base, shape_random)

    args = tuple(arg.ndarray_aligned(shape) for arg in args)
    kwargs = {k: kwargs[k].ndarray_aligned(shape) for k in kwargs}

    unit = None
    for a in args + tuple(kwargs.values()):
        if isinstance(a, u.Quantity):
            unit = a.unit
            break

    if unit is not None:
        args = tuple(
            arg.to_value(unit) if isinstance(arg, u.Quantity)
            else (arg << u.dimensionless_unscaled).to_value(unit)
            for arg in args
        )
        kwargs = {
            k: kwargs[k].to_value(unit) if isinstance(kwargs[k], u.Quantity)
            else (kwargs[k] << u.dimensionless_unscaled).to_value(unit)
            for k in kwargs
        }

    if seed is None:
        func = getattr(np.random, func.__name__)
    else:
        func = getattr(np.random.default_rng(seed), func.__name__)

    value = func(
        *args,
        size=tuple(shape.values()),
        **kwargs,
    )

    if unit is not None:
        value = value << unit

    return na.ScalarArray(
        ndarray=value,
        axes=tuple(shape.keys()),
    )


@_implements(na.random.binomial)
def random_binomial(
    n: int | u.Quantity | na.AbstractScalarArray,
    p: float | na.AbstractScalarArray,
    shape_random: None | dict[str, int] = None,
    seed: None | int = None,
):
    try:
        n = scalars._normalize(n)
        p = scalars._normalize(p)
    except na.ScalarTypeError:
        return NotImplemented

    if shape_random is None:
        shape_random = dict()

    shape_base = na.shape_broadcasted(n, p)
    shape = na.broadcast_shapes(shape_base, shape_random)

    n = n.ndarray_aligned(shape)
    p = p.ndarray_aligned(shape)

    unit = na.unit(n)

    if unit is not None:
        n = n.value

    if seed is None:
        func = np.random.binomial
    else:
        func = np.random.default_rng(seed).binomial

    value = func(
        n=n,
        p=p,
        size=tuple(shape.values()),
    )

    if unit is not None:
        value = value << unit

    return na.ScalarArray(
        ndarray=value,
        axes=tuple(shape.keys()),
    )


@_implements(na.random.gamma)
def random_gamma(
    shape: float | na.AbstractScalarArray,
    scale: float | u.Quantity | na.AbstractScalarArray = 1,
    shape_random: None | dict[str, int] = None,
    seed: None | int = None,
) -> na.ScalarArray:
    alpha = shape
    theta = scale

    try:
        alpha = scalars._normalize(alpha)
        theta = scalars._normalize(theta)
    except na.ScalarTypeError:
        return NotImplemented

    if shape_random is None:
        shape_random = dict()

    shape_base = na.shape_broadcasted(alpha, theta)
    shape = na.broadcast_shapes(shape_base, shape_random)

    alpha = alpha.ndarray_aligned(shape)
    theta = theta.ndarray_aligned(shape)

    unit = na.unit(theta)

    if unit is not None:
        theta = theta.value

    if seed is None:
        func = np.random.gamma
    else:
        func = np.random.default_rng(seed).gamma

    value = func(
        shape=alpha,
        scale=theta,
        size=tuple(shape.values()),
    )

    if unit is not None:
        value = value << unit

    return na.ScalarArray(
        ndarray=value,
        axes=tuple(shape.keys()),
    )


@_implements(na.random.choice)
def random_choice(
    a: na.AbstractScalarArray,
    p: None | na.AbstractScalarArray = None,
    axis: None | str | Sequence[str] = None,
    replace: bool = True,
    shape_random: None | dict[str, int] = None,
    seed: None | int = None,
) -> na.ScalarArray:

    try:
        a = scalars._normalize(a)
        p = scalars._normalize(p) if p is not None else p
    except na.ScalarTypeError:  # pragma: nocover
        return NotImplemented

    unit = na.unit(a)
    if unit is not None:
        a = a.value

    if shape_random is None:
        shape_random = dict()

    if seed is None:
        func = np.random.choice
    else:
        func = np.random.default_rng(seed).choice

    shape_ap = na.shape_broadcasted(a, p)
    a = a.broadcast_to(shape_ap)
    p = p.broadcast_to(shape_ap) if p is not None else p

    if axis is None:
        axis = tuple(shape_ap)
    elif isinstance(axis, str):
        axis = (axis, )

    shape_ap_orthogonal = {ax: shape_ap[ax] for ax in shape_ap if ax not in axis}

    shape_result = na.broadcast_shapes(shape_random, shape_ap_orthogonal)

    result = na.ScalarArray.empty(shape_result)

    shape_i = {ax: shape_random[ax] for ax in shape_random if ax not in shape_ap_orthogonal}

    for i in na.ndindex(shape_ap, axis_ignored=axis):

        if p is not None:
            p_i = p[i].ndarray.reshape(-1)
            p_i = p_i / p_i.sum()
        else:
            p_i = None

        result_i = func(
            a=a[i].ndarray.reshape(-1),
            size=tuple(shape_i.values()),
            replace=replace,
            p=p_i,
        )
        result_i = na.ScalarArray(
            ndarray=result_i,
            axes=tuple(shape_i),
        )
        result[i] = result_i

    if unit is not None:
        result = result << unit

    return result


def plt_plot_like(
        func: Callable,
        *args: na.AbstractScalarArray,
        ax: "None | matplotlib.axes.Axes | na.ScalarArray[npt.NDArray[matplotlib.axes.Axes]]" = None,
        axis: None | str = None,
        where: bool | na.AbstractScalarArray = True,
        components: None | tuple[str, ...] = None,
        **kwargs,
) -> "na.ScalarArray[npt.NDArray[None | matplotlib.artist.Artist]]":

    import matplotlib.pyplot as plt
    if components is not None:
        raise ValueError(f"`components` should be `None` for scalars, got {components}")

    try:
        args = tuple(scalars._normalize(arg) for arg in args)
        where = scalars._normalize(where)
        kwargs = {k: scalars._normalize(kwargs[k]) for k in kwargs}
    except na.ScalarTypeError:
        return NotImplemented

    if ax is None:
        ax = plt.gca()
    ax = na.as_named_array(ax)

    shape_args = na.shape_broadcasted(*args)

    shape = na.broadcast_shapes(ax.shape, shape_args)

    if axis is None:
        if len(shape_args) != 1:
            raise ValueError(
                f"if `axis` is `None`, the broadcasted shape of `*args`, "
                f"{shape_args}, should have one element"
            )
        axis = next(iter(shape_args))

    shape_orthogonal = {a: shape[a] for a in shape if a != axis}

    args = tuple(arg.broadcast_to(shape) for arg in args)

    if not set(ax.shape).issubset(shape_orthogonal):
        raise ValueError(
            f"the shape of `ax`, {ax.shape}, "
            f"should be a subset of the broadcasted shape of `*args` excluding `axis`, {shape_orthogonal}",
        )
    ax = ax.broadcast_to(shape_orthogonal)

    if not set(where.shape).issubset(shape_orthogonal):
        raise ValueError(
            f"the shape of `where`, {where.shape}, "
            f"should be a subset of the broadcasted shape of `*args` excluding `axis`, {shape_orthogonal}"
        )
    where = where.broadcast_to(shape_orthogonal)

    kwargs_broadcasted = dict()
    for k in kwargs:
        kwarg = kwargs[k]
        if not set(na.shape(kwarg)).issubset(shape_orthogonal):
            raise ValueError(
                f"the shape of `{k}`, {na.shape(kwarg)}, "
                f"should be a subset of the broadcasted shape of `*args` excluding `axis`, {shape_orthogonal}"
            )
        kwargs_broadcasted[k] = na.broadcast_to(kwarg, shape_orthogonal)
    kwargs = kwargs_broadcasted

    # a line drawn as a collection is drawn a segment at a time, so it has one
    # artist per gap between samples rather than one for the whole line
    is_line_collection = func is na.plt.line_collection
    if is_line_collection:
        shape_result = shape_orthogonal | {axis: shape[axis] - 1}
    else:
        shape_result = shape_orthogonal

    result = na.ScalarArray.empty(shape=shape_result, dtype=object)

    for index in na.ndindex(shape_orthogonal):
        if where[index]:
            axes = ax[index].ndarray
            args_index = tuple(arg[index].ndarray for arg in args)
            kwargs_index = {k: kwargs[k][index].ndarray for k in kwargs}
            if is_line_collection:
                result[index] = _line_collection(
                    ax=axes,
                    args=args_index,
                    kwargs=kwargs_index,
                    axis=axis,
                )
            elif _is_fill_3d(func, axes, args_index):
                result[index] = _fill_3d(axes, args_index, kwargs_index)
            else:
                func_matplotlib = getattr(axes, func.__name__)
                result[index] = func_matplotlib(
                    *args_index,
                    **kwargs_index,
                )[0]

    return result


def _line_collection(
        ax: "matplotlib.axes.Axes",
        args: tuple,
        kwargs: dict[str, Any],
        axis: str,
) -> na.ScalarArray:
    """
    Draw a line as one collection per segment.

    A collection is sorted into a 3D scene by a single depth, the minimum over
    its points, so a line which spans the scene is drawn a segment at a time.
    Given one depth for its whole length it would be placed either in front of
    every surface it crosses or behind all of them.
    """
    import matplotlib.collections
    import mpl_toolkits.mplot3d.art3d
    is_3d = isinstance(ax, mpl_toolkits.mplot3d.Axes3D)

    aliases = {
        "color": "colors",
        "linewidth": "linewidths",
        "linestyle": "linestyles",
    }
    kwargs = {aliases.get(k, k): kwargs[k] for k in kwargs}

    vertices = np.stack([u.Quantity(a).value for a in args], axis=~0)

    result = na.ScalarArray.empty(
        shape={axis: len(vertices) - 1},
        dtype=object,
    )

    for i in range(len(vertices) - 1):
        segment = [vertices[i : i + 2]]
        if is_3d:
            collection = mpl_toolkits.mplot3d.art3d.Line3DCollection(
                segment,
                **kwargs,
            )
            ax.add_collection3d(collection)
        else:
            collection = matplotlib.collections.LineCollection(segment, **kwargs)
            ax.add_collection(collection)
            ax.autoscale_view()
        result[{axis: i}] = collection

    return result


def _is_fill_3d(
        func: Callable,
        ax: "matplotlib.axes.Axes",
        args: tuple,
) -> bool:
    """Whether this is a filled polygon being drawn on a 3D axes."""
    import mpl_toolkits.mplot3d
    return (
        func is na.plt.fill
        and isinstance(ax, mpl_toolkits.mplot3d.Axes3D)
        and len(args) == 3
    )


def _fill_3d(
        ax: "mpl_toolkits.mplot3d.Axes3D",
        args: tuple,
        kwargs: dict[str, Any],
) -> "mpl_toolkits.mplot3d.art3d.Poly3DCollection":
    """
    Fill a polygon on a 3D axes.

    :meth:`matplotlib.axes.Axes.fill` has no 3D counterpart. Calling it on a 3D
    axes reads the third coordinate as another polygon, giving flat patches
    which lie in the plane of the page and never hide anything behind them.
    :class:`mpl_toolkits.mplot3d.art3d.Poly3DCollection` is the 3D equivalent:
    it is depth sorted along with everything else in the axes, so a surface
    drawn this way occludes what is behind it.
    """
    import mpl_toolkits.mplot3d.art3d
    aliases = {
        "color": "facecolors",
        "linewidth": "linewidths",
        "linestyle": "linestyles",
    }
    kwargs = {aliases.get(k, k): kwargs[k] for k in kwargs}

    vertices = np.stack([u.Quantity(a).value for a in args], axis=~0)

    result = mpl_toolkits.mplot3d.art3d.Poly3DCollection([vertices], **kwargs)
    ax.add_collection3d(result)
    return result


@_implements(na.plt.scatter)
def plt_scatter(
        *args: na.AbstractScalarArray,
        s: None | na.AbstractScalarArray = None,
        c: None | na.AbstractScalarArray = None,
        ax: "None | matplotlib.axes.Axes | na.ScalarArray" = None,
        where: bool | na.AbstractScalarArray = True,
        components: None | tuple[str, ...] = None,
        **kwargs,
) -> na.ScalarArray:

    import matplotlib.pyplot as plt
    if components is not None:
        raise ValueError(f"`components` should be `None` for scalars, got {components}")

    try:
        args = tuple(scalars._normalize(arg) for arg in args)
        s = scalars._normalize(s)
        c = scalars._normalize(c)
        where = scalars._normalize(where)
        kwargs = {k: scalars._normalize(kwargs[k]) for k in kwargs}
    except na.ScalarTypeError:
        return NotImplemented

    if ax is None:
        ax = plt.gca()
    ax = na.as_named_array(ax)

    shape_c = c.shape
    if "rgba" in c.shape:
        shape_c.pop("rgba")

    shape = na.shape_broadcasted(*args, s, ax, where)
    shape = na.broadcast_shapes(shape, shape_c)

    shape_orthogonal = ax.shape

    args = tuple(arg.broadcast_to(shape) for arg in args)

    if np.issubdtype(na.get_dtype(s), np.number):
        s = na.broadcast_to(s, shape)
    else:
        s = na.broadcast_to(s, shape_orthogonal)

    if np.issubdtype(na.get_dtype(c), np.number):
        if "rgba" in c.shape:
            c = na.broadcast_to(c, shape | dict(rgba=c.shape["rgba"]))
        else:
            c = na.broadcast_to(c, shape)
    else:
        c = na.broadcast_to(c, shape_orthogonal)

    where = where.broadcast_to(shape)

    args = tuple(np.where(where, arg, np.nan) for arg in args)

    kwargs_broadcasted = dict()
    for k in kwargs:
        kwarg = kwargs[k]
        if not set(na.shape(kwarg)).issubset(shape_orthogonal):
            raise ValueError(
                f"the shape of `{k}`, {na.shape(kwarg)}, "
                f"should be a subset of the shape of `ax`, {shape_orthogonal}"
            )
        kwargs_broadcasted[k] = na.broadcast_to(kwarg, shape_orthogonal)
    kwargs = kwargs_broadcasted

    result = na.ScalarArray.empty(shape=shape_orthogonal, dtype=object)

    for index in na.ndindex(shape_orthogonal):
        func_matplotlib = getattr(ax[index].ndarray, "scatter")
        args_index = tuple(arg[index].ndarray.reshape(-1) for arg in args)

        s_index = s[index].ndarray
        if s_index is not None:
            s_index = s_index.reshape(-1)

        c_index = c[index].ndarray
        if c_index is not None:
            if "rgba" in c.shape:
                c_index = c[index].ndarray.reshape(-1, c.shape["rgba"])
            else:
                c_index = c[index].ndarray.reshape(-1)

        kwargs_index = {k: kwargs[k][index].ndarray for k in kwargs}
        result[index] = func_matplotlib(
            *args_index,
            s=s_index,
            c=c_index,
            **kwargs_index,
        )

    return result


@_implements(na.plt.stairs)
def plt_stairs(
        *args: na.AbstractScalarArray,
        ax: "None | matplotlib.axes.Axes | na.ScalarArray[npt.NDArray[matplotlib.axes.Axes]]" = None,
        axis: None | str = None,
        where: bool | na.AbstractScalarArray = True,
        **kwargs,
) -> "na.ScalarArray[npt.NDArray[None | matplotlib.artist.Artist]]":

    import matplotlib.pyplot as plt
    if len(args) == 1:
        edges = None
        values, = args
    elif len(args) == 2:
        edges, values = args
    else:   # pragma: nocover
        raise ValueError(
            f"incorrect number of arguments, expected 1 or 2, got {len(args)}"
        )

    try:
        values = scalars._normalize(values)
        edges = scalars._normalize(edges) if edges is not None else edges
        where = scalars._normalize(where)
        kwargs = {k: scalars._normalize(kwargs[k]) for k in kwargs}
    except na.ScalarTypeError:  # pragma: nocover
        return NotImplemented

    if ax is None:
        ax = plt.gca()
    ax = na.as_named_array(ax)

    if axis is None:
        if len(values.shape) != 1:
            raise ValueError(
                f"if {axis=}, {values.shape=} should have only one element."
            )
        axis = next(iter(values.shape))
    else:
        if axis not in values.shape:
            raise ValueError(
                f"{axis=} must be an element of {values.shape}"
            )

    shape_values = na.shape(values)
    shape_edges = na.shape(edges)
    shape_args = na.broadcast_shapes(
        shape_values,
        {a: shape_edges[a] for a in shape_edges if a != axis},
    )

    shape = na.broadcast_shapes(ax.shape, shape_args)

    shape_orthogonal = {a: shape[a] for a in shape if a != axis}

    values = na.broadcast_to(values, shape)

    if edges is not None:
        edges = na.broadcast_to(
            array=edges,
            shape=shape_orthogonal | {axis: shape[axis] + 1},
        )

    if not set(ax.shape).issubset(shape_orthogonal):    # pragma: nocover
        raise ValueError(
            f"the shape of `ax`, {ax.shape}, "
            f"should be a subset of the broadcasted shape of `*args` excluding `axis`, {shape_orthogonal}",
        )
    ax = ax.broadcast_to(shape_orthogonal)

    if not set(where.shape).issubset(shape_orthogonal):     # pragma: nocover
        raise ValueError(
            f"the shape of `where`, {where.shape}, "
            f"should be a subset of the broadcasted shape of `*args` excluding `axis`, {shape_orthogonal}"
        )
    where = where.broadcast_to(shape_orthogonal)

    kwargs_broadcasted = dict()
    for k in kwargs:
        kwarg = kwargs[k]
        if not set(na.shape(kwarg)).issubset(shape_orthogonal):     # pragma: nocover
            raise ValueError(
                f"the shape of `{k}`, {na.shape(kwarg)}, "
                f"should be a subset of the broadcasted shape of `*args` excluding `axis`, {shape_orthogonal}"
            )
        kwargs_broadcasted[k] = na.broadcast_to(kwarg, shape_orthogonal)
    kwargs = kwargs_broadcasted

    result = na.ScalarArray.empty(shape=shape_orthogonal, dtype=object)

    for index in na.ndindex(shape_orthogonal):
        if where[index]:
            values_index = values[index].ndarray
            edges_index = edges[index].ndarray if edges is not None else edges
            kwargs_index = {k: kwargs[k][index].ndarray for k in kwargs}
            result[index] = ax[index].ndarray.stairs(
                values=values_index,
                edges=edges_index,
                **kwargs_index,
            )

    return result


def _plt_value(
    a: float | np.ndarray | u.Quantity,
    unit: None | u.UnitBase,
) -> float | np.ndarray:
    """
    Express `a` as a bare number in `unit`.

    The colors of :mod:`matplotlib` carry no unit, so the data of a mesh or
    an image are handed to :mod:`matplotlib` in their own unit, and the
    limits of the color scale are converted to that unit first.
    """
    if unit is None:
        unit = u.dimensionless_unscaled
    if not isinstance(a, u.Quantity):
        a = a << u.dimensionless_unscaled
    return a.to_value(unit)


@_implements(na.plt.imshow)
def plt_imshow(
    X: na.AbstractScalarArray,
    axis_x: str,
    axis_y: str,
    axis_rgb: None | str = None,
    ax: "None | matplotlib.axes.Axes | na.AbstractArray" = None,
    cmap: "None | str | matplotlib.colors.Colormap" = None,
    norm: "None | str | matplotlib.colors.Normalize" = None,
    aspect: None | na.ArrayLike = None,
    alpha: None | na.ArrayLike = None,
    vmin: None | na.ArrayLike = None,
    vmax: None | na.ArrayLike = None,
    extent: None | na.ArrayLike = None,
    **kwargs,
) -> na.ScalarArray:
    import matplotlib.pyplot as plt
    try:
        X = scalars._normalize(X)
        aspect = scalars._normalize(aspect) if aspect is not None else aspect
        alpha = scalars._normalize(alpha) if alpha is not None else alpha
        vmin = scalars._normalize(vmin) if vmin is not None else vmin
        vmax = scalars._normalize(vmax) if vmax is not None else vmax
        extent = scalars._normalize(extent) if extent is not None else extent
    except na.ScalarTypeError:  # pragma: nocover
        return NotImplemented

    if ax is None:
        ax = plt.gca()
    ax = na.as_named_array(ax)

    if axis_x not in X.shape:   # pragma: nocover
        raise ValueError(f"`{axis_x=}` must be a member of `{X.shape=}`")

    if axis_y not in X.shape:   # pragma: nocover
        raise ValueError(f"`{axis_y=}` must be a member of `{X.shape=}`")

    if axis_rgb is not None:    # pragma: nocover
        if axis_rgb not in X.shape:
            raise ValueError(f"`{axis_rgb=}` must be a member of `{X.shape=}`")

    shape_X = na.shape_broadcasted(X, ax)
    shape = {a: shape_X[a] for a in shape_X if a != axis_rgb}
    shape_orthogonal = ax.shape
    shape_extent = shape_orthogonal | {f"{axis_x},{axis_y}": 4}

    X = X.broadcast_to(shape_X)
    aspect = aspect.broadcast_to(shape_orthogonal) if aspect is not None else aspect
    alpha = alpha.broadcast_to(shape) if alpha is not None else alpha
    vmin = vmin.broadcast_to(shape_orthogonal) if vmin is not None else vmin
    vmax = vmax.broadcast_to(shape_orthogonal) if vmax is not None else vmax
    extent = extent.broadcast_to(shape_extent) if extent is not None else extent

    shape_index = {axis_y: shape[axis_y], axis_x: shape[axis_x]}

    if axis_rgb is not None:
        shape_X_index = shape_index | {axis_rgb: shape_X[axis_rgb]}
    else:
        shape_X_index = shape_index

    unit_X = na.unit(X)

    result = na.ScalarArray.empty(shape_orthogonal, dtype=object)

    for index in na.ndindex(shape_orthogonal):
        X_index = X[index].ndarray_aligned(shape_X_index)
        if unit_X is not None:
            X_index = _plt_value(X_index, unit_X)
        result[index] = ax[index].ndarray.imshow(
            X=X_index,
            cmap=cmap,
            norm=norm,
            aspect=aspect[index].ndarray if aspect is not None else aspect,
            alpha=alpha[index].ndarray_aligned(shape_index) if alpha is not None else alpha,
            vmin=_plt_value(vmin[index].ndarray, unit_X) if vmin is not None else vmin,
            vmax=_plt_value(vmax[index].ndarray, unit_X) if vmax is not None else vmax,
            extent=extent[index].ndarray if extent is not None else extent,
            **kwargs,
        )

    return result


@_implements(na.plt.pcolormesh)
def pcolormesh(
    *XY: na.AbstractScalarArray,
    C: na.AbstractScalarArray,
    axis_rgb: None | str = None,
    ax: "None | matplotlib.axes.Axes | na.AbstractScalarArray" = None,
    components: None | tuple[str, str] = None,
    cmap: "None | str | matplotlib.colors.Colormap" = None,
    norm: "None | str | matplotlib.colors.Normalize" = None,
    vmin: None | float | u.Quantity | na.AbstractScalarArray = None,
    vmax: None | float | u.Quantity | na.AbstractScalarArray = None,
    **kwargs,
) -> na.ScalarArray:

    import matplotlib.pyplot as plt
    if components is not None:  # pragma: nocover
        raise ValueError(f"`components` should be `None` for scalars, got {components}")

    try:
        XY = tuple(scalars._normalize(arg) for arg in XY)
        C = scalars._normalize(C)
        cmap = scalars._normalize(cmap) if cmap is not None else cmap
        vmin = scalars._normalize(vmin) if vmin is not None else vmin
        vmax = scalars._normalize(vmax) if vmax is not None else vmax
    except na.ScalarTypeError:  # pragma: nocover
        pass

    if ax is None:
        ax = plt.gca()
    ax = na.as_named_array(ax)

    if axis_rgb is not None:    # pragma: nocover
        if axis_rgb not in C.shape:
            raise ValueError(f"`{axis_rgb=}` must be a member of `{C.shape=}`")

    shape_orthogonal = ax.shape

    shape_XY = na.shape_broadcasted(ax, *XY)
    shape_C = na.shape_broadcasted(ax, C)

    axes_XY = tuple(ax for ax in shape_C if ax not in shape_orthogonal)
    axes_XY = tuple(ax for ax in axes_XY if ax != axis_rgb)

    axes_C = axes_XY
    if axis_rgb is not None:
        axes_C = axes_C + (axis_rgb,)

    XY = tuple(arg.broadcast_to(shape_XY) for arg in XY)
    C = C.broadcast_to(shape_C)
    cmap = cmap.broadcast_to(shape_orthogonal) if cmap is not None else cmap
    vmin = vmin.broadcast_to(shape_orthogonal) if vmin is not None else vmin
    vmax = vmax.broadcast_to(shape_orthogonal) if vmax is not None else vmax

    unit_C = na.unit(C)

    result = na.ScalarArray.empty(shape_orthogonal, dtype=object)

    for index in na.ndindex(shape_orthogonal):
        C_index = C[index].ndarray_aligned(axes_C)
        if unit_C is not None:
            C_index = _plt_value(C_index, unit_C)
        result[index] = ax[index].ndarray.pcolormesh(
            *[arg[index].ndarray_aligned(axes_XY) for arg in XY],
            C_index,
            cmap=cmap[index].ndarray if cmap is not None else cmap,
            norm=norm,
            vmin=_plt_value(vmin[index].ndarray, unit_C) if vmin is not None else vmin,
            vmax=_plt_value(vmax[index].ndarray, unit_C) if vmax is not None else vmax,
            **kwargs,
        )

    return result


@_implements(na.plt.pcolormovie)
def pcolormovie(
    *TXY: na.AbstractScalarArray,
    C: na.AbstractScalarArray,
    axis_time: str,
    axis_rgb: None | str = None,
    ax: "None | matplotlib.axes.Axes | na.AbstractScalarArray" = None,
    components: None | tuple[str, str] = None,
    cmap: "None | str | matplotlib.colors.Colormap" = None,
    norm: "None | str | matplotlib.colors.Normalize" = None,
    vmin: None | float | u.Quantity | na.AbstractScalarArray = None,
    vmax: None | float | u.Quantity | na.AbstractScalarArray = None,
    kwargs_pcolormesh: None | dict[str, Any] = None,
    kwargs_animation: None | dict[str, Any] = None,
) -> "matplotlib.animation.FuncAnimation":

    import matplotlib.animation
    import matplotlib.pyplot as plt
    t, x, y = TXY

    if ax is None:
        ax = plt.gca()
    ax = na.asanyarray(ax)

    ax0 = ax.ndarray.flat[0]
    fig = ax0.figure

    try:
        t = scalars._normalize(t)
        x = scalars._normalize(x)
        y = scalars._normalize(y)
        C = scalars._normalize(C)
    except na.ScalarTypeError:  # pragma: nocover
        return NotImplemented

    time_is_atleast_2d = (t.ndim > 1)

    shape = na.shape_broadcasted(t, x, y)

    if time_is_atleast_2d:
        shape_time = na.shape_broadcasted(t, ax)
        t = t.broadcast_to(na.shape_broadcasted(t, ax))
    else:
        shape_time = {axis_time: shape[axis_time]}

    t = t.broadcast_to(shape_time)
    x = x.broadcast_to(shape)
    y = y.broadcast_to(shape)

    if kwargs_pcolormesh is None:
        kwargs_pcolormesh = dict()
    kwargs_animation = dict(kwargs_animation or {})
    init_func = kwargs_animation.pop("init_func", None)
    num_frames = shape[axis_time]

    def func(frame: int) -> None:
        index_frame = {axis_time: frame}
        for i in ax.ndindex():
            ax_i = ax[i].ndarray
            for artist in ax_i.collections:
                artist.remove()
            ax_i.relim()
            if time_is_atleast_2d:
                ax_i.set_title(t[index_frame | i].ndarray)
            else:
                fig.suptitle(
                    t=t[index_frame].ndarray,
                    x=.99,
                    y=.01,
                    ha="right",
                    va="bottom",
                    fontsize="medium",
                )

        na.plt.pcolormesh(
            x[index_frame],
            y[index_frame],
            C=C[index_frame],
            axis_rgb=axis_rgb,
            ax=ax,
            components=components,
            cmap=cmap,
            norm=norm,
            vmin=vmin,
            vmax=vmax,
            **kwargs_pcolormesh,
        )

    fig_root = fig.canvas.figure

    def init() -> Any:
        """
        Draw the first frame and let the layout of the figure settle around it,
        then call `init_func`, if it was given.
        """
        if num_frames > 0:
            func(0)
            _settle_layout(fig_root)
        if init_func is not None:
            return init_func()

    result = matplotlib.animation.FuncAnimation(
        fig=fig_root,
        func=func,
        frames=num_frames,
        init_func=init,
        **kwargs_animation,
    )

    return result


def _settle_layout(
    fig: "matplotlib.figure.Figure",
) -> None:
    """
    Draw a figure until its layout engine, if it has one,
    stops moving the axes.

    A layout engine such as constrained layout moves the axes a little on
    each of the first few draws,
    which would make the first frames of an animation jump.
    The engine is left on,
    so it still lays out anything which changes from one frame to the next,
    such as tick labels which grow.

    Parameters
    ----------
    fig
        The figure to lay out.
    """
    import matplotlib.layout_engine

    engine = fig.get_layout_engine()
    if engine is None or isinstance(engine, matplotlib.layout_engine.PlaceHolderLayoutEngine):
        return

    # The largest number of times to draw the figure.
    num_draw_max = 20

    # The largest move of the edges of any axes, as a fraction of the figure,
    # from one draw to the next, at which the layout has stopped moving.
    # It is so small because the engine stays on,
    # so any move left over would carry into the frames.
    tolerance = 1e-6

    bounds_old = None
    for _ in range(num_draw_max):
        fig.draw_without_rendering()
        bounds = np.array([ax.get_position().bounds for ax in fig.axes])
        if bounds_old is not None:
            if np.allclose(bounds, bounds_old, rtol=0, atol=tolerance):
                break
        bounds_old = bounds

    # Drawing without rendering clears the canvas of a figure on screen,
    # so ask for it to be drawn again.
    fig.canvas.draw_idle()


@_implements(na.plt.text)
def plt_text(
    x: float | u.Quantity | na.AbstractScalarArray,
    y: float | u.Quantity | na.AbstractScalarArray,
    s: str | na.AbstractScalarArray,
    ax: "None | matplotlib.axes.Axes | na.AbstractScalarArray" = None,
    **kwargs,
) -> na.AbstractScalarArray:

    import matplotlib.axes
    import matplotlib.pyplot as plt
    if ax is None:
        ax = plt.gca()

    try:
        x = scalars._normalize(x)
        y = scalars._normalize(y)
        s = scalars._normalize(s)
        ax = scalars._normalize(ax)
        kwargs = {k: scalars._normalize(kwargs[k]) for k in kwargs}
    except na.ScalarTypeError:  # pragma: nocover
        return NotImplemented

    shape = na.shape_broadcasted(x, y, s, ax)

    x = x.broadcast_to(shape)
    y = y.broadcast_to(shape)
    s = s.broadcast_to(shape)
    ax = ax.broadcast_to(shape)
    kwargs = {k: kwargs[k].broadcast_to(shape) for k in kwargs}

    result = na.ScalarArray.empty(shape, dtype=matplotlib.axes.Axes)

    for index in na.ndindex(shape):
        kwargs_index = {k: kwargs[k][index].ndarray for k in kwargs}
        result[index] = ax[index].ndarray.text(
            x=x[index].ndarray,
            y=y[index].ndarray,
            s=s[index].ndarray,
            **kwargs_index,
        )

    return result


def plt_axes_setter(
    method: str,
    *args,
    ax: "None | matplotlib.axes.Axes | na.AbstractScalarArray" = None,
    **kwargs,
) -> na.ScalarArray:

    import matplotlib.pyplot as plt
    if ax is None:
        ax = plt.gca()

    try:
        args = [scalars._normalize(arg) for arg in args]
        ax = scalars._normalize(ax)
        kwargs = {k: scalars._normalize(kwargs[k]) for k in kwargs}
    except na.ScalarTypeError:  # pragma: nocover
        return NotImplemented

    shape = ax.shape

    args = [arg.broadcast_to(shape) for arg in args]
    kwargs = {k: kwargs[k].broadcast_to(shape) for k in kwargs}

    result = ax.type_explicit.empty(shape=ax.shape, dtype=object)

    for index in na.ndindex(shape):
        args_index = [arg[index].ndarray for arg in args]
        kwargs_index = {k: kwargs[k][index].ndarray for k in kwargs}
        r = getattr(ax[index].ndarray, method.__name__)(*args_index, **kwargs_index)
        result[index] = r

    return result


def plt_axes_getter(
    method: str,
    ax: na.AbstractScalarArray,
) -> na.ScalarArray:

    import matplotlib.pyplot as plt
    try:
        ax = scalars._normalize(ax)
    except na.ScalarTypeError:  # pragma: nocover
        return NotImplemented

    result = na.ScalarArray.empty(shape=ax.shape, dtype=object)

    for index in na.ndindex(ax.shape):
        ax_index = ax[index].ndarray
        if ax_index is None:
            ax_index = plt.gca()
        result[index] = getattr(ax_index, method.__name__)()

    return result


def plt_get_lim(
    method: str,
    ax: na.AbstractScalarArray,
) -> tuple[na.ScalarArray, na.ScalarArray]:

    import matplotlib.pyplot as plt
    try:
        ax = scalars._normalize(ax)
    except na.ScalarTypeError:  # pragma: nocover
        return NotImplemented

    result_lower = na.ScalarArray.empty(shape=ax.shape, dtype=object)
    result_upper = na.ScalarArray.empty(shape=ax.shape, dtype=object)

    for index in na.ndindex(ax.shape):
        ax_index = ax[index].ndarray
        if ax_index is None:
            ax_index = plt.gca()
        result_lower[index], result_upper[index] = getattr(ax_index, method.__name__)()

    return result_lower, result_upper


def plt_axes_attribute(
    method: str,
    ax: na.AbstractScalarArray,
) -> na.ScalarArray:

    import matplotlib.pyplot as plt
    try:
        ax = scalars._normalize(ax)
    except na.ScalarTypeError:  # pragma: nocover
        return NotImplemented

    result = na.ScalarArray.empty(shape=ax.shape, dtype=object)

    for index in na.ndindex(ax.shape):
        ax_index = ax[index].ndarray
        if ax_index is None:
            ax_index = plt.gca()
        result[index] = getattr(ax_index, method.__name__)

    return result


@_implements(na.jacobian)
def jacobian(
        function: Callable[[na.AbstractScalar], na.AbstractScalar],
        x: na.AbstractScalar,
        dx: None | na.AbstractScalar = None,
        like: None | na.AbstractScalar = None,
) -> na.AbstractScalar:

    f = function(x)

    if isinstance(f, na.AbstractScalar):
        if isinstance(x, na.AbstractScalar):
            x0 = x + dx
            f0 = function(x0)
            df = f0 - f
            return df / dx

        else:
            return NotImplemented
    else:
        return NotImplemented


@_implements(na.optimize.root_newton)
def optimize_root_newton(
        function: Callable[[na.ScalarLike], na.ScalarLike],
        guess: na.ScalarLike,
        jacobian: Callable[[na.ScalarLike], na.ScalarLike],
        max_abs_error: na.ScalarLike,
        max_iterations: int = 100,
        callback: None | Callable[[int, na.ScalarLike, na.ScalarLike, na.ScalarLike], None] = None,
) -> na.ScalarArray:

    if isinstance(guess, na.AbstractArray):
        if isinstance(guess, na.AbstractScalar):
            pass
        else:
            return NotImplemented
    else:
        guess = na.ScalarArray(guess)

    x = guess
    f = function(x)

    if isinstance(f, na.AbstractArray):
        if isinstance(f, na.AbstractScalar):
            pass
        else:
            return NotImplemented
    else:
        f = na.ScalarArray(f)

    if isinstance(max_abs_error, na.AbstractArray):
        if isinstance(max_abs_error, na.AbstractScalar):
            pass
        else:
            return NotImplemented
    else:
        max_abs_error = na.ScalarArray(max_abs_error)

    if na.shape(max_abs_error):
        raise ValueError(f"argument `max_abs_error` should have an empty shape, got {na.shape(max_abs_error)}")

    shape = na.shape_broadcasted(f, guess)

    converged = na.broadcast_to(0 * na.value(f), shape=shape).astype(bool)

    x = na.broadcast_to(x, shape).astype(float)

    for i in range(max_iterations):

        if callback is not None:
            callback(i, x, f, converged)

        converged = np.abs(f) < max_abs_error

        if np.all(converged):
            return x

        jac = jacobian(x)

        correction = f / jac

        x = x - correction

        f = function(x)

    raise ValueError("Max iterations exceeded")


@_implements(na.optimize.root_secant)
def optimize_root_secant(
        function: Callable[[na.ScalarLike], na.ScalarLike],
        guess: na.ScalarLike,
        min_step_size: na.ScalarLike,
        max_abs_error: na.ScalarLike,
        max_iterations: int = 100,
        damping: None | float = None,
        callback: None | Callable[[int, na.ScalarLike, na.ScalarLike, na.ScalarLike], None] = None,
) -> na.ScalarArray:

    try:
        guess = scalars._normalize(guess)

        min_step_size = scalars._normalize(min_step_size)

        x0 = guess - 10 * min_step_size
        x1 = guess

        f0 = function(x0)
        f0 = scalars._normalize(f0)

        max_abs_error = scalars._normalize(max_abs_error)

    except scalars.ScalarTypeError:
        return NotImplemented

    if na.shape(max_abs_error):
        raise ValueError(f"argument `max_abs_error` should have an empty shape, got {na.shape(max_abs_error)}")

    shape = na.shape_broadcasted(f0, guess, min_step_size)

    converged = na.broadcast_to(0 * na.value(f0), shape=shape).astype(bool)

    x1 = na.broadcast_to(x1, shape).astype(float)

    for i in range(max_iterations):


        f1 = function(x1)

        if callback is not None:
            callback(i, x1, f1, converged)

        if max_abs_error is not None:
            converged |= np.abs(f1) < max_abs_error

        dx = x1 - x0

        converged |= np.abs(dx) < np.abs(min_step_size)

        if np.all(converged):
            return x1

        active = ~converged

        df = f1 - f0

        if np.any(df == 0, where=active):
            raise ValueError("stationary point detected")

        dx_active = dx[active]
        f0_active = f0[active]
        f1_active = f1[active]

        df_active = f1_active - f0_active
        if np.any(df_active == 0):
            raise ValueError("stationary point detected")

        jacobian = df_active / dx_active

        correction = f1_active / jacobian
        if damping is not None:
            correction = damping * correction

        x2 = x1.copy()
        x2[active] -= correction

        x0 = x1
        x1 = x2
        f0 = f1

    raise ValueError("Max iterations exceeded")


@_implements(na.optimize.minimum_brent)
def optimize_minimum_brent(
        function: Callable[[na.ScalarLike], na.ScalarLike],
        a: na.ScalarLike,
        b: na.ScalarLike,
        min_step_size: na.ScalarLike,
        max_iterations: int = 100,
        callback: None | Callable[[int, na.ScalarLike, na.ScalarLike, na.ScalarLike], None] = None,
) -> na.ScalarArray:

    # the bracket and the function value may be uncertain as well as plain
    # scalars: the state of the search is promoted to uncertain arrays by
    # the first comparison involving one, so a single body serves both
    a = na.as_named_array(a)
    b = na.as_named_array(b)
    min_step_size = na.as_named_array(min_step_size)
    for arg in (a, b, min_step_size):
        if not isinstance(arg, na.AbstractScalar):
            return NotImplemented

    # the bracket, the step, and the tolerance are compared only with each
    # other, and the function values only with each other, so the search
    # runs on plain numbers and the units are reattached on the way out
    unit_x = na.unit(a)
    if unit_x is not None:
        b = b.to(unit_x)
        min_step_size = min_step_size.to(unit_x)
    a = na.value(a)
    b = na.value(b)
    tolerance = na.value(min_step_size)

    def attach(x: na.ScalarArray) -> na.ScalarArray:
        return x if unit_x is None else x * unit_x

    def evaluate(x: na.AbstractScalar) -> tuple[na.AbstractScalar, na.AbstractScalar]:
        f = na.as_named_array(function(attach(x)))
        return f, na.value(f)

    ratio_golden = (3 - np.sqrt(5)) / 2
    sqrt_eps = np.sqrt(np.finfo(float).eps)

    a, b = np.minimum(a, b), np.maximum(a, b)

    x = a + ratio_golden * (b - a)
    f, fx = evaluate(x)

    if not isinstance(f, na.AbstractScalar):
        return NotImplemented

    shape = na.shape_broadcasted(a, b, tolerance, fx)
    a = na.broadcast_to(a, shape).astype(float)
    b = na.broadcast_to(b, shape).astype(float)
    tolerance = na.broadcast_to(tolerance, shape)
    x = na.broadcast_to(x, shape).astype(float)
    fx = fx.astype(float)

    # the second- and third-best points, which seed the parabolic steps
    x_1 = x.copy()
    x_2 = x.copy()
    f_1 = fx.copy()
    f_2 = fx.copy()

    step = 0 * x
    step_prev = 0 * x

    for i in range(max_iterations):

        x_mid = (a + b) / 2
        tol_1 = sqrt_eps * np.abs(x) + tolerance / 3
        tol_2 = 2 * tol_1

        converged = np.abs(x - x_mid) <= (tol_2 - (b - a) / 2)

        result = attach(x)

        if callback is not None:
            callback(i, result, f, converged)

        if np.all(converged):
            return result

        active = ~converged

        # a parabola through the three best points, accepted only if the
        # last-but-one step was significant, the parabolic step is less
        # than half of it, and it lands inside the bracket
        r = (x - x_1) * (fx - f_2)
        q = (x - x_2) * (fx - f_1)
        p = (x - x_2) * q - (x - x_1) * r
        q = 2 * (q - r)
        p = np.where(q > 0, -p, p)
        q = np.abs(q)
        q_safe = np.where(q == 0, 1, q)
        parabolic = (
            (np.abs(step_prev) > tol_1)
            & (np.abs(p) < np.abs(q * step_prev / 2))
            & (p > q * (a - x))
            & (p < q * (b - x))
        )
        step_parabolic = np.where(parabolic, p / q_safe, 0)
        x_parabolic = x + step_parabolic
        near_bound = ((x_parabolic - a) < tol_2) | ((b - x_parabolic) < tol_2)
        sign_mid = np.sign(x_mid - x) + ((x_mid - x) == 0)
        step_parabolic = np.where(near_bound, tol_1 * sign_mid, step_parabolic)

        # otherwise a golden-section step into the larger part of the bracket
        step_golden_full = np.where(x >= x_mid, a - x, b - x)
        step_golden = ratio_golden * step_golden_full

        step_prev, step = (
            np.where(parabolic, step, step_golden_full),
            np.where(parabolic, step_parabolic, step_golden),
        )

        sign_step = np.sign(step) + (step == 0)
        u = x + sign_step * np.maximum(np.abs(step), tol_1)
        u = np.where(active, u, x)
        f_u, fu = evaluate(u)

        better = fu <= fx

        # update the bracket and the three best points
        a_new = np.where(better, np.where(u >= x, x, a), np.where(u < x, u, a))
        b_new = np.where(better, np.where(u >= x, b, x), np.where(u < x, b, u))
        second = ~better & ((fu <= f_1) | (x_1 == x))
        third = ~better & ~second & ((fu <= f_2) | (x_2 == x) | (x_2 == x_1))
        x_2_new = np.where(better | second, x_1, np.where(third, u, x_2))
        f_2_new = np.where(better | second, f_1, np.where(third, fu, f_2))
        x_1_new = np.where(better, x, np.where(second, u, x_1))
        f_1_new = np.where(better, fx, np.where(second, fu, f_1))
        x_new = np.where(better, u, x)
        fx_new = np.where(better, fu, fx)
        f_new = np.where(better, f_u, f)

        a = np.where(active, a_new, a)
        b = np.where(active, b_new, b)
        x_2 = np.where(active, x_2_new, x_2)
        f_2 = np.where(active, f_2_new, f_2)
        x_1 = np.where(active, x_1_new, x_1)
        f_1 = np.where(active, f_1_new, f_1)
        x = np.where(active, x_new, x)
        fx = np.where(active, fx_new, fx)
        f = np.where(active, f_new, f)

    raise ValueError("Max iterations exceeded")


@_implements(na.colorsynth.rgb)
def colorsynth_rgb(
    spd: na.AbstractScalarArray,
    wavelength: None | na.AbstractScalarArray = None,
    axis: None | str = None,
    spd_min: None | float | u.Quantity | na.AbstractScalarArray = None,
    spd_max: None | float | u.Quantity | na.AbstractScalarArray = None,
    spd_norm: None | Callable = None,
    wavelength_min: None | float | u.Quantity | na.AbstractScalarArray = None,
    wavelength_max: None | float | u.Quantity | na.AbstractScalarArray = None,
    wavelength_norm: None | Callable = None,
) -> na.ScalarArray:
    import colorsynth
    try:
        spd = scalars._normalize(spd).astype(float)
        wavelength = scalars._normalize(wavelength) if wavelength is not None else wavelength
        spd_min = scalars._normalize(spd_min) if spd_min is not None else spd_min
        spd_max = scalars._normalize(spd_max) if spd_max is not None else spd_max
        wavelength_min = scalars._normalize(wavelength_min) if wavelength_min is not None else wavelength_min
        wavelength_max = scalars._normalize(wavelength_max) if wavelength_max is not None else wavelength_max
    except na.ScalarTypeError:  # pragma: nocover
        return NotImplemented

    if axis is None:
        axes = tuple(set(na.shape(spd)) | set(na.shape(wavelength)))
        if len(axes) != 1:
            raise ValueError(
                f"If `axis` is `None`, the other arguments must have zero"
                f"or one axis, got {axes}."
            )
        axis = axes[0]

    if wavelength is not None:
        if axis in spd.shape:
            if wavelength.shape[axis] == spd.shape[axis] + 1:
                below = {axis: slice(None, ~0)}
                above = {axis: slice(+1, None)}
                wavelength = (wavelength[below] + wavelength[above]) / 2

    shape = na.shape_broadcasted(
        spd,
        wavelength,
        spd_min,
        spd_max,
        wavelength_min,
        wavelength_max,
    )

    axes = tuple(shape)
    axis_ndarray = axes.index(axis)

    result_ndarray = colorsynth.rgb(
        spd=spd.ndarray_aligned(shape),
        wavelength=wavelength.ndarray_aligned(shape) if wavelength is not None else wavelength,
        axis=axis_ndarray,
        spd_min=spd_min.ndarray_aligned(shape) if spd_min is not None else spd_min,
        spd_max=spd_max.ndarray_aligned(shape) if spd_max is not None else spd_max,
        spd_norm=spd_norm,
        wavelength_min=wavelength_min.ndarray_aligned(shape) if wavelength_min is not None else wavelength_min,
        wavelength_max=wavelength_max.ndarray_aligned(shape) if wavelength_max is not None else wavelength_max,
        wavelength_norm=wavelength_norm,
    )

    result = na.ScalarArray(
        ndarray=result_ndarray,
        axes=axes,
    )

    return result


@_implements(na.colorsynth.colorbar)
def colorsynth_colorbar(
    spd: na.AbstractScalarArray,
    wavelength: None | na.AbstractScalarArray = None,
    axis: None | str = None,
    axis_wavelength: str = "_wavelength",
    axis_intensity: str = "_intensity",
    spd_min: None | float | u.Quantity | na.AbstractScalarArray = None,
    spd_max: None | float | u.Quantity | na.AbstractScalarArray = None,
    spd_norm: None | Callable = None,
    wavelength_min: None | float | u.Quantity | na.AbstractScalarArray = None,
    wavelength_max: None | float | u.Quantity | na.AbstractScalarArray = None,
    wavelength_norm: None | Callable = None,
) -> na.FunctionArray[na.Cartesian2dVectorArray, na.ScalarArray]:
    import colorsynth
    try:
        spd = scalars._normalize(spd).astype(float)
        wavelength = scalars._normalize(wavelength) if wavelength is not None else wavelength
        spd_min = scalars._normalize(spd_min) if spd_min is not None else spd_min
        spd_max = scalars._normalize(spd_max) if spd_max is not None else spd_max
        wavelength_min = scalars._normalize(wavelength_min) if wavelength_min is not None else wavelength_min
        wavelength_max = scalars._normalize(wavelength_max) if wavelength_max is not None else wavelength_max
    except na.ScalarTypeError:  # pragma: nocover
        return NotImplemented

    if axis is None:
        axes = tuple(set(na.shape(spd)) | set(na.shape(wavelength)))
        if len(axes) != 1:
            raise ValueError(
                f"If `axis` is `None`, the other arguments must have zero "
                f"or one axis, got {axes}."
            )
        axis = axes[0]

    if wavelength is not None:
        if axis in spd.shape:
            if wavelength.shape[axis] == spd.shape[axis] + 1:
                below = {axis: slice(None, ~0)}
                above = {axis: slice(+1, None)}
                wavelength = (wavelength[below] + wavelength[above]) / 2

    shape = na.shape_broadcasted(
        spd,
        wavelength,
        spd_min,
        spd_max,
        wavelength_min,
        wavelength_max,
    )

    axes = tuple(shape)
    axis_ndarray = axes.index(axis)

    intensity, wavelength, rgb = colorsynth.colorbar(
        spd=spd.ndarray_aligned(shape),
        wavelength=wavelength.ndarray_aligned(shape) if wavelength is not None else wavelength,
        axis=axis_ndarray,
        spd_min=spd_min.ndarray_aligned(shape) if spd_min is not None else spd_min,
        spd_max=spd_max.ndarray_aligned(shape) if spd_max is not None else spd_max,
        spd_norm=spd_norm,
        wavelength_min=wavelength_min.ndarray_aligned(shape) if wavelength_min is not None else wavelength_min,
        wavelength_max=wavelength_max.ndarray_aligned(shape) if wavelength_max is not None else wavelength_max,
        wavelength_norm=wavelength_norm,
        squeeze=False,
    )

    axes_new = (axis_intensity, axis_wavelength) + axes

    intensity = na.ScalarArray(intensity, axes_new)
    wavelength = na.ScalarArray(wavelength, axes_new)
    rgb = na.ScalarArray(rgb, axes_new)

    shape_intensity = intensity.shape
    shape_wavelength = wavelength.shape
    shape_rgb = rgb.shape

    intensity = intensity[{ax: 0 for ax in shape_intensity if shape_intensity[ax] == 1}]
    wavelength = wavelength[{ax: 0 for ax in shape_wavelength if shape_wavelength[ax] == 1}]
    rgb = rgb[{ax: 0 for ax in shape_rgb if shape_rgb[ax] == 1}]

    return na.FunctionArray(
        inputs=na.Cartesian2dVectorArray(
            x=intensity,
            y=wavelength,
        ),
        outputs=rgb,
    )


def ndfilter(
    func: Callable,
    array: na.AbstractScalarArray,
    size: dict[str, int],
    where: bool | na.AbstractScalarArray,
    **kwargs,
) -> na.ScalarArray:
    import ndfilters

    func = getattr(ndfilters, func.__name__)

    try:
        array = scalars._normalize(array)
        where = scalars._normalize(where)
    except scalars.ScalarTypeError:   # pragma: nocover
        return NotImplemented

    shape = na.shape_broadcasted(array, where)
    axes = tuple(shape)
    if not set(size).issubset(axes):
        raise ValueError(
            f"the keys in {size=} must be a subset of the keys in {shape=}."
        )

    array = array.broadcast_to(shape)
    where = where.broadcast_to(shape)

    return array.type_explicit(
        ndarray=func(
            array=array.ndarray,
            size=tuple(size.values()),
            axis=tuple(axes.index(ax) for ax in size),
            where=where.ndarray,
            **kwargs,
        ),
        axes=axes,
    )


@_implements(na.regridding.weights)
def regridding_weights(
    coordinates_input: na.AbstractScalarArray | na.AbstractVectorArray,
    coordinates_output: na.AbstractScalarArray | na.AbstractVectorArray,
    axis_input: None | str | Sequence[str] = None,
    axis_output: None | str | Sequence[str] = None,
    weights_input: None | na.AbstractScalar = None,
    method: Literal['multilinear', 'conservative'] = 'multilinear',
    bounds: Literal["extrapolate", "nan", "raise"] = "extrapolate",
    perturb: None | bool = None,
    seed: "None | int | np.random.Generator" = na.regridding._seed_default,
    device: None | str = None,
    axis_average: None | str = None,
) -> tuple[na.AbstractScalar, dict[str, int], dict[str, int]]:

    if not isinstance(coordinates_output, na.AbstractVectorArray):
        coordinates_output = na.CartesianNdVectorArray(dict(x=coordinates_output))

    if not isinstance(coordinates_input, na.AbstractVectorArray):
        coordinates_input = na.CartesianNdVectorArray(dict(x=coordinates_input))

    return na.regridding.weights(
        coordinates_input=coordinates_input,
        coordinates_output=coordinates_output,
        axis_input=axis_input,
        axis_output=axis_output,
        weights_input=weights_input,
        method=method,
        bounds=bounds,
        perturb=perturb,
        seed=seed,
        device=device,
        axis_average=axis_average,
    )


@_implements(na.regridding.regrid_from_weights)
def regridding_regrid_from_weights(
    weights: na.AbstractScalarArray,
    shape_input: dict[str, int],
    shape_output: dict[str, int],
    values_input: na.AbstractScalarArray,
) -> na.ScalarArray:

    import regridding
    try:
        weights = scalars._normalize(weights)
        values_input = scalars._normalize(values_input)
    except scalars.ScalarTypeError:  # pragma: nocover
        return NotImplemented

    shape_weights = weights.shape

    axis_input = _axes_resampled(shape_weights, shape_input)
    axis_output = _axes_resampled(shape_weights, shape_output)

    shape_values_input = values_input.shape
    shape_orthogonal = {
        a: shape_values_input[a]
        for a in shape_values_input
        if a not in axis_input
    }
    shape_orthogonal = na.broadcast_shapes(shape_orthogonal, shape_weights)

    # the shape of the values on either side of the regridding: the axes which
    # the regridding leaves alone, followed by the axes of the grid itself
    shape_values_input = na.broadcast_shapes(shape_orthogonal, shape_input)
    shape_values_output = na.broadcast_shapes(shape_orthogonal, shape_output)

    weights = weights.broadcast_to({
        a: shape_values_input[a]
        for a in shape_values_input
        if a not in axis_input
    })
    values_input = values_input.broadcast_to(shape_values_input)

    # a device resampling cannot carry a unit through the kernel, so strip
    # it here and reapply it to the result, which serves the host path just
    # as well
    ndarray_values = values_input.ndarray
    unit_values = None
    if isinstance(ndarray_values, u.Quantity):
        unit_values = ndarray_values.unit
        ndarray_values = ndarray_values.value

    result = regridding.regrid_from_weights(
        weights=weights.ndarray,
        shape_input=tuple(shape_values_input.values()),
        shape_output=tuple(shape_values_output.values()),
        values_input=ndarray_values,
        axis_input=tuple(tuple(shape_values_input).index(a) for a in axis_input),
        axis_output=tuple(tuple(shape_values_output).index(a) for a in axis_output),
    )

    # weights built from a `weights_input` with a unit carry that unit, and
    # the resampling puts it on the result; the unit of the values multiplies
    # it rather than replacing it
    if isinstance(result, u.Quantity):
        unit_result = result.unit
        result = result.value
        if unit_values is None:
            unit_values = unit_result
        else:
            unit_values = unit_result * unit_values

    result = na.ScalarArray(
        ndarray=result,
        axes=tuple(shape_values_output),
    )
    if unit_values is not None:
        result = result << unit_values

    return result

@_implements(na.regridding.transpose_weights)
def regridding_transpose_weights(
        weights: na.AbstractScalar,
        shape_input: dict[str, int],
        shape_output: dict[str, int],
) -> na.AbstractScalar:

    import regridding
    new_weights, _, _, = regridding.transpose_weights((weights.ndarray, tuple(), tuple()))

    return (na.ScalarArray(new_weights, axes=weights.axes), shape_output, shape_input)


@_implements(na.regridding.transpose_weights_conservative)
def regridding_transpose_weights_conservative(
    weights: na.AbstractScalar,
    shape_input: dict[str, int],
    shape_output: dict[str, int],
    coordinates_input: na.AbstractScalarArray,
    coordinates_output: na.AbstractScalarArray,
    axis_input: None | str | Sequence[str] = None,
    axis_output: None | str | Sequence[str] = None,
    weights_input: None | na.AbstractScalar = None,
    axis_average: None | str = None,
) -> tuple[na.AbstractScalar, dict[str, int], dict[str, int]]:

    if not isinstance(coordinates_output, na.AbstractVectorArray):
        coordinates_output = na.CartesianNdVectorArray(dict(x=coordinates_output))
    else:
        return NotImplemented

    if not isinstance(coordinates_input, na.AbstractVectorArray):
        coordinates_input = na.CartesianNdVectorArray(dict(x=coordinates_input))
    else:
        return NotImplemented

    return na.regridding.transpose_weights_conservative(
        weights=(weights, shape_input, shape_output),
        coordinates_input=coordinates_input,
        coordinates_output=coordinates_output,
        axis_input=axis_input,
        axis_output=axis_output,
        weights_input=weights_input,
        axis_average=axis_average,
    )


def _axes_resampled(
    shape_weights: dict[str, int],
    shape: dict[str, int],
) -> tuple[str, ...]:
    """
    The resampled axes of a grid, which are the axes of its shape that the
    weights are not an array over.

    Parameters
    ----------
    shape_weights
        The shape of the array of weights, whose axes are the orthogonal axes.
    shape
        The shape of the input or the output grid the weights were built with.
    """
    return tuple(a for a in shape if a not in shape_weights)


@_implements(na.regridding.convolve_weights)
def regridding_convolve_weights(
    weights: na.AbstractScalar,
    shape_input: dict[str, int],
    shape_output: dict[str, int],
    kernel: na.AbstractScalar,
    axis: dict[str, str],
) -> tuple[na.ScalarArray, dict[str, int], dict[str, int]]:

    import regridding

    try:
        weights = scalars._normalize(weights)
        kernel = scalars._normalize(kernel)
    except scalars.ScalarTypeError:
        return NotImplemented

    if not isinstance(axis, dict):
        raise TypeError(
            f"axis must be a dict mapping each resampled output axis to the "
            f"kernel axis which runs along it, got {axis!r}"
        )

    shape_weights = weights.shape
    axis_input = _axes_resampled(shape_weights, shape_input)
    axis_output = _axes_resampled(shape_weights, shape_output)
    names_grids = set(shape_input) | set(shape_output)

    for axis_resampled, axis_kernel in axis.items():
        if axis_resampled not in axis_output:
            raise ValueError(
                f"{axis_resampled!r} is not a resampled axis of the output grid, "
                f"{axis_output}"
            )
        if axis_kernel not in kernel.shape:
            raise ValueError(
                f"the kernel has no axis {axis_kernel!r} to run along "
                f"{axis_resampled!r}; its axes are {tuple(kernel.shape)}"
            )
        if axis_kernel in names_grids:
            raise ValueError(
                f"the kernel axis {axis_kernel!r} is also an axis of the grids; "
                f"give the axes of the kernel itself names of their own"
            )
        if kernel.shape[axis_kernel] == 0:
            raise ValueError(f"the kernel axis {axis_kernel!r} is empty")
    if len(set(axis.values())) != len(axis):
        raise ValueError(f"{axis=} maps two output axes to the same kernel axis")

    # the unit is checked and converted by `regridding.convolve_weights`
    if not np.all(np.isfinite(kernel.ndarray)):
        raise ValueError("the kernel must be finite")

    # every other axis of the kernel is broadcast by name, against the output
    # grid if it is one of its resampled axes, or else against the weights
    shape_broadcast = {a: n for a, n in kernel.shape.items() if a not in axis.values()}

    for axis_broadcast, num in shape_broadcast.items():
        if axis_broadcast in axis_output:
            if num not in (1, shape_output[axis_broadcast]):
                raise ValueError(
                    f"the kernel varies along {axis_broadcast!r} with {num} "
                    f"elements, but the output grid has "
                    f"{shape_output[axis_broadcast]}"
                )
        elif axis_broadcast in axis_input:
            raise ValueError(
                f"the kernel varies along {axis_broadcast!r}, a resampled axis of "
                f"the input grid; a kernel which varies across the field varies "
                f"along the output axes, {axis_output}, instead"
            )

    shape_kernel_orthogonal = {
        a: n for a, n in shape_broadcast.items() if a not in axis_output
    }
    try:
        shape_orthogonal = na.broadcast_shapes(shape_weights, shape_kernel_orthogonal)
    except ValueError as error:
        raise ValueError(
            f"the kernel's axes {shape_kernel_orthogonal} cannot be broadcast "
            f"against the weights, which are an array over {shape_weights}"
        ) from error

    axes_orthogonal = tuple(shape_orthogonal)
    num_orthogonal = len(axes_orthogonal)

    # `regridding.convolve_weights` takes the kernel with its orthogonal axes,
    # then the resampled output axes, then one stencil axis for each of those,
    # all in the order of the grids; an output axis the kernel does not run
    # along gets a stencil of length one
    axes_stencil = tuple(axis[a] for a in axis_output if a in axis)
    kernel_ndarray = kernel.ndarray_aligned(axes_orthogonal + axis_output + axes_stencil)
    kernel_ndarray = kernel_ndarray.reshape(
        kernel_ndarray.shape[: num_orthogonal + len(axis_output)]
        + tuple(kernel.shape[axis[a]] if a in axis else 1 for a in axis_output)
    )

    weights_ndarray = weights.broadcast_to(shape_orthogonal).ndarray_aligned(axes_orthogonal)

    result, _, _ = regridding.convolve_weights(
        weights=(
            weights_ndarray,
            tuple(shape_orthogonal.values()) + tuple(shape_input[a] for a in axis_input),
            tuple(shape_orthogonal.values()) + tuple(shape_output[a] for a in axis_output),
        ),
        kernel=kernel_ndarray,
        axis_input=tuple(range(num_orthogonal, num_orthogonal + len(axis_input))),
        axis_output=tuple(range(num_orthogonal, num_orthogonal + len(axis_output))),
    )

    result = na.ScalarArray(result, axes_orthogonal)

    # the orthogonal axes come first, as `weights` returns them
    shape_input = na.broadcast_shapes(shape_orthogonal, shape_input)
    shape_output = na.broadcast_shapes(shape_orthogonal, shape_output)

    return result, shape_input, shape_output


def _image(
    a: na.AbstractScalarArray,
    shape: dict[str, int],
) -> np.ndarray:
    """
    The values of `a` for :func:`astroscrappy.detect_cosmics`: without units,
    and broadcast to `shape` with the axes in its order.
    """
    return a.value.broadcast_to(shape).ndarray


def _fill_nonfinite(
    image: np.ndarray,
    where: np.ndarray,
) -> np.ndarray:
    """
    Replace the non-finite values of an image with the median of its values
    where `where` is true.

    astroscrappy's median filters and Laplacian run over the pixels it
    ignores too, so a non-finite value there would spoil every pixel near it,
    and so would a value far from the rest of the image, like zero on an image
    with a background.
    """
    finite = np.isfinite(image)
    if np.all(finite):
        return image
    return np.where(finite, image, np.median(image[where]))


def despike(
    func: Callable,
    array: na.AbstractScalarArray,
    axis: tuple[str, str],
    where: None | bool | na.AbstractScalarArray,
    inbkg: None | na.AbstractScalarArray,
    invar: None | float | na.AbstractScalarArray,
    psfk: None | na.AbstractScalarArray,
    **kwargs: Any,
) -> na.ScalarArray:
    """
    Call :func:`astroscrappy.detect_cosmics` on each image of `array`.

    For :func:`named_arrays.despike`, return a copy of `array` with only the
    cosmic-ray pixels replaced, and for :func:`named_arrays.despike_mask`,
    return the mask of cosmic-ray pixels.
    """
    try:
        array = scalars._normalize(array)
        where = scalars._normalize(where) if where is not None else where
        inbkg = scalars._normalize(inbkg) if inbkg is not None else inbkg
        invar = scalars._normalize(invar) if invar is not None else invar
        psfk = scalars._normalize(psfk) if psfk is not None else psfk
    except scalars.ScalarTypeError:  # pragma: nocover
        return NotImplemented

    unit = na.unit(array)
    if unit is not None:
        if na.unit(inbkg) is not None:
            inbkg = inbkg.to(unit)
        if na.unit(invar) is not None:
            invar = invar.to(unit ** 2)

    shape = na.shape_broadcasted(
        array,
        where,
        inbkg,
        invar,
    )
    shape_image = {ax: shape[ax] for ax in shape if ax in axis}

    array = array.broadcast_to(shape)

    if func is na.despike:
        result = array.copy()
    else:
        result = na.ScalarArray.zeros(shape, dtype=bool)

    arguments = dict(indat=array, inbkg=inbkg, invar=invar)
    arguments = {name: a for name, a in arguments.items() if a is not None}

    for index in na.ndindex(shape, axis_ignored=axis):

        images = {name: _image(a[index], shape_image) for name, a in arguments.items()}

        where_valid = np.logical_and.reduce([np.isfinite(i) for i in images.values()])
        if where is not None:
            where_valid = np.logical_and(where_valid, _image(where[index], shape_image))

        if not np.any(where_valid):
            continue

        images = {name: _fill_nonfinite(images[name], where_valid) for name in images}

        # astroscrappy filters the variance and convolves with the kernel
        # as they are given, which needs C-ordered single precision.
        if invar is not None:
            images["invar"] = np.ascontiguousarray(images["invar"], dtype=np.float32)
        if psfk is not None:
            psfk_index = psfk[index].value.ndarray_aligned(tuple(shape_image))
            images["psfk"] = np.ascontiguousarray(psfk_index, dtype=np.float32)

        crmask, cleanarr = astroscrappy.detect_cosmics(
            inmask=~where_valid,
            **images,
            **kwargs,
        )

        if func is na.despike:
            result[index].value.ndarray[crmask] = cleanarr[crmask]
        else:
            result[index].ndarray[:] = crmask

    return result


@_implements(na.numexpr.evaluate)
def evaluate(
    ex: str,
    order: str = 'K',
    casting: str = 'same_kind',
    sanitize: None | bool = None,
    optimization: Literal["none", "moderate", "aggressive"] = "aggressive",
    truediv: bool | Literal["auto"] = "auto",
    **arrays,
) -> na.ScalarArray:

    try:
        arrays = {name: scalars._normalize(arrays[name]) for name in arrays}
    except scalars.ScalarTypeError:  # pragma: nocover
        return NotImplemented

    shape = na.shape_broadcasted(*arrays.values())

    axes = tuple(shape)

    try:
        arrays = {
            name: arrays[name].to(u.dimensionless_unscaled).value
            for name in arrays
        }
    except u.UnitConversionError:
        units = {name: na.unit(arrays[name]) for name in arrays}
        raise ValueError(
            f"All of the arguments should be dimensionless, got {units}."
        )

    arrays = {name: arrays[name].broadcast_to(shape).ndarray for name in arrays}

    result = numexpr.evaluate(
        ex=ex,
        local_dict=arrays,
        order=order,
        casting=casting,
        sanitize=sanitize,
        optimization=optimization,
        truediv=truediv,
    )

    return na.ScalarArray(
        ndarray=result,
        axes=axes,
    )


@_implements(na.geometry.point_in_polygon)
def point_in_polygon(
    x: na.AbstractScalarArray,
    y: na.AbstractScalarArray,
    vertices_x: na.AbstractScalarArray,
    vertices_y: na.AbstractScalarArray,
    axis: str,
) -> na.ScalarArray:

    try:
        x = scalars._normalize(x)
        y = scalars._normalize(y)
        vertices_x = scalars._normalize(vertices_x)
        vertices_y = scalars._normalize(vertices_y)
    except scalars.ScalarTypeError:  # pragma: nocover
        return NotImplemented

    if axis not in vertices_x.shape and axis not in vertices_y.shape:
        raise ValueError(
            f"`axis` {axis!r} is not an axis of the vertices, whose axes are "
            f"{tuple(na.shape_broadcasted(vertices_x, vertices_y))}."
        )

    shape_vertices = na.shape_broadcasted(
        x,
        y,
        vertices_x,
        vertices_y,
    )

    shape = {a: shape_vertices[a] for a in shape_vertices if a != axis}

    # The vertices keep their own shape, aligned to the points,
    # so that they are not copied once for every point.
    axes_vertices = tuple(shape) + (axis,)

    result = _point_in_polygon_quantity(
        x=x.ndarray_aligned(shape),
        y=y.ndarray_aligned(shape),
        vertices_x=vertices_x.ndarray_aligned(axes_vertices),
        vertices_y=vertices_y.ndarray_aligned(axes_vertices),
    )

    result = na.ScalarArray(
        ndarray=result,
        axes=tuple(shape),
    )

    return result
