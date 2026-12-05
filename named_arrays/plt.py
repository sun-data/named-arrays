"""
Wrappers around :mod:`matplotlib.pyplot` functions.

The first call to a function in this module which draws, or sets a
coordinate, enables :func:`astropy.visualization.quantity_support` for the
rest of the session, so an :class:`astropy.units.Quantity` is converted to
the unit of its axis, and labels the axis with it, without enabling that
support yourself.
The data of a mesh or an image are the exception, since the colors of
:mod:`matplotlib` carry no unit: they are drawn as bare values in their own
unit, and the limits of the color scale are converted to it.
"""

from __future__ import annotations
from typing import Literal, Any, Callable, TypeVar, TYPE_CHECKING
import functools
import astropy.units as u
import numpy as np
import numpy.typing as npt
import named_arrays as na

if TYPE_CHECKING:
    import matplotlib.animation
    import matplotlib.artist
    import matplotlib.axes
    import matplotlib.colors
    import matplotlib.figure
    import matplotlib.text
    import matplotlib.transforms

__all__ = [
    "subplots",
    "plot",
    "line_collection",
    "fill",
    "scatter",
    "stairs",
    "axhline",
    "axvline",
    "axhspan",
    "axvspan",
    "imshow",
    "pcolormesh",
    "rgbmesh",
    "pcolormovie",
    "rgbmovie",
    "text",
    "annotate",
    "brace_vertical",
    "dimension",
    "dimension_angular",
    "set_xlabel",
    "get_xlabel",
    "set_ylabel",
    "get_ylabel",
    "set_xlim",
    "get_xlim",
    "set_ylim",
    "get_ylim",
    "set_title",
    "get_title",
    "set_xscale",
    "get_xscale",
    "set_yscale",
    "get_yscale",
    "set_aspect",
    "get_aspect",
    "transAxes",
    "transData",
    "twinx",
    "twiny",
    "invert_xaxis",
    "invert_yaxis",
]


def _enable_quantity_support() -> None:
    """
    Enable :func:`astropy.visualization.quantity_support` if it is not already.

    :mod:`matplotlib` converts an :class:`astropy.units.Quantity` only when a
    converter for it is registered, and it warns when the converter an axis
    was given is later replaced by another.
    Every call to :func:`~astropy.visualization.quantity_support` makes a new
    converter, so the support is enabled once and left on, rather than
    entered around each call, so that every axis sees the same converter.
    """
    import matplotlib.units
    if u.Quantity not in matplotlib.units.registry:
        import astropy.visualization
        astropy.visualization.quantity_support()


def _with_quantity_support(func: Callable) -> Callable:
    """Enable unit support for :mod:`matplotlib` before calling `func`."""
    @functools.wraps(func)
    def result(*args, **kwargs):
        _enable_quantity_support()
        return func(*args, **kwargs)
    return result


def subplots(
        axis_rows: str = "subplots_row",
        axis_cols: str = "subplots_col",
        ncols: int = 1,
        nrows: int = 1,
        *,
        sharex: bool | Literal["none", "all", "row", "col"] = False,
        sharey: bool | Literal["none", "all", "row", "col"] = False,
        squeeze: bool = True,
        origin: Literal["lower", "upper"] = "lower",
        **kwargs,
) -> tuple[
    matplotlib.figure.Figure,
    matplotlib.axes.Axes | na.ScalarArray[npt.NDArray],
]:
    """
    A thin wrapper around :func:`matplotlib.pyplot.subplots()` which allows for
    providing axis names to the rows and columns.

    Unlike :func:`matplotlib.pyplot.subplots()`,
    this function arranges the subplot grid with the origin in the lower-left
    corner as opposed to the upper-left corner.

    Parameters
    ----------
    axis_rows
        Name of the axis representing the rows in the subplot grid.
        If :obj:`None`, the ``squeeze`` argument must be :obj:`True`.
    nrows
        Number of rows in the subplot grid
    axis_cols
        Name of the axis representing the columns in the subplot grid
        If :obj:`None`, the ``squeeze`` argument must be :obj:`True`.
    ncols
        Number of columns in the subplot grid
    sharex
        Controls whether all the :class:`matplotlib.axes.Axes` instances share the same horizontal axis properties.
        See the documentation of :func:`matplotlib.pyplot.subplots` for more information.
    sharey
        Controls whether all the :class:`matplotlib.axes.Axes` instances share the same vertical axis properties.
        See the documentation of :func:`matplotlib.pyplot.subplots` for more information.
    squeeze
        If :obj:`True`, :func:`numpy.squeeze` is called on the result, which removes singleton dimensions from the
        array.
        See the documentation of :func:`matplotlib.pyplot.subplots` for more information.
    origin
        Place the (0, 0) axis in the upper-left or lower-left corner.
        Defaults to lower-left since this mirrors the mathematical convention,
        but this is the opposite convention adopted by :func:`matplotlib.pyplot.subplots`.
    kwargs
        Additional keyword arguments passed to :func:`matplotlib.pyplot.subplots`
    """
    import matplotlib.pyplot as plt

    shape = {axis_rows: nrows, axis_cols: ncols}

    if squeeze:
        shape = {axis: shape[axis] for axis in shape if shape[axis] != 1}

    fig, axs = plt.subplots(
        ncols=ncols,
        nrows=nrows,
        sharex=sharex,
        sharey=sharey,
        squeeze=squeeze,
        **kwargs,
    )

    axs = na.ScalarArray(axs, axes=tuple(shape.keys()))

    if origin == "lower":
        if axis_rows in shape:
            axs = axs[{axis_rows: slice(None, None, -1)}]

    return fig, axs


@_with_quantity_support
def plot(
        *args: na.AbstractScalar,
        ax: None | matplotlib.axes.Axes | na.ScalarArray[npt.NDArray[matplotlib.axes.Axes]] = None,
        axis: None | str = None,
        where: bool | na.AbstractScalar = True,
        transformation: None | na.transformations.AbstractTransformation = None,
        components: None | tuple[str, ...] = None,
        **kwargs,
) -> na.ScalarArray[npt.NDArray[None | matplotlib.artist.Artist]]:
    """
    A thin wrapper around :meth:`matplotlib.axes.Axes.plot` for named arrays.

    The main difference of this function from :func:`matplotlib.pyplot.plot` is the addition of the ``axis`` parameter
    indicating along which axis the lines should be connected.

    Parameters
    ----------
    args
        Same signature as :meth:`matplotlib.axes.Axes.plot`.
        If ``ax`` is a 2D plot, ``*args`` should be ``y`` or ``x, y``.
        If ``ax`` is a 3D plot, ``*args`` should be ``x, y`` or ``x, y, z``.
    ax
        The instances of :class:`matplotlib.axes.Axes` to use.
        If :obj:`None`, calls :func:`matplotlib.pyplot.gca` to get the current axes.
        If an instance of :class:`named_arrays.ScalarArray`, ``ax.shape`` should be a subset of the broadcasted shape of
        ``*args``.
    axis
        The name of the axis that the plot lines should be connected along.
        If :obj:`None`, the broadcasted shape of ``args`` should have only one element,
        otherwise a :class:`ValueError` is raised.
    where
        A boolean array that selects which elements to plot
    transformation
        A callable that is applied to args before plotting
    components
        The component names of ``*args`` to plot, helpful if ``*args`` are an instance of
        :class:`named_arrays.AbstractVectorArray`.
    kwargs
        Additional keyword arguments passed to :meth:`matplotlib.axes.Axes.plot`.
        These can be instances of :class:`named_arrays.AbstractArray`.

    Returns
    -------
        An array of artists that were plotted

    Examples
    --------

    Plot a single scalar

    .. jupyter-execute::

        import numpy as np
        import matplotlib.pyplot as plt
        import named_arrays as na

        x = na.linspace(0, 2 * np.pi, axis="x",  num=101)
        y = np.sin(x)

        plt.figure();
        na.plt.plot(x, y);

    Plot an array of scalars

    .. jupyter-execute::

        z = na.linspace(0, np.pi, axis="z", num=5)

        y = np.sin(x - z)

        plt.figure();
        na.plt.plot(x, y, axis="x");

    Plot an uncertain scalar

    .. jupyter-execute::

        ux = na.NormalUncertainScalarArray(x, width=0.2)
        uy = np.sin(ux)

        plt.figure();
        na.plt.plot(x, uy);

    Broadcast an array of scalars against an array of :class:`matplotlib.axes.Axes`

    .. jupyter-execute::

        fig, ax = na.plt.subplots(axis_rows="z", nrows=z.shape["z"], sharex=True)

        na.plt.plot(x, y, ax=ax, axis="x");

    Plot a 2D Cartesian vector

    .. jupyter-execute::

        v = na.Cartesian2dVectorArray(x, np.sin(x))

        plt.figure()
        na.plt.plot(v)

    """
    if transformation is not None:
        args = tuple(transformation(arg) for arg in args)
    return na._named_array_function(
        plot,
        *args,
        ax=ax,
        axis=axis,
        where=where,
        components=components,
        **kwargs,
    )


@_with_quantity_support
def line_collection(
        *args: na.AbstractArray,
        ax: None | matplotlib.axes.Axes | na.ScalarArray[npt.NDArray] = None,
        axis: None | str = None,
        where: bool | na.AbstractScalar = True,
        transformation: None | na.transformations.AbstractTransformation = None,
        components: None | tuple[str, ...] = None,
        **kwargs,
) -> na.ScalarArray[npt.NDArray]:
    """
    Plot a line as a sequence of separate segments.

    This is a thin wrapper around :class:`matplotlib.collections.LineCollection`,
    and around :class:`mpl_toolkits.mplot3d.art3d.Line3DCollection` if ``ax`` is
    a 3D axes.

    The difference from :func:`plot` is what matplotlib is given to draw.
    :func:`plot` makes one :class:`matplotlib.lines.Line2D` per line, and a 3D
    axes leaves the zorder of such a line alone, which places the whole line
    either in front of every filled surface or behind all of them. This function
    makes a collection instead, and a 3D axes sorts a collection into the scene
    by its depth, so a line is drawn among the surfaces rather than over or
    under all of them.

    Each pair of adjacent points along ``axis`` becomes its own collection, since
    a collection is sorted by a single depth and a line spanning a scene needs
    more than one. The returned array therefore has the broadcasted shape of
    ``*args`` with ``axis`` one element shorter.

    Parameters
    ----------
    args
        The coordinates of the line, ``x, y`` on a 2D axes and ``x, y, z`` on a
        3D one.
    ax
        The instances of :class:`matplotlib.axes.Axes` to use.
        If :obj:`None`, calls :func:`matplotlib.pyplot.gca` to get the current axes.
        If an instance of :class:`named_arrays.ScalarArray`, ``ax.shape`` should be a subset of the broadcasted shape of
        ``*args``.
    axis
        The name of the axis that the line should be connected along.
        If :obj:`None`, the broadcasted shape of ``args`` should have only one element,
        otherwise a :class:`ValueError` is raised.
    where
        A boolean array that selects which elements to plot
    transformation
        A callable that is applied to args before plotting
    components
        The component names of ``*args`` to plot, helpful if ``*args`` are an instance of
        :class:`named_arrays.AbstractVectorArray`.
    kwargs
        Additional keyword arguments passed to
        :class:`matplotlib.collections.LineCollection`.
        These can be instances of :class:`named_arrays.AbstractArray`.
        The singular spellings ``color``, ``linewidth``, and ``linestyle`` are
        accepted and passed on as the plural forms a collection expects.

    Returns
    -------
        An array of the collections that were drawn.

    Notes
    -----
    A collection is given plain numbers rather than
    :class:`astropy.units.Quantity`, since matplotlib does not convert the units
    of the segments of a collection as it does for the data of a line. Convert
    the arguments to the unit you want before calling this function.

    Examples
    --------

    A helix, drawn a segment at a time so that each turn is sorted into the
    scene by its own depth.

    .. jupyter-execute::

        import numpy as np
        import matplotlib.pyplot as plt
        import named_arrays as na

        angle = na.linspace(0, 6 * np.pi, axis="angle", num=201)

        helix = na.Cartesian3dVectorArray(
            x=np.cos(angle),
            y=np.sin(angle),
            z=angle / (6 * np.pi),
        )

        fig = plt.figure();
        ax = fig.add_subplot(projection="3d");

        na.plt.line_collection(helix, axis="angle", ax=ax);

    """
    if transformation is not None:
        args = tuple(transformation(arg) for arg in args)
    return na._named_array_function(
        line_collection,
        *args,
        ax=ax,
        axis=axis,
        where=where,
        components=components,
        **kwargs,
    )


@_with_quantity_support
def fill(
        *args: na.AbstractArray,
        ax: None | matplotlib.axes.Axes | na.ScalarArray[npt.NDArray] = None,
        axis: None | str = None,
        where: bool | na.AbstractScalar = True,
        transformation: None | na.transformations.AbstractTransformation = None,
        components: None | tuple[str, ...] = None,
        **kwargs,
) -> na.ScalarArray[npt.NDArray]:
    """
    Plot filled polygons

    This is a thin wrapper around :meth:`matplotlib.axes.Axes.fill` for named arrays.

    The main difference of this function from :func:`matplotlib.pyplot.fill` is the addition of the ``axis`` parameter
    indicating along which axis the lines should be connected.

    Parameters
    ----------
    args
        Same signature as :meth:`matplotlib.axes.Axes.fill`.
        If ``ax`` is a 2D plot, ``*args`` should be ``x, y``.
        If ``ax`` is a 3D plot, ``*args`` should be ``x, y, z``.
    ax
        The instances of :class:`matplotlib.axes.Axes` to use.
        If :obj:`None`, calls :func:`matplotlib.pyplot.gca` to get the current axes.
        If an instance of :class:`named_arrays.ScalarArray`, ``ax.shape`` should be a subset of the broadcasted shape of
        ``*args``.
    axis
        The name of the axis that the plot lines should be connected along.
        If :obj:`None`, the broadcasted shape of ``args`` should have only one element,
        otherwise a :class:`ValueError` is raised.
    where
        A boolean array that selects which elements to plot
    transformation
        A callable that is applied to args before plotting
    components
        The component names of ``*args`` to plot, helpful if ``*args`` are an instance of
        :class:`named_arrays.AbstractVectorArray`.
    kwargs
        Additional keyword arguments passed to :meth:`matplotlib.axes.Axes.fill`.
        These can be instances of :class:`named_arrays.AbstractArray`.
    """
    if transformation is not None:
        args = tuple(transformation(arg) for arg in args)
    return na._named_array_function(
        fill,
        *args,
        ax=ax,
        axis=axis,
        where=where,
        components=components,
        **kwargs,
    )


@_with_quantity_support
def stairs(
    *args: na.AbstractArray,
    ax: None | matplotlib.axes.Axes | na.ScalarArray[npt.NDArray[matplotlib.axes.Axes]] = None,
    axis: None | str = None,
    where: bool | na.AbstractScalar = True,
    **kwargs,
) -> na.ScalarArray[npt.NDArray[None | matplotlib.artist.Artist]]:
    """
    A thin wrapper around :meth:`matplotlib.axes.Axes.stairs` for named arrays.

    The main difference of this function from :func:`matplotlib.pyplot.stairs`
    is the addition of the ``axis`` parameter indicating along which axis the
    lines should be connected.

    Another difference is that this function swaps the order of `values`
    and `edges` so that the signature matches :func:`plot`.

    Parameters
    ----------
    args
        Either a single instance of :class:`AbstractScalar` representing the step heights,
        or a pair of instances of :class:`AbstractScalar` representing the edges and heights.
    ax
        The instances of :class:`matplotlib.axes.Axes` to use.
        If :obj:`None`, calls :func:`matplotlib.pyplot.gca` to get the current axes.
        If an instance of :class:`named_arrays.ScalarArray`, ``ax.shape`` should
        be a subset of the broadcasted shape of ``*args``.
    axis
        The name of the axis that the plot lines should be connected along.
        If :obj:`None`, the broadcasted shape of ``args`` should have only one element,
        otherwise a :class:`ValueError` is raised.
    where
        A boolean array that selects which elements to plot
    kwargs
        Additional keyword arguments passed to :meth:`matplotlib.axes.Axes.stairs`.
        These can be instances of :class:`named_arrays.AbstractArray`.

    Examples
    --------

    Plot a single scalar

    .. jupyter-execute::

        import numpy as np
        import matplotlib.pyplot as plt
        import named_arrays as na

        x = na.linspace(0, 2 * np.pi, axis="x",  num=101)

        a = na.linspace(0, 2 * np.pi, axis="x", num=100, centers=True)
        y = np.sin(a)

        plt.figure();
        na.plt.stairs(x, y);

    Plot an array of scalars

    .. jupyter-execute::

        z = na.linspace(0, np.pi, axis="z", num=5)

        y = np.sin(a - z)

        plt.figure();
        na.plt.stairs(x, y, axis="x");

    Plot an uncertain scalar

    .. jupyter-execute::

        ua = na.NormalUncertainScalarArray(a, width=0.2)
        uy = np.sin(ua)

        plt.figure();
        na.plt.stairs(x, uy);

    """
    return na._named_array_function(
        stairs,
        *args,
        ax=ax,
        axis=axis,
        where=where,
        **kwargs,
    )


@_with_quantity_support
def scatter(
        *args: na.AbstractScalar,
        s: None | na.AbstractScalarArray = None,
        c: None | na.AbstractScalarArray = None,
        ax: None | matplotlib.axes.Axes | na.ScalarArray[npt.NDArray[matplotlib.axes.Axes]] = None,
        where: bool | na.AbstractScalar = True,
        transformation: None | na.transformations.AbstractTransformation = None,
        components: None | tuple[str, ...] = None,
        **kwargs,
) -> na.ScalarArray[npt.NDArray[None | matplotlib.artist.Artist]]:
    """
    A thin wrapper around :meth:`matplotlib.axes.Axes.scatter` for named arrays.

    Parameters
    ----------
    args
        Same signature as :meth:`matplotlib.axes.Axes.scatter`.
        If ``ax`` is a 2D plot, ``*args`` should be ``y`` or ``x, y``.
        If ``ax`` is a 3D plot, ``*args`` should be ``x, y`` or ``x, y, z``.
    s
        The marker size in points**2
    c
        The color of the markers
    ax
        The instances of :class:`matplotlib.axes.Axes` to use.
        If :obj:`None`, calls :func:`matplotlib.pyplot.gca` to get the current axes.
        If an instance of :class:`named_arrays.ScalarArray`, ``ax.shape`` should be a subset of the broadcasted shape of
        ``*args``.
    where
        A boolean array that selects which elements to plot
    transformation
        A callable that is applied to args before plotting
    components
        The component names of ``*args`` to plot, helpful if ``*args`` are an instance of
        :class:`named_arrays.AbstractVectorArray`.
    kwargs
        Additional keyword arguments passed to :meth:`matplotlib.axes.Axes.scatter`.
        These can be instances of :class:`named_arrays.AbstractArray`.

    Examples
    --------

    Plot a single scalar

    .. jupyter-execute::

        import numpy as np
        import matplotlib.pyplot as plt
        import named_arrays as na

        x = na.linspace(0, 2 * np.pi, axis="x",  num=51)
        y = np.sin(x)

        plt.figure();
        na.plt.scatter(x, y);

    Plot an array of scalars

    .. jupyter-execute::

        z = na.linspace(0, np.pi, axis="z", num=5)

        y = np.sin(x - z)

        plt.figure();
        na.plt.scatter(x, y, c=z);

    Plot an uncertain scalar

    .. jupyter-execute::

        ux = na.NormalUncertainScalarArray(x, width=0.2)
        uy = np.sin(ux)

        plt.figure();
        na.plt.scatter(x, uy);

    Broadcast an array of scalars against an array of :class:`matplotlib.axes.Axes`

    .. jupyter-execute::

        fig, ax = na.plt.subplots(axis_rows="z", nrows=z.shape["z"], sharex=True)

        na.plt.scatter(x, y, ax=ax);
    """
    if transformation is not None:
        args = tuple(transformation(arg) for arg in args)
    return na._named_array_function(
        scatter,
        *args,
        s=s,
        c=c,
        ax=ax,
        where=where,
        components=components,
        **kwargs,
    )


@_with_quantity_support
def axhline(
    y: float | na.AbstractScalar = 0,
    xmin: float | na.AbstractScalar = 0,
    xmax: float | na.AbstractScalar = 1,
    ax: None | matplotlib.axes.Axes | na.AbstractScalar = None,
    **kwargs,
) -> na.ScalarArray:
    """
    A wrapper around :meth:`matplotlib.axes.Axes.axhline`.

    Parameters
    ----------
    y
        `y`-coordinate of the line in data units.
    xmin
        Lower  `x`-coordinate of the span in `x` axis units (0-1).
    xmax
        Upper `x`-coordinate of the span in `x` axis units (0-1).
    ax
        The matplotlib axes instance(s) to use.
    """
    return na._named_array_function(
        axhline,
        y=na.as_named_array(y),
        xmin=xmin,
        xmax=xmax,
        ax=ax,
        **kwargs,
    )


@_with_quantity_support
def axvline(
    x: float | na.AbstractScalar = 0,
    ymin: float | na.AbstractScalar = 0,
    ymax: float | na.AbstractScalar = 1,
    ax: None | matplotlib.axes.Axes | na.AbstractScalar = None,
    **kwargs,
) -> na.ScalarArray:
    """
    A wrapper around :meth:`matplotlib.axes.Axes.axvline`.

    Parameters
    ----------
    x
        `x`-coordinate of the line in data units.
    ymin
        Lower  `y`-coordinate of the span in `y` axis units (0-1).
    ymax
        Upper `y`-coordinate of the span in `y` axis units (0-1).
    ax
        The matplotlib axes instance(s) to use.
    """
    return na._named_array_function(
        axvline,
        x=na.as_named_array(x),
        ymin=ymin,
        ymax=ymax,
        ax=ax,
        **kwargs,
    )


@_with_quantity_support
def axhspan(
    ymin: float | na.AbstractScalar,
    ymax: float | na.AbstractScalar,
    xmin: float | na.AbstractScalar = 0,
    xmax: float | na.AbstractScalar = 1,
    ax: None | matplotlib.axes.Axes | na.AbstractScalar = None,
    **kwargs,
) -> na.ScalarArray:
    """
    A wrapper around :meth:`matplotlib.axes.Axes.axhspan`.

    Parameters
    ----------
    ymin
        Lower `y`-coordinate of the span in data units.
    ymax
        Upper `y`-coordinate of the span in data units.
    xmin
        Lower  `x`-coordinate of the span in `x` axis units (0-1).
    xmax
        Upper `x`-coordinate of the span in `x` axis units (0-1).
    ax
        The matplotlib axes instance(s) to use.
    """
    return na._named_array_function(
        axhspan,
        ymin=na.as_named_array(ymin),
        ymax=ymax,
        xmin=xmin,
        xmax=xmax,
        ax=ax,
        **kwargs,
    )


@_with_quantity_support
def axvspan(
    xmin: float | na.AbstractScalar,
    xmax: float | na.AbstractScalar,
    ymin: float | na.AbstractScalar = 0,
    ymax: float | na.AbstractScalar = 1,
    ax: None | matplotlib.axes.Axes | na.AbstractScalar = None,
    **kwargs,
) -> na.ScalarArray:
    """
    A wrapper around :meth:`matplotlib.axes.Axes.axvspan`.

    Parameters
    ----------
    xmin
        Lower `x`-coordinate of the span in data units.
    xmax
        Upper `x`-coordinate of the span in data units.
    ymin
        Lower  `y`-coordinate of the span in `y` axis units (0-1).
    ymax
        Upper `y`-coordinate of the span in `y` axis units (0-1).
    ax
        The matplotlib axes instance(s) to use.
    """
    return na._named_array_function(
        axvspan,
        xmin=na.as_named_array(xmin),
        xmax=xmax,
        ymin=ymin,
        ymax=ymax,
        ax=ax,
        **kwargs,
    )


@_with_quantity_support
def imshow(
    X: na.AbstractArray,
    *,
    axis_x: str,
    axis_y: str,
    axis_rgb: None | str = None,
    ax: None | matplotlib.axes.Axes | na.AbstractArray = None,
    cmap: None | str | matplotlib.colors.Colormap = None,
    norm: None | str | matplotlib.colors.Normalize = None,
    aspect: None | na.ArrayLike = None,
    alpha: None | na.ArrayLike = None,
    vmin: None | na.ArrayLike = None,
    vmax: None | na.ArrayLike = None,
    extent: None | na.ArrayLike = None,
    **kwargs,
) -> na.AbstractArray:
    """
    A thin wrappper around :func:`matplotlib.pyplot.imshow` for named arrays.

    Parameters
    ----------
    X
        The image data.
    axis_x
        The name of the horizontal axis.
    axis_y
        The name of the vertical axis
    axis_rgb
        The optional name of the color axis.
    ax
        The instances of :class:`matplotlib.axes.Axes` to use.
        If :obj:`None`, calls :func:`matplotlib.pyplot.gca` to get the current axes.
        If an instance of :class:`named_arrays.ScalarArray`, ``ax.shape`` should be a subset of the broadcasted shape of
        ``*args``.
    cmap
        The Colormap instance or registered colormap name used to map scalar
        data to colors.
    norm
        The normalization method used to scale the data into the range 0 to 1
        before mapping colors.
    aspect
        The aspect ratio of the Axes.
    alpha
        The alpha blending value that ranges between 0 (transparent) and 1 (opaque).
    vmin
        The minimum value of the data range.
    vmax
        The maximum value of the data range.
    extent
        The bounding box in data coordinates that the image will fill.
        The logical axis name of the bounding box should be ``f"{axis_x},{axis_y}``
    kwargs
        An additional keyword arguments that are passed to :func:`matplotlib.pyplot.imshow`.

    Notes
    -----
    The colors of :mod:`matplotlib` carry no unit, so `X` is drawn as bare
    values in its own unit, and `vmin` and `vmax` are converted to that unit
    before use.
    `extent` may be an instance of :class:`astropy.units.Quantity`, which is
    converted to the unit of each axis, see :mod:`named_arrays.plt`.

    Examples
    --------

    Plot a random 2d array.

    .. jupyter-execute::

        import numpy as np
        import matplotlib.pyplot as plt
        import named_arrays as na

        # Define the horizontal and vertical axis names of the image
        axis_x = "x"
        axis_y = "y"

        # Define a random dummy array to plot
        a = na.random.uniform(
            low=0,
            high=1,
            shape_random={axis_x: 16, axis_y: 16},
        )

        # Create the plot axes
        fig, ax = plt.subplots()

        # Plot the dummy array
        na.plt.imshow(
            a,
            axis_x=axis_x,
            axis_y=axis_y,
            ax=ax,
            extent=na.ScalarArray(
                ndarray=np.array([0, 1, 0, 1]),
                axes=f"{axis_x},{axis_y}",
            ),
        );

    |

    Plot a grid of 2d dummy arrays

    .. jupyter-execute::

        import numpy as np
        import matplotlib.pyplot as plt
        import named_arrays as na

        # Define the horizontal and vertical axis names of the plot
        axis_x = "x"
        axis_y = "y"

        # Define the row and column axis names of the plot
        axis_rows = "row"
        axis_cols = "col"

        # Define the number of rows and columns of the plot
        num_rows = 2
        num_cols = 3

        # Define a random dummy array to plot
        a = na.random.uniform(
            low=0,
            high=1,
            shape_random={
                axis_rows: num_rows,
                axis_cols: num_cols,
                axis_x: 16,
                axis_y: 16,
            }
        )

        # Define the array of matplotlib axes
        fig, axs = na.plt.subplots(
            axis_rows=axis_rows,
            nrows=num_rows,
            axis_cols=axis_cols,
            ncols=num_cols,
            sharex=True,
            sharey=True,
            constrained_layout=True,
        )

        # Plot the dummy arrays
        na.plt.imshow(
            a,
            axis_x=axis_x,
            axis_y=axis_y,
            ax=axs,
            extent=na.ScalarArray(
                ndarray=np.array([0, 1, 0, 1]),
                axes=f"{axis_x},{axis_y}",
            ),
        );
    """
    return na._named_array_function(
        func=imshow,
        X=X,
        axis_x=axis_x,
        axis_y=axis_y,
        axis_rgb=axis_rgb,
        ax=ax,
        cmap=cmap,
        norm=norm,
        aspect=aspect,
        alpha=alpha,
        vmin=vmin,
        vmax=vmax,
        extent=extent,
        **kwargs,
    )


@_with_quantity_support
def pcolormesh(
    *XY: na.AbstractArray,
    C: na.AbstractArray,
    axis_rgb: None | str = None,
    ax: None | matplotlib.axes.Axes | na.AbstractArray = None,
    components: None | tuple[str, str] = None,
    cmap: None | str | matplotlib.colors.Colormap | na.AbstractArray = None,
    norm: None | str | matplotlib.colors.Normalize = None,
    vmin: None | na.ArrayLike = None,
    vmax: None | na.ArrayLike = None,
    **kwargs,
) -> na.AbstractScalar:
    """
    A thin wrapper around :func:`matplotlib.pyplot.pcolormesh` for named arrays.

    Parameters
    ----------
    XY
        The coordinates of the mesh.
        If `C` is a scalar, `XY` can either be two scalars or one vector .
        If `C` is a function, `XY` is not specified.
        If `XY` is not specified as two scalars, the `components` must be given,
        see below.
    C
        The mesh data.
    axis_rgb
        The optional logical axis along which the RGB color channels are
        distributed.
    ax
        The instances of :class:`matplotlib.axes.Axes` to use.
        If :obj:`None`, calls :func:`matplotlib.pyplot.gca` to get the current axes.
        If an instance of :class:`named_arrays.ScalarArray`, ``ax.shape`` should be a subset of the broadcasted shape of
        ``*args``.
    components
        If `XY` is not specified as two scalars, this parameter should
        be a tuple of two strings, specifying the vector components of `XY`
        to use as the horizontal and vertical components of the mesh.
    cmap
        The colormap used to map scalar data to colors.
    norm
        The normalization method used to scale data into the range [0, 1] before
        mapping to colors.
    vmin
        The minimum value of the data range.
    vmax
        The maximum value of the data range.
    kwargs
        Additional keyword arguments accepted by `matplotlib.pyplot.pcolormesh`

    Notes
    -----
    The coordinates may be instances of :class:`astropy.units.Quantity`,
    which are converted to the unit of each axis, see :mod:`named_arrays.plt`.
    The colors of :mod:`matplotlib` carry no unit, so `C` is drawn as bare
    values in its own unit, and `vmin` and `vmax` are converted to that unit
    before use.

    Examples
    --------

    Plot a random 2D mesh

    .. jupyter-execute::

        import matplotlib.pyplot as plt
        import named_arrays as na

        # Define the size of the grid
        shape = dict(x=16, y=16)

        # Define a simple coordinate grid
        x = na.linspace(-2, 2, axis="x", num=shape["x"])
        y = na.linspace(-1, 1, axis="y", num=shape["y"])

        # Define a random 2D array of values to plot
        a = na.random.uniform(-1, 1, shape_random=shape)

        # Plot the coordinates and values using pcolormesh
        fig, ax = plt.subplots(constrained_layout=True)
        na.plt.pcolormesh(x, y, C=a, ax=ax);

    |

    Plot a grid of random 2D meshes

    .. jupyter-execute::

        import named_arrays as na

        # Define the size of the grid
        shape = dict(row=2, col=3, x=16, y=16)

        # Define a simple coordinate grid
        x = na.linspace(-2, 2, axis="x", num=shape["x"])
        y = na.linspace(-1, 1, axis="y", num=shape["y"])

        # Define a random 2D array of values to plot
        a = na.random.uniform(-1, 1, shape_random=shape)

        # Plot the coordinates and values using pcolormesh
        fig, ax = na.plt.subplots(
            axis_rows="row",
            nrows=shape["row"],
            axis_cols="col",
            ncols=shape["col"],
            sharex=True,
            sharey=True,
            constrained_layout=True,
        )
        na.plt.pcolormesh(x, y, C=a, ax=ax);
    """
    return na._named_array_function(
        pcolormesh,
        *XY,
        C=C,
        axis_rgb=axis_rgb,
        ax=ax,
        components=components,
        cmap=cmap,
        norm=norm,
        vmin=vmin,
        vmax=vmax,
        **kwargs,
    )


@_with_quantity_support
def rgbmesh(
    *WXY: na.AbstractScalar | na.AbstractCartesian2dVectorArray | na.AbstractSpectralPositionalVectorArray,
    C: na.AbstractScalar,
    axis_wavelength: str,
    ax: None | matplotlib.axes.Axes | na.AbstractArray = None,
    norm: None | Callable = None,
    vmin: None | na.ArrayLike = None,
    vmax: None | na.ArrayLike = None,
    wavelength_norm: None | Callable = None,
    wavelength_min: None | float | u.Quantity | na.AbstractScalar = None,
    wavelength_max: None | float | u.Quantity | na.AbstractScalar = None,
    **kwargs,
) -> na.FunctionArray[na.Cartesian2dVectorArray, na.AbstractScalar]:
    """
    A convenience function that calls :func:`pcolormesh` with the outputs
    from :func:`named_arrays.colorsynth.rgb` and returns a colorbar.

    This allows us to plot 3D cubes, with the third dimension being represented
    by color, using a :func:`pcolormesh`-like interface.

    Parameters
    ----------
    WXY
        The coordinates of the mesh to plot.
        Allowed combinations are: an instance of :class:`named_arrays.AbstractSpectralPositionalVectorArray`,
        an instance of :class:`named_arrays.AbstractScalar` and an instance of
        :class:`named_arrays.AbstractCartesian2dVectorArray` or
        three instances of :class:`named_arrays.AbstractScalar`.
    C
        The mesh data.
    axis_wavelength
        The logical axis representing changing wavelength coordinate.
    ax
        The instances of :class:`matplotlib.axes.Axes` to use.
        If :obj:`None`, calls :func:`matplotlib.pyplot.gca` to get the current axes.
        If an instance of :class:`named_arrays.ScalarArray`, ``ax.shape`` should be a subset of the broadcasted shape of
        ``*args``.
    norm
        An optional function that transforms the spectral power distribution
        values before mapping to RGB.
        Equivalent to the `spd_norm` argument of :func:`named_arrays.colorsynth.rgb`.
    vmin
        The value of the spectral power distribution representing minimum
        intensity.
        Equivalent to the `spd_min` argument of :func:`named_arrays.colorsynth.rgb`.
    vmax
        The value of the spectral power distribution representing maximum
        intensity.
        Equivalent to the `spd_max` argument of :func:`named_arrays.colorsynth.rgb`.
    wavelength_norm
        An optional function to transform the wavelength values before they
        are mapped into the human visible color range.
    wavelength_min
        The wavelength value that is mapped to the minimum wavelength of the
        human visible color range, 380 nm.
    wavelength_max
        The wavelength value that is mapped to the maximum wavelength of the
        human visible color range, 700 nm
    kwargs
        Additional keyword arguments passed to :func:`matplotlib.pyplot.pcolormesh`.

    Examples
    --------

    Plot  a random, 3D cube.

    .. jupyter-execute::

        import matplotlib.pyplot as plt
        import astropy.units as u
        import named_arrays as na

        # Define a random 3d cube
        a = na.random.uniform(
            low=0 * u.photon,
            high=1000 * u.photon,
            shape_random=dict(x=16, y=16, wavelength=11),
        )

        # Define wavelength coordinates
        wavelength = na.linspace(
            start=100 * u.AA,
            stop=200 * u.AA,
            axis="wavelength",
            num=a.shape["wavelength"],
        )

        # Define spatial coordinates
        x = na.linspace(-1, 1, axis="x", num=a.shape["x"]) * u.mm
        y = na.linspace(-1, 1, axis="y", num=a.shape["y"]) * u.mm

        # Plot the colorbar
        fig, axs = plt.subplots(
            ncols=2,
            gridspec_kw=dict(width_ratios=[.9,.1]),
            constrained_layout=True,
        )
        colorbar = na.plt.rgbmesh(
            wavelength, x, y,
            C=a,
            axis_wavelength="wavelength",
            ax=axs[0],
        );
        na.plt.pcolormesh(
            C=colorbar,
            axis_rgb="wavelength",
            ax=axs[1],
        )
        axs[1].yaxis.tick_right()
        axs[1].yaxis.set_label_position("right")
    """

    if len(WXY) == 0:
        if isinstance(C, na.AbstractFunctionArray):
            WXY = (C.inputs,)
            C = C.outputs
        else:   # pragma: nocover
            raise TypeError(
                "if no positional arguments, `C` must be an instance of "
                f"`na.AbstractFunctionArray`. got {type(C)}."
            )

    if len(WXY) == 1:
        WXY, = WXY
        if isinstance(WXY, na.AbstractSpectralVectorArray):
            w = WXY.wavelength
            if isinstance(WXY, na.AbstractPositionalVectorArray):
                x = WXY.position.x
                y = WXY.position.y
            else:  # pragma: nocover
                raise TypeError(
                    "if one positional argument, it must be an instance of "
                    f"`na.AbstractPositionalVectorArray`, got {type(WXY)}."
                )
        else:   # pragma: nocover
            raise TypeError(
                "if one positional argument, it must be an instance of "
                f"`na.AbstractSpectralVectorArray`, got {type(WXY)}."
            )
    elif len(WXY) == 2:
        w, XY = WXY
        if isinstance(XY, na.AbstractCartesian2dVectorArray):
            x = XY.x
            y = XY.y
        else:   # pragma: nocover
            raise TypeError(
                "if two positional arguments, "
                "the second argument must be an instance of"
                f"`na.AbstractCartesian2dVectorArray`, got {type(XY)}`."
            )

    elif len(WXY) == 3:
        w, x, y = WXY
    else:  # pragma: nocover
        raise ValueError(
            f"incorrect number of arguments, expected 0 to 3, got {len(WXY)}."
        )

    rgb, colorbar = na.colorsynth.rgb_and_colorbar(
        spd=C,
        wavelength=w,
        axis=axis_wavelength,
        spd_min=vmin,
        spd_max=vmax,
        spd_norm=norm,
        wavelength_min=wavelength_min,
        wavelength_max=wavelength_max,
        wavelength_norm=wavelength_norm,
    )

    pcolormesh(
        x, y,
        C=rgb,
        axis_rgb=axis_wavelength,
        ax=ax,
        **kwargs,
    )

    return colorbar


@_with_quantity_support
def pcolormovie(
    *TXY: na.AbstractArray,
    C: na.AbstractArray,
    axis_time: str,
    axis_rgb: None | str = None,
    ax: None | matplotlib.axes.Axes | na.AbstractArray = None,
    components: None | tuple[str, str] = None,
    cmap: None | str | matplotlib.colors.Colormap | na.AbstractArray = None,
    norm: None | str | matplotlib.colors.Normalize = None,
    vmin: None | na.ArrayLike = None,
    vmax: None | na.ArrayLike = None,
    kwargs_pcolormesh: None | dict[str, Any] = None,
    kwargs_animation: None | dict[str, Any] = None,
) -> matplotlib.animation.FuncAnimation:
    """
    Animate a sequence of images using :class:`matplotlib.animation.FuncAnimation`
    and repeated calls to :func:`pcolormesh`.

    When the animation is first drawn, as by
    :meth:`~matplotlib.animation.Animation.to_jshtml` or
    :meth:`~matplotlib.animation.Animation.save`,
    the first frame is drawn,
    the layout engine of the figure, if it has one,
    such as constrained layout,
    lays the figure out until the axes stop moving,
    and the engine is then turned off,
    so that the axes stay in the same place in every frame.
    So draw anything else on the figure, such as a colorbar,
    before the animation is drawn.

    Parameters
    ----------
    TXY
        The coordinates of the mesh, including the temporal coordinate.
        If `C` is a scalar, `TXY` can either be three scalars or one scalar and
        one vector.
        If `C` is a function, `TXY` is not specified.
        If `XY` is not specified as two scalars, the `components` must be given,
        see below.
    C
        The mesh data.
    axis_time
        The logical axis corresponding to the different frames in the animation.
    axis_rgb
        The optional logical axis along which the RGB color channels are
        distributed.
    ax
        The instances of :class:`matplotlib.axes.Axes` to use.
        If :obj:`None`, calls :func:`matplotlib.pyplot.gca` to get the current axes.
        If an instance of :class:`named_arrays.ScalarArray`, ``ax.shape`` should be a subset of the broadcasted shape of
        ``*args``.
    components
        If `XY` is not specified as two scalars, this parameter should
        be a tuple of two strings, specifying the vector components of `XY`
        to use as the horizontal and vertical components of the mesh.
    cmap
        The colormap used to map scalar data to colors.
    norm
        The normalization method used to scale data into the range [0, 1] before
        mapping to colors.
    vmin
        The minimum value of the data range.
    vmax
        The maximum value of the data range.
    kwargs_pcolormesh
        Additional keyword arguments accepted by :func:`pcolormesh`.
    kwargs_animation
        Additional keyword arguments accepted by
        :class:`matplotlib.animation.FuncAnimation`.
        An ``init_func`` among them is called after the first frame is drawn
        and the layout of the figure is fixed.

    Examples
    --------

    Plot a random 2D mesh

    .. jupyter-execute::

        import matplotlib.pyplot as plt
        import IPython.display
        import astropy.units as u
        import named_arrays as na

        # Define the size of the grid
        shape = dict(
            t=3,
            x=16,
            y=16,
        )

        # Define a simple coordinate grid
        t = na.linspace(-1, 1, axis="t", num=shape["t"]) * u.s
        x = na.linspace(-2, 2, axis="x", num=shape["x"]) * u.mm
        y = na.linspace(-1, 1, axis="y", num=shape["y"]) * u.mm

        # Define a random 2D array of values to plot
        a = na.random.uniform(-1, 1, shape_random=shape)

        # Plot the coordinates and values using pcolormesh
        fig, ax = plt.subplots(constrained_layout=True)
        ani = na.plt.pcolormovie(t, x, y, C=a, axis_time="t", ax=ax);
        plt.close(fig)
        IPython.display.HTML(ani.to_jshtml())

    |

    Plot a grid of random 2D meshes

    .. jupyter-execute::

        import IPython.display
        import astropy.units as u
        import named_arrays as na

        # Define the size of the grid
        shape = dict(
            t=3,
            row=2,
            col=3,
            x=16,
            y=16,
        )

        # Define a simple coordinate grid
        t = na.linspace(-1, 1, axis="t", num=shape["t"]) * u.s
        x = na.linspace(-2, 2, axis="x", num=shape["x"]) * u.mm
        y = na.linspace(-1, 1, axis="y", num=shape["y"]) * u.mm

        # Define a random 2D array of values to plot
        a = na.random.uniform(-1, 1, shape_random=shape)

        # Plot the coordinates and values using pcolormesh
        fig, ax = na.plt.subplots(
            axis_rows="row",
            axis_cols="col",
            nrows=shape["row"],
            ncols=shape["col"],
            sharex=True,
            sharey=True,
            constrained_layout=True,
        )
        ani = na.plt.pcolormovie(t, x, y, C=a, axis_time="t", ax=ax);
        plt.close(fig)
        IPython.display.HTML(ani.to_jshtml())
    """
    return na._named_array_function(
        pcolormovie,
        *TXY,
        C=C,
        axis_time=axis_time,
        axis_rgb=axis_rgb,
        ax=ax,
        cmap=cmap,
        norm=norm,
        vmin=vmin,
        vmax=vmax,
        components=components,
        kwargs_pcolormesh=kwargs_pcolormesh,
        kwargs_animation=kwargs_animation,
    )


@_with_quantity_support
def rgbmovie(
    *TWXY: na.AbstractArray,
    C: na.AbstractArray,
    axis_time: str,
    axis_wavelength: str,
    ax: None | matplotlib.axes.Axes | na.AbstractArray = None,
    norm: None | Callable= None,
    vmin: None | na.ArrayLike = None,
    vmax: None | na.ArrayLike = None,
    wavelength_norm: None | Callable = None,
    wavelength_min: None | float | u.Quantity | na.AbstractScalar = None,
    wavelength_max: None | float | u.Quantity | na.AbstractScalar = None,
    kwargs_pcolormesh: None | dict[str, Any] = None,
    **kwargs_animation,
) -> tuple[
    matplotlib.animation.FuncAnimation,
    na.FunctionArray[na.Cartesian2dVectorArray, na.AbstractScalar]
]:
    """
    A convenience function that calls :func:`pcolormovie` with the outputs
    from :func:`named_arrays.colorsynth.rgb` and returns an animation
    instance and a colorbar.

    This allows us to plot 4D cubes, with the third dimension being represented
    by color, using a :func:`pcolormovie`-like interface.

    The layout of the figure is fixed when the animation is first drawn,
    as :func:`pcolormovie` fixes it,
    so draw anything else on the figure, such as the colorbar,
    before the animation is drawn.

    Parameters
    ----------
    TWXY
        The coordinates of the mesh to plot.
        Allowed combinations are:
        an instance of :class:`named_arrays.AbstractSpectralPositionalVectorArray`,
        an instance of :class:`named_arrays.AbstractScalar` and an instance of
        :class:`named_arrays.AbstractSpectralPositionalVectorArray`,
        two instances of :class:`named_arrays.AbstractScalar` and an instance of
        :class:`named_arrays.AbstractCartesian2dVectorArray`,
        or four instances of :class:`named_arrays.AbstractScalar`.
    C
        The mesh data.
    axis_time
        The logical axis corresponding to the different frames in the animation.
    axis_wavelength
        The logical axis representing changing wavelength coordinate.
    ax
        The instances of :class:`matplotlib.axes.Axes` to use.
        If :obj:`None`, calls :func:`matplotlib.pyplot.gca` to get the current axes.
        If an instance of :class:`named_arrays.ScalarArray`, ``ax.shape`` should be a subset of the broadcasted shape of
        ``*args``.
    norm
        An optional function that transforms the spectral power distribution
        values before mapping to RGB.
        Equivalent to the `spd_norm` argument of :func:`named_arrays.colorsynth.rgb`.
    vmin
        The value of the spectral power distribution representing minimum
        intensity.
        Equivalent to the `spd_min` argument of :func:`named_arrays.colorsynth.rgb`.
    vmax
        The value of the spectral power distribution representing maximum
        intensity.
        Equivalent to the `spd_max` argument of :func:`named_arrays.colorsynth.rgb`.
    wavelength_norm
        An optional function to transform the wavelength values before they
        are mapped into the human visible color range.
    wavelength_min
        The wavelength value that is mapped to the minimum wavelength of the
        human visible color range, 380 nm.
    wavelength_max
        The wavelength value that is mapped to the maximum wavelength of the
        human visible color range, 700 nm
    kwargs_pcolormesh
        Additional keyword arguments accepted by :func:`pcolormesh`.
    kwargs_animation
        Additional keyword arguments accepted by
        :class:`matplotlib.animation.FuncAnimation`.

    Examples
    --------

    Plot a random, 4D cube.

    .. jupyter-execute::

        import matplotlib.pyplot as plt
        import IPython.display
        import astropy.units as u
        import named_arrays as na

        # Define the size of the grid
        shape = dict(
            t=3,
            w=11,
            x=16,
            y=16,
        )

        # Define a simple coordinate grid
        t = na.linspace(0, 2, axis="t", num=shape["t"]) * u.s
        w = na.linspace(-1, 1, axis="w", num=shape["w"]) * u.mm
        x = na.linspace(-2, 2, axis="x", num=shape["x"]) * u.mm
        y = na.linspace(-1, 1, axis="y", num=shape["y"]) * u.mm

        # Define a random array of values to plot
        a = na.random.uniform(-1, 1, shape_random=shape)

        # Plot the coordinates and values using rgbmovie()
        fig, ax = plt.subplots(
            ncols=2,
            gridspec_kw=dict(width_ratios=[.9, .1]),
            constrained_layout=True,
        )
        ani, colorbar = na.plt.rgbmovie(
            t, w, x, y,
            C=a,
            axis_time="t",
            axis_wavelength="w",
            ax=ax[0],
        );
        na.plt.pcolormesh(
            C=colorbar,
            axis_rgb="w",
            ax=ax[1],
        )
        ax[1].yaxis.tick_right()
        ax[1].yaxis.set_label_position("right")
        ani = ani.to_jshtml()
        plt.close(fig)
        IPython.display.HTML(ani)

    """

    if len(TWXY) == 0:
        if isinstance(C, na.AbstractFunctionArray):
            TWXY = (C.inputs,)
            C = C.outputs
        else:   # pragma: nocover
            raise TypeError(
                "if no positional arguments, `C` must be an instance of "
                f"`na.AbstractFunctionArray`. got {type(C)}."
            )

    if len(TWXY) == 1:
        TWXY, = TWXY
        if isinstance(TWXY, na.AbstractTemporalSpectralPositionalVectorArray):
            t = TWXY.time
            w = TWXY.wavelength
            x = TWXY.position.x
            y = TWXY.position.y
        else:   # pragma: nocover
            raise TypeError(
                "if one positional argument, it must be an instance of "
                f"`na.AbstractTemporalSpectralPositionalVectorArray`, "
                f"got {type(TWXY)}."
            )
    elif len(TWXY) == 2:
        t, WXY = TWXY
        if isinstance(WXY, na.AbstractSpectralPositionalVectorArray):
            w = WXY.wavelength
            x = WXY.position.x
            y = WXY.position.y
        else:  # pragma: nocover
            raise TypeError(
                "if two positional arguments, "
                "the second argument must be an instance of "
                "`na.AbstarctSpectralPositionalVectorArray`, "
                f"got {type(WXY)}.`"
            )
    elif len(TWXY) == 3:
        t, w, XY = TWXY
        if isinstance(XY, na.AbstractCartesian2dVectorArray):
            x = XY.x
            y = XY.y
        else:   # pragma: nocover
            raise TypeError(
                "if three positional arguments, "
                "the third argument must be an instance of"
                f"`na.AbstractCartesian2dVectorArray`, got {type(XY)}`."
            )

    elif len(TWXY) == 4:
        t, w, x, y = TWXY
    else:  # pragma: nocover
        raise ValueError(
            f"incorrect number of arguments, expected 0, 1, 3, or 4,"
            f" got {len(TWXY)}."
        )

    rgb, colorbar = na.colorsynth.rgb_and_colorbar(
        spd=C,
        wavelength=w,
        axis=axis_wavelength,
        spd_min=vmin,
        spd_max=vmax,
        spd_norm=norm,
        wavelength_min=wavelength_min,
        wavelength_max=wavelength_max,
        wavelength_norm=wavelength_norm,
    )

    animation = pcolormovie(
        t, x, y,
        C=rgb,
        axis_time=axis_time,
        axis_rgb=axis_wavelength,
        ax=ax,
        kwargs_pcolormesh=kwargs_pcolormesh,
        kwargs_animation=kwargs_animation,
    )

    return animation, colorbar


@_with_quantity_support
def text(
    x: float | u.Quantity | na.AbstractScalar,
    y: float | u.Quantity | na.AbstractScalar,
    s: str | na.AbstractScalar,
    ax: None | matplotlib.axes.Axes | na.AbstractScalar = None,
    **kwargs,
) -> na.AbstractScalar:
    """
    A thin wrapper around :meth:`matplotlib.axes.Axes.text` for named arrays.

    Parameters
    ----------
    x
        The horizontal position of the text in data coordinates.
    y
        The vertical position of the text in data coordinates.
    s
        The text to plot.
    ax
        The matplotlib axes instance on which to plot the text.
    kwargs
        Additional keyword arguments to pass to :meth:`matplotlib.axes.Axes.text`.

    Examples
    --------

    Plot an array of text values at different locations.

    .. jupyter-execute::

        import numpy as np
        import matplotlib.pyplot as plt
        import astropy.units as u
        import named_arrays as na

        # Create an array of azimuths where the next will be placed
        azimuth = na.linspace(0, 360, axis="azimuth", num=4, endpoint=False) * u.deg

        # Compute the x and y coordinates for the given azimuth
        x = np.cos(azimuth)
        y = np.sin(azimuth)

        # Create an array of strings to plot at the chosen positions
        s = na.ScalarArray(
            ndarray=np.array(["East", "North", "West", "South"]),
            axes="azimuth"
        )

        # Plot the array of strings
        fig, ax = plt.subplots()
        na.plt.text(
            x=x,
            y=y,
            s=s,
            ax=ax,
        );
        ax.set_xlim(-2, 2);
        ax.set_ylim(-2, 2);
    """
    return na._named_array_function(
        text,
        x=na.as_named_array(x),
        y=na.as_named_array(y),
        s=s,
        ax=ax,
        **kwargs,
    )


VectorT = TypeVar("VectorT", bound="na.AbstractVectorArray")


@_with_quantity_support
def annotate(
    text: str | na.AbstractScalarArray,
    xy: VectorT,
    xytext: None | VectorT = None,
    components: None | tuple[str, str] = None,
    ax: None | matplotlib.axes.Axes | na.AbstractArray = None,
    xycoords: str | matplotlib.transforms.Transform | na.AbstractScalarArray | VectorT = "data",
    textcoords: None | str | matplotlib.transforms.Transform | na.AbstractScalarArray | VectorT = None,
    arrowprops: None | dict = None,
    annotation_clip: None | bool | na.AbstractScalarArray = None,
    **kwargs,
) -> na.ScalarArray[npt.NDArray[matplotlib.text.Annotation]]:
    """
    A thin wrapper around :meth:`matplotlib.axes.Axes.annotate` for named arrays.

    Parameters
    ----------
    text
        The text of the annotation
    xy
        The point to annotate in the coordinate system of `xycoords`.
    xytext
        The point to place the text in the coordinate system of `textcoords`.
    components
        If `xy` has more than two components,
        use this argument to specify which components correspond to
        horizontal and vertical positions.
    ax
        The matplotlib axes instance on which to plot the annotation.
    xycoords
        The coordinate system that `xy` is given in.
    textcoords
        The coordinate system that `xytext` is given in.
    arrowprops
        The properties used to draw the arrow.
        If :obj:`None`, no arrow is drawn.
    annotation_clip
        Whether to draw the annotation when the point is outside
        the axes limits.
    kwargs
        Additional arguments passed to :class:`matplotlib.text.Text`

    Examples
    --------

    Plot a single annotation

    .. jupyter-execute::

        import matplotlib.pyplot as plt
        import named_arrays as na

        fig, ax = plt.subplots()
        ann = na.plt.annotate(
            text="text",
            xy=na.Cartesian2dVectorArray(x=.5, y=.5),
            xytext=na.Cartesian2dVectorArray(x=.75, y=.75),
            arrowprops=dict(arrowstyle="->"),
        )

    |

    Plot annotations in a vectorized fashion

    .. jupyter-execute::

        fig, ax = plt.subplots()
        ann = na.plt.annotate(
            text="text",
            xy=na.Cartesian2dVectorArray(
                x=na.linspace(.25, .75, axis="x", num=3),
                y=.5,
            ),
            xytext=na.Cartesian2dVectorArray(x=.75, y=.75),
            arrowprops=dict(arrowstyle="->"),
        )
    """
    return na._named_array_function(
        annotate,
        text=text,
        xy=xy,
        xytext=xytext,
        components=components,
        ax=ax,
        xycoords=xycoords,
        textcoords=textcoords,
        arrowprops=arrowprops,
        annotation_clip=annotation_clip,
        **kwargs,
    )


def set_xlabel(
    xlabel: str | na.AbstractScalar,
    ax: None | matplotlib.axes.Axes | na.AbstractScalar = None,
    **kwargs,
) -> na.AbstractScalar:
    """
    A thin wrapper around :meth:`matplotlib.axes.Axes.set_xlabel` for named arrays.

    Parameters
    ----------
    xlabel
        The horizontal axis label for each axis.
    ax
        The matplotlib axes instance on which to apply the label.
    """
    return na._named_array_function(
        set_xlabel,
        xlabel=na.as_named_array(xlabel),
        ax=ax,
        **kwargs,
    )


def get_xlabel(
    ax: None | matplotlib.axes.Axes | na.AbstractScalar = None,
) -> str | na.AbstractScalar:
    """
    A thin wrapper around :meth:`matplotlib.axes.Axes.get_xlabel` for named arrays.

    Parameters
    ----------
    ax
        The matplotlib axes instance(s) to get the horizontal axis label from.
    """
    return na._named_array_function(
        get_xlabel,
        ax=na.as_named_array(ax),
    )



def set_ylabel(
    ylabel: str | na.AbstractScalar,
    ax: None | matplotlib.axes.Axes | na.AbstractScalar = None,
    **kwargs,
) -> na.AbstractScalar:
    """
    A thin wrapper around :meth:`matplotlib.axes.Axes.set_ylabel` for named arrays.

    Parameters
    ----------
    ylabel
        The vertical axis label for each axis.
    ax
        The matplotlib axes instance on which to apply the label.
    """
    return na._named_array_function(
        set_ylabel,
        ylabel=na.as_named_array(ylabel),
        ax=ax,
        **kwargs,
    )


def get_ylabel(
    ax: None | matplotlib.axes.Axes | na.AbstractScalar = None,
) -> str | na.AbstractScalar:
    """
    A thin wrapper around :meth:`matplotlib.axes.Axes.get_ylabel` for named arrays.

    Parameters
    ----------
    ax
        The matplotlib axes instance(s) to get the vertical axis label from.
    """
    return na._named_array_function(
        get_ylabel,
        ax=na.as_named_array(ax),
    )


@_with_quantity_support
def set_xlim(
    left: None | float | na.AbstractScalar = None,
    right: None | float | na.AbstractScalar = None,
    ax: None | matplotlib.axes.Axes | na.AbstractScalar = None,
    **kwargs,
) -> tuple[na.AbstractScalar, na.AbstractScalar]:
    """
    A thin wrapper around :meth:`matplotlib.axes.Axes.set_xlim` for named arrays.

    Parameters
    ----------
    left
        The left limit of the plot in data coordinates.
        If :obj:`None`, this limit is unchanged.
    right
        The right limit of the plot in data coordinates.
        If :obj:`None`, this limit is unchanged.
    ax
        The matplotlib axes instance on which to apply the label.
    """
    return na._named_array_function(
        set_xlim,
        left=na.as_named_array(left),
        right=right,
        ax=ax,
        **kwargs,
    )


def get_xlim(
    ax: None | matplotlib.axes.Axes | na.AbstractScalar = None,
) -> tuple[na.AbstractScalar, na.AbstractScalar]:
    """
    A thin wrapper around :meth:`matplotlib.axes.Axes.get_xlim` for named arrays.

    Parameters
    ----------
    ax
        The matplotlib axes instance(s) to get the horizontal axis label from.
    """
    return na._named_array_function(
        get_xlim,
        ax=na.as_named_array(ax),
    )


@_with_quantity_support
def set_ylim(
    bottom: None | float | na.AbstractScalar = None,
    top: None | float | na.AbstractScalar = None,
    ax: None | matplotlib.axes.Axes | na.AbstractScalar = None,
    **kwargs,
) -> tuple[na.AbstractScalar, na.AbstractScalar]:
    """
    A thin wrapper around :meth:`matplotlib.axes.Axes.set_ylim` for named arrays.

    Parameters
    ----------
    bottom
        The bottom of the plot in data coordinates.
        If :obj:`None`, this limit is unchanged.
    top
        The top of the plot in data coordinates.
        If :obj:`None`, this limit is unchanged.
    ax
        The matplotlib axes instance on which to apply the label.
    """
    return na._named_array_function(
        set_ylim,
        bottom=na.as_named_array(bottom),
        top=top,
        ax=ax,
        **kwargs,
    )


def get_ylim(
    ax: None | matplotlib.axes.Axes | na.AbstractScalar = None,
) -> tuple[na.AbstractScalar, na.AbstractScalar]:
    """
    A thin wrapper around :meth:`matplotlib.axes.Axes.get_ylim` for named arrays.

    Parameters
    ----------
    ax
        The matplotlib axes instance(s) to get the vertical axis label from.
    """
    return na._named_array_function(
        get_ylim,
        ax=na.as_named_array(ax),
    )


def set_title(
    label: str | na.AbstractScalar,
    ax: None | matplotlib.axes.Axes | na.AbstractScalar = None,
    **kwargs,
) -> na.AbstractScalar:
    """
    A thin wrapper around :meth:`matplotlib.axes.Axes.set_title` for named arrays.

    Parameters
    ----------
    label
        The title for each axis.
    ax
        The matplotlib axes instance on which to apply the label.
    """
    return na._named_array_function(
        set_title,
        label=na.as_named_array(label),
        ax=ax,
        **kwargs,
    )


def get_title(
    ax: None | matplotlib.axes.Axes | na.AbstractScalar = None,
) -> str | na.AbstractScalar:
    """
    A thin wrapper around :meth:`matplotlib.axes.Axes.get_title` for named arrays.

    Parameters
    ----------
    ax
        The matplotlib axes instance(s) to get the title label from.
    """
    return na._named_array_function(
        get_title,
        ax=na.as_named_array(ax),
    )


def set_xscale(
    value: str | na.AbstractScalar,
    ax: None | matplotlib.axes.Axes | na.AbstractScalar = None,
    **kwargs,
) -> na.AbstractScalar:
    """
    A thin wrapper around :meth:`matplotlib.axes.Axes.set_xscale` for named arrays.

    Parameters
    ----------
    value
        The scale type to apply to the horizontal scale of each axis.
    ax
        The matplotlib axes instance on which to apply the label.
    """
    return na._named_array_function(
        set_xscale,
        value=na.as_named_array(value),
        ax=ax,
        **kwargs,
    )


def get_xscale(
    ax: None | matplotlib.axes.Axes | na.AbstractScalar = None,
) -> str | na.AbstractScalar:
    """
    A thin wrapper around :meth:`matplotlib.axes.Axes.get_xscale` for named arrays.

    Parameters
    ----------
    ax
        The matplotlib axes instance(s) to get the horizontal axis scale from.
    """
    return na._named_array_function(
        get_xscale,
        ax=na.as_named_array(ax),
    )


def set_yscale(
    value: str | na.AbstractScalar,
    ax: None | matplotlib.axes.Axes | na.AbstractScalar = None,
    **kwargs,
) -> na.AbstractScalar:
    """
    A thin wrapper around :meth:`matplotlib.axes.Axes.set_yscale` for named arrays.

    Parameters
    ----------
    value
        The scale type to apply to the vertical scale of each axis.
    ax
        The matplotlib axes instance on which to apply the label.
    """
    return na._named_array_function(
        set_yscale,
        value=na.as_named_array(value),
        ax=ax,
        **kwargs,
    )


def get_yscale(
    ax: None | matplotlib.axes.Axes | na.AbstractScalar = None,
) -> str | na.AbstractScalar:
    """
    A thin wrapper around :meth:`matplotlib.axes.Axes.get_yscale` for named arrays.

    Parameters
    ----------
    ax
        The matplotlib axes instance(s) to get the vertical axis scale from.
    """
    return na._named_array_function(
        get_yscale,
        ax=na.as_named_array(ax),
    )


def set_aspect(
    aspect: float | str | na.AbstractScalar,
    ax: None | matplotlib.axes.Axes | na.AbstractScalar = None,
    **kwargs,
) -> na.AbstractScalar:
    """
    A thin wrapper around :meth:`matplotlib.axes.Axes.set_aspect` for named arrays.

    Parameters
    ----------
    aspect
        The aspect ratio to apply to each axis
    ax
        The matplotlib axes instance on which to apply the label.
    """
    return na._named_array_function(
        set_aspect,
        aspect=na.as_named_array(aspect),
        ax=ax,
        **kwargs,
    )


def get_aspect(
    ax: None | matplotlib.axes.Axes | na.AbstractScalar = None,
) -> str | na.AbstractScalar:
    """
    A thin wrapper around :meth:`matplotlib.axes.Axes.get_aspect` for named arrays.

    Parameters
    ----------
    ax
        The matplotlib axes instance(s) to get the aspect ratio from.
    """
    return na._named_array_function(
        get_aspect,
        ax=na.as_named_array(ax),
    )


def transAxes(
    ax: None | matplotlib.axes.Axes | na.AbstractScalar = None,
) -> matplotlib.transforms.Transform | na.AbstractScalar:
    """
    A thin wrapper around :attr:`matplotlib.axes.Axes.transAxes` for named arrays.

    Parameters
    ----------
    ax
        The matplotlib axes instance(s) to get the axes transformation from.
    """
    return na._named_array_function(
        transAxes,
        ax=na.as_named_array(ax),
    )


def transData(
    ax: None | matplotlib.axes.Axes | na.AbstractScalar = None,
) -> matplotlib.transforms.Transform | na.AbstractScalar:
    """
    A thin wrapper around :attr:`matplotlib.axes.Axes.transData` for named arrays.

    Parameters
    ----------
    ax
        The matplotlib axes instance(s) to get the axes transformation from.
    """
    return na._named_array_function(
        transData,
        ax=na.as_named_array(ax),
    )


def twinx(
    ax: None | matplotlib.axes.Axes | na.AbstractScalar = None,
) -> na.AbstractScalar:
    """
    A thin wrapper around :meth:`matplotlib.axes.Axes.twinx` for named arrays.

    Parameters
    ----------
    ax
        The matplotlib axes instance(s) to make the twin axes from.
    """
    return na._named_array_function(
        twinx,
        ax=na.as_named_array(ax),
    )


def twiny(
    ax: None | matplotlib.axes.Axes | na.AbstractScalar = None,
) -> na.AbstractScalar:
    """
    A thin wrapper around :meth:`matplotlib.axes.Axes.twiny` for named arrays.

    Parameters
    ----------
    ax
        The matplotlib axes instance(s) to make the twin axes from.
    """
    return na._named_array_function(
        twiny,
        ax=na.as_named_array(ax),
    )


def invert_xaxis(
    ax: None | matplotlib.axes.Axes | na.AbstractScalar = None,
) -> na.AbstractScalar:
    """
    A thin wrapper around :meth:`matplotlib.axes.Axes.invert_xaxis` for named arrays.

    Parameters
    ----------
    ax
        The matplotlib axes instance(s) to invert the horizontal axis of.
    """
    return na._named_array_function(
        invert_xaxis,
        ax=na.as_named_array(ax),
    )


def invert_yaxis(
    ax: None | matplotlib.axes.Axes | na.AbstractScalar = None,
) -> na.AbstractScalar:
    """
    A thin wrapper around :meth:`matplotlib.axes.Axes.invert_yaxis` for named arrays.

    Parameters
    ----------
    ax
        The matplotlib axes instance(s) to invert the vertical axis of.
    """
    return na._named_array_function(
        invert_xaxis,
        ax=na.as_named_array(ax),
    )


_gap_brace = 0.5
"""The gap between the tip of a curly bracket and its label, in font sizes."""


@_with_quantity_support
def brace_vertical(
    x: float | u.Quantity | na.AbstractScalar,
    width: float | u.Quantity | na.AbstractScalar,
    ymin: float | u.Quantity | na.AbstractScalar,
    ymax: float | u.Quantity | na.AbstractScalar,
    ax: None | matplotlib.axes | na.AbstractScalar = None,
    label: None | str | na.AbstractScalar = None,
    beta: None | float | na.AbstractScalar = None,
    kind: Literal["left", "right"] = "left",
    kwargs_plot: None | dict[str, Any] = None,
    kwargs_text: None | dict[str, Any] = None,
    **kwargs,
) -> na.AbstractScalar:
    """
    Plot a vertical curly bracket at the given coordinates.

    Parameters
    ----------
    x
        The horizontal position of the vertical curly bracket.
    width
        The width of the curly bracket in data coordinates.
    ymin
        The minimum span of the vertical curly bracket.
    ymax
        The maximum span of the vertical curly bracket.
    ax
        A matplotlib axes instance on which to plot the curly bracket.
    label
        The optional text label for the curly bracket.
        It is placed half the font size away from the tip of the bracket.
        If :obj:`None`, no label is drawn.
    beta
        Parameter which controls the "curlyness" of the bracket.
        If :obj:`None`, ``beta = 2 / width``.
    kind
        The kind of the brace, left or right.
    kwargs_plot
        Additional keyword arguments that are passed to :func:`plot`.
    kwargs_text
        Additional keyword arguments that are passed to :func:`annotate`.
    kwargs
        Additional keyword arguments that are passed to both
        :func:`plot` and :func:`annotate`.

    Examples
    --------

    Plot an array of braces with different lengths

    .. jupyter-execute::

        import matplotlib.pyplot as plt
        import named_arrays as na

        # Define the number of braces to plot
        num = 5

        # Define the x coordinate of the braces
        x = na.linspace(0.2, 0.9, axis="y", num=num)

        # Define the y ranges of the braces
        ymin = -na.linspace(.3, .8, axis="y", num=num)
        ymax = +na.linspace(.3, .8, axis="y", num=num)

        # Define the label as the length of the brace
        label = ymax - ymin

        # Plot the braces
        fig, ax = plt.subplots()
        na.plt.brace_vertical(
            x=x,
            width=0.05,
            ymin=ymin,
            ymax=ymax,
            ax=ax,
            kind="left",
            label=label,
        );
        ax.set_xlim(0, 1);
        ax.set_ylim(-1, 1);
    """
    if kwargs_plot is None:
        kwargs_plot = dict()
    kwargs_plot = kwargs | kwargs_plot

    if kwargs_text is None:
        kwargs_text = dict()
    kwargs_text = kwargs | kwargs_text

    if beta is None:
        beta = 1 / (width / 2)

    axis = "_brace"

    y = na.linspace(ymin, ymax, axis=axis, num=1001)

    ycen = (ymin + ymax) / 2
    z = np.abs(y - ycen)

    f_outer = 1 / (1 + np.exp(-beta * (z - z.min(axis))))
    f_inner = 1 / (1 + np.exp(-beta * (z - z.max(axis))))

    f = f_outer + f_inner

    f = f - 1.5

    if kind == "left":
        sign = -1
        ha = "right"
    elif kind == "right":
        f = -f
        sign = +1
        ha = "left"
    else:   # pragma: nocover
        raise ValueError(
            f"Invalide kind of brace '{kind}', the only supported options are "
            f"'left' and 'right'."
        )

    f = x + width * f

    result = plot(
        f,
        y,
        ax=ax,
        axis=axis,
        **kwargs_plot,
    )

    if label is not None:
        # The gap is an offset rather than spaces around the label,
        # since TeX discards spaces at the ends of a label.
        annotate(
            text=na.as_named_array(label).astype(str).astype(object),
            xy=na.Cartesian2dVectorArray(x + sign * width, ycen),
            xytext=na.Cartesian2dVectorArray(sign * _gap_brace, 0),
            ax=ax,
            textcoords="offset fontsize",
            annotation_clip=False,
            ha=ha,
            va="center",
            **kwargs_text
        )

    return result


def _display_aspect(
    ax: matplotlib.axes.Axes | na.AbstractScalar,
) -> na.ScalarArray:
    """
    The ratio of the vertical to horizontal scale of the data-to-display
    transform, ``sy / sx``, for each axes.

    This is a snapshot of the current axes limits and size, used by
    :func:`dimension` to make the displacement direction and label rotation
    visually correct under a non-equal aspect ratio.

    Assumes the axes are linear and unrotated.
    """
    ax = na.as_named_array(ax)
    result = na.ScalarArray.empty(ax.shape, dtype=float)
    for index in na.ndindex(ax.shape):
        ax_index = ax[index].ndarray
        bbox = ax_index.bbox
        xmin, xmax = ax_index.get_xlim()
        ymin, ymax = ax_index.get_ylim()
        result[index] = (bbox.height / bbox.width) * ((xmax - xmin) / (ymax - ymin))
    return result


def _facecolor(
    ax: matplotlib.axes.Axes | na.AbstractScalar,
) -> na.ScalarArray:
    """
    The background (face) color of each axes, as a hex string.

    Used by :func:`dimension` to draw the label on a background that matches
    the axes so it cleanly masks the dimension line underneath.
    """
    import matplotlib.colors
    ax = na.as_named_array(ax)
    result = na.ScalarArray.empty(ax.shape, dtype=object)
    for index in na.ndindex(ax.shape):
        ax_index = ax[index].ndarray
        result[index] = matplotlib.colors.to_hex(
            ax_index.get_facecolor(),
            keep_alpha=True,
        )
    return result


@_with_quantity_support
def dimension(
    a: na.AbstractCartesian2dVectorArray,
    b: na.AbstractCartesian2dVectorArray,
    offset: float | u.Quantity | na.AbstractScalar = 0,
    label: None | str | na.AbstractScalar = None,
    decimals: int = 2,
    gap: float | na.AbstractScalar = 0.1,
    rotate: bool = True,
    ax: None | matplotlib.axes.Axes | na.AbstractScalar = None,
    components: None | tuple[str, str] = None,
    arrowstyle: str = "<->",
    kwargs_extension: None | dict[str, Any] = None,
    kwargs_dimension: None | dict[str, Any] = None,
    kwargs_text: None | dict[str, Any] = None,
    along: None | str = None,
    **kwargs,
) -> na.ScalarArray[npt.NDArray[matplotlib.text.Annotation]]:
    """
    Annotate the distance between two points like a mechanical drawing.

    A dimension line with arrowheads at both ends is drawn parallel to the
    segment connecting `a` and `b`, joined to each point by an extension line.
    The dimension line can be displaced to either side of the segment using the
    `offset` parameter, which is useful for moving the annotation clear of other
    components in the drawing.

    Parameters
    ----------
    a
        The first point being dimensioned, in data coordinates.
    b
        The second point being dimensioned, in data coordinates.
    offset
        The displacement of the dimension line from the segment connecting `a`
        and `b`. The magnitude is given in data coordinates, but the direction
        is perpendicular to the segment *as it appears on screen*, computed from
        the data-to-display transform so that the displacement looks orthogonal
        and the label is rotated correctly even when the aspect ratio is not
        equal.
        Positive values displace the dimension line 90 degrees
        counterclockwise from the direction pointing from `a` to `b`,
        negative values displace it to the other side.
        Use this to move the annotation away from other components.

        .. note::

            The displacement direction and label rotation are a snapshot of the
            axes limits and size at the time `dimension` is called, so call it
            after the data has been plotted and the limits have been set.
            Linear, unrotated axes are assumed.
    label
        The text label for the dimension.
        If :obj:`None`, the measured distance :math:`|b - a|`,
        rounded to `decimals` places, is used.
    decimals
        The number of decimal places to round the default `label` to.
        Ignored if `label` is given explicitly.
    gap
        The gap to leave between each point and the start of its extension
        line, matching the convention of a mechanical drawing, as a fraction
        of the length of the longer extension line, so that the gap is the
        same at both points.
        Unless `along` is given, both extension lines are `offset` long.
        A gap is never longer than the extension line it starts.
    rotate
        If :obj:`True`, the default, rotate the label to match the on-screen
        angle of the dimension line.
        If :obj:`False`, draw the label horizontally.
    ax
        A matplotlib axes instance on which to plot the dimension.
    components
        If `a` and `b` have more than two components, use this argument to
        specify which components correspond to the horizontal and vertical
        positions.
    arrowstyle
        The :class:`matplotlib.patches.ArrowStyle` used to draw the
        dimension line.
        Defaults to a double-headed arrow, ``"<->"``.
    kwargs_extension
        Additional keyword arguments passed to :func:`plot` when drawing the
        extension lines.
    kwargs_dimension
        Additional keyword arguments passed to :func:`annotate` when drawing
        the dimension line.
    kwargs_text
        Additional keyword arguments passed to :func:`text` when drawing the
        label.
    along
        If :obj:`None`, the default, the distance between `a` and `b` is
        dimensioned along the segment connecting them.
        Otherwise, the name of one of the two plotted components, and only
        the distance between `a` and `b` along it is dimensioned, as a
        mechanical drawing dimensions the horizontal or the vertical distance
        between two features which are not level with each other.
        The dimension line is then parallel to that component, displaced by
        `offset` from `a`, and each point is joined to it by an extension
        line of its own length.
        The direction from `a` to `b` which a positive `offset` is measured
        from is then the direction along that component in which `b` lies
        from `a`, so the side the dimension line is displaced to depends on
        which side of `a` `b` lies on.
        To displace the dimension lines from `a` to points on both sides of
        it to the same side, give the offsets of the points on one side the
        opposite sign.
    kwargs
        Additional keyword arguments passed to :func:`plot`, :func:`annotate`,
        and :func:`text`.

    Returns
    -------
        The array of annotations representing the dimension lines.

    Examples
    --------

    Dimension a horizontal distance, displaced below the segment to clear a
    plotted marker.

    .. jupyter-execute::

        import numpy as np
        import matplotlib.pyplot as plt
        import named_arrays as na

        a = na.Cartesian2dVectorArray(0.2, 0.5)
        b = na.Cartesian2dVectorArray(0.8, 0.5)

        fig, ax = plt.subplots()
        na.plt.scatter(
            na.stack([a.x, b.x], axis="point"),
            na.stack([a.y, b.y], axis="point"),
            ax=ax,
        )
        na.plt.dimension(a, b, offset=-0.15, ax=ax)
        ax.set_xlim(0, 1)
        ax.set_ylim(0, 1)

    |

    Dimension an array of distances, alternating the side the annotation is
    displaced to.

    .. jupyter-execute::

        num = 3

        a = na.Cartesian2dVectorArray(
            x=na.linspace(0.1, 0.5, axis="d", num=num),
            y=0.2,
        )
        b = na.Cartesian2dVectorArray(
            x=na.linspace(0.5, 0.9, axis="d", num=num),
            y=na.linspace(0.4, 0.9, axis="d", num=num),
        )
        offset = na.ScalarArray(np.array([0.1, -0.1, 0.1]), axes="d")

        fig, ax = plt.subplots()
        na.plt.dimension(a, b, offset=offset, ax=ax)
        ax.set_xlim(0, 1)
        ax.set_ylim(0, 1)
    """
    import matplotlib.cbook
    import matplotlib.lines
    import matplotlib.text
    import matplotlib.pyplot as plt
    if ax is None:
        ax = plt.gca()

    components_a = a.cartesian_nd.components
    components_b = b.cartesian_nd.components

    if components is None:
        components = tuple(components_a)

    cx, cy = components
    a = na.Cartesian2dVectorArray(components_a[cx], components_a[cy])
    b = na.Cartesian2dVectorArray(components_b[cx], components_b[cy])

    # The point the extension line from `b` starts at. If only the distance
    # along one component is dimensioned, `b` is replaced by the point level
    # with `a` which is as far along that component as `b`, and the
    # dimension is drawn between `a` and it.
    b_point = b
    if along is not None:
        if along == cx:
            b = na.Cartesian2dVectorArray(b.x, a.y)
        elif along == cy:
            b = na.Cartesian2dVectorArray(a.x, b.y)
        else:
            raise ValueError(
                f"{along=} must be one of the plotted components, {components=}."
            )

    # Each set of keyword arguments has the aliases of matplotlib, like `c`
    # and `lw`, replaced by the names they stand for before they are merged,
    # so that they replace the defaults rather than conflict with them.
    normalize = matplotlib.cbook.normalize_kwargs

    kwargs_extension = (
        dict(color="gray")
        | normalize(kwargs, matplotlib.lines.Line2D)
        | normalize(kwargs_extension, matplotlib.lines.Line2D)
    )

    kwargs_dimension = normalize(kwargs, matplotlib.text.Annotation) | normalize(
        kwargs_dimension, matplotlib.text.Annotation
    )

    kwargs_text = normalize(kwargs, matplotlib.text.Text) | normalize(
        kwargs_text, matplotlib.text.Text
    )

    # Direction from `a` to `b` and the unit normal used for the displacement.
    # The perpendicular direction is computed in display coordinates (via the
    # snapshot scale ratio `aspect`) so the displacement is visually orthogonal
    # and the label is rotated correctly even when the aspect ratio is not
    # equal, while the offset magnitude stays in data coordinates.
    delta = b - a
    length = delta.length
    if np.any(length == 0):
        raise ValueError(
            "The distance to dimension must not be zero, but `a` and `b` "
            "coincide, or lie level with each other across the component "
            f"dimensioned along, {along=}."
        )
    aspect = _display_aspect(ax)
    normal = na.Cartesian2dVectorArray(-aspect * delta.y, delta.x / aspect)
    normal = normal / normal.length

    # Give a unitless `offset` the same unit as the coordinates so that the
    # default `offset=0` can be displaced against unitful points.
    offset = na.as_named_array(offset)
    if na.unit(offset) is None:
        offset = offset * na.unit_normalized(length)

    if label is None:
        label = na.as_named_array(length).to_string_array(f"%.{decimals}f")
    label = na.as_named_array(label).astype(str).astype(object)

    # Endpoints of the dimension line, displaced to one side of the segment.
    p1 = a + offset * normal
    p2 = b + offset * normal

    # Start each extension line a gap away from its point so that it does
    # not touch it, as in a mechanical drawing. The gap is the same at both
    # points, a fraction of the longer extension line, but no longer than
    # the extension line it starts. Each extension line runs along the
    # normal, so its signed length is its projection onto the normal.
    distance_a = offset
    distance_b = (p2 - b_point) @ normal
    size_gap = gap * np.maximum(np.abs(distance_a), np.abs(distance_b))
    gap_a = np.sign(distance_a) * np.minimum(size_gap, np.abs(distance_a))
    gap_b = np.sign(distance_b) * np.minimum(size_gap, np.abs(distance_b))
    a_gap = a + gap_a * normal
    b_gap = b_point + gap_b * normal

    axis = "_dimension"

    # Extension lines joining each point to the dimension line.
    plot(
        na.stack([a_gap.x, p1.x], axis=axis),
        na.stack([a_gap.y, p1.y], axis=axis),
        ax=ax,
        axis=axis,
        **kwargs_extension,
    )
    plot(
        na.stack([b_gap.x, p2.x], axis=axis),
        na.stack([b_gap.y, p2.y], axis=axis),
        ax=ax,
        axis=axis,
        **kwargs_extension,
    )

    # Dimension line drawn as a double-headed arrow between the displaced points.
    arrowprops = dict(arrowstyle=arrowstyle, shrinkA=0, shrinkB=0)
    arrowprops = arrowprops | kwargs_dimension.pop("arrowprops", dict())
    result = annotate(
        text="",
        xy=p1,
        xytext=p2,
        ax=ax,
        arrowprops=arrowprops,
        **kwargs_dimension,
    )

    # Label placed at the midpoint of the dimension line, rotated to match its
    # angle as it appears on screen (in display coordinates). It is drawn on a
    # background matching the axes, and above the dimension line, so it masks
    # the line underneath.
    midpoint = (p1 + p2) / 2
    if rotate:
        rotation = (np.arctan2(aspect * delta.y, delta.x) << u.rad).to_value(u.deg)
    else:
        rotation = 0
    kwargs_text = dict(
        horizontalalignment="center",
        verticalalignment="center",
        rotation=rotation,
        rotation_mode="anchor",
        backgroundcolor=_facecolor(ax),
        zorder=5,
    ) | kwargs_text
    text(
        x=midpoint.x,
        y=midpoint.y,
        s=label,
        ax=ax,
        **kwargs_text,
    )

    return result


def dimension_angular(
    center: na.AbstractCartesian2dVectorArray,
    radius: float | u.Quantity | na.AbstractScalar,
    angle_a: u.Quantity | na.AbstractScalar,
    angle_b: u.Quantity | na.AbstractScalar,
    radius_inner: float | u.Quantity | na.AbstractScalar = 0,
    angle_label: None | u.Quantity | na.AbstractScalar = None,
    label: None | str | na.AbstractScalar = None,
    decimals: int = 1,
    gap: float | na.AbstractScalar = 0.1,
    num: int = 101,
    ax: None | matplotlib.axes.Axes | na.AbstractScalar = None,
    components: None | tuple[str, str] = None,
    arrowstyle: str = "->",
    kwargs_extension: None | dict[str, Any] = None,
    kwargs_dimension: None | dict[str, Any] = None,
    kwargs_text: None | dict[str, Any] = None,
    **kwargs,
) -> na.ScalarArray[npt.NDArray[None | matplotlib.artist.Artist]]:
    """
    Annotate the angle between two directions like a mechanical drawing.

    The counterpart of :func:`dimension` for angles. An arc with an arrowhead
    at each end is drawn around `center` at a distance `radius`, from the
    direction `angle_a` to the direction `angle_b`, and each end of the arc is
    joined back towards `center` by an extension line. The extension lines
    stop short of `radius_inner`, so that they can begin at the edge of the
    component whose angle is being dimensioned rather than at its center.

    Parameters
    ----------
    center
        The vertex of the angle, in data coordinates.
    radius
        The distance from `center` to the arc, in data coordinates.
    angle_a
        The direction of one side of the angle, measured counterclockwise
        from the horizontal axis.
        Angles without units are in radians.
    angle_b
        The direction of the other side of the angle, measured the same way.
    radius_inner
        How far from `center` the component being dimensioned extends, in
        data coordinates. The extension lines begin a gap beyond it.
    angle_label
        The direction from `center` in which the label is drawn, at a
        distance `radius`.
        If :obj:`None`, the label is drawn at the middle of the arc.
        Move it off the arc when the arc is too short to hold it.
    label
        The text label for the dimension.
        If :obj:`None`, the size of the angle :math:`|b - a|` in degrees,
        rounded to `decimals` places and followed by a degree sign, is used.
    decimals
        The number of decimal places to round the default `label` to.
        Ignored if `label` is given explicitly.
    gap
        The fraction of the distance from `radius_inner` to `radius` to leave
        as a gap before the start of each extension line, matching the
        convention of a mechanical drawing.
    num
        The number of points the arc is drawn through, at least 3 so that
        it bends.
    ax
        A matplotlib axes instance on which to plot the dimension.
    components
        If `center` has more than two components, use this argument to
        specify which components correspond to the horizontal and vertical
        positions.
    arrowstyle
        The :class:`matplotlib.patches.ArrowStyle` of the arrowhead drawn at
        each end of the arc, pointing outwards along the arc.
        Each end is drawn as an arrow of its own, along the last segment of
        the arc, so a style with a head at one end, like the default
        ``"->"`` or ``"-|>"``, gives the arc one head at each end.
        A style with a head at both ends, like ``"<->"``, gives each end of
        the arc a second head, which points back along it.
        Use ``"-"`` to draw the arc without heads.
    kwargs_extension
        Additional keyword arguments passed to :func:`plot` when drawing the
        extension lines.
    kwargs_dimension
        Additional keyword arguments passed to :func:`plot` when drawing the
        arc.
        The arrowheads are drawn with every one of them which an arrow has
        too, like the color, the line width and the transparency of the arc,
        and at its zorder, and an ``arrowprops`` entry is passed to
        :func:`annotate` when drawing them.
    kwargs_text
        Additional keyword arguments passed to :func:`text` when drawing the
        label.
    kwargs
        Additional keyword arguments passed to :func:`plot` and :func:`text`.

    Notes
    -----
    The angles are measured in data coordinates, so the drawing is only true
    to them on axes with an equal aspect ratio, which is what a mechanical
    drawing uses.

    Returns
    -------
        The array of lines representing the arcs.

    Examples
    --------

    Dimension how far a plate is tilted from the vertical.

    .. jupyter-execute::

        import numpy as np
        import matplotlib.pyplot as plt
        import astropy.units as u
        import named_arrays as na

        center = na.Cartesian2dVectorArray(0, 0)
        tilt = 40 * u.deg
        half_length = 1

        fig, ax = plt.subplots()
        na.plt.plot(
            na.linspace(-1, 1, axis="plate", num=2) * half_length * -np.sin(tilt),
            na.linspace(-1, 1, axis="plate", num=2) * half_length * np.cos(tilt),
            ax=ax,
            axis="plate",
            color="black",
            linewidth=3,
        )
        ax.set_aspect("equal")
        ax.set_xlim(-1.6, 1.6)
        ax.set_ylim(-1.2, 1.7)
        na.plt.dimension_angular(
            center=center,
            radius=1.5 * half_length,
            angle_a=90 * u.deg,
            angle_b=90 * u.deg + tilt,
            radius_inner=half_length,
            ax=ax,
        );
    """
    import matplotlib
    import matplotlib.cbook
    import matplotlib.lines
    import matplotlib.patches
    import matplotlib.text
    import matplotlib.pyplot as plt

    if num < 3:
        raise ValueError(f"{num=} must be at least 3, so that the arc bends.")

    if ax is None:
        ax = plt.gca()

    components_center = center.cartesian_nd.components

    if components is None:
        components = tuple(components_center)

    cx, cy = components
    center = na.Cartesian2dVectorArray(components_center[cx], components_center[cy])

    # Each set of keyword arguments has the aliases of matplotlib, like `c`
    # and `lw`, replaced by the names they stand for before they are merged,
    # so that they replace the defaults rather than conflict with them.
    normalize = matplotlib.cbook.normalize_kwargs

    kwargs_extension = (
        dict(color="gray")
        | normalize(kwargs, matplotlib.lines.Line2D)
        | normalize(kwargs_extension, matplotlib.lines.Line2D)
    )

    # The arc is drawn as a line, so it is given the color and the width of
    # the line :func:`dimension` draws its dimension with, an arrow, rather
    # than the next color in the cycle and the width of a plotted line.
    kwargs_dimension = (
        dict(color="black", linewidth=matplotlib.rcParams["patch.linewidth"])
        | normalize(kwargs, matplotlib.lines.Line2D)
        | normalize(kwargs_dimension, matplotlib.lines.Line2D)
    )
    arrowprops = normalize(
        kwargs_dimension.pop("arrowprops", None),
        matplotlib.patches.FancyArrowPatch,
    )

    # The arrowheads are drawn like the arc. The arrow of each is given every
    # property of the arc which an arrow has, like its color, its width and
    # its transparency, except its transform, since an annotation places its
    # arrow itself. The arrow is drawn by its annotation, at the zorder of
    # the annotation, which is given the zorder of the arc.
    arrowprops = (
        dict(arrowstyle=arrowstyle, shrinkA=0, shrinkB=0)
        | {
            key: value
            for key, value in kwargs_dimension.items()
            if key != "transform"
            and hasattr(matplotlib.patches.FancyArrowPatch, f"set_{key}")
        }
        | arrowprops
    )
    kwargs_arrowhead = dict()
    if "zorder" in kwargs_dimension:
        kwargs_arrowhead["zorder"] = kwargs_dimension["zorder"]

    kwargs_text = normalize(kwargs, matplotlib.text.Text) | normalize(
        kwargs_text, matplotlib.text.Text
    )

    # Give a unitless `radius_inner` the same unit as the radius so that the
    # default `radius_inner=0` can be used with unitful coordinates.
    radius = na.as_named_array(radius)
    radius_inner = na.as_named_array(radius_inner)
    if na.unit(radius_inner) is None:
        radius_inner = radius_inner * na.unit_normalized(radius)

    if angle_label is None:
        angle_label = (angle_a + angle_b) / 2

    if label is None:
        size = na.as_named_array(np.abs(angle_b - angle_a))
        # Angles without units are in radians, as the cosine and sine which
        # draw the arc take them to be.
        if na.unit(size) is None:
            size = size * u.rad
        label = size.to(u.deg).to_string_array(f"%.{decimals}f", pad_unit="")
    label = na.as_named_array(label).astype(str).astype(object)

    def _direction(
        angle: u.Quantity | na.AbstractScalar,
    ) -> na.Cartesian2dVectorArray:
        return na.Cartesian2dVectorArray(np.cos(angle), np.sin(angle))

    axis = "_dimension_angular"

    # Extension lines along each side of the angle, from a gap beyond the
    # component out to the arc.
    radius_start = radius_inner + gap * (radius - radius_inner)
    for angle in (angle_a, angle_b):
        direction = _direction(angle)
        start = center + radius_start * direction
        stop = center + radius * direction
        plot(
            na.stack([start.x, stop.x], axis=axis),
            na.stack([start.y, stop.y], axis=axis),
            ax=ax,
            axis=axis,
            **kwargs_extension,
        )

    # The arc between the two extension lines.
    angle = na.linspace(angle_a, angle_b, axis=axis, num=num)
    arc = center + radius * _direction(angle)
    result = plot(
        arc.x,
        arc.y,
        ax=ax,
        axis=axis,
        **kwargs_dimension,
    )

    # An arrowhead at each end of the arc, drawn along its last segment so
    # that it points along the arc.
    for end, inside in [(0, 1), (num - 1, num - 2)]:
        annotate(
            text="",
            xy=arc[{axis: end}],
            xytext=arc[{axis: inside}],
            ax=ax,
            arrowprops=arrowprops,
            annotation_clip=False,
            **kwargs_arrowhead,
        )

    # The label is drawn on a background matching the axes, and above the
    # arc, so it masks the arc underneath, as :func:`dimension` does.
    position = center + radius * _direction(angle_label)
    kwargs_text = dict(
        horizontalalignment="center",
        verticalalignment="center",
        backgroundcolor=_facecolor(ax),
        zorder=5,
    ) | kwargs_text
    text(
        x=position.x,
        y=position.y,
        s=label,
        ax=ax,
        **kwargs_text,
    )

    return result
