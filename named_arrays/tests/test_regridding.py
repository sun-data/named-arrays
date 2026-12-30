from typing import Any
import pytest
import numpy as np
import astropy.units as u
import named_arrays as na

shape_vertices = dict(x=10, y=11)
shape_centers = {a: shape_vertices[a] - 1 for a in shape_vertices}

x = na.linspace(-1, 1, axis="x", num=shape_vertices["x"])
y = na.linspace(-1, 1, axis="y",  num=shape_vertices["y"])
z = na.linspace(-1, 1, axis="z", num=3)

x_new = na.linspace(-1, 1, axis="x_new", num=5)
y_new = na.linspace(-1, 1, axis="y_new", num=6)


def _cuda_available() -> bool:
    try:
        from numba import cuda

        return bool(cuda.is_available())
    except Exception:  # pragma: nocover
        return False


@pytest.mark.parametrize(
    argnames="coordinates_input,coordinates_output,values_input,axis_input,axis_output,result_expected",
    argvalues=[
        (
            na.linspace(-1, 1, axis="x_input", num=11),
            na.linspace(-1, 1, axis="x_output", num=11),
            np.square(na.linspace(-1, 1, axis="x_input", num=11)),
            None,
            None,
            np.square(na.linspace(-1, 1, axis="x_output", num=11)),
        ),
        (
            y,
            y_new,
            x + y,
            "y",
            "y_new",
            x + y_new,
        ),
        (
            x,
            x_new,
            x + y,
            ("x",),
            ("x_new",),
            x_new + y,
        ),
        (
            x,
            0.1 * x_new + 0.001 * y_new,
            x,
            ("x",),
            ("x_new",),
            0.1 * x_new + 0.001 * y_new,
        ),
    ],
)
def test_regrid_multilinear_1d(
    coordinates_input: tuple[np.ndarray, ...],
    coordinates_output: tuple[np.ndarray, ...],
    values_input: np.ndarray,
    axis_input: None | int | tuple[int, ...],
    axis_output: None | int | tuple[int, ...],
    result_expected: np.ndarray,
):
    result = na.regridding.regrid(
        coordinates_input=coordinates_input,
        coordinates_output=coordinates_output,
        values_input=values_input,
        axis_input=axis_input,
        axis_output=axis_output,
        method="multilinear",
    )
    assert isinstance(result, na.AbstractArray)
    assert np.issubdtype(result.dtype, float)
    assert np.allclose(result, result_expected)


def test_regrid_multilinear_scattered() -> None:
    """
    The multilinear method interpolates a 2D grid at points listed along a
    single axis of their own, without naming it in `axis_output`.
    """
    points = na.Cartesian2dVectorArray(
        x=na.random.uniform(-1, 1, shape_random=dict(point=7), seed=0),
        y=na.random.uniform(-1, 1, shape_random=dict(point=7), seed=1),
    )
    result = na.regridding.regrid(
        coordinates_input=na.Cartesian2dVectorArray(x, y),
        coordinates_output=points,
        values_input=2 * x + 3 * y,
        method="multilinear",
    )
    assert np.allclose(result, 2 * points.x + 3 * points.y)
    assert result.shape == dict(point=7)


_x_outside = na.ScalarArray(np.array([0.0, 1.5, -2.0]), axes="x_new")


@pytest.mark.parametrize(
    argnames="bounds,result_expected",
    argvalues=[
        ("extrapolate", 2 * _x_outside + 0.5),
        ("nan", na.ScalarArray(np.array([0.5, np.nan, np.nan]), axes="x_new")),
    ],
)
def test_regrid_multilinear_bounds(
    bounds: str,
    result_expected: na.ScalarArray,
) -> None:
    """
    Points outside of the input grid are extrapolated or set to NaN.
    """
    result = na.regridding.regrid(
        coordinates_input=x,
        coordinates_output=_x_outside,
        values_input=2 * x + 0.5,
        method="multilinear",
        bounds=bounds,
    )
    assert np.allclose(result, result_expected, equal_nan=True)


def test_regrid_multilinear_bounds_raise() -> None:
    """
    Points outside of the input grid raise an error if asked to.
    """
    with pytest.raises(ValueError, match="2 of the output points fall outside"):
        na.regridding.regrid(
            coordinates_input=x,
            coordinates_output=_x_outside,
            values_input=2 * x + 0.5,
            method="multilinear",
            bounds="raise",
        )


@pytest.mark.parametrize(
    argnames="coordinates_input, values_input, axis_input, "
    "coordinates_output, axis_output, weights_input",
    argvalues=[
        (
            na.Cartesian2dVectorArray(x, y),
            na.random.normal(0, 1, shape_random=shape_centers),
            None,
            na.Cartesian2dVectorArray(
                x=1.1 * x + 0.01,
                y=1.2 * y + 0.01,
            ),
            None,
            1,
        ),
        (
            na.Cartesian2dVectorArray(
                x=x + 0.01 * z,
                y=y + 0.01 * z,
            ),
            na.random.normal(0, 1, shape_random=shape_centers | z.shape),
            ("x", "y"),
            na.Cartesian2dVectorArray(
                x=1.1 * (x + 0.001 * z) + 0.01,
                y=1.2 * (y + 0.01 * z) + 0.001,
            ),
            ("x", "y"),
            1,
        ),
        (
            # distinct output axis names with a per-input-cell ``weights_input``
            na.Cartesian2dVectorArray(x, y),
            na.random.normal(0, 1, shape_random=shape_centers),
            ("x", "y"),
            na.Cartesian2dVectorArray(
                x=1.1 * na.linspace(-1, 1, axis="x_new", num=shape_vertices["x"]) + 0.01,
                y=1.2 * na.linspace(-1, 1, axis="y_new", num=shape_vertices["y"]) + 0.01,
            ),
            ("x_new", "y_new"),
            na.random.uniform(0.5, 1.5, shape_random=shape_centers),
        ),
    ],
)
def test_regrid_conservative_2d(
    coordinates_input: tuple[np.ndarray, ...],
    coordinates_output: tuple[np.ndarray, ...],
    values_input: np.ndarray,
    axis_input: None | int | tuple[int, ...],
    axis_output: None | int | tuple[int, ...],
    weights_input: int | na.AbstractScalar,
):
    result = na.regridding.regrid(
        coordinates_input=coordinates_input,
        coordinates_output=coordinates_output,
        values_input=values_input,
        axis_input=axis_input,
        axis_output=axis_output,
        method="conservative",
    )

    weights = na.regridding.weights(
        coordinates_input=coordinates_input,
        coordinates_output=coordinates_output,
        axis_input=axis_input,
        axis_output=axis_output,
        weights_input=1,
        method="conservative",
    )
    result2 = na.regridding.regrid_from_weights(
        *weights,
        values_input=values_input,
    )

    assert np.allclose(result, result2, atol=1e-6)

    if axis_output is None:
        axis_output = tuple(coordinates_output.shape)
    elif isinstance(axis_output, str):
        axis_output = (axis_output, )

    shape_result = coordinates_output.shape
    shape_result = {
        a: shape_result[a] - 1 if a in axis_output
        else shape_result[a]
        for a in shape_result
    }

    assert np.issubdtype(result.dtype, float)
    assert result.shape == shape_result
    assert np.allclose(result.sum(), values_input.sum())

    # a non-scalar ``weights_input`` is applied per *input* cell, so passing it
    # to ``weights`` must be equivalent to folding it into the input values
    # before regridding.  ``perturb=False`` keeps the two geometric weights
    # identical so the results can be compared exactly.
    kwargs_weights = dict(
        coordinates_input=coordinates_input,
        coordinates_output=coordinates_output,
        axis_input=axis_input,
        axis_output=axis_output,
        method="conservative",
        perturb=False,
    )
    result_weighted = na.regridding.regrid_from_weights(
        *na.regridding.weights(weights_input=weights_input, **kwargs_weights),
        values_input=values_input,
    )
    result_folded = na.regridding.regrid_from_weights(
        *na.regridding.weights(**kwargs_weights),
        values_input=values_input * weights_input,
    )
    assert np.allclose(result_weighted, result_folded)


@pytest.mark.parametrize(
    argnames="coordinates_input, values_input, axis_input, coordinates_output, axis_output",
    argvalues=[
        (
                na.Cartesian2dVectorArray(x, y),
                na.random.normal(0, 1, shape_random=shape_centers),
                None,
                na.Cartesian2dVectorArray(
                    x=1.1 * x + 0.01,
                    y=1.2 * y + 0.01,
                ),
                None,
        ),
        (
                na.Cartesian2dVectorArray(
                    x=x + 0.01 * z,
                    y=y + 0.01 * z,
                ),
                na.random.normal(0, 1, shape_random=shape_centers | z.shape),
                ("x", "y"),
                na.Cartesian2dVectorArray(
                    x=1.1 * (x + 0.001 * z) + 0.01,
                    y=1.2 * (y + 0.01 * z) + 0.001,
                ),
                ("x", "y"),
        ),
    ],
)
def test_transpose_weights(
    coordinates_input: na.AbstractVectorArray,
    coordinates_output: na.AbstractVectorArray,
    values_input: na.AbstractScalarArray,
    axis_input: None | str | tuple[str, ...],
    axis_output: None | str | tuple[str, ...],
):

    weights = na.regridding.weights(
        coordinates_input=coordinates_input,
        coordinates_output=coordinates_output,
        axis_input=axis_input,
        axis_output=axis_output,
        method="conservative",
    )

    data = na.regridding.regrid_from_weights(
        *weights,
        values_input=values_input,
    )

    transposed_weights = na.regridding.transpose_weights(weights)

    reversed_data = na.regridding.regrid_from_weights(
        *transposed_weights,
        values_input=data,
    )

    assert values_input.shape == reversed_data.shape


@pytest.mark.parametrize(
    argnames="coordinates_input,"
    "values_input,"
    "axis_input,"
    "coordinates_output,"
    "axis_output,"
    "weights_input",
    argvalues=[
        (
            na.Cartesian2dVectorArray(x, y),
            na.random.uniform(0, 1, shape_random=shape_centers),
            None,
            na.Cartesian2dVectorArray(x, y),
            None,
            1,
        ),
        (
            na.Cartesian2dVectorArray(
                x=x + 0.01 * z,
                y=y + 0.01 * z,
            ),
            na.random.uniform(0, 1, shape_random=shape_centers | z.shape),
            ("x", "y"),
            na.Cartesian2dVectorArray(
                x=x + 0.01 * z,
                y=y + 0.01 * z,
            ),
            ("x", "y"),
            None,
        ),
        (
            x,
            na.random.uniform(0, 1, shape_random=shape_centers),
            "x",
            x,
            "x",
            None,
        )
    ],
)
def test_transpose_weights_conservative(
    coordinates_input: na.AbstractVectorArray,
    coordinates_output: na.AbstractVectorArray,
    values_input: na.AbstractScalarArray,
    axis_input: None | str | tuple[str, ...],
    axis_output: None | str | tuple[str, ...],
    weights_input: None | na.AbstractScalarArray,
):

    weights = na.regridding.weights(
        coordinates_input=coordinates_input,
        coordinates_output=coordinates_output,
        axis_input=axis_input,
        axis_output=axis_output,
        method="conservative",
        weights_input=weights_input,
    )

    data = na.regridding.regrid_from_weights(
        *weights,
        values_input=values_input,
    )

    transposed_weights = na.regridding.transpose_weights_conservative(
        weights=weights,
        coordinates_input=coordinates_input,
        coordinates_output=coordinates_output,
        axis_input=axis_input,
        axis_output=axis_output,
        weights_input=weights_input,
    )

    reversed_data = na.regridding.regrid_from_weights(
        *transposed_weights,
        values_input=data,
    )

    assert values_input.shape == reversed_data.shape

    assert np.allclose(values_input.sum(axis_input), data.sum(axis_output))
    assert np.allclose(data.sum(axis_output), reversed_data.sum(axis_output))


def test_weights_seed():
    """
    A swept conservative build perturbs the output grid to break degenerate
    overlaps, so its result is only reproducible if that perturbation is seeded.

    The grid is sheared so that it is not axis-aligned. `regridding` 3.4 resamples
    a uniform, axis-aligned lattice with a clipping kernel that resolves
    degeneracies geometrically and so is never perturbed; that case is covered by
    :func:`test_weights_seed_unperturbed` below.
    """
    kwargs = dict(
        coordinates_input=na.Cartesian2dVectorArray(x, y),
        coordinates_output=na.Cartesian2dVectorArray(
            x=1.1 * x + 0.01 + 0.05 * y,
            y=1.2 * y + 0.01,
        ),
        values_input=na.random.normal(0, 1, shape_random=shape_centers),
        method="conservative",
    )

    result = na.regridding.regrid(**kwargs)
    result_expected = na.regridding.regrid(**kwargs)
    assert np.all(result == result_expected)

    # a different seed moves the result, but only in the last few digits
    result_seed = na.regridding.regrid(seed=1, **kwargs)
    assert not np.all(result_seed == result)
    assert np.allclose(result_seed, result, atol=1e-6)

    # an unseeded generator draws a fresh perturbation for every call
    result_none = na.regridding.regrid(seed=None, **kwargs)
    result_none_expected = na.regridding.regrid(seed=None, **kwargs)
    assert not np.all(result_none == result_none_expected)

    # the seed is inert if the grid is not perturbed
    result_unperturbed = na.regridding.regrid(perturb=False, seed=0, **kwargs)
    result_unperturbed_expected = na.regridding.regrid(perturb=False, seed=1, **kwargs)
    assert np.all(result_unperturbed == result_unperturbed_expected)


def test_weights_seed_unperturbed():
    """
    A uniform, axis-aligned output lattice is resampled by the clipping kernel
    added in `regridding` 3.4, which resolves degenerate overlaps geometrically.
    Nothing is perturbed, so the seed cannot change the result and every call
    already reproduces.
    """
    kwargs = dict(
        coordinates_input=na.Cartesian2dVectorArray(x, y),
        coordinates_output=na.Cartesian2dVectorArray(
            x=1.1 * x + 0.01,
            y=1.2 * y + 0.01,
        ),
        values_input=na.random.normal(0, 1, shape_random=shape_centers),
        method="conservative",
    )

    result = na.regridding.regrid(**kwargs)

    assert np.all(na.regridding.regrid(seed=1, **kwargs) == result)
    assert np.all(na.regridding.regrid(seed=None, **kwargs) == result)


def test_regrid_from_weights_quantity():
    """
    Values with a unit are resampled as plain floats and the unit is restored
    on the result, which is what a device kernel needs and what the host path
    accepted already.
    """
    kwargs = dict(
        coordinates_input=na.Cartesian2dVectorArray(x, y),
        coordinates_output=na.Cartesian2dVectorArray(
            x=1.1 * x + 0.01, y=1.2 * y + 0.01
        ),
        axis_input=("x", "y"),
        axis_output=("x", "y"),
        method="conservative",
    )
    weights, shape_input, shape_output = na.regridding.weights(**kwargs)
    values = na.random.normal(0, 1, shape_random=shape_centers)
    result = na.regridding.regrid_from_weights(
        weights=weights,
        shape_input=shape_input,
        shape_output=shape_output,
        values_input=values * u.erg,
    )
    result_plain = na.regridding.regrid_from_weights(
        weights=weights,
        shape_input=shape_input,
        shape_output=shape_output,
        values_input=values,
    )
    assert na.unit(result) == u.erg
    assert np.all(na.value(result) == result_plain)


def test_regrid_from_weights_quantity_weights():
    """
    Weights built from a ``weights_input`` with a unit carry that unit onto
    the result, multiplied by the unit of the values, and a dimensionless
    ``weights_input`` leaves the unit of the values alone.
    """
    kwargs = dict(
        coordinates_input=na.Cartesian2dVectorArray(x, y),
        coordinates_output=na.Cartesian2dVectorArray(
            x=1.1 * x + 0.01, y=1.2 * y + 0.01
        ),
        axis_input=("x", "y"),
        axis_output=("x", "y"),
        method="conservative",
    )
    values = na.random.normal(0, 1, shape_random=shape_centers)
    weights_input = na.random.uniform(0.5, 1.5, shape_random=shape_centers)
    result_plain = na.regridding.regrid_from_weights(
        *na.regridding.weights(weights_input=weights_input, **kwargs),
        values_input=values,
    )
    for unit_weights, unit_expected in (
        (u.dimensionless_unscaled, u.erg),
        (u.mm, u.erg * u.mm),
    ):
        result = na.regridding.regrid_from_weights(
            *na.regridding.weights(
                weights_input=weights_input * unit_weights,
                **kwargs,
            ),
            values_input=values * u.erg,
        )
        assert na.unit(result) == unit_expected
        assert np.allclose(na.value(result), result_plain)

    # values without a unit take the unit of the weights alone
    result = na.regridding.regrid_from_weights(
        *na.regridding.weights(weights_input=weights_input * u.mm, **kwargs),
        values_input=values,
    )
    assert na.unit(result) == u.mm
    assert np.allclose(na.value(result), result_plain)


def test_weights_device_host():
    """The host is the default device, so asking for it changes nothing."""
    kwargs = dict(
        coordinates_input=na.Cartesian2dVectorArray(x, y),
        coordinates_output=na.Cartesian2dVectorArray(
            x=1.1 * x + 0.01, y=1.2 * y + 0.01
        ),
        axis_input=("x", "y"),
        axis_output=("x", "y"),
        method="conservative",
    )
    values = na.random.normal(0, 1, shape_random=shape_centers)
    result = na.regridding.regrid_from_weights(
        *na.regridding.weights(**kwargs),
        values_input=values,
    )
    result_host = na.regridding.regrid_from_weights(
        *na.regridding.weights(device=None, **kwargs),
        values_input=values,
    )
    assert np.all(result_host == result)


@pytest.mark.skipif(
    not _cuda_available(),
    reason="a CUDA device is needed to build weights on one",
)
def test_weights_device_cuda():  # pragma: nocover
    """Weights built on a device apply to the same result as the host build."""
    import warnings

    from numba.core.errors import NumbaPerformanceWarning

    # the test grid is tiny, which numba flags as an under-used GPU
    warnings.simplefilter("ignore", NumbaPerformanceWarning)
    kwargs = dict(
        coordinates_input=na.Cartesian2dVectorArray(x, y),
        coordinates_output=na.Cartesian2dVectorArray(
            x=1.1 * x + 0.01, y=1.2 * y + 0.01
        ),
        axis_input=("x", "y"),
        axis_output=("x", "y"),
        method="conservative",
    )
    values = na.random.normal(0, 1, shape_random=shape_centers)
    host = na.regridding.regrid_from_weights(
        *na.regridding.weights(**kwargs),
        values_input=values,
    )
    device = na.regridding.regrid_from_weights(
        *na.regridding.weights(device="cuda", **kwargs),
        values_input=values,
    )
    device = na.ScalarArray(np.asarray(device.ndarray.copy_to_host()), axes=device.axes)
    assert np.allclose(device, host)


grid_rotated = na.Cartesian2dRotationMatrixArray(
    na.linspace(0.1, 0.7, axis="channel", num=2) * u.rad
) @ na.Cartesian2dVectorLinearSpace(
    start=-4,
    stop=4,
    axis=na.Cartesian2dVectorArray("x", "y"),
    num=17,
).explicit
"""A square grid of vertices, rotated by two angles along an orthogonal axis."""

grid_lattice = na.Cartesian2dVectorLinearSpace(
    start=na.Cartesian2dVectorArray(-6, -6),
    stop=na.Cartesian2dVectorArray(6, 5),
    axis=na.Cartesian2dVectorArray("x_new", "y_new"),
    num=na.Cartesian2dVectorArray(25, 23),
)
"""A uniform lattice of vertices, larger than `grid_rotated`."""

axis_rotated = ("x_new", "y_new")
"""The resampled output axes of `weights_rotated`."""

axis_kernel = dict(x_new="kernel_x", y_new="kernel_y")
"""The axes of the test kernels, and the output axes they run along."""

values_rotated = na.random.uniform(0, 1, shape_random=dict(channel=2, x=16, y=16), seed=1)


@pytest.fixture(scope="module")
def weights_rotated() -> tuple[na.AbstractScalar, dict[str, int], dict[str, int]]:
    """Weights which rotate `grid_rotated` onto `grid_lattice`."""
    return na.regridding.weights(
        coordinates_input=grid_rotated,
        coordinates_output=grid_lattice,
        axis_input=("x", "y"),
        axis_output=axis_rotated,
        method="conservative",
    )


def _image(
    weights: tuple[na.AbstractScalar, dict[str, int], dict[str, int]],
) -> na.ScalarArray:
    """The test values, resampled by `weights`."""
    return na.regridding.regrid_from_weights(*weights, values_input=values_rotated)


def _shift(a: na.ScalarArray, axis: str, offset: int) -> na.ScalarArray:
    """Move the contents of `a` by `offset` cells along `axis`, filling with zeros."""
    num = a.shape[axis]
    result = 0 * a
    if abs(offset) >= num:
        return result
    if offset >= 0:
        result[{axis: slice(offset, num)}] = a[{axis: slice(0, num - offset)}]
    else:
        result[{axis: slice(0, num + offset)}] = a[{axis: slice(-offset, num)}]
    return result


def _convolve_reference(
    image: na.ScalarArray,
    kernel: na.ScalarArray,
    axis: dict[str, str],
) -> na.ScalarArray:
    """
    Convolve an image with a kernel by shifting it once for each element of
    the kernel, independently of how `convolve_weights` lays the kernel out.
    """
    shape_stencil = {a: kernel.shape[a] for a in axis.values()}
    result = 0 * image
    for index in na.ndindex(shape_stencil):
        contribution = image * kernel[index]
        for axis_grid, axis_stencil in axis.items():
            offset = index[axis_stencil] - shape_stencil[axis_stencil] // 2
            contribution = _shift(contribution, axis_grid, offset)
        result = result + contribution
    return result


def _kernel(shape: dict[str, int], seed: int = 2) -> na.ScalarArray:
    """A random kernel of the given shape."""
    return na.random.uniform(0, 1, shape_random=shape, seed=seed)


shape_kernel = dict(kernel_x=3, kernel_y=5)


@pytest.mark.parametrize(
    argnames="kernel,axis",
    argvalues=[
        (_kernel(shape_kernel), axis_kernel),
        (_kernel(shape_kernel), dict(x_new="kernel_y", y_new="kernel_x")),
        (_kernel(dict(kernel_x=4, kernel_y=2)), axis_kernel),
        (_kernel(dict(kernel_x=3)), dict(x_new="kernel_x")),
        (_kernel(shape_kernel | dict(channel=2)), axis_kernel),
        (_kernel(shape_kernel | dict(x_new=24)), axis_kernel),
        (_kernel(shape_kernel | dict(channel=2, y_new=22)), axis_kernel),
        (_kernel(shape_kernel | dict(channel=1)), axis_kernel),
        (_kernel(shape_kernel) * u.dimensionless_unscaled, axis_kernel),
    ],
    ids=[
        "centered",
        "axes swapped",
        "even lengths",
        "one axis",
        "per channel",
        "varying along x",
        "per channel varying along y",
        "length one",
        "dimensionless quantity",
    ],
)
def test_convolve_weights(
    weights_rotated: tuple[na.AbstractScalar, dict[str, int], dict[str, int]],
    kernel: na.ScalarArray,
    axis: dict[str, str],
) -> None:
    """Convolving the weights is the same as convolving what they produce."""
    result = na.regridding.convolve_weights(weights_rotated, kernel, axis)

    assert result[0].shape == weights_rotated[0].shape
    assert list(result[1].items()) == list(weights_rotated[1].items())
    assert list(result[2].items()) == list(weights_rotated[2].items())

    actual = na.regridding.regrid_from_weights(*result, values_input=values_rotated)
    expected = _convolve_reference(_image(weights_rotated), na.value(kernel), axis)

    assert np.allclose(actual, expected, rtol=1e-12, atol=1e-15)


def test_convolve_weights_percent(
    weights_rotated: tuple[na.AbstractScalar, dict[str, int], dict[str, int]],
) -> None:
    """A kernel in a dimensionless unit other than one is scaled to one."""
    kernel = _kernel(shape_kernel)

    result = na.regridding.convolve_weights(
        weights_rotated,
        100 * kernel * u.percent,
        axis_kernel,
    )

    actual = na.regridding.regrid_from_weights(*result, values_input=values_rotated)
    expected = _convolve_reference(_image(weights_rotated), kernel, axis_kernel)
    assert np.allclose(actual, expected, rtol=1e-12, atol=1e-15)


@pytest.mark.parametrize(
    argnames="kernel",
    argvalues=[
        na.ScalarArray(np.array([0.25, 0.5, 0.25]), axes="kernel"),
        _kernel(dict(kernel=25)),
    ],
    ids=["narrow", "wider than the grid"],
)
def test_convolve_weights_1d(kernel: na.ScalarArray) -> None:
    """
    A kernel with one axis convolves one-dimensional weights, including one
    wide enough to spread some of the light entirely off the output grid.
    """
    x_in = na.linspace(-1, 1, axis="x", num=21)
    x_out = na.linspace(-1.1, 1.1, axis="x_new", num=12)
    weights = na.regridding.weights(x_in, x_out, method="conservative")
    axis = dict(x_new="kernel")
    values = na.random.uniform(0, 1, shape_random=dict(x=20), seed=3)

    result = na.regridding.convolve_weights(weights, kernel, axis)

    actual = na.regridding.regrid_from_weights(*result, values_input=values)
    expected = _convolve_reference(
        image=na.regridding.regrid_from_weights(*weights, values_input=values),
        kernel=kernel,
        axis=axis,
    )
    assert np.allclose(actual, expected, rtol=1e-12, atol=1e-15)


def test_convolve_weights_new_axis(
    weights_rotated: tuple[na.AbstractScalar, dict[str, int], dict[str, int]],
) -> None:
    """A kernel which varies along an axis the weights lack adds that axis."""
    kernels = [_kernel(shape_kernel, seed=seed) for seed in (5, 6, 7)]
    kernel = np.stack(kernels, axis="wavelength")

    result = na.regridding.convolve_weights(weights_rotated, kernel, axis_kernel)

    assert result[0].shape == dict(channel=2, wavelength=3)
    assert list(result[1]) == ["channel", "wavelength", "x", "y"]
    assert list(result[2]) == ["channel", "wavelength", "x_new", "y_new"]

    actual = na.regridding.regrid_from_weights(*result, values_input=values_rotated)
    for w, kernel_w in enumerate(kernels):
        expected = _convolve_reference(_image(weights_rotated), kernel_w, axis_kernel)
        assert np.allclose(actual[dict(wavelength=w)], expected, rtol=1e-12, atol=1e-15)


def test_convolve_weights_new_axis_length_one(
    weights_rotated: tuple[na.AbstractScalar, dict[str, int], dict[str, int]],
) -> None:
    """A new axis of length one is added like any other, as broadcasting does."""
    kernel = _kernel(shape_kernel | dict(wavelength=1))

    result = na.regridding.convolve_weights(weights_rotated, kernel, axis_kernel)

    assert result[0].shape == dict(channel=2, wavelength=1)
    assert list(result[1]) == ["channel", "wavelength", "x", "y"]
    assert list(result[2]) == ["channel", "wavelength", "x_new", "y_new"]


def test_convolve_weights_shared_names() -> None:
    """
    When the input and output grids share the names of their axes, a kernel
    varying along one of them varies across the output grid.
    """
    coordinates = na.Cartesian2dVectorArray(x, y)
    weights = na.regridding.weights(
        coordinates_input=coordinates,
        coordinates_output=na.Cartesian2dVectorArray(1.1 * x + 0.01, 1.2 * y + 0.01),
        axis_input=("x", "y"),
        axis_output=("x", "y"),
        method="conservative",
    )
    kernel = _kernel(dict(kernel_x=3, kernel_y=3, x=9))
    axis = dict(x="kernel_x", y="kernel_y")
    values = na.random.uniform(0, 1, shape_random=shape_centers, seed=10)

    result = na.regridding.convolve_weights(weights, kernel, axis)

    actual = na.regridding.regrid_from_weights(*result, values_input=values)
    expected = _convolve_reference(
        image=na.regridding.regrid_from_weights(*weights, values_input=values),
        kernel=kernel,
        axis=axis,
    )
    assert np.allclose(actual, expected, rtol=1e-12, atol=1e-15)


def test_convolve_weights_transpose(
    weights_rotated: tuple[na.AbstractScalar, dict[str, int], dict[str, int]],
) -> None:
    """
    The conservative transpose of the convolved weights is their adjoint:
    the input and output cells have the same area here, so the inner
    products of the forward and the transposed operation agree.
    """
    result = na.regridding.convolve_weights(
        weights_rotated,
        _kernel(shape_kernel),
        axis_kernel,
    )
    transposed = na.regridding.transpose_weights_conservative(
        weights=result,
        coordinates_input=grid_rotated,
        coordinates_output=grid_lattice,
        axis_input=("x", "y"),
        axis_output=axis_rotated,
    )

    image = na.random.uniform(0, 1, shape_random=dict(channel=2, x_new=24, y_new=22), seed=4)

    forward = na.regridding.regrid_from_weights(*result, values_input=values_rotated)
    backward = na.regridding.regrid_from_weights(*transposed, values_input=image)

    assert np.allclose(
        (forward * image).sum(axis_rotated),
        (values_rotated * backward).sum(("x", "y")),
        rtol=1e-12,
    )


def test_convolve_weights_transpose_weights_input() -> None:
    """
    Weights built with `weights_input`, convolved with a kernel which adds
    an axis, transpose with the same `weights_input`.
    """
    weights_input = na.random.uniform(0.5, 1, shape_random=dict(x=16, y=16), seed=8)
    kwargs: dict[str, Any] = dict(
        coordinates_input=grid_rotated,
        coordinates_output=grid_lattice,
        axis_input=("x", "y"),
        axis_output=axis_rotated,
    )
    weights = na.regridding.weights(
        method="conservative",
        weights_input=weights_input,
        **kwargs,
    )

    kernel = _kernel(shape_kernel | dict(wavelength=3))

    result = na.regridding.convolve_weights(weights, kernel, axis_kernel)
    transposed = na.regridding.transpose_weights_conservative(
        result,
        weights_input=weights_input,
        **kwargs,
    )

    assert transposed[0].shape == dict(channel=2, wavelength=3)

    image = na.random.uniform(0, 1, shape_random=dict(x_new=24, y_new=22), seed=9)
    backward = na.regridding.regrid_from_weights(*transposed, values_input=image)
    assert backward.shape == dict(channel=2, wavelength=3, x=16, y=16)

    for w in range(3):
        weights_w = na.regridding.convolve_weights(
            weights,
            kernel[dict(wavelength=w)],
            axis_kernel,
        )
        transposed_w = na.regridding.transpose_weights_conservative(
            weights_w,
            weights_input=weights_input,
            **kwargs,
        )
        expected = na.regridding.regrid_from_weights(*transposed_w, values_input=image)
        assert np.allclose(backward[dict(wavelength=w)], expected, rtol=1e-12, atol=0)


@pytest.mark.parametrize(
    argnames="kernel,axis,error,match",
    argvalues=[
        (_kernel(shape_kernel), dict(x_new="kernel_x", z_new="kernel_y"), ValueError, "not a resampled axis of the output grid"),
        (_kernel(shape_kernel), dict(x_new="kernel_x", channel="kernel_y"), ValueError, "not a resampled axis of the output grid"),
        (_kernel(shape_kernel), dict(x_new="kernel_x", y_new="kernel_z"), ValueError, "has no axis 'kernel_z'"),
        (_kernel(shape_kernel), dict(x_new="kernel_x", y_new="kernel_x"), ValueError, "maps two output axes"),
        (_kernel(dict(x_new=3, kernel_y=5)), dict(x_new="x_new", y_new="kernel_y"), ValueError, "also an axis of the grids"),
        (_kernel(dict(kernel_x=0, kernel_y=5)), axis_kernel, ValueError, "is empty"),
        (_kernel(shape_kernel | dict(x=16)), axis_kernel, ValueError, "resampled axis of the input grid"),
        (_kernel(shape_kernel | dict(x_new=5)), axis_kernel, ValueError, "with 5 elements"),
        (_kernel(shape_kernel | dict(channel=3)), axis_kernel, ValueError, "cannot be broadcast against the weights"),
        (_kernel(shape_kernel) * u.mm, axis_kernel, ValueError, "must be dimensionless"),
        (np.nan * _kernel(shape_kernel), axis_kernel, ValueError, "must be finite"),
        (_kernel(shape_kernel), "x_new", TypeError, "axis must be a dict"),
        (na.UncertainScalarArray(_kernel(shape_kernel), 0.1), axis_kernel, TypeError, "NotImplemented"),
        (na.FunctionArray(na.Cartesian2dVectorArray(0, 0), _kernel(shape_kernel)), axis_kernel, TypeError, "NotImplemented"),
    ],
    ids=[
        "unknown output axis",
        "orthogonal axis",
        "missing kernel axis",
        "kernel axis twice",
        "kernel axis named like a grid axis",
        "empty kernel axis",
        "varying along an input axis",
        "varying along an output axis with the wrong length",
        "orthogonal axis of the wrong length",
        "kernel in mm",
        "not finite",
        "axis not a dict",
        "uncertain",
        "function",
    ],
)
def test_convolve_weights_errors(
    weights_rotated: tuple[na.AbstractScalar, dict[str, int], dict[str, int]],
    kernel: Any,
    axis: Any,
    error: type[Exception],
    match: str,
) -> None:
    with pytest.raises(error, match=match):
        na.regridding.convolve_weights(weights_rotated, kernel, axis)


@pytest.mark.skipif(
    not _cuda_available(),
    reason="a CUDA device is needed to build weights on one",
)
def test_convolve_weights_device_cuda(
    weights_rotated: tuple[na.AbstractScalar, dict[str, int], dict[str, int]],
) -> None:  # pragma: nocover
    """Weights on a device are convolved there, to the same result as the host."""
    import warnings

    from numba.core.errors import NumbaPerformanceWarning

    # the test grid is tiny, which numba flags as an under-used GPU
    warnings.simplefilter("ignore", NumbaPerformanceWarning)

    weights = na.regridding.weights(
        coordinates_input=grid_rotated,
        coordinates_output=grid_lattice,
        axis_input=("x", "y"),
        axis_output=axis_rotated,
        method="conservative",
        device="cuda",
    )
    kernel = _kernel(shape_kernel | dict(channel=2))

    result = na.regridding.convolve_weights(weights, kernel, axis_kernel)

    device = na.regridding.regrid_from_weights(*result, values_input=values_rotated)
    device = na.ScalarArray(np.asarray(device.ndarray.copy_to_host()), axes=device.axes)
    expected = _convolve_reference(_image(weights_rotated), kernel, axis_kernel)
    assert np.allclose(device, expected, rtol=1e-10, atol=1e-12)


velocity = na.ScalarArray(np.array([0, 1, 1.5, 3]), axes="bin")
"""The edges of three bins of different widths, which move `grid_moving`."""

grid_moving = na.Cartesian2dVectorArray(
    x=0.5 * grid_rotated.x + velocity - 0.2,
    y=0.5 * grid_rotated.y + 0.05 * grid_rotated.x * velocity,
)
"""
The grids of `grid_rotated`, at half the size, moving across `grid_lattice` by
a different distance in each bin without leaving it.
"""

kwargs_moving = dict(
    coordinates_input=grid_moving,
    coordinates_output=grid_lattice,
    axis_input=("x", "y"),
    axis_output=axis_rotated,
)
"""The grids of the tests of averaging, with their resampled axes."""

values_moving = na.random.uniform(
    low=0,
    high=1,
    shape_random=dict(channel=2, bin=3, x=16, y=16),
    seed=1,
)


def test_weights_average() -> None:
    """
    The weights averaged along an axis are close to the average of the
    weights in between its elements.
    """
    weights, shape_input, shape_output = na.regridding.weights(
        **kwargs_moving,
        method="conservative",
        axis_average="bin",
    )
    assert weights.shape == dict(channel=2, bin=3)
    assert shape_input == dict(channel=2, bin=3, x=16, y=16)
    assert shape_output == dict(channel=2, bin=3, x_new=24, y_new=22)

    result = na.regridding.regrid_from_weights(
        weights,
        shape_input,
        shape_output,
        values_input=values_moving,
    )
    assert result.shape == dict(channel=2, bin=3, x_new=24, y_new=22)

    lower = grid_moving[dict(bin=slice(None, ~0))]
    upper = grid_moving[dict(bin=slice(1, None))]
    t = (na.arange(0, 20, axis="t") + 0.5) / 20
    expected = na.regridding.regrid(
        **kwargs_moving | dict(coordinates_input=lower + t * (upper - lower)),
        values_input=values_moving,
        method="conservative",
    )
    assert np.allclose(result, expected.mean("t"), atol=0.02)

    # and the same in one step
    result_regrid = na.regridding.regrid(
        **kwargs_moving,
        values_input=values_moving,
        method="conservative",
        axis_average="bin",
    )
    assert np.all(result_regrid == result)


@pytest.mark.parametrize(
    argnames="coordinates_output",
    argvalues=[
        grid_lattice.explicit,
        grid_lattice + na.ScalarArray(np.array([0, 0.5, 1]), axes="bin"),
    ],
)
@pytest.mark.parametrize(
    argnames="weights_input",
    argvalues=[
        None,
        1 + na.random.uniform(0, 1, shape_random=dict(x=16, y=16), seed=2),
        1 + na.random.uniform(0, 1, shape_random=dict(y=16, bin=3), seed=3),
    ],
)
def test_transpose_weights_conservative_average(
    coordinates_output: na.AbstractCartesian2dVectorArray,
    weights_input: None | na.AbstractScalar,
) -> None:
    """The conservative transpose of averaged weights returns what they gave."""
    kwargs = kwargs_moving | dict(
        coordinates_output=coordinates_output,
        weights_input=weights_input,
        axis_average="bin",
    )
    weights = na.regridding.weights(**kwargs, method="conservative")
    images = na.regridding.regrid_from_weights(*weights, values_input=values_moving)
    transposed = na.regridding.transpose_weights_conservative(weights, **kwargs)
    assert transposed[1] == weights[2]
    assert transposed[2] == weights[1]

    result = na.regridding.regrid_from_weights(*transposed, values_input=images)
    assert result.shape == values_moving.shape

    # a uniform scene comes back as it was, away from its edges
    uniform = na.regridding.regrid_from_weights(
        *weights,
        values_input=na.ScalarArray.ones(values_moving.shape),
    )
    result = na.regridding.regrid_from_weights(*transposed, values_input=uniform)
    if weights_input is None:
        assert np.allclose(result[dict(x=8, y=8)], 1, atol=1e-3)


def test_transpose_weights_conservative_average_one_interval() -> None:
    """One interval to average over can be used for every element of the output."""
    weights_input = 1 + na.random.uniform(0, 1, shape_random=dict(bin=5), seed=4)
    kwargs = kwargs_moving | dict(
        coordinates_input=grid_moving[dict(bin=slice(None, 2))],
        coordinates_output=grid_lattice + na.linspace(0, 1, axis="bin", num=5),
        weights_input=weights_input,
        axis_average="bin",
    )
    weights = na.regridding.weights(**kwargs, method="conservative")
    assert weights[0].shape == dict(channel=2, bin=5)
    assert weights[1] == dict(channel=2, bin=5, x=16, y=16)
    assert weights[2] == dict(channel=2, bin=5, x_new=24, y_new=22)

    transposed = na.regridding.transpose_weights_conservative(weights, **kwargs)
    assert transposed[1] == weights[2]
    assert transposed[2] == weights[1]

    # a uniform scene comes back as it was, away from its edges
    uniform = na.regridding.regrid_from_weights(
        *weights,
        values_input=na.ScalarArray.ones(weights[1]),
    )
    result = na.regridding.regrid_from_weights(*transposed, values_input=uniform)
    assert np.allclose(result[dict(x=8, y=8)], 1, atol=1e-3)


@pytest.mark.parametrize("axis_average", [None, "bin"])
def test_weights_lattice_stored_order(axis_average: None | str) -> None:
    """A lattice is the same grid whichever order its axes are stored in."""
    shape = grid_lattice.shape
    flipped = grid_lattice.broadcast_to({a: shape[a] for a in reversed(shape)})
    assert tuple(flipped.shape) == axis_rotated[::-1]

    kwargs = kwargs_moving | dict(method="conservative", axis_average=axis_average)
    if axis_average is None:
        kwargs["coordinates_input"] = grid_moving[dict(bin=slice(None, ~0))]

    expected = na.regridding.regrid(**kwargs, values_input=values_moving)
    result = na.regridding.regrid(
        **kwargs | dict(coordinates_output=flipped),
        values_input=values_moving,
    )
    assert np.all(result == expected)


@pytest.mark.parametrize(
    argnames="kwargs,match",
    argvalues=[
        (dict(axis_average="x"), "not resampled"),
        (dict(axis_average="missing"), "not resampled"),
        (dict(axis_average="bin", method="multilinear"), "conservative method"),
    ],
)
def test_weights_average_invalid(kwargs: dict[str, Any], match: str) -> None:
    """Weights can only be averaged along an axis which is not resampled."""
    with pytest.raises(ValueError, match=match):
        na.regridding.weights(**kwargs_moving | dict(method="conservative") | kwargs)


def test_weights_average_1d() -> None:
    """Scalar grids cannot be averaged, since they have one resampled axis."""
    kwargs = dict(
        coordinates_input=x + velocity,
        coordinates_output=x_new,
        axis_input="x",
        axis_output="x_new",
    )
    with pytest.raises(ValueError, match="two resampled axes"):
        na.regridding.weights(**kwargs, method="conservative", axis_average="bin")

    weights = na.regridding.weights(**kwargs, method="conservative")
    with pytest.raises(ValueError, match="two resampled axes"):
        na.regridding.transpose_weights_conservative(
            tuple(w[dict(bin=slice(1, None))] if i == 0 else w for i, w in enumerate(weights)),
            **kwargs,
            axis_average="bin",
        )
