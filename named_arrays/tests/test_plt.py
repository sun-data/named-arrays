import pytest
import numpy as np
import matplotlib.axes
import matplotlib.animation
import matplotlib.cm
import matplotlib.collections
import matplotlib.colors
import matplotlib.figure
import matplotlib.image
import matplotlib.layout_engine
import matplotlib.lines
import matplotlib.patches
import matplotlib.text
import matplotlib.units
import matplotlib.pyplot as plt
import mpl_toolkits.mplot3d.art3d
import astropy.units as u
import astropy.visualization
import named_arrays as na

_num_t = 11
_num_w = 12
_num_x = 13
_num_y = 14


@pytest.mark.parametrize(
    argnames="y",
    argvalues=[
        2,
    ],
)
@pytest.mark.parametrize(
    argnames="ax",
    argvalues=[
        None,
        na.plt.subplots(ncols=3)[1]
    ]
)
def test_axhline(
    y: float | na.AbstractScalar,
    ax: None | matplotlib.axes.Axes | na.AbstractScalar,
):
    result = na.plt.axhline(
        y=y,
        ax=ax,
    )

    for r in result.ndarray.flat:
        assert isinstance(r, plt.Line2D)


@pytest.mark.parametrize(
    argnames="x",
    argvalues=[
        2,
    ],
)
@pytest.mark.parametrize(
    argnames="ax",
    argvalues=[
        None,
        na.plt.subplots(ncols=3)[1]
    ]
)
def test_axvline(
    x: float | na.AbstractScalar,
    ax: None | matplotlib.axes.Axes | na.AbstractScalar,
):
    result = na.plt.axvline(
        x=x,
        ax=ax,
    )

    for r in result.ndarray.flat:
        assert isinstance(r, plt.Line2D)


@pytest.mark.parametrize(
    argnames="ymin",
    argvalues=[
        2,
    ],
)
@pytest.mark.parametrize(
    argnames="ymax",
    argvalues=[
        3,
    ],
)
@pytest.mark.parametrize(
    argnames="ax",
    argvalues=[
        None,
        na.plt.subplots(ncols=3)[1]
    ]
)
def test_axhspan(
    ymin: float | na.AbstractScalar,
    ymax: float | na.AbstractScalar,
    ax: None | matplotlib.axes.Axes | na.AbstractScalar,
):
    result = na.plt.axhspan(
        ymin=ymin,
        ymax=ymax,
        ax=ax,
    )

    for r in result.ndarray.flat:
        assert isinstance(r, plt.Rectangle)


@pytest.mark.parametrize(
    argnames="xmin",
    argvalues=[
        2,
    ],
)
@pytest.mark.parametrize(
    argnames="xmax",
    argvalues=[
        3,
    ],
)
@pytest.mark.parametrize(
    argnames="ax",
    argvalues=[
        None,
        na.plt.subplots(ncols=3)[1]
    ]
)
def test_axvspan(
    xmin: float | na.AbstractScalar,
    xmax: float | na.AbstractScalar,
    ax: None | matplotlib.axes.Axes | na.AbstractScalar,
):
    result = na.plt.axvspan(
        xmin=xmin,
        xmax=xmax,
        ax=ax,
    )

    for r in result.ndarray.flat:
        assert isinstance(r, plt.Rectangle)


@pytest.mark.parametrize(
    argnames="text",
    argvalues=[
        "foo",
    ],
)
@pytest.mark.parametrize(
    argnames="xy,xytext,components",
    argvalues=[
        (
            na.Cartesian2dVectorArray(1, 1),
            None,
            None,
        ),
        (
            na.Cartesian2dVectorArray(1, 1),
            na.Cartesian2dVectorArray(2, 1),
            None,
        ),
        (
            na.Cartesian2dVectorArray(na.Cartesian2dVectorArray(1, 2), 1),
            None,
            ("x.y", "y"),
        ),
    ],
)
def test_annotate(
    text: str | na.AbstractScalarArray,
    xy: na.AbstractVectorArray,
    xytext: None | na.AbstractVectorArray,
    components: None | tuple[str, str],
):

    fig, ax = plt.subplots()

    result = na.plt.annotate(
        text=text,
        xy=xy,
        xytext=xytext,
        components=components,
    )

    for element in result.ndarray.flat:
        assert isinstance(element, matplotlib.text.Annotation)
        assert element.arrow_patch is None

    plt.close(fig)


@pytest.mark.parametrize(
    argnames="arrowprops,has_arrow",
    argvalues=[
        (None, False),
        (dict(), True),
        (dict(arrowstyle="->"), True),
    ],
)
def test_annotate_arrowprops(
    arrowprops: None | dict,
    has_arrow: bool,
) -> None:
    """As in matplotlib, an arrow is drawn unless `arrowprops` is `None`."""
    fig, ax = plt.subplots()

    result = na.plt.annotate(
        text="text",
        xy=na.Cartesian2dVectorArray(
            x=na.linspace(0.25, 0.75, axis="x", num=3),
            y=0.5,
        ),
        xytext=na.Cartesian2dVectorArray(0.75, 0.75),
        ax=ax,
        arrowprops=arrowprops,
    )

    for element in result.ndarray.flat:
        assert (element.arrow_patch is not None) == has_arrow

    plt.close(fig)


@pytest.mark.parametrize(
    argnames="x,y",
    argvalues=[
        (1, 2),
        (1.0, 2.0),
        (1 * u.mm, 2 * u.mm),
        (na.ScalarArray(1), 2),
    ],
)
def test_text_plain_coordinates(
    x: float | u.Quantity | na.AbstractScalar,
    y: float | u.Quantity | na.AbstractScalar,
):
    """The coordinates of a text need not be named arrays."""
    fig, ax = plt.subplots()

    result = na.plt.text(x, y, "foo", ax=ax)

    assert isinstance(result, na.ScalarArray)
    assert isinstance(result[dict()].ndarray, matplotlib.text.Text)

    plt.close(fig)


@pytest.mark.parametrize(
    argnames="a,b,components",
    argvalues=[
        (
            na.Cartesian2dVectorArray(0.2, 0.5) * u.mm,
            na.Cartesian2dVectorArray(0.8, 0.5) * u.mm,
            None,
        ),
        (
            na.Cartesian2dVectorArray(
                x=na.linspace(0.1, 0.5, axis="d", num=3),
                y=0.2,
            ) * u.mm,
            na.Cartesian2dVectorArray(
                x=0.9,
                y=na.linspace(0.4, 0.9, axis="d", num=3),
            ) * u.mm,
            None,
        ),
        (
            na.Cartesian2dVectorArray(na.Cartesian2dVectorArray(0.2, 0.3), 0.5) * u.mm,
            na.Cartesian2dVectorArray(na.Cartesian2dVectorArray(0.8, 0.7), 0.5) * u.mm,
            ("x.y", "y"),
        ),
    ],
)
@pytest.mark.parametrize(
    argnames="offset",
    argvalues=[
        0,
        0.0 * u.mm,
        0.15 * u.mm,
        na.ScalarArray(np.array([0.1, -0.1, 0.1]), axes="d") * u.mm,
    ],
)
@pytest.mark.parametrize(
    argnames="label",
    argvalues=[
        None,
        "foo",
    ],
)
@pytest.mark.parametrize(
    argnames="rotate",
    argvalues=[
        True,
        False,
    ],
)
def test_dimension(
    a: na.AbstractCartesian2dVectorArray,
    b: na.AbstractCartesian2dVectorArray,
    components: None | tuple[str, str],
    offset: float | na.AbstractScalar,
    label: None | str,
    rotate: bool,
):
    fig, ax = plt.subplots()

    result = na.plt.dimension(
        a=a,
        b=b,
        offset=offset,
        label=label,
        rotate=rotate,
        components=components,
        ax=ax,
    )

    for element in result.ndarray.flat:
        assert isinstance(element, matplotlib.text.Annotation)

    plt.close(fig)


def test_dimension_default_ax():
    fig, ax = plt.subplots()

    result = na.plt.dimension(
        a=na.Cartesian2dVectorArray(0.2, 0.5),
        b=na.Cartesian2dVectorArray(0.8, 0.5),
    )

    for element in result.ndarray.flat:
        assert isinstance(element, matplotlib.text.Annotation)

    plt.close(fig)


@pytest.mark.parametrize(
    argnames="along,b,offset,expected_line,expected_extension_a,expected_extension_b",
    argvalues=[
        (
            "x",
            na.Cartesian2dVectorArray(1, 0.5),
            1,
            [[0, 1], [1, 1]],
            [[0, 0.1], [0, 1]],
            [[1, 0.6], [1, 1]],
        ),
        (
            "y",
            na.Cartesian2dVectorArray(0.5, 1),
            1,
            [[-1, 0], [-1, 1]],
            [[-0.15, 0], [-1, 0]],
            [[0.35, 1], [-1, 1]],
        ),
        (
            "x",
            na.Cartesian2dVectorArray(1, 5),
            1,
            [[0, 1], [1, 1]],
            [[0, 0.4], [0, 1]],
            [[1, 4.6], [1, 1]],
        ),
        (
            "x",
            na.Cartesian2dVectorArray(1, 0.95),
            1,
            [[0, 1], [1, 1]],
            [[0, 0.1], [0, 1]],
            [[1, 1], [1, 1]],
        ),
        (
            "y",
            na.Cartesian2dVectorArray(0.5, 1),
            0,
            [[0, 0], [0, 1]],
            [[0, 0], [0, 0]],
            [[0.45, 1], [0, 1]],
        ),
    ],
)
def test_dimension_along(
    along: str,
    b: na.Cartesian2dVectorArray,
    offset: float,
    expected_line: list,
    expected_extension_a: list,
    expected_extension_b: list,
) -> None:
    """
    Dimensioned along one component, only the distance along it is measured,
    the dimension line is parallel to it at the offset from `a`, and each
    point is joined to the line by an extension line of its own length,
    which starts the same gap from each point, a fraction of the longer one,
    but no further than the dimension line.
    """
    fig, ax = plt.subplots()

    result = na.plt.dimension(
        a=na.Cartesian2dVectorArray(0, 0),
        b=b,
        offset=offset,
        along=along,
        gap=0.1,
        ax=ax,
    )

    annotation = result[dict()].ndarray
    line = np.array([annotation.xy, annotation.xyann])
    assert np.allclose(line, expected_line)

    extension_a, extension_b = ax.lines
    assert np.allclose(extension_a.get_xydata(), expected_extension_a)
    assert np.allclose(extension_b.get_xydata(), expected_extension_b)

    (label,) = ax.texts[1:]
    assert label.get_text() == "1.00"

    plt.close(fig)


def test_dimension_along_components() -> None:
    """The component dimensioned along is named as the vectors name it."""
    fig, ax = plt.subplots()

    result = na.plt.dimension(
        a=na.Cartesian3dVectorArray(0, 7, 0),
        b=na.Cartesian3dVectorArray(0.5, 7, 2),
        offset=1,
        components=("z", "x"),
        along="z",
        ax=ax,
    )

    annotation = result[dict()].ndarray
    line = np.array([annotation.xy, annotation.xyann])
    assert np.allclose(line, [[0, 1], [2, 1]])

    plt.close(fig)


def test_dimension_along_invalid() -> None:
    fig, ax = plt.subplots()

    with pytest.raises(ValueError, match="must be one of the plotted components"):
        na.plt.dimension(
            a=na.Cartesian2dVectorArray(0, 0),
            b=na.Cartesian2dVectorArray(1, 1),
            along="z",
            ax=ax,
        )

    plt.close(fig)


@pytest.mark.parametrize(
    argnames="b,along",
    argvalues=[
        (na.Cartesian2dVectorArray(0, 0), None),
        (na.Cartesian2dVectorArray(0, 1), "x"),
        (na.Cartesian2dVectorArray(1, 0), "y"),
    ],
)
def test_dimension_zero(
    b: na.Cartesian2dVectorArray,
    along: None | str,
) -> None:
    """A distance of zero has no direction to dimension it in."""
    fig, ax = plt.subplots()

    with pytest.raises(ValueError, match="must not be zero"):
        na.plt.dimension(
            a=na.Cartesian2dVectorArray(0, 0),
            b=b,
            offset=0.1,
            along=along,
            ax=ax,
        )

    plt.close(fig)


def test_dimension_kwargs() -> None:
    """
    The aliases of matplotlib replace the defaults they stand for, rather
    than conflicting with them.
    """
    fig, ax = plt.subplots()

    na.plt.dimension(
        a=na.Cartesian2dVectorArray(0, 0),
        b=na.Cartesian2dVectorArray(1, 0),
        offset=0.1,
        ax=ax,
        kwargs_extension=dict(lw=3),
        kwargs_text=dict(ha="left"),
        c="red",
    )

    for extension in ax.lines:
        assert matplotlib.colors.same_color(extension.get_color(), "red")
        assert extension.get_linewidth() == 3

    annotation, label = ax.texts
    assert matplotlib.colors.same_color(annotation.get_color(), "red")
    assert matplotlib.colors.same_color(label.get_color(), "red")
    assert label.get_horizontalalignment() == "left"

    plt.close(fig)


@pytest.mark.parametrize(
    argnames="center,radius,radius_inner,components",
    argvalues=[
        (na.Cartesian2dVectorArray(0.5, 0.5), 0.3, 0, None),
        (
            na.Cartesian2dVectorArray(
                x=na.linspace(0.2, 0.8, axis="d", num=3),
                y=0.5,
            ) * u.mm,
            0.3 * u.mm,
            0.1 * u.mm,
            None,
        ),
        (
            na.Cartesian3dVectorArray(0.5, 0.2, 0.5) * u.mm,
            0.3 * u.mm,
            0,
            ("x", "z"),
        ),
    ],
)
@pytest.mark.parametrize(
    argnames="angle_b,degrees",
    argvalues=[
        (30 * u.deg, 30),
        (np.pi / 6, 30),
        (
            na.linspace(10, 50, axis="d", num=3) * u.deg,
            na.linspace(10, 50, axis="d", num=3),
        ),
    ],
)
@pytest.mark.parametrize(
    argnames="label",
    argvalues=[
        None,
        "foo",
    ],
)
def test_dimension_angular(
    center: na.AbstractCartesian2dVectorArray | na.AbstractCartesian3dVectorArray,
    radius: float | u.Quantity,
    radius_inner: float | u.Quantity,
    components: None | tuple[str, str],
    angle_b: float | u.Quantity | na.AbstractScalar,
    degrees: float | na.AbstractScalar,
    label: None | str,
) -> None:
    """
    The arc is drawn around the center, in the plotted components, with and
    without units, for each element of an array, and the default label is
    the size of the angle in degrees, whether or not the angles have units.
    """
    fig, ax = plt.subplots()

    angle_a = 0
    num = 11

    result = na.plt.dimension_angular(
        center=center,
        radius=radius,
        angle_a=angle_a,
        angle_b=angle_b,
        radius_inner=radius_inner,
        label=label,
        num=num,
        components=components,
        ax=ax,
    )

    if components is None:
        components = ("x", "y")
    components_center = center.cartesian_nd.components
    vertex = na.Cartesian2dVectorArray(
        x=components_center[components[0]],
        y=components_center[components[1]],
    )
    angle = na.linspace(angle_a, angle_b, axis="arc", num=num)
    arc = vertex + radius * na.Cartesian2dVectorArray(np.cos(angle), np.sin(angle))
    unit = na.unit_normalized(arc)

    for index in na.ndindex(result.shape):
        line = result[index].ndarray
        assert isinstance(line, matplotlib.lines.Line2D)
        xy = line.get_xydata()
        expected = arc[index]
        assert np.allclose(xy[:, 0] * unit, expected.x.ndarray)
        assert np.allclose(xy[:, 1] * unit, expected.y.ndarray)

    labels = ax.texts[-result.ndarray.size :]
    for index, text in zip(na.ndindex(result.shape), labels):
        if label is None:
            size = na.as_named_array(degrees)[index].ndarray
            expected_label = f"{size:.1f}{u.deg:latex_inline}"
        else:
            expected_label = label
        assert text.get_text() == expected_label

    plt.close(fig)


def test_dimension_angular_geometry() -> None:
    """
    The arc runs around the center at the radius from one angle to the
    other, the extension lines run from a gap beyond the component out to
    the arc, an arrowhead sits at each end of the arc, and the default label
    is the size of the angle in degrees.
    """
    fig, ax = plt.subplots()

    center = np.array([0.3, 0.2])
    radius = 0.5
    radius_inner = 0.2
    gap = 0.1
    angle_a = 10
    angle_b = 40
    num = 101

    result = na.plt.dimension_angular(
        center=na.Cartesian2dVectorArray(*center),
        radius=radius,
        angle_a=angle_a * u.deg,
        angle_b=angle_b * u.deg,
        radius_inner=radius_inner,
        gap=gap,
        num=num,
        ax=ax,
    )

    def point(r: float, angle: float | np.ndarray) -> np.ndarray:
        """A point at a distance and direction from the center."""
        angle = np.deg2rad(angle)
        return center + r * np.stack([np.cos(angle), np.sin(angle)], axis=-1)

    arc = result[dict()].ndarray
    expected_arc = point(radius, np.linspace(angle_a, angle_b, num))
    assert np.allclose(arc.get_xydata(), expected_arc)

    extension_a, extension_b = (line for line in ax.lines if line is not arc)
    radius_start = radius_inner + gap * (radius - radius_inner)
    for extension, angle in [(extension_a, angle_a), (extension_b, angle_b)]:
        expected = np.stack([point(radius_start, angle), point(radius, angle)])
        assert np.allclose(extension.get_xydata(), expected)

    *arrowheads, label = ax.texts
    assert np.allclose(arrowheads[0].xy, expected_arc[0])
    assert np.allclose(arrowheads[0].xyann, expected_arc[1])
    assert np.allclose(arrowheads[1].xy, expected_arc[-1])
    assert np.allclose(arrowheads[1].xyann, expected_arc[-2])

    assert label.get_text() == f"30.0{u.deg:latex_inline}"
    assert np.allclose(label.get_position(), point(radius, (angle_a + angle_b) / 2))

    plt.close(fig)


def test_dimension_angular_kwargs() -> None:
    """
    The aliases of matplotlib replace the defaults they stand for, rather
    than conflicting with them, and the arrowheads are drawn like the arc.
    """
    fig, ax = plt.subplots()

    result = na.plt.dimension_angular(
        center=na.Cartesian2dVectorArray(0.5, 0.5),
        radius=0.3,
        angle_a=0 * u.deg,
        angle_b=30 * u.deg,
        ax=ax,
        kwargs_extension=dict(c="blue", lw=3),
        kwargs_dimension=dict(c="red", lw=2, alpha=0.3, zorder=10),
        kwargs_text=dict(ha="left"),
    )

    arc = result[dict()].ndarray
    assert matplotlib.colors.same_color(arc.get_color(), "red")
    assert arc.get_linewidth() == 2
    assert arc.get_alpha() == 0.3
    assert arc.get_zorder() == 10

    extensions = [line for line in ax.lines if line is not arc]
    assert len(extensions) == 2
    for extension in extensions:
        assert matplotlib.colors.same_color(extension.get_color(), "blue")
        assert extension.get_linewidth() == 3

    *arrowheads, label = ax.texts
    assert len(arrowheads) == 2
    for arrowhead in arrowheads:
        arrow = arrowhead.arrow_patch
        assert matplotlib.colors.same_color(arrow.get_edgecolor(), (1, 0, 0, 0.3))
        assert arrow.get_linewidth() == 2
        assert arrow.get_alpha() == 0.3
        assert arrowhead.get_zorder() == 10

    assert label.get_horizontalalignment() == "left"

    plt.close(fig)


@pytest.mark.parametrize("num", [1, 2])
def test_dimension_angular_num_invalid(num: int) -> None:
    with pytest.raises(ValueError, match="must be at least 3"):
        na.plt.dimension_angular(
            center=na.Cartesian2dVectorArray(0.5, 0.5),
            radius=0.3,
            angle_a=0 * u.deg,
            angle_b=30 * u.deg,
            num=num,
        )


def test_dimension_angular_default_ax() -> None:
    fig, ax = plt.subplots()

    result = na.plt.dimension_angular(
        center=na.Cartesian2dVectorArray(0.5, 0.5),
        radius=0.3,
        angle_a=0 * u.deg,
        angle_b=30 * u.deg,
    )

    for element in result.ndarray.flat:
        assert isinstance(element, matplotlib.lines.Line2D)

    plt.close(fig)


@pytest.mark.parametrize(
    argnames="W",
    argvalues=[
        na.linspace(-1, 1, axis="w", num=_num_w) * u.mm,
    ],
)
@pytest.mark.parametrize(
    argnames="X",
    argvalues=[
        na.linspace(-2, 2, axis="x", num=_num_x),
    ],
)
@pytest.mark.parametrize(
    argnames="Y",
    argvalues=[
        na.linspace(-1, 1, axis="y", num=_num_y),
    ],
)
@pytest.mark.parametrize(
    argnames="C",
    argvalues=[
        na.random.uniform(-1, 1, shape_random=dict(w=_num_w, x=_num_x, y=_num_y)),
    ],
)
def test_rgbmesh(
    W: na.AbstractScalar,
    X: na.AbstractScalar,
    Y: na.AbstractScalar,
    C: na.AbstractScalar,
):
    result_1 = na.plt.rgbmesh(
        W,
        X,
        Y,
        C=C,
        axis_wavelength="w",
    )
    result_2 = na.plt.rgbmesh(
        W,
        na.Cartesian2dVectorArray(X, Y),
        C=C,
        axis_wavelength="w",
    )
    result_3 = na.plt.rgbmesh(
        na.SpectralPositionalVectorArray(
            wavelength=W,
            position=na.Cartesian2dVectorArray(X, Y),
        ),
        C=C,
        axis_wavelength="w",
    )
    result_4 = na.plt.rgbmesh(
        C=na.FunctionArray(
            inputs=na.SpectralPositionalVectorArray(
                wavelength=W,
                position=na.Cartesian2dVectorArray(X, Y),
            ),
            outputs=C,
        ),
        axis_wavelength="w",
    )

    assert np.all(result_1 == result_2)
    assert np.all(result_1 == result_3)
    assert np.all(result_1 == result_4)


@pytest.mark.parametrize(
    argnames="t,x,y,C,axis_time,ax",
    argvalues=[
        (
            na.random.uniform(-1, 1, shape_random=dict(t=_num_t)),
            na.linspace(-2, 2, axis="x", num=_num_x),
            na.linspace(-1, 1, axis="y", num=_num_y),
            na.random.uniform(-1, 1, shape_random=dict(t=_num_t, x=_num_x, y=_num_y)),
            "t",
            None,
        ),
        (
            na.random.uniform(-1, 1, shape_random=dict(t=_num_t, c=2)),
            na.linspace(-2, 2, axis="x", num=_num_x),
            na.linspace(-1, 1, axis="y", num=_num_y),
            na.random.uniform(-1, 1, shape_random=dict(t=_num_t, x=_num_x, y=_num_y)),
            "t",
            na.plt.subplots(axis_rows="c", nrows=2)[1],
        ),
    ],
)
def test_pcolormovie(
    t: na.AbstractArray,
    x: na.AbstractArray,
    y: na.AbstractArray,
    C: na.AbstractScalarArray,
    axis_time: str,
    ax: None | matplotlib.axes.Axes | na.AbstractArray,
):
    result = na.plt.pcolormovie(
        t, x, y,
        C=C,
        axis_time=axis_time,
        ax=ax,
    )
    assert isinstance(result, matplotlib.animation.FuncAnimation)
    assert isinstance(result.to_jshtml(), str)


class _WriterBounds(matplotlib.animation.AbstractMovieWriter):
    """
    A movie writer which records where the axes of the figure are in each
    frame, and the extent of everything drawn, instead of saving the frame.
    """

    def setup(
        self,
        fig: matplotlib.figure.Figure,
        outfile: str,
        dpi: None | float = None,
    ) -> None:
        """Start a new list of the frames."""
        super().setup(fig, outfile, dpi=dpi)
        self.bounds = []
        self.extents = []

    def grab_frame(self, **savefig_kwargs: object) -> None:
        """Draw the frame and record where the axes are and what it covers."""
        self.fig.draw_without_rendering()
        renderer = self.fig.canvas.get_renderer()
        self.bounds.append(_bounds(self.fig))
        self.extents.append(self.fig.get_tightbbox(renderer).bounds)

    def finish(self) -> None:
        """Nothing to save."""


def _bounds(fig: matplotlib.figure.Figure) -> np.ndarray:
    """Where each axes of a figure is, as fractions of the figure."""
    return np.array([ax.get_position().bounds for ax in fig.axes])


def _movie(
    num_t: int = 3,
) -> tuple[na.AbstractScalar, na.AbstractScalar, na.AbstractScalar, na.AbstractScalar]:
    """The times, coordinates and data of a random movie."""
    t = na.linspace(-1, 1, axis="t", num=num_t) * u.s
    x = na.linspace(-155, 155, axis="x", num=_num_x) * u.arcsec
    y = na.linspace(-154, 166, axis="y", num=_num_y) * u.arcsec
    C = na.random.uniform(-1, 1, shape_random=dict(t=num_t, x=_num_x, y=_num_y))
    return t, x, y, C


def _assert_still(writer: _WriterBounds) -> None:
    """Assert that the axes are in the same place in every frame."""
    for bounds in writer.bounds:
        assert np.allclose(bounds, writer.bounds[0], rtol=0, atol=1e-6)


def _assert_inside(writer: _WriterBounds) -> None:
    """Assert that nothing in any frame is drawn past the edges of the figure."""
    width, height = writer.fig.get_size_inches()
    for x0, y0, w, h in writer.extents:
        assert x0 >= 0
        assert y0 >= 0
        assert x0 + w <= width
        assert y0 + h <= height


@pytest.mark.parametrize(
    argnames="layout",
    argvalues=[
        "constrained",
        "compressed",
        "tight",
        None,
    ],
)
def test_pcolormovie_still(layout: None | str) -> None:
    t, x, y, C = _movie(num_t=4)
    fig, ax = plt.subplots(figsize=(5.5, 6.2), layout=layout)
    ax.set_aspect("equal")
    ax.set_xlabel("x")
    ax.set_ylabel("y")
    fig.colorbar(
        matplotlib.cm.ScalarMappable(),
        ax=ax,
        location="top",
        label="colorbar",
    )
    ani = na.plt.pcolormovie(t, x, y, C=C, axis_time="t", ax=ax)
    writer = _WriterBounds()
    ani.save("unused", writer=writer)
    plt.close(fig)
    assert len(writer.bounds) == t.shape["t"]
    _assert_still(writer)
    if layout is not None:
        _assert_inside(writer)


@pytest.mark.parametrize(
    argnames="layout",
    argvalues=[
        "constrained",
        "tight",
    ],
)
def test_pcolormovie_growing_labels(layout: str) -> None:
    t, x, y, C = _movie(num_t=4)
    scale = 10 ** (t / u.s + 1)
    fig, ax = plt.subplots(figsize=(4, 3), layout=layout)
    ani = na.plt.pcolormovie(t, x * scale, y * scale, C=C, axis_time="t", ax=ax)
    writer = _WriterBounds()
    ani.save("unused", writer=writer)
    plt.close(fig)
    assert len(writer.bounds) == t.shape["t"]
    _assert_inside(writer)


def test_pcolormovie_init_func() -> None:
    t, x, y, C = _movie()
    fig, ax = plt.subplots(constrained_layout=True)
    ax.set_aspect("equal")
    called = []

    def init_func() -> list:
        """
        Record how many meshes are on the axes,
        where the axes are,
        and the layout engine of the figure, when called.
        """
        called.append((len(ax.collections), _bounds(fig), fig.get_layout_engine()))
        return []

    ani = na.plt.pcolormovie(
        t, x, y,
        C=C,
        axis_time="t",
        ax=ax,
        kwargs_animation=dict(init_func=init_func),
    )
    writer = _WriterBounds()
    ani.save("unused", writer=writer)
    plt.close(fig)
    assert len(called) == 1
    num_meshes, bounds, engine = called[0]
    assert num_meshes == 1
    assert np.allclose(bounds, writer.bounds[0], rtol=0, atol=1e-6)
    assert isinstance(engine, matplotlib.layout_engine.ConstrainedLayoutEngine)


def test_pcolormovie_no_frames() -> None:
    t, x, y, C = _movie(num_t=0)
    fig, ax = plt.subplots(constrained_layout=True)
    ani = na.plt.pcolormovie(t, x, y, C=C, axis_time="t", ax=ax)
    writer = _WriterBounds()
    ani.save("unused", writer=writer)
    plt.close(fig)
    assert len(writer.bounds) == 0


def test_pcolormovie_subfigure() -> None:
    t, x, y, C = _movie()
    fig = plt.figure(layout="constrained")
    subfigs = fig.subfigures(nrows=1, ncols=2)
    ax = subfigs[0].subplots()
    ax.set_aspect("equal")
    subfigs[1].subplots()
    ani = na.plt.pcolormovie(t, x, y, C=C, axis_time="t", ax=ax)
    writer = _WriterBounds()
    ani.save("unused", writer=writer)
    plt.close(fig)
    assert len(writer.bounds) == t.shape["t"]
    _assert_still(writer)
    _assert_inside(writer)


def test_rgbmovie_still() -> None:
    t, x, y, _ = _movie()
    w = na.linspace(-1, 1, axis="w", num=_num_w) * u.mm
    C = na.random.uniform(
        low=-1,
        high=1,
        shape_random=dict(t=t.shape["t"], w=_num_w, x=_num_x, y=_num_y),
    )
    fig, ax = plt.subplots(
        ncols=2,
        gridspec_kw=dict(width_ratios=[0.9, 0.1]),
        constrained_layout=True,
    )
    ax[0].set_aspect("equal")
    ani, colorbar = na.plt.rgbmovie(
        t, w, x, y,
        C=C,
        axis_time="t",
        axis_wavelength="w",
        ax=ax[0],
    )
    na.plt.pcolormesh(C=colorbar, axis_rgb="w", ax=ax[1])
    ax[1].yaxis.tick_right()
    ax[1].yaxis.set_label_position("right")
    writer = _WriterBounds()
    ani.save("unused", writer=writer)
    plt.close(fig)
    assert len(writer.bounds) == t.shape["t"]
    _assert_still(writer)
    _assert_inside(writer)


@pytest.mark.parametrize(
    argnames="T",
    argvalues=[
        na.linspace(-1, 1, axis="t", num=_num_t) * u.s,
    ],
)
@pytest.mark.parametrize(
    argnames="W",
    argvalues=[
        na.linspace(-1, 1, axis="w", num=_num_w) * u.mm,
    ],
)
@pytest.mark.parametrize(
    argnames="X",
    argvalues=[
        na.linspace(-2, 2, axis="x", num=_num_x),
    ],
)
@pytest.mark.parametrize(
    argnames="Y",
    argvalues=[
        na.linspace(-1, 1, axis="y", num=_num_y),
    ],
)
@pytest.mark.parametrize(
    argnames="C",
    argvalues=[
        na.random.uniform(
            low=-1,
            high=1,
            shape_random=dict(t=_num_t, w=_num_w, x=_num_x, y=_num_y),
        ),
    ],
)
def test_rgbmovie(
    T: na.AbstractScalar,
    W: na.AbstractScalar,
    X: na.AbstractScalar,
    Y: na.AbstractScalar,
    C: na.AbstractScalar,
):
    ani_1, cbar_1 = na.plt.rgbmovie(
        T,
        W,
        X,
        Y,
        C=C,
        axis_time="t",
        axis_wavelength="w",
    )
    ani_2, cbar_2 = na.plt.rgbmovie(
        T,
        na.SpectralPositionalVectorArray(
            wavelength=W,
            position=na.Cartesian2dVectorArray(X, Y),
        ),
        C=C,
        axis_time="t",
        axis_wavelength="w",
    )
    ani_3, cbar_3 = na.plt.rgbmovie(
        T,
        W,
        na.Cartesian2dVectorArray(X, Y),
        C=C,
        axis_time="t",
        axis_wavelength="w",
    )
    ani_4, cbar_4 = na.plt.rgbmovie(
        na.TemporalSpectralPositionalVectorArray(
            time=T,
            wavelength=W,
            position=na.Cartesian2dVectorArray(X, Y),
        ),
        C=C,
        axis_time="t",
        axis_wavelength="w",
    )
    ani_5, cbar_5 = na.plt.rgbmovie(
        C=na.FunctionArray(
            inputs=na.TemporalSpectralPositionalVectorArray(
                time=T,
                wavelength=W,
                position=na.Cartesian2dVectorArray(X, Y),
            ),
            outputs=C,
        ),
        axis_time="t",
        axis_wavelength="w",
    )

    assert isinstance(ani_1, matplotlib.animation.FuncAnimation)
    assert isinstance(ani_2, matplotlib.animation.FuncAnimation)
    assert isinstance(ani_3, matplotlib.animation.FuncAnimation)
    assert isinstance(ani_4, matplotlib.animation.FuncAnimation)
    assert isinstance(ani_5, matplotlib.animation.FuncAnimation)

    assert isinstance(ani_1.to_jshtml(), str)
    assert isinstance(ani_2.to_jshtml(), str)
    assert isinstance(ani_3.to_jshtml(), str)
    assert isinstance(ani_4.to_jshtml(), str)
    assert isinstance(ani_5.to_jshtml(), str)

    assert np.all(cbar_1 == cbar_2)
    assert np.all(cbar_1 == cbar_3)
    assert np.all(cbar_1 == cbar_4)
    assert np.all(cbar_1 == cbar_5)


@pytest.mark.parametrize(
    argnames="xlabel,ax",
    argvalues=[
        ("foo", None),
        ("foo", na.plt.subplots(ncols=3)[1]),
    ]
)
def test_set_xlabel(
    xlabel: str | na.AbstractScalar,
    ax: None | matplotlib.axes.Axes | na.AbstractScalar,
):
    na.plt.set_xlabel(xlabel, ax=ax)
    result = na.plt.get_xlabel(ax)
    assert np.all(result == xlabel)


@pytest.mark.parametrize(
    argnames="ylabel,ax",
    argvalues=[
        ("foo", None),
        ("foo", na.plt.subplots(ncols=3)[1]),
    ]
)
def test_set_ylabel(
    ylabel: str | na.AbstractScalar,
    ax: None | matplotlib.axes.Axes | na.AbstractScalar,
):
    na.plt.set_ylabel(ylabel, ax=ax)
    result = na.plt.get_ylabel(ax)
    assert np.all(result == ylabel)


@pytest.mark.parametrize(
    argnames="left,right,ax",
    argvalues=[
        (4, 5, na.plt.subplots(ncols=3)[1]),
    ]
)
def test_set_xlim(
    left: float | na.AbstractScalar,
    right: float | na.AbstractScalar,
    ax: None | matplotlib.axes.Axes | na.AbstractScalar,
):
    na.plt.set_xlim(left, right, ax=ax, emit=False)
    left_saved, right_saved = na.plt.get_xlim(ax)
    if left is not None:
        assert np.all(left_saved == left)
    if right is not None:
        assert np.all(right_saved == right)


@pytest.mark.parametrize(
    argnames="bottom,top,ax",
    argvalues=[
        (1, 2, na.plt.subplots(ncols=3)[1]),
    ]
)
def test_set_ylim(
    bottom: float | na.AbstractScalar,
    top: float | na.AbstractScalar,
    ax: None | matplotlib.axes.Axes | na.AbstractScalar,
):
    na.plt.set_ylim(bottom, top, ax=ax)
    b, t = na.plt.get_ylim(ax)
    if bottom is not None:
        assert np.all(b == bottom)
    if top is not None:
        assert np.all(t == top)


@pytest.mark.parametrize(
    argnames="label,ax",
    argvalues=[
        ("foo", None),
        ("foo", na.plt.subplots(ncols=3)[1]),
    ]
)
def test_set_title(
    label: str | na.AbstractScalar,
    ax: None | matplotlib.axes.Axes | na.AbstractScalar,
):
    na.plt.set_title(label, ax=ax)
    result = na.plt.get_title(ax)
    assert np.all(result == label)


@pytest.mark.parametrize(
    argnames="value,ax",
    argvalues=[
        ("log", None),
        ("log", na.plt.subplots(ncols=3)[1]),
    ]
)
def test_set_xscale(
    value: str | na.AbstractScalar,
    ax: None | matplotlib.axes.Axes | na.AbstractScalar,
):
    na.plt.set_xscale(value, ax=ax)
    result = na.plt.get_xscale(ax)
    assert np.all(result == value)


@pytest.mark.parametrize(
    argnames="value,ax",
    argvalues=[
        ("log", None),
        ("log", na.plt.subplots(ncols=3)[1]),
    ]
)
def test_set_yscale(
    value: str | na.AbstractScalar,
    ax: None | matplotlib.axes.Axes | na.AbstractScalar,
):
    na.plt.set_yscale(value, ax=ax)
    result = na.plt.get_yscale(ax)
    assert np.all(result == value)


@pytest.mark.parametrize(
    argnames="aspect,ax",
    argvalues=[
        (1, None),
        (1, na.plt.subplots(ncols=3)[1]),
        (2, na.plt.subplots(ncols=3)[1]),
    ]
)
def test_set_aspect(
    aspect: str | na.AbstractScalar,
    ax: None | matplotlib.axes.Axes | na.AbstractScalar,
):
    na.plt.set_aspect(aspect, ax=ax)
    result = na.plt.get_aspect(ax)
    assert np.all(result == aspect)


@pytest.mark.parametrize(
    argnames="ax",
    argvalues=[
        None,
        na.plt.subplots(ncols=3)[1]
    ]
)
def test_transAxes(
    ax: None | matplotlib.axes.Axes | na.AbstractScalar,
):
    result = na.plt.transAxes(ax)
    assert isinstance(result, na.AbstractArray)
    assert result.shape == na.shape(ax)


@pytest.mark.parametrize(
    argnames="ax",
    argvalues=[
        None,
        na.plt.subplots(ncols=3)[1]
    ]
)
def test_transData(
    ax: None | matplotlib.axes.Axes | na.AbstractScalar,
):
    result = na.plt.transData(ax)
    assert isinstance(result, na.AbstractArray)
    assert result.shape == na.shape(ax)


@pytest.mark.parametrize(
    argnames="ax",
    argvalues=[
        None,
        na.plt.subplots(ncols=3)[1]
    ]
)
def test_twinx(
    ax: None | matplotlib.axes.Axes | na.AbstractScalar,
):
    result = na.plt.twinx(ax)
    for r in np.nditer(result.ndarray, flags=("refs_ok",)):
        assert isinstance(r.item(), matplotlib.axes.Axes)


@pytest.mark.parametrize(
    argnames="ax",
    argvalues=[
        None,
        na.plt.subplots(ncols=3)[1]
    ]
)
def test_twiny(
    ax: None | matplotlib.axes.Axes | na.AbstractScalar,
):
    result = na.plt.twiny(ax)
    for r in np.nditer(result.ndarray, flags=("refs_ok",)):
        assert isinstance(r.item(), matplotlib.axes.Axes)


@pytest.mark.parametrize(
    argnames="ax",
    argvalues=[
        None,
        na.plt.subplots(ncols=3)[1]
    ]
)
def test_invert_xaxis(
    ax: None | matplotlib.axes.Axes | na.AbstractScalar,
):
    na.plt.invert_xaxis(ax)


@pytest.mark.parametrize(
    argnames="ax",
    argvalues=[
        None,
        na.plt.subplots(ncols=3)[1]
    ]
)
def test_invert_yaxis(
    ax: None | matplotlib.axes.Axes | na.AbstractScalar,
):
    na.plt.invert_yaxis(ax)


def _square(y: float) -> na.Cartesian3dVectorArray:
    """A unit square in the plane of constant `y`."""
    return na.Cartesian3dVectorArray(
        x=na.ScalarArray(np.array([-1.0, 1, 1, -1]), axes=("wire",)) * u.mm,
        y=na.ScalarArray(np.array([y] * 4, dtype=float), axes=("wire",)) * u.mm,
        z=na.ScalarArray(np.array([-1.0, -1, 1, 1]), axes=("wire",)) * u.mm,
    )


def test_fill_3d():
    """
    A polygon filled on a 3D axes is drawn as a 3D collection.

    :meth:`matplotlib.axes.Axes.fill` has no 3D counterpart, and on a 3D axes
    it reads the third coordinate as another polygon, giving flat patches in
    the plane of the page.
    """
    fig = plt.figure()
    ax = fig.add_subplot(111, projection="3d")

    result = na.plt.fill(
        _square(0),
        ax=ax,
        axis="wire",
        components=("x", "y", "z"),
    )

    assert isinstance(
        result[dict()].ndarray,
        mpl_toolkits.mplot3d.art3d.Poly3DCollection,
    )
    assert not ax.patches
    plt.close(fig)


def test_fill_3d_occludes():
    """
    A polygon filled on a 3D axes hides what is behind it.

    This is the point of drawing one as a collection: it takes part in the
    depth sorting of the axes, where a flat patch would not.
    """
    fig = plt.figure(figsize=(3, 3))
    ax = fig.add_subplot(111, projection="3d")
    ax.set_axis_off()
    ax.view_init(elev=0, azim=-90)

    for y, color in ((1, "tab:red"), (-1, "tab:blue")):
        na.plt.fill(
            _square(y),
            ax=ax,
            axis="wire",
            components=("x", "y", "z"),
            color=color,
        )

    fig.canvas.draw()
    image = np.asarray(fig.canvas.buffer_rgba())[..., :3] / 255
    plt.close(fig)

    red, _, blue = image[image.shape[0] // 2, image.shape[1] // 2]
    assert blue > red


def test_fill_2d():
    """Filling on a 2D axes is unchanged."""
    fig, ax = plt.subplots()

    na.plt.fill(
        _square(0),
        ax=ax,
        axis="wire",
        components=("x", "z"),
    )

    assert len(ax.patches) == 1
    plt.close(fig)


def _diagonal() -> na.Cartesian3dVectorArray:
    """A line crossing the origin, sampled at five points."""
    t = na.linspace(-2, 2, axis="t", num=5)
    return na.Cartesian3dVectorArray(x=t, y=t, z=0 * t) * u.mm


def test_line_collection_3d():
    """A line drawn on a 3D axes becomes one collection per segment."""
    fig = plt.figure()
    ax = fig.add_subplot(111, projection="3d")

    result = na.plt.line_collection(
        _diagonal(),
        ax=ax,
        axis="t",
        components=("x", "y", "z"),
    )

    # one artist per gap between samples, rather than one for the whole line
    assert na.shape(result) == dict(t=4)
    assert len(ax.collections) == 4
    assert not ax.lines

    for artist in result.ndarray.flat:
        assert isinstance(artist, mpl_toolkits.mplot3d.art3d.Line3DCollection)

    plt.close(fig)


def test_line_collection_2d():
    """On a 2D axes it is an ordinary line collection, and it sets the limits."""
    fig, ax = plt.subplots()

    result = na.plt.line_collection(
        _diagonal(),
        ax=ax,
        axis="t",
        components=("x", "y"),
    )

    assert na.shape(result) == dict(t=4)
    assert len(ax.collections) == 4
    assert not ax.lines

    # the axes has been told how big the line is
    assert ax.get_xlim()[0] < -2
    assert ax.get_xlim()[1] > 2

    plt.close(fig)


def test_line_collection_3d_is_depth_sorted():
    """
    A line drawn this way is sorted into a 3D scene by its depth.

    This is the point of drawing one as a collection. A 3D axes sorts only its
    collections and patches, so a line drawn by :func:`named_arrays.plt.plot`
    keeps the zorder it was given and is placed either in front of every filled
    surface or behind all of them.
    """
    fig = plt.figure()
    ax = fig.add_subplot(111, projection="3d")

    # looking along the y axis, so the line at negative y is the nearer one
    ax.view_init(elev=0, azim=-90)

    def line(y: float) -> na.Cartesian3dVectorArray:
        t = na.linspace(-2, 2, axis="t", num=5)
        return na.Cartesian3dVectorArray(x=t, y=0 * t + y, z=0 * t) * u.mm

    near = na.plt.line_collection(
        line(-4), ax=ax, axis="t", components=("x", "y", "z")
    )
    far = na.plt.line_collection(
        line(4), ax=ax, axis="t", components=("x", "y", "z")
    )
    plotted = na.plt.plot(line(0), ax=ax, axis="t", components=("x", "y", "z"))

    fig.canvas.draw()

    zorder_near = [a.get_zorder() for a in near.ndarray.flat]
    zorder_far = [a.get_zorder() for a in far.ndarray.flat]
    zorder_plotted = [a.get_zorder() for a in np.atleast_1d(plotted.ndarray).flat]

    plt.close(fig)

    # every segment of the nearer line is drawn after every segment of the
    # further one, which the axes worked out for itself
    assert min(zorder_near) > max(zorder_far)

    # while a plotted line is left where it started, underneath both of them
    assert all(z < min(zorder_far) for z in zorder_plotted)


def test_line_collection_kwargs_singular():
    """The spellings a line takes are accepted for a collection."""
    fig, ax = plt.subplots()

    result = na.plt.line_collection(
        _diagonal(),
        ax=ax,
        axis="t",
        components=("x", "y"),
        color="tab:red",
        linewidth=2,
        linestyle="--",
    )

    artist = result[dict(t=0)].ndarray
    assert artist.get_linewidth()[0] == 2
    assert tuple(artist.get_color()[0]) == matplotlib.colors.to_rgba("tab:red")

    plt.close(fig)


def test_line_collection_transformation():
    """The line is moved before it is drawn, as with the other plotting functions."""
    fig, ax = plt.subplots()

    shift = 10 * u.mm
    result = na.plt.line_collection(
        _diagonal(),
        ax=ax,
        axis="t",
        components=("x", "y"),
        transformation=na.transformations.Cartesian3dTranslation(x=shift),
    )

    segment = result[dict(t=0)].ndarray.get_segments()[0]

    # the line started at -2 mm and has been moved along by ten
    assert segment[0][0] == pytest.approx(-2 + shift.to_value(u.mm))

    plt.close(fig)


def _mesh_x() -> na.ScalarArray:
    return na.linspace(-1, 1, axis="x", num=5) * u.mm


def _mesh_y() -> na.ScalarArray:
    return na.linspace(-1, 1, axis="y", num=4) * u.mm


def _mesh_c() -> na.ScalarArray:
    """Mesh data with a physical unit."""
    x = _mesh_x()
    y = _mesh_y()
    return (np.square(x / u.mm) + np.square(y / u.mm)) * u.nm


def _mesh_c_masked() -> na.ScalarArray:
    """Mesh data with a physical unit and a NaN, which matplotlib masks."""
    c = _mesh_c()
    return np.where(c < 1.5 * u.nm, c, np.nan * u.nm)


@pytest.fixture(params=[False, True], ids=["default", "quantity_support"])
def quantity_support(request) -> bool:
    """
    Run a test with and without the user having enabled unit support.

    The plotting functions enable it themselves, so the outcome should be
    the same either way, and enabling it twice should be harmless.
    """
    if request.param:
        with astropy.visualization.quantity_support():
            yield True
    else:
        yield False


@pytest.mark.parametrize(
    argnames="C",
    argvalues=[
        _mesh_c(),
        _mesh_c_masked(),
    ],
)
@pytest.mark.parametrize(
    argnames="XY",
    argvalues=[
        (_mesh_x(), _mesh_y()),
        (na.Cartesian2dVectorArray(_mesh_x(), _mesh_y()),),
        (),
    ],
    ids=["scalars", "vector", "function"],
)
def test_pcolormesh_quantity(
    quantity_support: bool,
    XY: tuple[na.AbstractArray, ...],
    C: na.AbstractScalarArray,
):
    """
    Quantities are accepted by pcolormesh.

    The coordinates label the axes with their unit, and the data are drawn
    in their own unit.
    """
    if not XY:
        C = na.FunctionArray(na.Cartesian2dVectorArray(_mesh_x(), _mesh_y()), C)

    fig, ax = plt.subplots()

    result = na.plt.pcolormesh(*XY, C=C, ax=ax)

    assert isinstance(result, na.ScalarArray)
    mesh = result[dict()].ndarray
    assert isinstance(mesh, matplotlib.collections.QuadMesh)

    assert ax.xaxis.units == u.mm
    assert ax.yaxis.units == u.mm

    outputs = C.outputs if isinstance(C, na.FunctionArray) else C
    assert mesh.get_array().max() == pytest.approx(np.nanmax(outputs.value.ndarray))

    plt.close(fig)


def test_pcolormesh_vmin_vmax_quantity():
    """The limits of the color scale are converted to the unit of the data."""
    fig, ax = plt.subplots()

    result = na.plt.pcolormesh(
        _mesh_x(),
        _mesh_y(),
        C=_mesh_c(),
        ax=ax,
        vmin=0.5 * u.nm,
        vmax=1e-6 * u.mm,
    )

    mesh = result[dict()].ndarray
    assert mesh.norm.vmin == pytest.approx(0.5)
    assert mesh.norm.vmax == pytest.approx(1)

    plt.close(fig)


@pytest.mark.parametrize(
    argnames="C,vmin",
    argvalues=[
        (_mesh_c(), 1 * u.s),
        (_mesh_c(), 1),
        (_mesh_c().value, 1 * u.nm),
    ],
    ids=["wrong dimension", "missing unit", "unexpected unit"],
)
def test_pcolormesh_vmin_incompatible(
    C: na.AbstractScalarArray,
    vmin: float | u.Quantity,
):
    """A limit which cannot be expressed in the unit of the data is an error."""
    fig, ax = plt.subplots()

    with pytest.raises(u.UnitConversionError):
        na.plt.pcolormesh(_mesh_x(), _mesh_y(), C=C, ax=ax, vmin=vmin)

    plt.close(fig)


def test_imshow_quantity(quantity_support: bool):
    """The extent may be a Quantity, and the limits are converted to the data's unit."""
    fig, ax = plt.subplots()

    result = na.plt.imshow(
        _mesh_c_masked(),
        axis_x="x",
        axis_y="y",
        ax=ax,
        vmin=0.5 * u.nm,
        vmax=1e-6 * u.mm,
        extent=na.ScalarArray(np.array([0, 1, 0, 1]) * u.mm, axes="x,y"),
    )

    image = result[dict()].ndarray
    assert isinstance(image, matplotlib.image.AxesImage)
    assert image.norm.vmin == pytest.approx(0.5)
    assert image.norm.vmax == pytest.approx(1)
    assert tuple(image.get_extent()) == (0, 1, 0, 1)

    plt.close(fig)


def test_stairs_quantity(quantity_support: bool):
    """Both the edges and the values of a step plot may be Quantities."""
    fig, ax = plt.subplots()

    edges = na.linspace(0, 1, axis="x", num=6) * u.mm
    values = na.linspace(0, 1, axis="x", num=5) * u.nm

    result = na.plt.stairs(edges, values, ax=ax)

    assert isinstance(result[dict()].ndarray, matplotlib.patches.StepPatch)
    assert ax.xaxis.units == u.mm
    assert ax.yaxis.units == u.nm

    plt.close(fig)


def test_axes_setters_quantity(quantity_support: bool):
    """Lines, spans and limits may be given in data units."""
    fig, ax = plt.subplots()

    na.plt.axvline(1 * u.mm, ax=ax)
    na.plt.axhline(1 * u.mm, ax=ax)
    na.plt.axvspan(0 * u.mm, 1 * u.mm, ax=ax)
    na.plt.axhspan(0 * u.mm, 1 * u.mm, ax=ax)
    na.plt.set_xlim(0 * u.mm, 2 * u.mm, ax=ax)
    na.plt.set_ylim(0 * u.mm, 3 * u.mm, ax=ax)

    assert ax.get_xlim() == (0, 2)
    assert ax.get_ylim() == (0, 3)
    assert ax.xaxis.units == u.mm
    assert ax.yaxis.units == u.mm

    plt.close(fig)


def test_plot_quantity_axis_units():
    """
    A plotted Quantity labels its axis, and later plots convert to that unit.

    Unit support is enabled by the first call, without the caller asking, and
    a later plot on the same axes is converted to the unit already recorded.
    """
    fig, ax = plt.subplots()

    x = na.linspace(0, 1, axis="x", num=5) * u.mm
    y = na.linspace(0, 1, axis="x", num=5) * u.nm

    na.plt.plot(x, y, ax=ax)
    assert ax.xaxis.units == u.mm
    assert ax.yaxis.units == u.nm

    line = na.plt.plot(x.to(u.m), y, ax=ax)[dict()].ndarray
    assert line.get_xdata(orig=False).max() == pytest.approx(1)

    t = na.linspace(0, 1, axis="x", num=5) * u.s
    with pytest.raises(matplotlib.units.ConversionError):
        na.plt.plot(t, y, ax=ax)

    plt.close(fig)


@pytest.mark.parametrize("kind", ["left", "right"])
@pytest.mark.parametrize("unit", [1, u.mm])
def test_brace_vertical_label_gap(
    kind: str,
    unit: float | u.UnitBase,
) -> None:
    """
    The label is half the font size away from the tip of the brace.

    The gap is an offset, not spaces around the label, which TeX discards.
    """
    fig, ax = plt.subplots()

    result = na.plt.brace_vertical(
        x=0.5 * unit,
        width=0.05 * unit,
        ymin=0.1 * unit,
        ymax=0.9 * unit,
        ax=ax,
        label="label",
        kind=kind,
    )
    fig.canvas.draw()

    line = result[dict()].ndarray
    x = ax.transData.transform(line.get_xydata())[:, 0]
    (text,) = ax.texts
    bbox = text.get_window_extent()

    assert text.get_text() == "label"
    if kind == "left":
        gap = x.min() - bbox.x1
    else:
        gap = bbox.x0 - x.max()
    assert gap == pytest.approx(0.5 * text.get_size() * fig.dpi / 72, abs=1e-3)

    plt.close(fig)


def test_brace_vertical_no_label() -> None:
    """Without a label, only the brace is drawn."""
    fig, ax = plt.subplots()

    na.plt.brace_vertical(
        x=0.5,
        width=0.05,
        ymin=0.1,
        ymax=0.9,
        ax=ax,
    )

    assert len(ax.texts) == 0

    plt.close(fig)
