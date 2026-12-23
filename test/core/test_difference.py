import dask.array as da
import numpy as np
import numpy.testing as nt
import pytest
import xarray as xr

import uxarray as ux
from uxarray.constants import INT_FILL_VALUE


def _reference_edge_face_difference(d_var, edge_faces, n_edge):
    """The original numpy implementation of the face-to-edge difference."""
    out = np.zeros(list(d_var.shape[:-1]) + [n_edge])
    saddle = edge_faces[:, 1] != INT_FILL_VALUE
    out[..., saddle] = (
        d_var[..., edge_faces[saddle, 0]] - d_var[..., edge_faces[saddle, 1]]
    )
    return np.abs(out)


@pytest.fixture
def oqu480(gridpath):
    # regional ocean mesh: has boundary edges with a single neighboring face
    path = gridpath("mpas", "QU", "oQU480.231010.nc")
    return ux.open_dataset(path, path)


def _random_face_field(uxgrid, dtype=np.float64):
    data = np.random.default_rng(0).standard_normal((3, 2, uxgrid.n_face)).astype(dtype)
    return ux.UxDataArray(
        xr.DataArray(
            data,
            dims=("time", "lev", "n_face"),
            coords={"time": [10, 20, 30]},
            name="t",
            attrs={"units": "K"},
        ),
        uxgrid=uxgrid,
    )


def test_face_difference_matches_reference(oqu480):
    uxgrid = oqu480.uxgrid
    edge_faces = uxgrid.edge_face_connectivity.values
    assert (edge_faces[:, 1] == INT_FILL_VALUE).any()

    uxda = oqu480["latCell"]
    result = uxda.difference()

    assert isinstance(result, ux.UxDataArray)
    assert result.dims == ("n_edge",)
    assert result.name == "latCell_edge_face_difference"
    assert result.dtype == np.float64
    nt.assert_array_equal(
        result.values,
        _reference_edge_face_difference(uxda.values, edge_faces, uxgrid.n_edge),
    )
    # edges with one neighboring face are zero
    assert (result.values[edge_faces[:, 1] == INT_FILL_VALUE] == 0).all()


def test_face_difference_quad_hexagon(gridpath):
    uxds = ux.open_dataset(
        gridpath("ugrid", "quad-hexagon", "grid.nc"),
        gridpath("ugrid", "quad-hexagon", "random-face-data.nc"),
    )
    uxda = uxds["random_data_face"]
    uxgrid = uxds.uxgrid
    nt.assert_array_equal(
        uxda.difference().values,
        _reference_edge_face_difference(
            uxda.values, uxgrid.edge_face_connectivity.values, uxgrid.n_edge
        ),
    )


def test_face_difference_leading_dims(oqu480):
    uxgrid = oqu480.uxgrid
    uxda = _random_face_field(uxgrid)
    result = uxda.difference()

    assert result.dims == ("time", "lev", "n_edge")
    nt.assert_array_equal(result["time"].values, [10, 20, 30])
    assert result.attrs == {}
    nt.assert_array_equal(
        result.values,
        _reference_edge_face_difference(
            uxda.values, uxgrid.edge_face_connectivity.values, uxgrid.n_edge
        ),
    )


def test_face_difference_face_dim_not_last(oqu480):
    uxda = _random_face_field(oqu480.uxgrid)
    expected = uxda.difference()

    result = uxda.transpose("n_face", "time", "lev").difference()

    assert result.dims == ("n_edge", "time", "lev")
    nt.assert_array_equal(result.transpose(*expected.dims).values, expected.values)


def test_face_difference_dask_is_lazy(oqu480):
    uxda = _random_face_field(oqu480.uxgrid)
    expected = uxda.difference()

    # n_face is split across chunks on input and must be merged into one
    chunked = uxda.chunk({"time": 1, "n_face": 500})
    result = chunked.difference()

    assert isinstance(result.data, da.Array)
    assert result.dims == expected.dims
    assert result.chunks[0] == (1, 1, 1)
    assert result.chunks[-1] == (oqu480.uxgrid.n_edge,)
    nt.assert_array_equal(result.values, expected.values)


@pytest.mark.parametrize(
    "dtype, expected_dtype",
    [
        (np.float32, np.float32),
        (np.float64, np.float64),
        (np.int32, np.float64),
        (np.int64, np.float64),
    ],
)
def test_face_difference_dtype(oqu480, dtype, expected_dtype):
    uxgrid = oqu480.uxgrid
    uxda = _random_face_field(uxgrid)
    uxda = (uxda * 100).astype(dtype)

    result = uxda.difference()

    assert result.dtype == expected_dtype
    assert uxda.chunk({"time": 1}).difference().dtype == expected_dtype
    # values are identical to the old implementation, which subtracted in the
    # input's own precision and only then widened the result to float64
    nt.assert_array_equal(
        result.values,
        _reference_edge_face_difference(
            uxda.values, uxgrid.edge_face_connectivity.values, uxgrid.n_edge
        ),
    )


def test_face_difference_float32_rounds_like_numpy():
    # |1 - 2**-30| rounds to 1 in float32 but not in float64; the result
    # must match numpy's float32 subtraction, not a float64 one
    data = np.array([[1.0, 2.0**-30]], dtype=np.float32)
    edge_faces = np.array([[0, 1]], dtype=np.intp)

    from uxarray.core.gradient import _edge_face_difference_block

    result = _edge_face_difference_block(data, edge_faces)

    assert result.dtype == np.float32
    nt.assert_array_equal(result, np.abs(data[:, [0]] - data[:, [1]]))
    nt.assert_array_equal(
        result.astype(np.float64),
        _reference_edge_face_difference(data, edge_faces, 1),
    )


def test_face_difference_large_int64_is_exact():
    # promoting each operand to float64 first would round both to 2**53
    data = np.array([[2**53 + 1, 2**53]], dtype=np.int64)
    edge_faces = np.array([[0, 1]], dtype=np.intp)

    from uxarray.core.gradient import _edge_face_difference_block

    result = _edge_face_difference_block(data, edge_faces)

    assert result.dtype == np.float64
    nt.assert_array_equal(result, [[1.0]])


def test_face_difference_invalid_destinations(oqu480):
    uxda = oqu480["latCell"]
    with pytest.raises(ux.errors.DataCenteringError):
        uxda.difference(destination="face")
    with pytest.raises(ux.errors.DataCenteringError):
        uxda.difference(destination="node")
    with pytest.raises(ValueError):
        uxda.difference(destination="cell")


def test_node_difference(gridpath):
    uxds = ux.open_dataset(
        gridpath("ugrid", "quad-hexagon", "grid.nc"),
        gridpath("ugrid", "quad-hexagon", "random-node-data.nc"),
    )
    uxda = uxds["random_data_node"]
    edge_nodes = uxds.uxgrid.edge_node_connectivity.values

    result = uxda.difference()

    assert result.dims == ("n_edge",)
    nt.assert_array_equal(
        result.values,
        np.abs(uxda.values[edge_nodes[:, 0]] - uxda.values[edge_nodes[:, 1]]),
    )


def test_face_difference_kernel_choice(oqu480, monkeypatch):
    """In-memory arrays with several rows run the threaded kernel; dask blocks
    and single rows run the serial one, and both give the same values."""
    from uxarray.core import gradient

    calls = []
    for name in ("_edge_face_difference_rows", "_edge_face_difference_rows_parallel"):
        kernel = getattr(gradient, name)
        monkeypatch.setattr(
            gradient,
            name,
            lambda *a, _k=kernel, _n=name: calls.append(_n) or _k(*a),
        )

    uxda = _random_face_field(oqu480.uxgrid)
    expected = _reference_edge_face_difference(
        uxda.values,
        oqu480.uxgrid.edge_face_connectivity.values,
        oqu480.uxgrid.n_edge,
    )

    nt.assert_array_equal(uxda.difference().values, expected)
    assert calls == ["_edge_face_difference_rows_parallel"]

    calls.clear()
    nt.assert_array_equal(uxda.chunk({"time": 1}).difference().values, expected)
    assert set(calls) == {"_edge_face_difference_rows"}

    calls.clear()
    uxda.isel(time=0, lev=0).difference()
    assert calls == ["_edge_face_difference_rows"]
