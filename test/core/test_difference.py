import dask.array as da
import numpy as np
import numpy.testing as nt
import pytest
import xarray as xr

import uxarray as ux
from uxarray.constants import INT_FILL_VALUE


def _reference_edge_face_difference(d_var, edge_faces, n_edge):
    """The previous numpy implementation of the face-to-edge difference."""
    out = np.zeros(list(d_var.shape[:-1]) + [n_edge])
    saddle = edge_faces[:, 1] != INT_FILL_VALUE
    with np.errstate(invalid="ignore"):  # inf - inf is part of the data
        out[..., saddle] = (
            d_var[..., edge_faces[saddle, 0]] - d_var[..., edge_faces[saddle, 1]]
        )
    return np.abs(out)


@pytest.fixture
def oqu480(gridpath):
    # regional ocean mesh: has boundary edges with a single neighboring face
    path = gridpath("mpas", "QU", "oQU480.231010.nc")
    return ux.open_dataset(path, path).uxgrid


def _with_special_values(data, edge_faces):
    """Puts NaN, +inf and -inf on faces of distinct edges, including both faces
    of one edge (inf - inf) and the only face of a boundary edge."""
    interior = np.flatnonzero(edge_faces[:, 1] != INT_FILL_VALUE)
    boundary = np.flatnonzero(edge_faces[:, 1] == INT_FILL_VALUE)
    used = set()

    def free_edge(edges):
        for e in edges:
            faces = set(edge_faces[e]) - {INT_FILL_VALUE}
            if not faces & used:
                used.update(faces)
                return e

    f0, f1 = edge_faces[free_edge(interior)]
    data[..., f0] = np.nan
    f0, f1 = edge_faces[free_edge(interior)]
    data[..., f0] = data[..., f1] = np.inf
    f0, _ = edge_faces[free_edge(interior)]
    data[..., f0] = -np.inf
    f0, _ = edge_faces[free_edge(boundary)]
    data[..., f0] = np.inf
    return data


def _face_field(uxgrid, case):
    """Data for one comparison case, with ``n_face`` last unless noted."""
    rng = np.random.default_rng(0)
    edge_faces = uxgrid.edge_face_connectivity.values
    if case == "numpy-int64":
        # differences of int64 values above 2**53 are only exact in integers
        data = 2**53 + rng.integers(0, 1000, uxgrid.n_face)
        return ux.UxDataArray(data, dims=("n_face",), name="t", uxgrid=uxgrid)

    dtype = np.float32 if case.startswith("dask") else np.float64
    data = rng.standard_normal((3, 2, uxgrid.n_face)).astype(dtype)
    data *= np.float32(10) ** rng.integers(-3, 3, data.shape).astype(dtype)
    uxda = ux.UxDataArray(
        xr.DataArray(
            _with_special_values(data, edge_faces),
            dims=("time", "lev", "n_face"),
            coords={"time": [10, 20, 30]},
            name="t",
            attrs={"units": "K"},
        ),
        uxgrid=uxgrid,
    )
    if case.startswith("dask"):
        # n_face first, and split across chunks that must be merged into one
        uxda = uxda.transpose("n_face", "time", "lev").chunk({"time": 1, "n_face": 500})
    return uxda


@pytest.mark.parametrize(
    "case, expected_dtype",
    [
        ("numpy-float64", np.float64),
        ("dask-float32-face-first", np.float32),
        ("numpy-int64", np.float64),
    ],
)
def test_face_difference_matches_reference(oqu480, case, expected_dtype):
    """Values, NaN and inf included, match the previous implementation, which
    subtracted in the input's own precision and only then widened to float64.
    One subtraction per edge rounds the same on every platform, so the
    comparison is exact."""
    uxda = _face_field(oqu480, case)
    edge_faces = oqu480.edge_face_connectivity.values
    assert (edge_faces[:, 1] == INT_FILL_VALUE).any()

    result = uxda.difference()

    assert isinstance(result, ux.UxDataArray)
    assert result.dims == tuple("n_edge" if d == "n_face" else d for d in uxda.dims)
    assert result.name == "t_edge_face_difference"
    assert result.dtype == expected_dtype
    assert result.attrs == {}
    if "time" in uxda.dims:
        nt.assert_array_equal(result["time"].values, [10, 20, 30])
    if case.startswith("dask"):
        assert isinstance(result.data, da.Array)
        assert result.chunksizes["n_edge"] == (oqu480.n_edge,)
        assert result.chunksizes["time"] == (1, 1, 1)

    leading = [d for d in uxda.dims if d != "n_face"]
    expected = _reference_edge_face_difference(
        uxda.transpose(*leading, "n_face").values, edge_faces, oqu480.n_edge
    )
    actual = result.transpose(*leading, "n_edge").values
    nt.assert_array_equal(actual, expected)
    if case != "numpy-int64":
        assert np.isnan(actual).any() and np.isinf(actual).any()


def test_face_difference_kernel_choice(oqu480, monkeypatch):
    """In-memory arrays with several rows run the threaded kernel; dask blocks
    and single rows run the serial one, which is safe under dask's threads."""
    from uxarray.core import gradient

    calls = []
    for name in ("_edge_face_difference_rows", "_edge_face_difference_rows_parallel"):
        kernel = getattr(gradient, name)
        monkeypatch.setattr(
            gradient,
            name,
            lambda *a, _k=kernel, _n=name: calls.append(_n) or _k(*a),
        )

    uxda = _face_field(oqu480, "numpy-float64")

    uxda.difference()
    assert calls == ["_edge_face_difference_rows_parallel"]

    calls.clear()
    uxda.chunk({"time": 1}).difference().compute()
    assert set(calls) == {"_edge_face_difference_rows"}

    calls.clear()
    uxda.isel(time=0, lev=0).difference()
    assert calls == ["_edge_face_difference_rows"]


def test_face_difference_invalid_destinations(oqu480):
    uxda = _face_field(oqu480, "numpy-int64")
    with pytest.raises(ux.errors.DataCenteringError):
        uxda.difference(destination="face")
    with pytest.raises(ux.errors.DataCenteringError):
        uxda.difference(destination="node")
    with pytest.raises(ValueError):
        uxda.difference(destination="cell")
