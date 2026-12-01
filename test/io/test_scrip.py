import os

import dask
import dask.array as da
import dask.dataframe as dd
import numpy as np
import numpy.testing as nt
import pytest
import xarray as xr

import uxarray as ux
from uxarray.constants import INT_DTYPE, INT_FILL_VALUE
from uxarray.errors import GridInvalidError
from uxarray.grid.connectivity import _collapse_repeated_face_corners
from uxarray.io._scrip import (
    _dedup_scrip_nodes_dask,
    _dedup_scrip_nodes_eager,
    _detect_multigrid,
    _lookup_node_ids,
)


def test_read_ugrid(gridpath, mesh_constants):
    """Reads a ugrid file."""
    uxgrid_ne30 = ux.open_grid(str(gridpath("ugrid", "outCSne30", "outCSne30.ug")))
    uxgrid_RLL1deg = ux.open_grid(str(gridpath("ugrid", "outRLL1deg", "outRLL1deg.ug")))
    uxgrid_RLL10deg_ne4 = ux.open_grid(str(gridpath("ugrid", "ov_RLL10deg_CSne4", "ov_RLL10deg_CSne4.ug")))

    nt.assert_equal(uxgrid_ne30.node_lon.size, mesh_constants['NNODES_outCSne30'])
    nt.assert_equal(uxgrid_RLL1deg.node_lon.size, mesh_constants['NNODES_outRLL1deg'])
    nt.assert_equal(uxgrid_RLL10deg_ne4.node_lon.size, mesh_constants['NNODES_ov_RLL10deg_CSne4'])

# TODO: UNCOMMENT
# def test_read_ugrid_opendap():
#     """Read an ugrid model from an OPeNDAP URL."""
#     try:
#         url = "http://test.opendap.org:8080/opendap/ugrid/NECOFS_GOM3_FORECAST.nc"
#         uxgrid_url = ux.open_grid(url, drop_variables="siglay")
#     except OSError:
#         warnings.warn(f'Could not connect to OPeNDAP server: {url}')
#         pass
#     else:
#         assert isinstance(getattr(uxgrid_url, "node_lon"), xr.DataArray)
#         assert isinstance(getattr(uxgrid_url, "node_lat"), xr.DataArray)
#         assert isinstance(getattr(uxgrid_url, "face_node_connectivity"), xr.DataArray)

def test_to_xarray_ugrid(gridpath):
    """Read an Exodus dataset and convert it to UGRID format using to_xarray."""
    ux_grid = ux.open_grid(gridpath("scrip", "outCSne8", "outCSne8.nc"))
    xr_obj = ux_grid.to_xarray("UGRID")
    xr_obj.to_netcdf("scrip_ugrid_csne8.nc")
    reloaded_grid = ux.open_grid("scrip_ugrid_csne8.nc")
    # Check that the grid topology is perfectly preserved
    nt.assert_array_equal(ux_grid.face_node_connectivity.values,
                          reloaded_grid.face_node_connectivity.values)

    # Check that node coordinates are numerically close
    nt.assert_allclose(ux_grid.node_lon.values, reloaded_grid.node_lon.values)
    nt.assert_allclose(ux_grid.node_lat.values, reloaded_grid.node_lat.values)

    # Cleanup
    reloaded_grid._ds.close()
    del reloaded_grid
    os.remove("scrip_ugrid_csne8.nc")


def test_oasis_multigrid_format_detection():
    """Detect OASIS-style multi-grid naming."""
    ds = xr.Dataset()
    ds["ocn.cla"] = xr.DataArray(np.random.rand(100, 4), dims=["nc_ocn", "nv_ocn"])
    ds["ocn.clo"] = xr.DataArray(np.random.rand(100, 4), dims=["nc_ocn", "nv_ocn"])
    ds["atm.cla"] = xr.DataArray(np.random.rand(200, 4), dims=["nc_atm", "nv_atm"])
    ds["atm.clo"] = xr.DataArray(np.random.rand(200, 4), dims=["nc_atm", "nv_atm"])

    format_type, grids = _detect_multigrid(ds)
    assert format_type == "multi_scrip"
    assert set(grids.keys()) == {"ocn", "atm"}


def test_open_multigrid_with_masks(gridpath):
    """Load OASIS multi-grids with masks applied."""
    grid_file = gridpath("scrip", "oasis", "grids.nc")
    mask_file = gridpath("scrip", "oasis", "masks.nc")

    grids = ux.open_multigrid(grid_file, mask_filename=mask_file)
    assert grids["ocn"].n_face == 8
    assert grids["atm"].n_face == 20

    ocean_only = ux.open_multigrid(
        grid_file, gridnames=["ocn"], mask_filename=mask_file
    )
    assert set(ocean_only.keys()) == {"ocn"}
    assert ocean_only["ocn"].n_face == 8

    grid_names = ux.list_grid_names(grid_file)
    assert set(grid_names) == {"ocn", "atm"}


def test_open_multigrid_mask_active_value_default(gridpath):
    """Default mask semantics keep value==1 active for both grids."""
    grid_file = gridpath("scrip", "oasis", "grids.nc")
    mask_file = gridpath("scrip", "oasis", "masks_no_atm.nc")

    grids = ux.open_multigrid(grid_file, mask_filename=mask_file)

    with xr.open_dataset(mask_file) as mask_ds:
        expected_ocn = int(mask_ds["ocn.msk"].values.sum())
        expected_atm = int(mask_ds["atm.msk"].values.sum())

    assert grids["ocn"].n_face == expected_ocn
    assert grids["atm"].n_face == expected_atm


def test_scrip_radians_units(gridpath):
    """SCRIP files with coordinates in radians are converted to degrees on load."""
    # scrip_radians.nc has a 2-cell grid whose lat/lon are stored in radians.
    # The expected degree values are: face_lon=[10, 20], face_lat=[30, 40].
    grid_file = gridpath("scrip", "scrip_radians", "scrip_radians_grid.nc")
    grid = ux.open_grid(grid_file)

    expected_face_lon = np.array([10.0, 20.0])
    expected_face_lat = np.array([30.0, 40.0])
    # 7 unique nodes: the two cells share only one corner point (15, 35)
    expected_node_lon = np.array([5., 5., 15., 15., 15., 25., 25.])
    expected_node_lat = np.array([25., 35., 25., 35., 45., 35., 45.])

    nt.assert_allclose(np.sort(grid.face_lon.values), np.sort(expected_face_lon), atol=1e-10)
    nt.assert_allclose(np.sort(grid.face_lat.values), np.sort(expected_face_lat), atol=1e-10)
    nt.assert_allclose(np.sort(grid.node_lon.values), np.sort(expected_node_lon), atol=1e-10)
    nt.assert_allclose(np.sort(grid.node_lat.values), np.sort(expected_node_lat), atol=1e-10)


@pytest.mark.parametrize(
    "chunks",
    [
        {"grid_size": 7},  # many tiny partitions
        {"grid_size": 10**6},  # one partition, larger than the grid
        "auto",  # what a caller (and the docstring) would reach for
        -1,
    ],
    ids=["tiny_chunks", "single_chunk", "auto", "minus_one"],
)
def test_scrip_dask_lazy_dedup_matches_eager(gridpath, chunks):
    """Opening a SCRIP grid with ``chunks=`` must produce the same mesh as
    the eager path, even though the underlying dedup algorithm differs
    (dask-native vs. Polars) once the corner arrays are dask-backed.

    The comparison is on corner coordinates *in winding order*, not sorted:
    the two paths are free to number nodes differently, but the order of
    corners within a face is what determines area sign and normal
    direction, so it must be preserved exactly.
    """
    grid_file = gridpath("scrip", "outCSne8", "outCSne8.nc")

    grid_eager = ux.open_grid(grid_file)
    grid_lazy = ux.open_grid(grid_file, chunks=chunks)

    assert isinstance(grid_lazy._ds["face_node_connectivity"].data, da.Array), (
        f"chunks={chunks!r} did not produce a dask-backed connectivity, so this "
        "test would silently compare the eager path against itself"
    )

    assert grid_eager.n_face == grid_lazy.n_face
    assert grid_eager.n_node == grid_lazy.n_node

    fnc_eager = grid_eager.face_node_connectivity.values
    fnc_lazy = grid_lazy.face_node_connectivity.values

    # Same set of unique nodes, independent of how each path numbered them.
    nodes_eager = np.unique(
        np.stack([grid_eager.node_lon.values, grid_eager.node_lat.values], 1), axis=0
    )
    nodes_lazy = np.unique(
        np.stack([grid_lazy.node_lon.values, grid_lazy.node_lat.values], 1), axis=0
    )
    nt.assert_allclose(nodes_eager, nodes_lazy, atol=1e-10)

    # Same corners per face, in the same order.
    nt.assert_allclose(
        grid_eager.node_lon.values[fnc_eager],
        grid_lazy.node_lon.values[fnc_lazy],
        atol=1e-10,
    )
    nt.assert_allclose(
        grid_eager.node_lat.values[fnc_eager],
        grid_lazy.node_lat.values[fnc_lazy],
        atol=1e-10,
    )


def test_scrip_dask_lazy_dedup_matches_eager_radians(gridpath):
    """The lazy path must also agree with the eager one when the file is in
    radians, i.e. when ``_values_in_degrees`` converts a dask array rather
    than returning it untouched."""
    grid_file = gridpath("scrip", "scrip_radians", "scrip_radians_grid.nc")

    grid_eager = ux.open_grid(grid_file)
    grid_lazy = ux.open_grid(grid_file, chunks={"grid_size": 3})

    assert isinstance(grid_lazy._ds["face_node_connectivity"].data, da.Array)
    assert grid_eager.n_node == grid_lazy.n_node

    fnc_eager = grid_eager.face_node_connectivity.values
    fnc_lazy = grid_lazy.face_node_connectivity.values
    nt.assert_allclose(
        grid_eager.node_lon.values[fnc_eager],
        grid_lazy.node_lon.values[fnc_lazy],
        atol=1e-10,
    )
    nt.assert_allclose(
        grid_eager.node_lat.values[fnc_eager],
        grid_lazy.node_lat.values[fnc_lazy],
        atol=1e-10,
    )


@pytest.mark.parametrize(
    "chunks",
    [
        {"grid_size": 7},  # many tiny partitions
        {"grid_size": 10**6},  # one partition, larger than the grid
        "auto",  # what a caller (and the docstring) would reach for
        -1,
    ],
    ids=["tiny_chunks", "single_chunk", "auto", "minus_one"],
)
def test_scrip_dask_and_eager_dedup_assign_identical_node_ids(gridpath, chunks):
    """The SCRIP reader's eager and dask dedup paths number nodes identically.
    (Uses ``merge_coincident_nodes=False`` intentionally, to isolate the reader's own dedup.
    Using True would instead also check the default dedup applied to all grids; this is
    tested elsewhere, see: ``test_scrip_dask_and_eager_grids_match_with_default_settings``.)
    """
    grid_file = gridpath("scrip", "outCSne8", "outCSne8.nc")
    grid_eager = ux.open_grid(grid_file, merge_coincident_nodes=False)
    grid_lazy = ux.open_grid(grid_file, chunks=chunks, merge_coincident_nodes=False)
    assert isinstance(grid_lazy._ds["face_node_connectivity"].data, da.Array), (
        f"chunks={chunks!r} did not produce a dask-backed connectivity, so this "
        "test would silently compare the eager path against itself"
    )
    assert grid_lazy == grid_eager


def test_scrip_dask_and_eager_grids_match_with_default_settings(gridpath):
    """Opening a SCRIP grid with or without ``chunks=`` gives the same grid.
    Regression test for #1905.
    """
    grid_file = gridpath("scrip", "outCSne8", "outCSne8.nc")
    assert ux.open_grid(grid_file) == ux.open_grid(grid_file, chunks=-1)


def test_lookup_node_ids_preserves_input_order():
    """``_lookup_node_ids`` must return ids positionally aligned with its
    inputs, and must find every corner.

    ``map_blocks`` splices each block's output back by position, so a lookup
    that reordered rows would build every face from the wrong corners -- a
    silently wrong mesh, not an error. The lookup is a binary search over the
    sorted unique-node arrays; that the dask dedup really hands it a sorted
    table is pinned by ``test_scrip_dask_lazy_dedup_matches_eager``, which
    fails if the sort is missing or sorts on longitude alone.
    """
    # sorted lexicographically by (lon, lat), as the dedup produces them
    unq_lon = np.array([10.0, 20.0, 30.0])
    unq_lat = np.array([1.0, 2.0, 3.0])

    # blocks repeat nodes, as a real corner table does, in neither sorted nor
    # lookup order
    lon_block = np.array([20.0, 30.0, 10.0, 20.0, 10.0])
    lat_block = np.array([2.0, 3.0, 1.0, 2.0, 1.0])

    ids = _lookup_node_ids(lon_block, lat_block, (unq_lon, unq_lat))

    nt.assert_array_equal(ids, np.array([1, 2, 0, 1, 0], dtype=INT_DTYPE))
    assert len(ids) == len(lon_block)

    # the property face_node_connectivity depends on: ids round-trip back to
    # the coordinates they came from
    nt.assert_allclose(unq_lon[ids], lon_block)
    nt.assert_allclose(unq_lat[ids], lat_block)


def test_lookup_node_ids_rejects_a_corner_it_cannot_find():
    """A corner absent from the unique table must raise, not guess.

    searchsorted returns an insertion point for a missing key rather than an
    error, so without the check a mismatch between the two halves of the
    dedup would map that corner to an arbitrary neighbouring node.
    """
    unq_lon = np.array([10.0, 20.0])
    unq_lat = np.array([1.0, 2.0])

    with pytest.raises(GridInvalidError, match="absent from the unique-node table"):
        _lookup_node_ids(np.array([15.0]), np.array([1.5]), (unq_lon, unq_lat))


def test_scrip_dedup_merges_nan_corners():
    """Corners decoded from a ``_FillValue`` are NaN, and NaN != NaN, so a
    naive comparison would make every one its own node. Both paths must merge
    equal pairs into one node, or the same file gets a different mesh
    depending on whether chunks= was passed.
    """
    lon = np.array([0.0, 10.0, np.nan, np.nan, 10.0, np.nan, np.nan, np.nan])
    lat = np.array([0.0, 5.0, np.nan, np.nan, 5.0, np.nan, 1.0, 1.0])
    # unique pairs: (0, 0), (10, 5), (nan, nan), (nan, 1)

    eager = _dedup_scrip_nodes_eager(lon, lat)
    lazy = _dedup_scrip_nodes_dask(
        da.from_array(lon, chunks=3), da.from_array(lat, chunks=3)
    )

    for unq_lon, unq_lat, inv in (eager, lazy):
        inv = np.asarray(inv)
        assert len(unq_lon) == 4
        # every corner maps back to its own coordinates (NaN == NaN here)
        nt.assert_array_equal(unq_lon[inv], lon)
        nt.assert_array_equal(unq_lat[inv], lat)


def test_scrip_open_with_one_corner_variable_in_memory(gridpath):
    """A chunked Dataset whose corner_lat is already in memory must open like the
    eager path. map_blocks passes a non-dask argument whole to every block,
    so without matching chunks each lon block was paired with the wrong
    latitudes.
    """
    grid_file = gridpath("scrip", "outCSne8", "outCSne8.nc")
    grid_eager = ux.open_grid(grid_file)

    ds = xr.open_dataset(grid_file, chunks={"grid_size": 50})
    # only corner_lat in memory; corner_lon stays dask-backed
    ds["grid_corner_lat"].load()
    grid_mixed = ux.open_grid(ds)

    fnc_eager = grid_eager.face_node_connectivity.values
    fnc_mixed = grid_mixed.face_node_connectivity.values
    nt.assert_allclose(
        grid_eager.node_lon.values[fnc_eager], grid_mixed.node_lon.values[fnc_mixed]
    )
    nt.assert_allclose(
        grid_eager.node_lat.values[fnc_eager], grid_mixed.node_lat.values[fnc_mixed]
    )


@pytest.mark.parametrize("chunks", [None, {"grid_size": 10}], ids=["eager", "dask"])
def test_scrip_open_empty_grid(gridpath, chunks):
    """A SCRIP grid with no faces opens as an empty mesh on both paths."""
    ds = xr.open_dataset(gridpath("scrip", "outCSne8", "outCSne8.nc"))
    ds = ds.isel(grid_size=slice(0, 0))
    if chunks is not None:
        ds = ds.chunk(chunks)

    grid = ux.open_grid(ds)

    assert grid.n_face == 0
    assert grid.n_node == 0


def test_scrip_dask_dedup_passes_shuffle_method_explicitly(monkeypatch):
    """dask's drop_duplicates prefers an order-preserving shuffle and
    overrides a method set through dask.config rather than honoring it, so a
    caller's choice only takes effect when passed as an argument. Pin that a
    configured method is forwarded, and that with nothing configured the
    reader forwards nothing and leaves the choice to dask.
    """
    requested = []
    sentinel = object()
    drop_duplicates = dd.DataFrame.drop_duplicates

    def spy(self, *args, **kwargs):
        requested.append(kwargs.get("shuffle_method", sentinel))
        return drop_duplicates(self, *args, **kwargs)

    monkeypatch.setattr(dd.DataFrame, "drop_duplicates", spy)

    lon = da.from_array(np.array([0.0, 1.0, 0.0, 2.0]), chunks=2)
    lat = da.from_array(np.array([5.0, 6.0, 5.0, 7.0]), chunks=2)

    with dask.config.set({"dataframe.shuffle.method": None}):
        _dedup_scrip_nodes_dask(lon, lat)
    with dask.config.set({"dataframe.shuffle.method": "tasks"}):
        _dedup_scrip_nodes_dask(lon, lat)

    assert requested == [sentinel, "tasks"]


def test_scrip_dask_dedup_does_not_materialize_corner_arrays(gridpath):
    """The point of the dask path is that the full corner table is never
    resident. Guard it: the connectivity must still be lazy after open, so
    a future refactor that quietly calls ``.compute()`` in the reader --
    reintroducing the OOM this path exists to avoid -- fails here rather
    than only on a multi-GB file nobody runs in CI.
    """
    grid = ux.open_grid(gridpath("scrip", "outCSne8", "outCSne8.nc"), chunks="auto")

    fnc = grid._ds["face_node_connectivity"].data
    assert isinstance(fnc, da.Array)
    assert fnc.npartitions >= 1


def test_open_multigrid_mask_active_value_per_grid_override(gridpath):
    """Per-grid override supports masks with different active values."""
    grid_file = gridpath("scrip", "oasis", "grids.nc")
    mask_file = gridpath("scrip", "oasis", "masks_no_atm.nc")

    grids = ux.open_multigrid(
        grid_file,
        mask_filename=mask_file,
        mask_active_value={"atm": 0, "ocn": 1},
    )

    with xr.open_dataset(mask_file) as mask_ds:
        expected_ocn = int(mask_ds["ocn.msk"].values.sum())
        expected_atm = int((mask_ds["atm.msk"].values == 0).sum())

    assert grids["ocn"].n_face == expected_ocn
    assert grids["atm"].n_face == expected_atm


_FV = INT_FILL_VALUE


@pytest.mark.parametrize(
    ("row", "expected"),
    [
        ([0, 1, 2, 3], [0, 1, 2, 3]),
        ([4, 5, 6, 6], [4, 5, 6, _FV]),  # trailing repeat, as _encode_scrip writes it
        ([7, 8, 9, 7], [8, 9, 7, _FV]),  # closed ring: drops the first corner
        ([1, 1, 2, 3], [1, 2, 3, _FV]),  # repeat at the start
        ([3, _FV, 4, 5, 5], [3, 4, 5, _FV, _FV]),  # fill mid-row is padding
        ([1, 2, 1, 3], [1, 2, 1, 3]),  # bowtie: kept as written
        ([0, 0, 0, 0], [0, 0, 0, 0]),  # fewer than three distinct corners:
        ([1, 1, 2, 2], [1, 1, 2, 2]),  # degenerate in the file, left visible
    ],
    ids=[
        "quad",
        "trailing",
        "closed-ring",
        "leading",
        "fill-mid-row",
        "bowtie",
        "one-node",
        "two-nodes",
    ],
)
def test_collapse_repeated_face_corners_without_merge_map(row, expected):
    """SCRIP pads a short face by repeating a corner; the reader undoes that.

    With no merge map every repeating row is inspected. Only cyclically
    adjacent repeats collapse, as on the coincident-node merge path, and the
    input is never modified in place.
    """
    face_nodes = np.array([row], dtype=INT_DTYPE)
    original = face_nodes.copy()

    nt.assert_array_equal(
        _collapse_repeated_face_corners(face_nodes, raise_on_nonconsecutive=False),
        [expected],
    )
    nt.assert_array_equal(face_nodes, original)


@pytest.mark.parametrize("chunks", [None, {"grid_size": 1}])
def test_read_scrip_collapses_repeated_corners(tmp_path, chunks):
    """The reader recovers real face sizes from repeated and missing corners,
    eagerly and lazily across several blocks, and keeps a bowtie as written."""
    a, b, c, d, e = (0.0, 0.0), (10.0, 0.0), (10.0, 10.0), (0.0, 10.0), (20.0, 0.0)
    nan = (np.nan, np.nan)
    rings = [
        [a, b, c, d],  # quad
        [b, e, c, c],  # triangle, trailing repeat
        [a, c, d, a],  # triangle, closed ring
        [b, e, c, nan],  # triangle, missing corner (files from before this fix)
        [a, b, a, c],  # bowtie
    ]
    corners = np.array(rings)
    path = tmp_path / "repeated_corners.scrip.nc"
    xr.Dataset(
        {
            "grid_corner_lon": (("grid_size", "grid_corners"), corners[..., 0]),
            "grid_corner_lat": (("grid_size", "grid_corners"), corners[..., 1]),
            "grid_center_lon": (("grid_size",), np.nanmean(corners[..., 0], axis=1)),
            "grid_center_lat": (("grid_size",), np.nanmean(corners[..., 1], axis=1)),
            "grid_imask": (("grid_size",), np.ones(len(rings), dtype="i4")),
        }
    ).to_netcdf(path)

    grid = ux.open_grid(path, **({} if chunks is None else {"chunks": chunks}))
    if chunks is not None:
        assert grid.face_node_connectivity.chunks is not None
    conn = np.asarray(grid.face_node_connectivity.values)

    nt.assert_array_equal(grid.n_nodes_per_face.values, [4, 3, 3, 3, 4])
    # The faces use the five real corners. (The missing corner still dedupes
    # into a node of its own, unreferenced, as it always has.)
    assert len(np.unique(conn[conn != INT_FILL_VALUE])) == 5
    # A leftover -1 would be a valid index that wraps to the last node
    assert ((conn >= 0) | (conn == INT_FILL_VALUE)).all()


@pytest.mark.parametrize(
    "padded",
    [[1, 4, 2, _FV], [_FV, 1, 4, 2], [1, _FV, 4, 2]],
    ids=["trailing-fill", "leading-fill", "fill-mid-row"],
)
def test_encode_scrip_padding_keeps_the_face(padded, tmp_path):
    """A padded triangle is written as the same triangle, wherever its fill sits.

    Its corners are packed to the front and the last one repeated, and the
    exported center is the one the unpadded triangle gets: counting the repeat
    would pull it toward that corner.
    """
    node_lon = np.array([0.0, 10.0, 10.0, 0.0, 20.0])
    node_lat = np.array([0.0, 0.0, 10.0, 10.0, 0.0])
    triangle = ux.Grid.from_topology(node_lon, node_lat, np.array([[1, 4, 2]]))
    padded = ux.Grid.from_topology(
        node_lon, node_lat, np.array([padded]), fill_value=INT_FILL_VALUE
    )

    expected = triangle.to_xarray("scrip")
    encoded = padded.to_xarray("scrip")

    nt.assert_array_equal(encoded["grid_corner_lon"], [node_lon[[1, 4, 2, 2]]])
    nt.assert_array_equal(encoded["grid_corner_lat"], [node_lat[[1, 4, 2, 2]]])
    for name in ("grid_center_lon", "grid_center_lat"):
        nt.assert_allclose(encoded[name], expected[name], rtol=0, atol=1e-12)

    path = tmp_path / "padded_triangle.scrip.nc"
    encoded.to_netcdf(path)
    nt.assert_array_equal(ux.open_grid(path).n_nodes_per_face.values, [3])


def test_scrip_load_is_deterministic():
    """Ensure loading the same SCRIP grid file repeatedly does not change results.
    Regression test for issue #1738.
    """
    examples = ["scrip-ne30pg2", "scrip-outCSne8"]
    n_faces = [21600, 384]
    for config in ({}, {"dataframe.shuffle.method": "disk"}):
        # "disk" can be more prone to nondeterminism than dask's default.
        with dask.config.set(config):
            for example, n_face in zip(examples, n_faces):
                for kw in (dict(), dict(chunks="auto"), dict(chunks={"grid_size": n_face // 4})):
                    # load 3 times instead of 2, to drastically reduce the odds of
                    # non-deterministic results which "just happen" to align.
                    gridA = ux.tutorial.open_grid(example, **kw)
                    gridB = ux.tutorial.open_grid(example, **kw)
                    gridC = ux.tutorial.open_grid(example, **kw)
                    assert gridA == gridB == gridC


def test_scrip_parses_grid_area(gridpath):
    """``grid_area`` in radians^2 is used as ``face_areas`` instead of being recomputed."""
    grid_file = gridpath("scrip", "ne30pg2", "grid.nc")
    with xr.open_dataset(grid_file) as ds:
        grid_area = ds["grid_area"].values

    grid = ux.open_grid(grid_file)
    assert "face_areas" in grid._ds
    nt.assert_array_equal(grid.face_areas.values, grid_area)
    jacobian = grid.face_jacobian
    nt.assert_array_equal(jacobian, grid.compute_face_areas(return_jacobian=True)[1])
    nt.assert_allclose(grid.face_areas.values, grid.compute_face_areas(), rtol=1e-10)


def test_scrip_grid_area_without_unit_sphere_units_is_ignored(gridpath):
    """``grid_area`` without square-radian units is not trusted as face areas."""
    # scrip_radians_grid.nc has a placeholder grid_area of 1.0 and no units
    grid = ux.open_grid(gridpath("scrip", "scrip_radians", "scrip_radians_grid.nc"))
    assert "face_areas" not in grid._ds
    nt.assert_allclose(grid.face_areas.values, grid.compute_face_areas())

    with xr.open_dataset(gridpath("scrip", "ne30pg2", "grid.nc")) as ds:
        ds["grid_area"].attrs["units"] = "m^2"
        grid = ux.open_grid(ds)
    assert "face_areas" not in grid._ds
