import uxarray as ux
import os
import pytest
import xarray as xr
import numpy as np
from uxarray.constants import ERROR_TOLERANCE, INT_FILL_VALUE
from uxarray.errors import GridInvalidError


def test_read_esmf(gridpath):
    """Tests the reading of an ESMF grid file and its encoding into the UGRID
    conventions."""
    uxgrid = ux.open_grid(gridpath("esmf", "ne30", "ne30pg3.grid.nc"))

    dims = ['n_node', 'n_face', 'n_max_face_nodes']
    coords = ['node_lon', 'node_lat', 'face_lon', 'face_lat']
    conns = ['face_node_connectivity', 'n_nodes_per_face']

    for dim in dims:
        assert dim in uxgrid._ds.dims

    for coord in coords:
        assert coord in uxgrid._ds

    for conn in conns:
        assert conn in uxgrid._ds

def test_read_esmf_element_area(gridpath):
    """``elementArea`` in radians^2 is used as ``face_areas``."""
    grid_file = gridpath("esmf", "ne30", "ne30pg3.grid.nc")
    with xr.open_dataset(grid_file) as ds:
        element_area = ds["elementArea"].values

    uxgrid = ux.open_grid(grid_file)
    assert "face_areas" in uxgrid._ds
    np.testing.assert_array_equal(uxgrid.face_areas.values, element_area)
    np.testing.assert_allclose(
        uxgrid.face_areas.values, uxgrid.compute_face_areas(), rtol=1e-10
    )

def test_read_esmf_dataset(gridpath, datasetpath):
    """Tests the constructing of a UxDataset from an ESMF Grid and Data
    File."""
    uxds = ux.open_dataset(gridpath("esmf", "ne30", "ne30pg3.grid.nc"),
                           datasetpath("esmf", "ne30", "ne30pg3.data.nc"))

    dims = ['n_node', 'n_face']

    for dim in dims:
        assert dim in uxds.dims

@pytest.mark.parametrize("mask_and_scale", [True, False])
@pytest.mark.parametrize(
    "num_element_conn", [[4, 3, 3], [4, 4, 4]], ids=["counted", "miscounted"]
)
def test_read_esmf_padding_independent_of_cf_decoding(
    num_element_conn, mask_and_scale, tmp_path
):
    """Padding is recognized whether or not xarray decoded the fill value.

    ESMF pads a short face in `elementConn` with that variable's `_FillValue`.
    With CF decoding on, xarray replaces it with NaN and promotes the array to
    float; with decoding off, the raw -1 comes through. Casting first and checking
    for INT_FILL_VALUE afterwards recognizes neither: the raw -1 becomes the index
    -2, and the NaN cast is platform-dependent -- arm64 gives 0, so the padding
    decodes to -1, a negative index that silently wraps to the last node.

    So the padding has to be located before the cast, from `numElementConn`.
    """
    node_lon = np.array([0.0, 120.0, 120.0, 0.0, 240.0])
    node_lat = np.array([0.0, 0.0, 10.0, 10.0, 5.0])

    # 1-based and -1 padded, as ESMF specifies: one quad and two triangles
    in_ds = xr.Dataset(
        {
            "nodeCoords": xr.DataArray(
                np.column_stack([node_lon, node_lat]),
                dims=("nodeCount", "coordDim"),
                attrs={"units": "degrees"},
            ),
            "elementConn": xr.DataArray(
                np.array([[1, 2, 3, 4], [2, 5, 3, -1], [1, 4, 5, -1]], dtype=np.int32),
                dims=("elementCount", "maxNodePElement"),
                attrs={"_FillValue": np.int32(-1)},
            ),
            "numElementConn": xr.DataArray(
                np.array(num_element_conn, dtype=np.byte), dims="elementCount"
            ),
        }
    )

    path = tmp_path / "esmf_ragged.nc"
    in_ds.to_netcdf(path)

    with xr.open_dataset(path, mask_and_scale=mask_and_scale) as raw:
        uxgrid = ux.open_grid(raw)

    np.testing.assert_array_equal(
        uxgrid.face_node_connectivity.values,
        np.array([
            [0, 1, 2, 3],
            [1, 4, 2, INT_FILL_VALUE],
            [0, 3, 4, INT_FILL_VALUE],
        ]),
    )
    # The connectivity knows each face's real size whatever the file claimed
    real_sizes = (uxgrid.face_node_connectivity.values != INT_FILL_VALUE).sum(axis=1)
    np.testing.assert_array_equal(real_sizes, [4, 3, 3])

    # "n_nodes_per_face" is still the declared count, so a miscount survives here
    np.testing.assert_array_equal(uxgrid.n_nodes_per_face.values, num_element_conn)
    assert uxgrid.n_node == 5

def test_read_esmf_1d_element_conn(gridpath, tmp_path):
    """A 1D `elementConn` sized by `connectionCount` reads the same as the 2D form."""
    path_2d = gridpath("esmf", "ne30", "ne30pg3.grid.nc")
    with xr.open_dataset(path_2d) as ds_2d:
        grid_2d = ux.open_grid(ds_2d)

        # mix in a triangle so the ragged layout is exercised
        conn = ds_2d["elementConn"].values.copy()
        counts = ds_2d["numElementConn"].values.copy()
        conn[0, 3] = -1
        counts[0] = 3
        mask = np.arange(conn.shape[1]) < counts[:, np.newaxis]

        ds_1d = ds_2d.drop_vars(["elementConn", "numElementConn"])
        ds_1d["numElementConn"] = xr.DataArray(counts, dims="elementCount")
        ds_1d["elementConn"] = xr.DataArray(
            conn[mask], dims="connectionCount", attrs={"start_index": 1}
        )

    path_1d = tmp_path / "esmf_1d.nc"
    ds_1d.to_netcdf(path_1d)
    grid_1d = ux.open_grid(path_1d)

    expected = grid_2d.face_node_connectivity.values.copy()
    expected[0, 3] = INT_FILL_VALUE
    assert "maxNodePElement" not in ds_1d.dims
    np.testing.assert_array_equal(grid_1d.face_node_connectivity.values, expected)
    np.testing.assert_array_equal(grid_1d.n_nodes_per_face.values, counts)
    np.testing.assert_array_equal(grid_1d.node_lon.values, grid_2d.node_lon.values)

def test_read_esmf_1d_element_conn_upstream_fixture(gridpath):
    """A 1D `elementConn` file taken unmodified from the ESMF project's own tests.

    `test/meshfiles/esmf/esmf_upstream_1d_elemconn/test_sph_1D_elemConn_esmf.nc` is
    copied unmodified from ESMF's own test suite
    (`src/Infrastructure/Mesh/tests/data/test_sph_1D_elemConn_esmf.nc`), where it is
    read by `ESMF_MeshFileIOUTest.F90` to test ESMF's own ESMFMesh reader against a 1D
    `elementConn` layout. ``esmpy.Mesh(filename=..., filetype=esmpy.FileFormat.ESMFMESH)``
    (ESMF's own mesh reader, not uxarray's) reads this file and reports
    ``mesh.size == [16, 12]`` (node count, element count), matching what uxarray parses
    below -- this is not a file manufactured for this PR, it is the file ESMF itself
    uses to test its own 1D `elementConn` support.
    """
    uxgrid = ux.open_grid(
        gridpath("esmf", "esmf_upstream_1d_elemconn", "test_sph_1D_elemConn_esmf.nc")
    )

    assert uxgrid.n_node == 16
    assert uxgrid.n_face == 12
    np.testing.assert_array_equal(
        uxgrid.n_nodes_per_face.values, [3, 3, 3, 3, 4, 4, 4, 4, 4, 4, 3, 3]
    )
    assert uxgrid.validate()

def _write_esmf_1d(path, element_conn, num_element_conn, **conn_attrs):
    node = np.array([[0, 0], [10, 0], [10, 10], [0, 10], [20, 0], [30, 0], [25, 10]], float)
    xr.Dataset({
        "nodeCoords": (("nodeCount", "coordDim"), node, {"units": "degrees"}),
        "elementConn": ("connectionCount", np.array(element_conn, "i4"), conn_attrs),
        "numElementConn": ("elementCount", np.array(num_element_conn, "i4")),
    }).to_netcdf(path)
    return path


def test_read_esmf_float_start_index(tmp_path):
    """A double `start_index` (e.g. `0.`) still gives integer connectivity."""
    path = _write_esmf_1d(tmp_path / "f.nc", [0, 1, 2, 3, 4, 5, 6], [4, 3], start_index=0.0)
    uxgrid = ux.open_grid(path)
    assert uxgrid.face_node_connectivity.dtype.kind == "i"
    np.testing.assert_array_equal(
        uxgrid.face_node_connectivity.values,
        [[0, 1, 2, 3], [4, 5, 6, INT_FILL_VALUE]],
    )


def test_read_esmf_polygon_break_raises(tmp_path):
    """A multi-polygon element must not be read as indices counted from the end."""
    path = _write_esmf_1d(
        tmp_path / "b.nc", [0, 1, 2, 3, 4, 5, -8, 4, 5, 6], [4, 6],
        start_index=0, polygon_break_value=-8,
    )
    with pytest.raises(NotImplementedError, match="polygon_break_value"):
        ux.open_grid(path)

def test_read_esmf_polygon_break_in_padding_is_ignored(tmp_path):
    """A break value that only appears as padding is not a multi-polygon element."""
    node = np.array([[0, 0], [10, 0], [10, 10], [0, 10], [20, 0], [30, 0], [25, 10]], float)
    conn = np.array([[1, 2, 3, 4], [5, 6, 7, -1]], "i4")
    path = tmp_path / "pad.nc"
    xr.Dataset({
        "nodeCoords": (("nodeCount", "coordDim"), node, {"units": "degrees"}),
        "elementConn": (("elementCount", "maxNodePElement"), conn,
                        {"start_index": 1, "polygon_break_value": -1}),
        "numElementConn": ("elementCount", np.array([4, 3], "i4")),
    }).to_netcdf(path)
    np.testing.assert_array_equal(
        ux.open_grid(path).face_node_connectivity.values,
        [[0, 1, 2, 3], [4, 5, 6, INT_FILL_VALUE]],
    )


@pytest.mark.parametrize("bad", [-2, 7])
def test_read_esmf_out_of_range_index_raises(tmp_path, bad):
    """Indices outside the node range are rejected instead of wrapping around."""
    path = _write_esmf_1d(
        tmp_path / "r.nc", [0, 1, 2, 3, 4, 5, bad], [4, 3], start_index=0
    )
    with pytest.raises(GridInvalidError, match="outside"):
        ux.open_grid(path)

def test_esmf_round_trip_consistency(gridpath):
    """Test round-trip serialization of grid objects through ESMF xarray format.

    Validates that grid objects can be successfully converted to ESMF xarray.Dataset
    format, serialized to disk, and reloaded while maintaining numerical accuracy
    and topological integrity.

    The test verifies:
    - Successful conversion to ESMF xarray format
    - File I/O round-trip consistency
    - Preservation of face-node connectivity (exact)
    - Preservation of node coordinates (within numerical tolerance)

    Raises:
        AssertionError: If any round-trip validation fails
    """
    # Load original grid
    original_grid = ux.open_grid(gridpath("ugrid", "outCSne30", "outCSne30.ug"))

    # Convert to ESMF xarray format
    esmf_dataset = original_grid.to_xarray("ESMF")

    # Verify dataset structure
    assert isinstance(esmf_dataset, xr.Dataset)
    assert 'nodeCoords' in esmf_dataset
    assert 'elementConn' in esmf_dataset

    # Define output file path
    esmf_filepath = "test_esmf_ne30.nc"

    # Remove existing test file to ensure clean state
    if os.path.exists(esmf_filepath):
        os.remove(esmf_filepath)

    try:
        # Serialize dataset to disk
        esmf_dataset.to_netcdf(esmf_filepath)

        # Reload grid from serialized file
        reloaded_grid = ux.open_grid(esmf_filepath)

        # Validate topological consistency (face-node connectivity)
        # Integer connectivity arrays must be exactly preserved
        np.testing.assert_array_equal(
            original_grid.face_node_connectivity.values,
            reloaded_grid.face_node_connectivity.values,
            err_msg="ESMF face connectivity mismatch"
        )

        # Validate coordinate consistency with numerical tolerance
        # Coordinate transformations and I/O precision may introduce minor differences
        np.testing.assert_allclose(
            original_grid.node_lon.values,
            reloaded_grid.node_lon.values,
            err_msg="ESMF longitude mismatch",
            rtol=ERROR_TOLERANCE
        )
        np.testing.assert_allclose(
            original_grid.node_lat.values,
            reloaded_grid.node_lat.values,
            err_msg="ESMF latitude mismatch",
            rtol=ERROR_TOLERANCE
        )

    finally:
        # Clean up temporary test file
        if os.path.exists(esmf_filepath):
            os.remove(esmf_filepath)


def test_encode_esmf_ragged_indices_are_usable(tmp_path):
    """Every index written to elementConn names a real node or is the fill value.

    `elementConn` is encoded as int32. Offsetting INT_FILL_VALUE along with the
    valid indices leaves `-2**63 + 1` in the padded slots, which the narrowing
    truncates to `1` -- node 0, indistinguishable from a real vertex to any
    reader. Nothing raises, so check the encoded output rather than a round trip.
    """
    uxgrid = ux.Grid.from_topology(
        node_lon=np.array([0.0, 120.0, 120.0, 0.0, 240.0]),
        node_lat=np.array([0.0, 0.0, 10.0, 10.0, 5.0]),
        face_node_connectivity=np.array([
            [0, 1, 2, 3],
            [1, 4, 2, INT_FILL_VALUE],
            [0, 3, 4, INT_FILL_VALUE],
        ]),
        fill_value=INT_FILL_VALUE,
    )

    # The padded slots are exactly the ones numElementConn reports as unused
    is_padding = np.array([
        [False, False, False, False],
        [False, False, False, True],
        [False, False, False, True],
    ])

    encoded = uxgrid.to_xarray("ESMF")
    assert encoded["elementConn"].attrs["_FillValue"] == -1
    np.testing.assert_array_equal(encoded["elementConn"].values == -1, is_padding)
    np.testing.assert_array_equal(encoded["numElementConn"].values, [4, 3, 3])

    # Check what actually lands on disk: the fill value has to survive int32
    path = tmp_path / "esmf_ragged.nc"
    encoded.to_netcdf(path)
    with xr.open_dataset(path, mask_and_scale=False) as ds:
        on_disk = ds["elementConn"].values

    assert on_disk.dtype == np.int32
    np.testing.assert_array_equal(on_disk == -1, is_padding)

    valid = on_disk[~is_padding]
    assert valid.min() >= 1, "elementConn holds an index below 1"
    assert valid.max() <= uxgrid.n_node, "elementConn indexes a node that does not exist"
