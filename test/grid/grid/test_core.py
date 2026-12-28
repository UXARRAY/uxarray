import dask.array as da
import numpy as np
import numpy.testing as nt
import pytest
import xarray as xr

import uxarray as ux
from uxarray.constants import INT_FILL_VALUE
from uxarray.grid.connectivity import (
    _merge_coincident_grid_ds_nodes,
    _spec_guarantees_unique_nodes,
)
from uxarray.grid.validation import (
    _check_duplicate_nodes_indices,
    _find_duplicate_node_map,
    _find_duplicate_nodes,
)
from uxarray.errors import GridInvalidError


def test_grid_with_holes(gridpath):
    """Test _holes_in_mesh function."""
    grid_without_holes = ux.open_grid(gridpath("mpas", "QU", "mesh.QU.1920km.151026.nc"))
    grid_with_holes = ux.open_grid(gridpath("mpas", "QU", "oQU480.231010.nc"))

    assert grid_with_holes.partial_sphere_coverage
    assert grid_without_holes.global_sphere_coverage


def test_grid_init_verts():
    """Create a uxarray grid from multiple face vertices with duplicate nodes and saves a ugrid file."""
    cart_x = [
        0.577340924821405, 0.577340924821405, 0.577340924821405,
        0.577340924821405, -0.577345166204668, -0.577345166204668,
        -0.577345166204668, -0.577345166204668
    ]
    cart_y = [
        0.577343045516932, 0.577343045516932, -0.577343045516932,
        -0.577343045516932, 0.577338804118089, 0.577338804118089,
        -0.577338804118089, -0.577338804118089
    ]
    cart_z = [
        0.577366836872017, -0.577366836872017, 0.577366836872017,
        -0.577366836872017, 0.577366836872017, -0.577366836872017,
        0.577366836872017, -0.577366836872017
    ]

    face_vertices = [
        [0, 1, 2, 3],  # front face
        [1, 5, 6, 2],  # right face
        [5, 4, 7, 6],  # back face
        [4, 0, 3, 7],  # left face
        [3, 2, 6, 7],  # top face
        [4, 5, 1, 0]  # bottom face
    ]

    faces_coords = []
    for face in face_vertices:
        face_coords = []
        for vertex_index in face:
            face_coords.append([cart_x[vertex_index], cart_y[vertex_index], cart_z[vertex_index]])
        faces_coords.append(face_coords)

    grid_verts = ux.open_grid(faces_coords, latlon=False)

    # validate the grid
    assert grid_verts.validate()


def test_read_scrip(gridpath):
    """Test to check the read_scrip function."""
    grid_scrip = ux.open_grid(gridpath("scrip", "outCSne8", "outCSne8.nc"))
    assert grid_scrip.validate()


def test_operators_eq(gridpath):
    """Test to check the == operator."""
    grid_mpas_1 = ux.open_grid(gridpath("mpas", "QU", "mesh.QU.1920km.151026.nc"))
    grid_mpas_2 = ux.open_grid(gridpath("mpas", "QU", "mesh.QU.1920km.151026.nc"))

    assert grid_mpas_1 == grid_mpas_2


def test_operators_ne(gridpath):
    """Test to check the != operator."""
    grid_mpas = ux.open_grid(gridpath("mpas", "QU", "mesh.QU.1920km.151026.nc"))
    grid_scrip = ux.open_grid(gridpath("scrip", "outCSne8", "outCSne8.nc"))

    assert grid_mpas != grid_scrip

    # Regression test for #1881: == must check lon AND lat, not just one or the other.
    # construct some grids with same connectivity, and same lon or same lat, but not both.
    lonA = [0, 10, 20, 30]
    lonB = [30, 40, 50, 60]
    lat0 = [0, 0, 10, 10]
    lat1 = [30, 30, 40, 40]
    conn = [[0,1,2],[1,2,3]]
    gridA0 = ux.Grid.from_topology(node_lon=lonA, node_lat=lat0, face_node_connectivity=conn)
    gridA1 = ux.Grid.from_topology(node_lon=lonA, node_lat=lat1, face_node_connectivity=conn)
    gridB0 = ux.Grid.from_topology(node_lon=lonB, node_lat=lat0, face_node_connectivity=conn)
    gridB1 = ux.Grid.from_topology(node_lon=lonB, node_lat=lat1, face_node_connectivity=conn)

    assert gridA0 != gridA1
    assert gridA0 != gridB0
    assert gridA1 != gridB1
    assert gridB0 != gridB1


def test_grid_properties(gridpath):
    """Tests to see if accessing variables through set properties is equal to using the dict."""
    grid_CSne30 = ux.open_grid(gridpath("ugrid", "outCSne30", "outCSne30.ug"))
    xr.testing.assert_equal(grid_CSne30.node_lon, grid_CSne30._ds["node_lon"])
    xr.testing.assert_equal(grid_CSne30.node_lat, grid_CSne30._ds["node_lat"])
    xr.testing.assert_equal(grid_CSne30.face_node_connectivity, grid_CSne30._ds["face_node_connectivity"])

    n_nodes = grid_CSne30.node_lon.shape[0]
    n_faces, n_face_nodes = grid_CSne30.face_node_connectivity.shape

    assert n_nodes == grid_CSne30.n_node
    assert n_faces == grid_CSne30.n_face
    assert n_face_nodes == grid_CSne30.n_max_face_nodes

    grid_geoflow = ux.open_grid(gridpath("ugrid", "geoflow-small", "grid.nc"))


def test_class_methods_from_dataset(gridpath):
    # UGRID
    xrds = xr.open_dataset(gridpath("ugrid", "geoflow-small", "grid.nc"))
    uxgrid = ux.Grid.from_dataset(xrds)

    # MPAS
    xrds = xr.open_dataset(gridpath("mpas", "QU", "mesh.QU.1920km.151026.nc"))
    uxgrid = ux.Grid.from_dataset(xrds, use_dual=False)
    uxgrid = ux.Grid.from_dataset(xrds, use_dual=True)

    # Exodus
    xrds = xr.open_dataset(gridpath("exodus", "outCSne8", "outCSne8.g"))
    uxgrid = ux.Grid.from_dataset(xrds)

    # SCRIP
    xrds = xr.open_dataset(gridpath("scrip", "outCSne8", "outCSne8.nc"))
    uxgrid = ux.Grid.from_dataset(xrds)


def test_dual_mesh_mpas(gridpath):
    """Test dual mesh creation for MPAS grids."""
    grid = ux.open_grid(gridpath("mpas", "QU", "mesh.QU.1920km.151026.nc"), use_dual=False)
    mpas_dual = ux.open_grid(gridpath("mpas", "QU", "mesh.QU.1920km.151026.nc"), use_dual=True)

    dual = grid.get_dual()

    assert dual.n_face == mpas_dual.n_face
    assert dual.n_node == mpas_dual.n_node
    assert dual.n_max_face_nodes == mpas_dual.n_max_face_nodes

    nt.assert_equal(dual.face_node_connectivity.values, mpas_dual.face_node_connectivity.values)


def test_dual_duplicate(gridpath):
    """Test dual mesh creation on a grid whose source file has duplicate
    (coincident) node indices, merged at construction time."""
    grid_path = gridpath("ugrid", "geoflow-small", "grid.nc")
    grid = ux.open_grid(grid_path)

    # The source file really does contain duplicates: 6000 node coordinates for
    # 3842 distinct locations, so 2158 indices are coincident with an earlier one.
    # The count is hard-coded here only to guard against unexpected
    # regressions in which duplicates are identified; it is not independently
    # derived from the source file. For a correctness check of the duplicate
    # identification itself, see test_duplicate_nodes_minimal_example.
    duplicates = _find_duplicate_nodes(grid)
    assert grid.n_node == 6000
    assert len(duplicates) == 2158

    # Connectivity is canonicalized to a single index per coincident group, so no
    # face references any duplicate index.
    assert not _check_duplicate_nodes_indices(grid)
    # duplicate coordinates are left in place by design, but connectivity is
    # fully canonicalized, so validation passes
    assert grid.validate()

    dual = grid.get_dual()

    assert dual.n_node == grid.n_face

    # One dual face per node that is a corner of at least three faces. After the
    # merge, 3842 distinct nodes remain; every one is touched by at least three
    # faces and therefore produces a dual cell.
    face_nodes = grid.face_node_connectivity.values
    faces_per_node = np.bincount(
        face_nodes[face_nodes != INT_FILL_VALUE], minlength=grid.n_node
    )
    assert grid.n_node - len(duplicates) == 3842
    assert (faces_per_node >= 3).sum() == 3842
    assert dual.n_face == 3842

    dataset = ux.open_dataset(grid_path, grid_path)
    dual_ds = dataset.get_dual()
    assert dual_ds.uxgrid.n_face == dual.n_face


def test_dual_duplicate_geos_cs(gridpath):
    """Test dual mesh creation on a cube-sphere grid with duplicate node
    indices (issue #865)."""
    grid_path = gridpath("geos-cs", "c12", "test-c12.native.nc4")
    grid = ux.open_grid(grid_path)

    assert len(_find_duplicate_nodes(grid)) > 0
    assert not _check_duplicate_nodes_indices(grid)

    dual = grid.get_dual()
    assert dual.n_node == grid.n_face
    assert dual.n_face > 0


def test_duplicate_nodes_minimal_example():
    """Two quads that share an edge, but whose shared corners are stored twice.

    Nodes 1 and 2 are repeated as nodes 6 and 7, so the file describes 8 nodes
    at 6 distinct locations. Node 6 must canonicalize to node 1 and node 7 to
    node 2, leaving the second face pointing at the first face's corners.

        3-----2/7-----5    lat 1
        |      |      |
        |  f0  |  f1  |
        |      |      |
        0-----1/6-----4    lat 0
       lon 0  lon 1  lon 2

    f0 = [0, 1, 2, 3] uses the shared edge as nodes 1, 2; f1 = [6, 4, 5, 7]
    uses the duplicates 6, 7 for the same two corners.
    """
    node_lon = np.array([0.0, 1.0, 1.0, 0.0, 2.0, 2.0, 1.0, 1.0])
    node_lat = np.array([0.0, 0.0, 1.0, 1.0, 0.0, 1.0, 0.0, 1.0])
    #                    left quad        right quad, via the duplicates
    face_node_connectivity = np.array([[0, 1, 2, 3], [6, 4, 5, 7]])

    grid = ux.Grid.from_topology(node_lon, node_lat, face_node_connectivity)

    assert grid._duplicate_node_map == {6: 1, 7: 2}
    duplicates = _find_duplicate_nodes(grid)
    assert duplicates == {6: 1, 7: 2}

    # No face may still reference a duplicate index.
    assert not _check_duplicate_nodes_indices(grid)
    nt.assert_equal(
        grid.face_node_connectivity.values, np.array([[0, 1, 2, 3], [1, 4, 5, 2]])
    )


@pytest.mark.parametrize(
    "lon_offset, merges",
    [
        (1e-9, True),  # 1.7e-11 chord, well inside
        (1e-7, True),  # 1.7e-09 chord, inside
        (1e-5, False),  # 1.7e-07 chord, outside
    ],
)
def test_duplicate_nodes_tolerance(lon_offset, merges):
    """Nodes merge only when they are coincident within the merge tolerance.

    Same topology as test_duplicate_nodes_minimal_example, but duplicate node 6
    is offset in lon. The tolerance is a chord length of ERROR_TOLERANCE (1e-8)
    on the unit sphere, so the cutoff sits near 5.7e-7 degrees: the first two
    offsets must still canonicalize 6 to 1, the third must not.
    """
    node_lon = np.array([0.0, 1.0, 1.0, 0.0, 2.0, 2.0, 1.0 + lon_offset, 1.0])
    node_lat = np.array([0.0, 0.0, 1.0, 1.0, 0.0, 1.0, 0.0, 1.0])
    face_node_connectivity = np.array([[0, 1, 2, 3], [6, 4, 5, 7]])

    grid = ux.Grid.from_topology(node_lon, node_lat, face_node_connectivity)

    duplicates = _find_duplicate_nodes(grid)
    # Node 7 is an exact duplicate of node 2 in every case.
    assert duplicates == ({6: 1, 7: 2} if merges else {7: 2})
    assert not _check_duplicate_nodes_indices(grid)

    # Face 1's first corner follows node 6: canonicalized to 1 when merged,
    # left as 6 when the offset puts it outside the tolerance.
    assert grid.face_node_connectivity.values[1][0] == (1 if merges else 6)


def test_duplicate_nodes_across_lon_wraps():
    """Ensures de-duplication properly handles lon value wrapping mod 360.
    Uses a minimal example, composed of just two triangles sharing an edge,
    but with nodes on the edge represented at different values (equivalent mod 360).
    Focuses on "extra suspicious" cases in particular: lon=0 and the antimeridian.
    """
    # Two triangles sharing the edge at lon=0, but one side writes it as lon=360
    node_lon = np.array([300., 360., 360., 0., 0., 60.])
    node_lat = np.array([  0.,   0.,  30., 0., 30., 0.])
    fnc = np.array([[0, 1, 2], [3, 5, 4]])
    gridA = ux.Grid.from_topology(node_lon, node_lat, fnc)
    assert gridA.n_edge == 5                                # shared edge counted once
    assert gridA.face_face_connectivity.values[0, 0] == 1   # the two triangles are neighbours
    assert gridA.face_face_connectivity.values[1, 0] == 0

    # Two triangles sharing the edge at the antimeridian: lon=180 on one side, lon=-180 on the other
    node_lon = np.array([120., 180., 180., -180., -180., -120.])
    node_lat = np.array([  0.,   0.,  30.,    0.,   30.,    0.])
    fnc = np.array([[0, 1, 2], [3, 5, 4]])
    gridB = ux.Grid.from_topology(node_lon, node_lat, fnc)
    assert gridB.n_edge == 5                                # shared edge counted once
    assert gridB.face_face_connectivity.values[0, 0] == 1   # the two triangles are neighbours
    assert gridB.face_face_connectivity.values[1, 0] == 0


def test_merge_warns_when_node_locations_are_unknown():
    """Without node coordinates the merge cannot run; it must say so rather
    than quietly return connectivity that may still hold duplicates."""
    grid_ds = xr.Dataset(
        {
            "face_node_connectivity": (
                ("n_face", "n_max_face_nodes"),
                np.array([[0, 1, 2, 3], [6, 4, 5, 7]]),
            )
        }
    )

    with pytest.warns(RuntimeWarning, match="Coincident nodes were not merged"):
        out = _merge_coincident_grid_ds_nodes(grid_ds)

    nt.assert_equal(
        out["face_node_connectivity"].values,
        grid_ds["face_node_connectivity"].values,
    )


def test_merge_compacts_face_and_invalidates_edge_variables():
    grid_ds = xr.Dataset(
        {
            "node_lon": ("n_node", [0.0, 1.0, 0.0, 1.0]),
            "node_lat": ("n_node", [0.0, 0.0, 1.0, 0.0]),
            "face_node_connectivity": (
                ("n_face", "n_max_face_nodes"),
                [[0, 1, 3, 2]],
            ),
            "edge_node_connectivity": (("n_edge", "two"), np.zeros((4, 2))),
            "edge_data": ("n_edge", np.arange(4)),
            "n_nodes_per_face": ("n_face", [4]),
        }
    )

    merged = _merge_coincident_grid_ds_nodes(grid_ds)

    nt.assert_equal(
        merged["face_node_connectivity"].values,
        np.array([[0, 1, 2, INT_FILL_VALUE]]),
    )
    assert "n_edge" not in merged.dims
    assert "edge_node_connectivity" not in merged
    assert "edge_data" not in merged
    assert "n_nodes_per_face" not in merged

    grid = ux.Grid(merged, source_grid_spec="User Defined Topology")
    nt.assert_equal(grid.n_nodes_per_face.values, [3])
    assert grid.n_edge == 3


def test_merge_preserves_face_with_fewer_than_three_distinct_corners():
    grid_ds = xr.Dataset(
        {
            "node_lon": ("n_node", [0.0, 1.0, 1.0]),
            "node_lat": ("n_node", [0.0, 0.0, 0.0]),
            "face_node_connectivity": (
                ("n_face", "n_max_face_nodes"),
                [[0, 1, 2]],
            ),
        }
    )

    merged = _merge_coincident_grid_ds_nodes(grid_ds)
    nt.assert_equal(merged["face_node_connectivity"].values, [[0, 1, 1]])


def test_merge_rejects_nonconsecutive_repeated_face_corner():
    grid_ds = xr.Dataset(
        {
            "node_lon": ("n_node", [0.0, 1.0, 0.0, 1.0]),
            "node_lat": ("n_node", [0.0, 0.0, 1.0, 0.0]),
            "face_node_connectivity": (
                ("n_face", "n_max_face_nodes"),
                [[0, 1, 2, 3]],
            ),
        }
    )

    with pytest.raises(GridInvalidError, match="nonconsecutive repeated corners"):
        _merge_coincident_grid_ds_nodes(grid_ds)


def test_merge_collapses_face_with_fill_mid_row():
    """Fill in the middle of a row is padding, not the end of the face.

    Reading only the first n_valid slots would take the fill for a corner and
    drop the last real one (node 3 here).
    """
    fv = INT_FILL_VALUE
    grid_ds = xr.Dataset(
        {
            "node_lon": ("n_node", [0.0, 1.0, 1.0, 0.0]),
            "node_lat": ("n_node", [0.0, 0.0, 0.0, 1.0]),
            "face_node_connectivity": (
                ("n_face", "n_max_face_nodes"),
                [[0, fv, 1, 2, 3]],
            ),
        }
    )

    merged = _merge_coincident_grid_ds_nodes(grid_ds)
    nt.assert_equal(merged["face_node_connectivity"].values, [[0, 1, 3, fv, fv]])


def test_bowtie_merge_opt_out_reaches_grid_constructor(tmp_path):
    dataset = xr.Dataset(
        {
            "mesh": ((), 0, {"cf_role": "mesh_topology", "topology_dimension": 2,
                            "node_coordinates": "lon lat", "face_node_connectivity": "faces"}),
            "lon": ("nodes", [0.0, 1.0, 0.0, 1.0], {"standard_name": "longitude"}),
            "lat": ("nodes", [0.0, 0.0, 1.0, 0.0], {"standard_name": "latitude"}),
            "faces": (("faces_dim", "corners"), [[0, 1, 2, 3]], {"start_index": 0}),
        }
    )
    path = tmp_path / "bowtie.nc"
    dataset.to_netcdf(path)
    with pytest.raises(GridInvalidError, match="nonconsecutive"):
        ux.open_grid(path)
    grids = [
        ux.Grid.from_dataset(dataset, merge_coincident_nodes=False),
        ux.open_grid(dataset, merge_coincident_nodes=False),
        ux.open_grid(path, merge_coincident_nodes=False),
        ux.open_dataset(path, path, grid_kwargs={"merge_coincident_nodes": False}).uxgrid,
    ]
    for grid in grids:
        nt.assert_equal(grid.face_node_connectivity.values, [[0, 1, 2, 3]])
        with pytest.raises(GridInvalidError, match="Duplicate nodes"):
            grid.get_dual()


def test_chunked_dual_matches_eager_without_mutating_source(gridpath):
    path = gridpath("ugrid", "geoflow-small", "grid.nc")
    eager = ux.open_grid(path).get_dual()
    lazy = ux.open_grid(path, chunks={})
    original = lazy.face_node_connectivity.data
    dual = lazy.get_dual()
    assert dual.n_face == eager.n_face == 3842
    nt.assert_equal(dual.face_node_connectivity.values, eager.face_node_connectivity.values)
    assert lazy.face_node_connectivity.data is original
    assert lazy.face_node_connectivity.chunks is not None


_SEAM_LON = np.array([350.0, 0.0, 0.0, 360.0, 10.0, 360.0])
_SEAM_LAT = np.array([0.0, 0.0, 10.0, 0.0, 0.0, 10.0])
_SEAM_FACES = np.array([[0, 1, 2], [3, 4, 5]])


@pytest.mark.parametrize("face_chunks", [(2, 3), (1, 3), (1, 1)])
def test_lazy_grid_merges_coincident_nodes_like_eager(face_chunks):
    """#1905: chunking must not change the merged topology."""
    eager = ux.Grid.from_topology(_SEAM_LON, _SEAM_LAT, _SEAM_FACES)
    lazy = ux.Grid.from_topology(
        da.from_array(_SEAM_LON, chunks=2),
        da.from_array(_SEAM_LAT, chunks=2),
        da.from_array(_SEAM_FACES, chunks=face_chunks),
    )
    assert isinstance(lazy._ds["face_node_connectivity"].data, da.Array)
    nt.assert_equal(lazy.face_node_connectivity.values, [[0, 1, 2], [1, 4, 2]])
    assert lazy == eager
    assert lazy.n_edge == eager.n_edge == 5
    lazy.validate()


@pytest.mark.parametrize(
    "path, chunks",
    [
        (("ugrid", "geoflow-small", "grid.nc"), {"n_face": 1000}),
        (("scrip", "outCSne8", "outCSne8.nc"), {"grid_size": 7}),
        (("scrip", "outCSne8", "outCSne8.nc"), -1),
    ],
)
def test_lazy_grid_with_coincident_nodes_matches_eager(gridpath, path, chunks):
    eager = ux.open_grid(gridpath(*path))
    lazy = ux.open_grid(gridpath(*path), chunks=chunks)
    assert eager._duplicate_node_map
    assert lazy._duplicate_node_map == eager._duplicate_node_map
    assert isinstance(lazy._ds["face_node_connectivity"].data, da.Array)
    assert lazy == eager
    assert lazy.n_edge == eager.n_edge
    lazy.validate()


def test_lazy_merge_does_not_compute_face_node_connectivity():
    """Merging must stay a lazy graph op on the connectivity; only the 1-D node
    coordinates may be loaded for the spatial search."""

    def explode(block):
        raise AssertionError("face_node_connectivity was computed")

    faces = da.from_array(_SEAM_FACES, chunks=(1, 3)).map_blocks(explode, dtype=int)
    grid = ux.Grid.from_topology(_SEAM_LON, _SEAM_LAT, faces)
    assert grid._duplicate_node_map == {3: 1, 5: 2}
    with pytest.raises(AssertionError, match="was computed"):
        grid.face_node_connectivity.values


def test_lazy_merge_reports_global_face_index_for_bad_ring():
    # Node 4 coincides with node 0, so face 2 becomes (0, 5, 0, 6).
    lon = np.array([0.0, 10.0, 10.0, 0.0, 0.0, 20.0, 20.0])
    lat = np.array([0.0, 0.0, 10.0, 10.0, 0.0, 0.0, 10.0])
    faces = np.array([[0, 1, 2, 3], [0, 1, 2, 3], [4, 5, 0, 6]])
    with pytest.raises(GridInvalidError, match="Face 2 "):
        ux.Grid.from_topology(lon, lat, faces)
    lazy = ux.Grid.from_topology(lon, lat, da.from_array(faces, chunks=(1, 2)))
    with pytest.raises(GridInvalidError, match="Face 2 "):
        lazy.face_node_connectivity.values


def test_chunked_data_dual_matches_eager(gridpath):
    path = gridpath("ugrid", "geoflow-small", "grid.nc")
    eager = ux.open_grid(path)
    lazy = ux.open_grid(path, chunks={})
    values = np.arange(eager.n_node, dtype=float)
    array = ux.UxDataArray(values, dims="n_node", uxgrid=lazy).chunk()
    expected = ux.UxDataArray(values, dims="n_node", uxgrid=eager).get_dual()
    result = array.get_dual()
    nt.assert_equal(result.values, expected.values)
    nt.assert_equal(result.uxgrid.face_node_connectivity.values, expected.uxgrid.face_node_connectivity.values)
    assert result.chunks is not None
    dataset = ux.UxDataset({"ids": array}, uxgrid=lazy).get_dual()
    nt.assert_equal(dataset.ids.values, expected.values)
    assert lazy.face_node_connectivity.chunks is not None


def test_repeated_face_dual_paths_agree(gridpath):
    primal = ux.open_grid(gridpath("exodus", "outCSne8", "outCSne8.g"))
    connectivity = np.vstack([
        primal.face_node_connectivity.values,
        primal.face_node_connectivity.values[:1],
    ])
    grid = ux.Grid.from_topology(primal.node_lon.values, primal.node_lat.values, connectivity)
    dual = grid.get_dual()
    ids = ux.UxDataArray(np.arange(grid.n_node), dims="n_node", uxgrid=grid)
    array_dual = ids.get_dual()
    dataset_dual = ux.UxDataset({"ids": ids}, uxgrid=grid).get_dual()
    nt.assert_equal(dual.face_node_connectivity.values, array_dual.uxgrid.face_node_connectivity.values)
    nt.assert_equal(dual.face_node_connectivity.values, dataset_dual.uxgrid.face_node_connectivity.values)
    nt.assert_equal(array_dual.values, dataset_dual.ids.values)
    assert dual.get_dual().n_face > 0


@pytest.mark.parametrize("lazy", [False, True])
@pytest.mark.parametrize("merge", [False, True])
def test_dual_preserves_merge_setting(gridpath, lazy, merge):
    primal = ux.open_grid(gridpath("exodus", "outCSne8", "outCSne8.g"))
    lon = np.append(primal.node_lon.values, primal.node_lon.values[0])
    lat = np.append(primal.node_lat.values, primal.node_lat.values[0])
    faces = primal.face_node_connectivity.values.copy()
    row, column = np.argwhere(faces == 0)[0]
    faces[row, column] = lon.size - 1
    dataset = xr.Dataset(
        {
            "mesh": ((), 0, {"cf_role": "mesh_topology", "topology_dimension": 2,
                            "node_coordinates": "lon lat", "face_node_connectivity": "faces"}),
            "lon": ("nodes", lon, {"standard_name": "longitude"}),
            "lat": ("nodes", lat, {"standard_name": "latitude"}),
            "faces": (("cells", "corners"), faces, {"start_index": 0}),
        }
    )
    grid = ux.open_grid(dataset.chunk() if lazy else dataset, merge_coincident_nodes=merge)
    original = grid.face_node_connectivity.data
    array = ux.UxDataArray(np.arange(grid.n_node), dims="n_node", uxgrid=grid)
    data = ux.UxDataset({"ids": array}, uxgrid=grid)
    for obj in (grid, array, data):
        if merge:
            dual = obj.get_dual()
            dual_grid = dual if isinstance(dual, ux.Grid) else dual.uxgrid
            assert dual_grid.n_face == 386
        else:
            with pytest.raises(GridInvalidError, match="Duplicate nodes"):
                obj.get_dual()
    assert grid.face_node_connectivity.data is original
    assert grid._merge_coincident_nodes is merge


def test_get_dual_rejects_faces_referencing_duplicate_nodes():
    """``construct_dual`` reads ``node_face_connectivity`` with no duplicate
    handling, so a face still pointing at a dead duplicate index would yield a
    degenerate dual face instead of an error. Merging at construction makes this
    unreachable today; the guard keeps it that way."""
    node_lon = np.array([0.0, 1.0, 1.0, 0.0, 2.0, 2.0, 1.0, 1.0])
    node_lat = np.array([0.0, 0.0, 1.0, 1.0, 0.0, 1.0, 0.0, 1.0])
    unmerged = np.array([[0, 1, 2, 3], [6, 4, 5, 7]])

    grid = ux.Grid.from_topology(node_lon, node_lat, unmerged)
    # Construction canonicalized the connectivity; put the duplicates back.
    grid.face_node_connectivity = xr.DataArray(
        unmerged, dims=grid.face_node_connectivity.dims
    )

    assert _check_duplicate_nodes_indices(grid)
    with pytest.raises(GridInvalidError):
        grid.get_dual()


def test_pole_matching_merges_only_exact_xyz_rows():
    from uxarray.grid.validation import _coincident_node_canonical_indices

    z = 1.0 - 1e-6
    x = np.sqrt(1.0 - z * z)

    points_xyz = np.array(
        [
            [0.0, 0.0, 1.0],
            [0.0, 0.0, 1.0],  # exact duplicate pole row
            [np.finfo(np.float64).eps, 0.0, 1.0],  # distinct pole representation
            [x, 0.0, z],
            [x, 0.0, z],
        ]
    )

    canonical = _coincident_node_canonical_indices(points_xyz)

    nt.assert_equal(canonical, np.array([0, 0, 2, 3, 3]))


def test_merge_prefers_float64_lonlat_over_xyz():
    grid_ds = xr.Dataset(
        {
            "node_lon": (
                "n_node", np.array([0.0, 1.0, 1.0, 90.0], dtype=np.float32)
            ),
            "node_lat": ("n_node", np.zeros(4, dtype=np.float32)),
            "node_x": ("n_node", np.array([1.0, 0.0, -1.0, 0.0])),
            "node_y": ("n_node", np.array([0.0, 1.0, 0.0, -1.0])),
            "node_z": ("n_node", np.zeros(4)),
            "face_node_connectivity": (
                ("n_face", "n_max_face_nodes"),
                np.array([[0, 1, 2, 3]]),
            ),
        }
    )

    merged = _merge_coincident_grid_ds_nodes(grid_ds)

    nt.assert_equal(
        merged["face_node_connectivity"].values,
        np.array([[0, 1, 3, INT_FILL_VALUE]]),
    )


def test_merge_normalizes_xyz_fallback():
    grid_ds = xr.Dataset(
        {
            "node_x": ("n_node", np.array([1.0, 2.0, 0.0, 0.0])),
            "node_y": ("n_node", np.array([0.0, 0.0, 1.0, 0.0])),
            "node_z": ("n_node", np.array([0.0, 0.0, 0.0, 1.0])),
            "face_node_connectivity": (
                ("n_face", "n_max_face_nodes"),
                np.array([[0, 1, 2, 3]]),
            ),
        }
    )

    merged = _merge_coincident_grid_ds_nodes(grid_ds)

    nt.assert_equal(
        merged["face_node_connectivity"].values,
        np.array([[0, 2, 3, INT_FILL_VALUE]]),
    )


@pytest.mark.parametrize("invalid", [np.nan, np.inf])
def test_merge_preserves_unused_nonfinite_nodes(invalid):
    grid = ux.Grid.from_topology(
        np.array([0.0, 1.0, 1.0, 0.0, invalid]),
        np.array([0.0, 0.0, 1.0, 1.0, invalid]),
        np.array([[0, 1, 2, 3]]),
    )
    assert grid.n_node == 5
    nt.assert_equal(grid.face_node_connectivity.values, [[0, 1, 2, 3]])
    assert _find_duplicate_nodes(grid) == {}


def test_merge_maps_finite_nodes_back_to_original_indices():
    grid = ux.Grid.from_topology(
        np.array([np.nan, 0.0, 1.0, 1.0, 0.0, 1.0]),
        np.array([np.nan, 0.0, 0.0, 1.0, 1.0, 0.0]),
        np.array([[1, 5, 3, 4]]),
    )
    nt.assert_equal(grid.face_node_connectivity.values, [[1, 2, 3, 4]])
    assert _find_duplicate_nodes(grid) == {5: 2}


@pytest.mark.parametrize("invalid", [np.nan, np.inf])
def test_merge_rejects_referenced_nonfinite_lonlat(invalid):
    with pytest.raises(ValueError, match="finite"):
        ux.Grid.from_topology(
            np.array([0.0, 1.0, invalid]),
            np.array([0.0, 0.0, invalid]),
            np.array([[0, 1, 2]]),
        )


@pytest.mark.parametrize("invalid", [np.nan, np.inf])
def test_merge_rejects_invalid_xyz_fallback(invalid):
    grid_ds = xr.Dataset(
        {
            "node_x": ("n_node", np.array([invalid, 0.0, 0.0])),
            "node_y": ("n_node", np.array([0.0, 1.0, 0.0])),
            "node_z": ("n_node", np.array([0.0, 0.0, 1.0])),
            "face_node_connectivity": (
                ("n_face", "n_max_face_nodes"),
                np.array([[0, 1, 2]]),
            ),
        }
    )

    with pytest.raises(ValueError, match="finite"):
        _merge_coincident_grid_ds_nodes(grid_ds)


def test_coincident_prescreen_keeps_both_ends_of_a_run():
    """The x-sorted prescreen must mark both members of a close pair.

    It flags a point when the gap to its predecessor *or* its successor is within
    tolerance. Dropping either half of that OR silently loses one node of every
    coincident pair, so this places coincident pairs at both ends of the sorted
    order, where only one of the two neighbour tests fires.
    """
    from uxarray.grid.validation import _coincident_node_canonical_indices

    # x strictly increasing and far apart, except for the duplicated first and
    # last points, which have no predecessor / no successor respectively.
    points_xyz = np.array(
        [
            [-1.0, 0.0, 0.0],  # 0
            [-1.0, 0.0, 0.0],  # 1, coincident with 0 -> first in sorted x
            [0.25, np.sqrt(1.0 - 0.25**2), 0.0],  # 2
            [0.5, np.sqrt(1.0 - 0.5**2), 0.0],  # 3
            [1.0, 0.0, 0.0],  # 4
            [1.0, 0.0, 0.0],  # 5, coincident with 4 -> last in sorted x
        ]
    )

    canonical = _coincident_node_canonical_indices(points_xyz)

    nt.assert_equal(canonical, np.array([0, 0, 2, 3, 4, 4]))


def test_no_duplicate_nodes_ne30pg3(gridpath):
    """``esmf/ne30/ne30pg3.grid.nc`` no longer reproduces issue #865's
    duplicate-node bug; this only checks the general fix is a safe no-op."""
    grid_path = gridpath("esmf", "ne30", "ne30pg3.grid.nc")
    grid = ux.open_grid(grid_path)

    assert len(_find_duplicate_nodes(grid)) == 0


def test_spec_guarantees_unique_nodes_membership():
    """Only formats whose node list is an already-unique vertex array may claim
    the skip; per-face-corner formats must still be searched."""
    assert _spec_guarantees_unique_nodes("HEALPix")

    # File formats are always searched because their names alone cannot guarantee
    # that a particular file has unique node coordinates.
    for spec in ("MPAS", "Scrip", "Exodus", "GEOS-CS", "UGRID", "ESMF", "ICON"):
        assert not _spec_guarantees_unique_nodes(spec)

    # An unrecognized or absent spec must fall back to searching.
    assert not _spec_guarantees_unique_nodes(None)
    assert not _spec_guarantees_unique_nodes("SomeFutureFormat")


def test_skipped_spec_really_has_no_coincident_nodes():
    """Only internally generated HEALPix nodes bypass the duplicate search."""
    healpix = ux.Grid.from_healpix(zoom=3)
    assert _spec_guarantees_unique_nodes(healpix.source_grid_spec)
    assert (
        _find_duplicate_node_map(healpix.node_lon.values, healpix.node_lat.values) == {}
    )


def test_mpas_label_does_not_skip_duplicate_merge():
    node_lon = np.array([0.0, 1.0, 1.0, 0.0, 2.0, 2.0, 1.0, 1.0])
    node_lat = np.array([0.0, 0.0, 1.0, 1.0, 0.0, 1.0, 0.0, 1.0])
    connectivity = np.array([[0, 1, 2, 3], [6, 4, 5, 7]])
    grid = ux.Grid.from_topology(
        node_lon, node_lat, connectivity, source_grid_spec="MPAS"
    )

    nt.assert_equal(
        grid.face_node_connectivity.values,
        np.array([[0, 1, 2, 3], [1, 4, 5, 2]]),
    )


def test_duplicates_still_merged_for_non_skipped_specs(gridpath):
    """The skip must not weaken the #865 fix for formats that do have duplicates."""
    grid = ux.open_grid(gridpath("ugrid", "geoflow-small", "grid.nc"))
    assert grid.source_grid_spec == "UGRID"
    assert not _spec_guarantees_unique_nodes(grid.source_grid_spec)
    assert grid.get_dual().n_face == 3842
