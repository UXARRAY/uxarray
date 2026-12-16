import numpy as np
import numpy.testing as nt
import pytest

import uxarray as ux
from uxarray.constants import INT_FILL_VALUE
from uxarray.grid.coordinates import _lonlat_rad_to_xyz
from uxarray.grid.utils import _get_cartesian_face_edge_nodes_array, _get_cartesian_face_edge_nodes
from uxarray.grid.point_in_face import _point_in_face_from_grid


def test_point_inside(gridpath):
    """Test the function `point_in_face`, where the points are all inside the face"""

    grid = ux.open_grid(gridpath("mpas", "QU", "mesh.QU.1920km.151026.nc"))
    grid.normalize_cartesian_coordinates()

    # Loop through each face
    for i in range(grid.n_face):
        # Set the point as the face center of the polygon
        point_xyz = np.array([grid.face_x[i].values, grid.face_y[i].values, grid.face_z[i].values])
        # Assert that the point is in the polygon
        assert _point_in_face_from_grid(point_xyz, grid, i)


def test_point_outside(gridpath):
    """Test the function `point_in_face`, where the point is outside the face"""

    grid = ux.open_grid(gridpath("mpas", "QU", "mesh.QU.1920km.151026.nc"))

    # Set the point as the face center of a different face than the face tested
    point_xyz = np.array([grid.face_x[1].values, grid.face_y[1].values, grid.face_z[1].values])

    # Assert that the point is not in the face tested
    assert not _point_in_face_from_grid(point_xyz, grid, fidx=0)


def test_point_on_node(gridpath):
    """Test the function `point_in_face`, when the point is on the node of the polygon"""

    grid = ux.open_grid(gridpath("mpas", "QU", "mesh.QU.1920km.151026.nc"))

    # Set the point as a node
    point_xyz = np.array([grid.node_x[0].values, grid.node_y[0].values, grid.node_z[0].values])

    # Assert that the point is in the face
    assert _point_in_face_from_grid(point_xyz, grid, fidx=0)


def test_point_inside_close():
    """Test the function `point_in_face`, where the point is inside the face, but very close to the edge"""

    # Create a square
    vertices_lonlat = [[-10.0, 10.0], [-10.0, -10.0], [10.0, -10.0], [10.0, 10.0]]
    vertices_lonlat = np.array(vertices_lonlat)

    # Choose a point just inside the square
    point = np.array(_lonlat_rad_to_xyz(np.deg2rad(0.0), np.deg2rad(-9.8)))

    # Create the grid and face edges
    grid = ux.Grid.from_face_vertices(vertices_lonlat, latlon=True)

    assert _point_in_face_from_grid(point, grid, fidx=0)


def test_point_outside_close():
    """Test the function `point_in_face`, where the point is outside the face, but very close to the edge"""

    # Create a square
    vertices_lonlat = [[-10.0, 10.0], [-10.0, -10.0], [10.0, -10.0], [10.0, 10.0]]
    vertices_lonlat = np.array(vertices_lonlat)

    # Choose a point just outside the square
    point = np.array(_lonlat_rad_to_xyz(np.deg2rad(0.0), np.deg2rad(-10.2)))

    # Create the grid and face edges
    grid = ux.Grid.from_face_vertices(vertices_lonlat, latlon=True)

    assert not _point_in_face_from_grid(point, grid, fidx=0)


@pytest.mark.parametrize("scale", [0.5, 2.0, 6.371e6, 1e200, 1e-200])
def test_get_faces_containing_point_normalizes_queries(gridpath, scale):
    """Cartesian queries off the unit sphere are projected onto it first."""
    grid = ux.open_grid(gridpath("mpas", "QU", "480", "grid.nc"))
    n = 200
    points = np.c_[grid.face_x.values, grid.face_y.values, grid.face_z.values][:n]
    face_indices, counts = grid.get_faces_containing_point(points=points * scale)
    assert all(i in face_indices[i, : counts[i]] for i in range(n))


@pytest.mark.parametrize("mesh", ["grid.nc", "triangulated-grid.nc"])
def test_float32_boundary_queries_match_connectivity(gridpath, mesh):
    grid = ux.open_grid(gridpath("ugrid", "quad-hexagon", mesh))
    assert grid.node_x.dtype == np.float32
    # Float64 queries exercise the rounding difference from float32 XYZ.
    for lon, lat, connectivity in (
        (grid.node_lon, grid.node_lat, grid.node_face_connectivity),
        (grid.edge_lon, grid.edge_lat, grid.edge_face_connectivity),
    ):
        points = np.column_stack((lon, lat)).astype(np.float64)
        found = grid.get_faces_containing_point(points, return_counts=False)
        for faces, row in zip(found, connectivity.values, strict=True):
            assert set(faces) == set(row[row != INT_FILL_VALUE])


def test_empty_and_undefined_cartesian_queries():
    grid = ux.Grid.from_face_vertices([[0, 0], [10, 0], [5, 10]], latlon=True)
    indices, counts = grid.get_faces_containing_point(np.empty((0, 3)))
    assert indices.shape == (0, 1) and counts.shape == (0,)
    for points in ([0, 0, 0], [np.nan, 0, 1], [0, np.inf, 0]):
        with pytest.raises(ValueError, match="finite, nonzero"):
            grid.get_faces_containing_point(points)


def test_point_queries_skip_fill_inside_face_rings():
    from uxarray.grid.bounds import _construct_face_bounds_array_gca
    from uxarray.grid.point_in_face import _batch_point_in_face

    grid = ux.Grid.from_face_vertices([[0, 0], [10, 0], [5, 10]], latlon=True)
    xyz = grid.node_x.values, grid.node_y.values, grid.node_z.values
    row = grid.face_node_connectivity.values
    mixed = np.insert(row, 1, INT_FILL_VALUE, axis=1)
    n = np.array([3])
    nt.assert_array_equal(_construct_face_bounds_array_gca(mixed, n, *xyz), grid.bounds.values)
    q = np.array([[grid.face_x.item(), grid.face_y.item(), grid.face_z.item()]])
    hits, counts = _batch_point_in_face(q, np.array([0]), np.array([0, 1]), mixed, n, *xyz, 1)
    nt.assert_array_equal(counts, [1])
    nt.assert_array_equal(hits, [[0]])


def test_get_faces_containing_point_on_nodes_shared_by_many_faces(gridpath):
    """A node shared by more faces than n_max_face_nodes returns all of them."""
    grid = ux.open_grid(gridpath("icon", "R02B04", "icon_grid_0010_R02B04_G.nc"))
    points = np.c_[grid.node_x.values, grid.node_y.values, grid.node_z.values]
    face_indices, counts = grid.get_faces_containing_point(points=points)
    expected = grid.node_face_connectivity.values
    n_expected = (expected != INT_FILL_VALUE).sum(axis=1)
    assert n_expected.max() > grid.n_max_face_nodes
    nt.assert_array_equal(counts, n_expected)
    for i in range(grid.n_node):
        assert set(face_indices[i, : counts[i]]) == set(expected[i, : n_expected[i]])
