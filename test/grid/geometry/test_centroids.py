import numpy as np
import numpy.testing as nt
import uxarray as ux
from uxarray.constants import INT_FILL_VALUE
from uxarray.grid.coordinates import (
    _populate_face_centroids,
    _populate_edge_centroids,
    _populate_face_centerpoints,
    _is_inside_circle,
    _circle_from_three_points,
    _circle_from_two_points,
    _normalize_xyz,
)


def test_centroids_from_mean_verts_triangle():
    """Test finding the centroid of a triangle."""
    test_triangle = np.array([(0, 0, 1), (0, 0, -1), (1, 0, 0)])
    expected_centroid = np.mean(test_triangle, axis=0)
    norm_x, norm_y, norm_z = _normalize_xyz(
        expected_centroid[0], expected_centroid[1], expected_centroid[2]
    )

    grid = ux.open_grid(test_triangle, latlon=False)
    _populate_face_centroids(grid)

    assert norm_x == grid.face_x
    assert norm_y == grid.face_y
    assert norm_z == grid.face_z

def test_centroids_from_mean_verts_pentagon():
    """Test finding the centroid of a pentagon."""
    test_polygon = np.array([(0, 0, 1), (0, 0, -1), (1, 0, 0), (0, 1, 0), (125, 125, 1)])
    expected_centroid = np.mean(test_polygon, axis=0)
    norm_x, norm_y, norm_z = _normalize_xyz(
        expected_centroid[0], expected_centroid[1], expected_centroid[2]
    )

    grid = ux.open_grid(test_polygon, latlon=False)
    _populate_face_centroids(grid)

    assert norm_x == grid.face_x
    assert norm_y == grid.face_y
    assert norm_z == grid.face_z

def test_centroids_from_mean_verts_scrip(gridpath):
    """Test computed centroid values compared to values from a SCRIP dataset."""
    uxgrid = ux.open_grid(gridpath("scrip", "outCSne8", "outCSne8.nc"))

    expected_face_x = uxgrid.face_lon.values
    expected_face_y = uxgrid.face_lat.values

    uxgrid.construct_face_centers(method="cartesian average")

    computed_face_x = uxgrid.face_lon.values
    computed_face_y = uxgrid.face_lat.values

    nt.assert_array_almost_equal(expected_face_x, computed_face_x)
    nt.assert_array_almost_equal(expected_face_y, computed_face_y)

def test_edge_centroids_from_triangle():
    """Test finding the centroid of a triangle."""
    test_triangle = np.array([(0, 0, 0), (-1, 1, 0), (-1, -1, 0)])
    grid = ux.open_grid(test_triangle, latlon=False)
    _populate_edge_centroids(grid)

    edge_nodes = grid.edge_node_connectivity.values

    centroid_x = grid.node_x.values[edge_nodes].mean(axis=1)
    centroid_y = grid.node_y.values[edge_nodes].mean(axis=1)
    centroid_z = grid.node_z.values[edge_nodes].mean(axis=1)
    centroid_x, centroid_y, centroid_z = _normalize_xyz(centroid_x, centroid_y, centroid_z)

    nt.assert_array_almost_equal(grid.edge_x.values, centroid_x)
    nt.assert_array_almost_equal(grid.edge_y.values, centroid_y)
    nt.assert_array_almost_equal(grid.edge_z.values, centroid_z)

def test_edge_centroids_from_mpas(gridpath):
    """Test computed centroid values compared to values from a MPAS dataset."""
    uxgrid = ux.open_grid(gridpath("mpas", "QU", "mesh.QU.1920km.151026.nc"))

    expected_edge_lon = uxgrid.edge_lon.values
    expected_edge_lat = uxgrid.edge_lat.values

    _populate_edge_centroids(uxgrid, repopulate=True)

    computed_edge_lon = (uxgrid.edge_lon.values + 180) % 360 - 180
    computed_edge_lat = uxgrid.edge_lat.values

    nt.assert_array_almost_equal(expected_edge_lon, computed_edge_lon)
    nt.assert_array_almost_equal(expected_edge_lat, computed_edge_lat)

def test_circle_from_two_points():
    """Test creation of circle from 2 points."""
    p1 = (0, 0)
    p2 = (0, 90)
    center, radius = _circle_from_two_points(p1, p2)

    expected_center = (0.0, 45.0)
    expected_radius = np.deg2rad(45.0)

    assert np.allclose(center, expected_center), f"Expected center {expected_center}, but got {center}"
    assert np.allclose(radius, expected_radius), f"Expected radius {expected_radius}, but got {radius}"

def test_circle_from_three_points():
    """Test creation of circle from 3 points."""
    p1 = (0, 0)
    p2 = (0, 90)
    p3 = (90, 0)
    center, radius = _circle_from_three_points(p1, p2, p3)
    expected_radius = np.deg2rad(45.0)
    expected_center = (30.0, 30.0)

    assert np.allclose(center, expected_center), f"Expected center {expected_center}, but got {center}"
    assert np.allclose(radius, expected_radius), f"Expected radius {expected_radius}, but got {radius}"

def test_is_inside_circle():
    """Test if a points is inside the circle."""
    circle = ((0.0, 0.0), 1)  # Center at lon/lat with a radius in radians

    point_inside = (30.0, 30.0)
    point_outside = (90.0, 0.0)

    assert _is_inside_circle(circle, point_inside), f"Point {point_inside} should be inside the circle."
    assert not _is_inside_circle(circle, point_outside), f"Point {point_outside} should be outside the circle."

def test_face_centerpoint():
    """Use points from an actual spherical face and get the centerpoint."""
    points = np.array([
        (-35.26438968, -45.0),
        (-36.61769496, -42.0),
        (-33.78769181, -42.0),
        (-32.48416571, -45.0)
    ])
    uxgrid = ux.open_grid(points, latlon=True)

    ctr_lon = uxgrid.face_lon.values[0]
    ctr_lat = uxgrid.face_lat.values[0]

    uxgrid.construct_face_centers(method="welzl")

    nt.assert_array_almost_equal(ctr_lon, uxgrid.face_lon.values[0], decimal=2)
    nt.assert_array_almost_equal(ctr_lat, uxgrid.face_lat.values[0], decimal=2)

def test_construct_face_centers_overwrites_all_coordinates():
    """Switching the method must not leave or reuse coordinates of the previous one."""
    # an obtuse triangle, so the two methods give different centers,
    # with longitudes and latitudes which are not zero
    points = np.array([(10.0, 10.0), (10.0, 20.0), (9.0, 11.0)])
    uxgrid = ux.open_grid(points, latlon=True)

    x, y, z = _normalize_xyz(
        uxgrid.node_x.values.mean(),
        uxgrid.node_y.values.mean(),
        uxgrid.node_z.values.mean(),
    )
    average = (np.rad2deg(np.arctan2(y, x)), np.rad2deg(np.arcsin(z)))
    # the smallest circle has the longest edge as its diameter
    welzl = (10.0, 15.0)

    for method, (lon, lat) in (
        ("cartesian average", average),
        ("welzl", welzl),
        ("cartesian average", average),
    ):
        uxgrid.construct_face_centers(method=method)

        nt.assert_allclose(
            [uxgrid.face_lon.item(), uxgrid.face_lat.item()], [lon, lat], atol=1e-12
        )
        lon, lat = np.deg2rad([lon, lat])
        nt.assert_allclose(
            [uxgrid.face_x.item(), uxgrid.face_y.item(), uxgrid.face_z.item()],
            [np.cos(lon) * np.cos(lat), np.sin(lon) * np.cos(lat), np.sin(lat)],
            atol=1e-12,
        )

def test_construct_face_centers_drops_values_of_the_previous_centers():
    """Stored values which depend on the face centers must match the new centers
    after a switch of the method, as on a grid which never had other centers."""
    faces = [
        [(10.0, 10.0), (10.0, 20.0), (9.0, 11.0)],
        [(10.0, 20.0), (10.0, 10.0), (12.0, 22.0)],
    ]
    uxgrid = ux.Grid.from_face_vertices(faces, latlon=True)

    for method in ("cartesian average", "welzl", "cartesian average"):
        uxgrid.construct_face_centers(method=method)
        new_grid = ux.Grid.from_face_vertices(faces, latlon=True)
        new_grid.construct_face_centers(method=method)

        nt.assert_allclose(uxgrid.max_face_radius, new_grid.max_face_radius)
        nt.assert_allclose(uxgrid.edge_face_distances, new_grid.edge_face_distances)

        # every search tree contains the current centers
        lonlat = np.stack([uxgrid.face_lon, uxgrid.face_lat], axis=1)
        xyz = np.stack([uxgrid.face_x, uxgrid.face_y, uxgrid.face_z], axis=1)
        nt.assert_allclose(uxgrid.get_ball_tree().query(lonlat)[0], 0, atol=1e-5)
        nt.assert_allclose(uxgrid.get_kd_tree().query(xyz)[0], 0, atol=1e-12)
        nt.assert_array_equal(uxgrid._get_scipy_kd_tree().data, xyz)

def test_construct_face_centers_fill_values_before_nodes(gridpath):
    """In the dual grid of an MPAS ocean mesh, a face at the coast can have fill
    values before its nodes. They must not be used as node indices."""
    uxgrid = ux.open_grid(gridpath("mpas", "QU", "oQU480.231010.nc"), use_dual=True)
    nodes = uxgrid.face_node_connectivity.values
    is_node = nodes != INT_FILL_VALUE
    assert not is_node[:, 0].all()

    uxgrid.construct_face_centers()

    node_xyz = np.stack([uxgrid.node_x, uxgrid.node_y, uxgrid.node_z], axis=1)
    total = (node_xyz[np.where(is_node, nodes, 0)] * is_node[:, :, None]).sum(axis=1)
    expected = total / np.linalg.norm(total, axis=1, keepdims=True)
    actual = np.stack([uxgrid.face_x, uxgrid.face_y, uxgrid.face_z], axis=1)
    nt.assert_allclose(actual, expected, atol=1e-12)
