"""Tests for grid bounds calculation functionality.

This module contains tests for computing face bounds including:
- Normal bounds calculations
- Antimeridian handling in bounds
- Pole handling in bounds
- GCA (Great Circle Arc) bounds
- LatLonFace bounds
- Mixed bounds scenarios
"""

import numpy as np
import numpy.testing as nt

import uxarray as ux
from uxarray.constants import ERROR_TOLERANCE, INT_FILL_VALUE
from uxarray.grid.coordinates import _lonlat_rad_to_xyz, _xyz_to_lonlat_rad
from uxarray.grid.arcs import extreme_gca_z
from uxarray.grid.bounds import (
    _construct_face_bounds,
    _populate_face_bounds,
    insert_pt_in_latlonbox,
)


def _get_cartesian_face_edge_nodes_testcase_helper_latlon_bounds_gca(face_nodes_ind, face_edges_ind, edge_nodes_grid,
                                                                     node_x, node_y, node_z):
    """Construct an array to hold the edge Cartesian coordinates connectivity for a face in a grid."""
    mask = face_edges_ind != INT_FILL_VALUE
    valid_edges = face_edges_ind[mask]
    face_edges = edge_nodes_grid[valid_edges]

    face_edges[0] = [face_nodes_ind[0], face_nodes_ind[1]]

    for idx in range(1, len(face_edges)):
        if face_edges[idx][0] != face_edges[idx - 1][1]:
            face_edges[idx] = face_edges[idx][::-1]

    cartesian_coordinates = np.array(
        [
            [[node_x[node], node_y[node], node_z[node]] for node in edge]
            for edge in face_edges
        ]
    )

    return cartesian_coordinates


def _get_lonlat_rad_face_edge_nodes_testcase_helper_latlon_bounds_gca(face_nodes_ind, face_edges_ind, edge_nodes_grid,
                                                                      node_lon, node_lat):
    """Construct an array to hold the edge lat lon in radian connectivity for a face in a grid."""
    mask = face_edges_ind != INT_FILL_VALUE
    valid_edges = face_edges_ind[mask]
    face_edges = edge_nodes_grid[valid_edges]

    face_edges[0] = [face_nodes_ind[0], face_nodes_ind[1]]

    for idx in range(1, len(face_edges)):
        if face_edges[idx][0] != face_edges[idx - 1][1]:
            face_edges[idx] = face_edges[idx][::-1]

    lonlat_coordinates = np.array(
        [
            [
                [
                    np.mod(np.deg2rad(node_lon[node]), 2 * np.pi),
                    np.deg2rad(node_lat[node]),
                ]
                for node in edge
            ]
            for edge in face_edges
        ]
    )

    return lonlat_coordinates


def _bounds_from_face_edges(face_edges_cart, face_edges_lonlat, **kwargs):
    """Call _construct_face_bounds using face-edge arrays as input,
    similar to the old _construct_face_bounds interface from before solving issue #1896.
    Old tests use this function; newer tests should prefer the new interface instead.

    face_edges_cart : np.ndarray, shape (n_edges, 2, 3)
        Cartesian (x, y, z) of each edge's (start, end) nodes.
    face_edges_lonlat : np.ndarray, shape (n_edges, 2, 2)
        (lon, lat) in radians of each edge's (start, end) nodes.
    **kwargs
        Passed to _construct_face_bounds (is_latlonface, is_GCA_list).
    """
    # Edge i goes from node i to node i+1, so this helper passes
    # node i = face_edges[i, 0] to _construct_face_bounds.
    start_xyz = face_edges_cart[:, 0]
    start_lonlat = face_edges_lonlat[:, 0]
    # Column slices like start_xyz[:, 0] are strided (non-contiguous) views. Numba accepts these,
    # but compiles a separate specialization of _construct_face_bounds for non-contiguous arrays.
    # Making them contiguous ensures the tests exercise the same compiled code used in production.
    return _construct_face_bounds(
        np.arange(len(face_edges_cart)),
        np.ascontiguousarray(start_xyz[:, 0]),
        np.ascontiguousarray(start_xyz[:, 1]),
        np.ascontiguousarray(start_xyz[:, 2]),
        np.ascontiguousarray(start_lonlat[:, 0]),
        np.ascontiguousarray(start_lonlat[:, 1]),
        **kwargs,
    )


def test_populate_bounds_normal_latlon_bounds_gca():
    vertices_lonlat = [[10.0, 60.0], [10.0, 10.0], [50.0, 10.0], [50.0, 60.0]]
    vertices_lonlat = np.array(vertices_lonlat)

    vertices_rad = np.radians(vertices_lonlat)
    vertices_cart = np.vstack([_lonlat_rad_to_xyz(vertices_rad[:, 0], vertices_rad[:, 1])]).T
    lat_max = max(np.deg2rad(60.0),
                  np.asin(extreme_gca_z(np.array([vertices_cart[0], vertices_cart[3]]), extreme_type="max")))
    lat_min = min(np.deg2rad(10.0),
                  np.asin(extreme_gca_z(np.array([vertices_cart[1], vertices_cart[2]]), extreme_type="min")))
    lon_min = np.deg2rad(10.0)
    lon_max = np.deg2rad(50.0)
    grid = ux.Grid.from_face_vertices(vertices_lonlat, latlon=True)
    face_edges_connectivity_cartesian = _get_cartesian_face_edge_nodes_testcase_helper_latlon_bounds_gca(
        grid.face_node_connectivity.values[0],
        grid.face_edge_connectivity.values[0],
        grid.edge_node_connectivity.values, grid.node_x.values,
        grid.node_y.values, grid.node_z.values)
    face_edges_connectivity_lonlat = _get_lonlat_rad_face_edge_nodes_testcase_helper_latlon_bounds_gca(
        grid.face_node_connectivity.values[0],
        grid.face_edge_connectivity.values[0],
        grid.edge_node_connectivity.values, grid.node_lon.values,
        grid.node_lat.values)
    expected_bounds = np.array([[lat_min, lat_max], [lon_min, lon_max]])
    bounds = _bounds_from_face_edges(face_edges_connectivity_cartesian, face_edges_connectivity_lonlat)
    np.testing.assert_allclose(bounds, expected_bounds, atol=ERROR_TOLERANCE)


def test_populate_bounds_antimeridian_latlon_bounds_gca():
    vertices_lonlat = [[350, 60.0], [350, 10.0], [50.0, 10.0], [50.0, 60.0]]
    vertices_lonlat = np.array(vertices_lonlat)

    vertices_rad = np.radians(vertices_lonlat)
    vertices_cart = np.vstack([_lonlat_rad_to_xyz(vertices_rad[:, 0], vertices_rad[:, 1])]).T
    lat_max = max(np.deg2rad(60.0),
                  np.asin(extreme_gca_z(np.array([vertices_cart[0], vertices_cart[3]]), extreme_type="max")))
    lat_min = min(np.deg2rad(10.0),
                  np.asin(extreme_gca_z(np.array([vertices_cart[1], vertices_cart[2]]), extreme_type="min")))
    lon_min = np.deg2rad(350.0)
    lon_max = np.deg2rad(50.0)
    grid = ux.Grid.from_face_vertices(vertices_lonlat, latlon=True)
    face_edges_connectivity_cartesian = _get_cartesian_face_edge_nodes_testcase_helper_latlon_bounds_gca(
        grid.face_node_connectivity.values[0],
        grid.face_edge_connectivity.values[0],
        grid.edge_node_connectivity.values, grid.node_x.values,
        grid.node_y.values, grid.node_z.values)
    face_edges_connectivity_lonlat = _get_lonlat_rad_face_edge_nodes_testcase_helper_latlon_bounds_gca(
        grid.face_node_connectivity.values[0],
        grid.face_edge_connectivity.values[0],
        grid.edge_node_connectivity.values, grid.node_lon.values,
        grid.node_lat.values)
    expected_bounds = np.array([[lat_min, lat_max], [lon_min, lon_max]])
    bounds = _bounds_from_face_edges(face_edges_connectivity_cartesian, face_edges_connectivity_lonlat)
    np.testing.assert_allclose(bounds, expected_bounds, atol=ERROR_TOLERANCE)


def test_populate_bounds_equator_latlon_bounds_gca():
    face_edges_cart = np.array([
        [[0.99726469, -0.05226443, -0.05226443], [0.99862953, 0.0, -0.05233596]],
        [[0.99862953, 0.0, -0.05233596], [1.0, 0.0, 0.0]],
        [[1.0, 0.0, 0.0], [0.99862953, -0.05233596, 0.0]],
        [[0.99862953, -0.05233596, 0.0], [0.99726469, -0.05226443, -0.05226443]]
    ])
    face_edges_lonlat = np.array(
        [[_xyz_to_lonlat_rad(*edge[0]), _xyz_to_lonlat_rad(*edge[1])] for edge in face_edges_cart])

    bounds = _bounds_from_face_edges(face_edges_cart, face_edges_lonlat)
    expected_bounds = np.array([[-0.05235988, 0], [6.23082543, 0]])
    np.testing.assert_allclose(bounds, expected_bounds, atol=ERROR_TOLERANCE)


def test_populate_bounds_south_sphere_latlon_bounds_gca():
    face_edges_cart = np.array([
        [[-1.04386773e-01, -5.20500333e-02, -9.93173799e-01], [-1.04528463e-01, -1.28010448e-17, -9.94521895e-01]],
        [[-1.04528463e-01, -1.28010448e-17, -9.94521895e-01], [-5.23359562e-02, -6.40930613e-18, -9.98629535e-01]],
        [[-5.23359562e-02, -6.40930613e-18, -9.98629535e-01], [-5.22644277e-02, -5.22644277e-02, -9.97264689e-01]],
        [[-5.22644277e-02, -5.22644277e-02, -9.97264689e-01], [-1.04386773e-01, -5.20500333e-02, -9.93173799e-01]]
    ])

    face_edges_lonlat = np.array(
        [[_xyz_to_lonlat_rad(*edge[0]), _xyz_to_lonlat_rad(*edge[1])] for edge in face_edges_cart])

    bounds = _bounds_from_face_edges(face_edges_cart, face_edges_lonlat)
    expected_bounds = np.array([[-1.51843645, -1.45388627], [3.14159265, 3.92699082]])
    np.testing.assert_allclose(bounds, expected_bounds, atol=ERROR_TOLERANCE)


def test_populate_bounds_near_pole_latlon_bounds_gca():
    face_edges_cart = np.array([
        [[3.58367950e-01, 0.00000000e+00, -9.33580426e-01], [3.57939780e-01, 4.88684203e-02, -9.32465008e-01]],
        [[3.57939780e-01, 4.88684203e-02, -9.32465008e-01], [4.06271283e-01, 4.78221112e-02, -9.12500241e-01]],
        [[4.06271283e-01, 4.78221112e-02, -9.12500241e-01], [4.06736643e-01, 2.01762691e-16, -9.13545458e-01]],
        [[4.06736643e-01, 2.01762691e-16, -9.13545458e-01], [3.58367950e-01, 0.00000000e+00, -9.33580426e-01]]
    ])

    face_edges_lonlat = np.array(
        [[_xyz_to_lonlat_rad(*edge[0]), _xyz_to_lonlat_rad(*edge[1])] for edge in face_edges_cart])

    bounds = _bounds_from_face_edges(face_edges_cart, face_edges_lonlat)
    expected_bounds = np.array([[-1.20427718, -1.14935491], [0, 0.13568803]])
    np.testing.assert_allclose(bounds, expected_bounds, atol=ERROR_TOLERANCE)


def test_populate_bounds_near_pole2_latlon_bounds_gca():
    face_edges_cart = np.array([
        [[3.57939780e-01, -4.88684203e-02, -9.32465008e-01], [3.58367950e-01, 0.00000000e+00, -9.33580426e-01]],
        [[3.58367950e-01, 0.00000000e+00, -9.33580426e-01], [4.06736643e-01, 2.01762691e-16, -9.13545458e-01]],
        [[4.06736643e-01, 2.01762691e-16, -9.13545458e-01], [4.06271283e-01, -4.78221112e-02, -9.12500241e-01]],
        [[4.06271283e-01, -4.78221112e-02, -9.12500241e-01], [3.57939780e-01, -4.88684203e-02, -9.32465008e-01]]
    ])

    face_edges_lonlat = np.array(
        [[_xyz_to_lonlat_rad(*edge[0]), _xyz_to_lonlat_rad(*edge[1])] for edge in face_edges_cart])

    bounds = _bounds_from_face_edges(face_edges_cart, face_edges_lonlat)
    expected_bounds = np.array([[-1.20427718, -1.14935491], [6.147497, 4.960524e-16]])
    np.testing.assert_allclose(bounds, expected_bounds, atol=ERROR_TOLERANCE)


def test_populate_bounds_long_face_latlon_bounds_gca():
    face_edges_cart = np.array([
        [[9.9999946355819702e-01, -6.7040475551038980e-04, 8.0396590055897832e-04],
         [9.9999439716339111e-01, -3.2541253603994846e-03, -8.0110825365409255e-04]],
        [[9.9999439716339111e-01, -3.2541253603994846e-03, -8.0110825365409255e-04],
         [9.9998968839645386e-01, -3.1763643492013216e-03, -3.2474612817168236e-03]],
        [[9.9998968839645386e-01, -3.1763643492013216e-03, -3.2474612817168236e-03],
         [9.9998861551284790e-01, -8.2993711112067103e-04, -4.7004125081002712e-03]],
        [[9.9998861551284790e-01, -8.2993711112067103e-04, -4.7004125081002712e-03],
         [9.9999368190765381e-01, 1.7522916896268725e-03, -3.0944822356104851e-03]],
        [[9.9999368190765381e-01, 1.7522916896268725e-03, -3.0944822356104851e-03],
         [9.9999833106994629e-01, 1.6786820488050580e-03, -6.4892979571595788e-04]],
        [[9.9999833106994629e-01, 1.6786820488050580e-03, -6.4892979571595788e-04],
         [9.9999946355819702e-01, -6.7040475551038980e-04, 8.0396590055897832e-04]]
    ])

    face_edges_lonlat = np.array(
        [[_xyz_to_lonlat_rad(*edge[0]), _xyz_to_lonlat_rad(*edge[1])] for edge in face_edges_cart])

    bounds = _bounds_from_face_edges(face_edges_cart, face_edges_lonlat)

    # The expected bounds should not contain the south pole [0,-0.5*np.pi]
    assert bounds[1][0] != 0.0


def test_face_bounds_latlon_bounds_files(gridpath):
    """Test face bounds calculation for various grid files."""
    grid_files = [
        gridpath("ugrid", "outCSne30", "outCSne30.ug"),
        gridpath("ugrid", "outRLL1deg", "outRLL1deg.ug"),
        gridpath("ugrid", "geoflow-small", "grid.nc"),
        gridpath("mpas", "QU", "mesh.QU.1920km.151026.nc"),
        gridpath("scrip", "outCSne8", "outCSne8.nc")
    ]

    for grid_file in grid_files:
        uxgrid = ux.open_grid(grid_file)
        bounds = uxgrid.bounds

        # Check that bounds array has correct shape
        assert bounds.shape == (uxgrid.n_face, 2, 2)

        # Check that latitude bounds are within valid range
        assert np.all(bounds[:, 0, 0] >= -np.pi/2)  # min lat >= -90°
        assert np.all(bounds[:, 0, 1] <= np.pi/2)   # max lat <= 90°

        # Check that longitude bounds are within valid range
        assert np.all(bounds[:, 1, 0] >= 0)         # min lon >= 0°
        assert np.all(bounds[:, 1, 1] <= 2*np.pi)   # max lon <= 360°

        # Check that min <= max for each bound
        assert np.all(bounds[:, 0, 0] <= bounds[:, 0, 1])  # lat_min <= lat_max
        # Note: longitude bounds can wrap around antimeridian, so we don't check lon_min <= lon_max


def _node_lat_range(uxgrid):
    """Per-face ``(min, max)`` latitude over the face's own nodes, in degrees."""
    conn = uxgrid.face_node_connectivity.values
    valid = conn != INT_FILL_VALUE
    lat = uxgrid.node_lat.values[np.where(valid, conn, 0)]
    return (
        np.where(valid, lat, np.inf).min(axis=1),
        np.where(valid, lat, -np.inf).max(axis=1),
    )


def test_face_bounds_contain_every_node(gridpath):
    """A face's latitude bounds must not be narrower than its own nodes.

    Before PR #1779, each edge contributed either its interior latitude extreme
    or its first node, never both, so a face whose edges all bulge poleward lost
    its lowest node; ``geoflow-small`` has 70 such faces. This regression check
    protects the bounding-box screen's requirement that face bounds contain
    every node.
    """
    # Triangles near the pole whose every edge reaches a higher latitude than
    # both of its endpoints.
    vertices = [
        [[-60, 80], [0, 75], [60, 80]],
        [[-80, 70], [0, 50], [80, 70]],
        [[-30, 60], [0, 58], [30, 60]],
    ]
    grids = [
        ux.Grid.from_face_vertices(vertices, latlon=True),
        ux.open_grid(gridpath("ugrid", "geoflow-small", "grid.nc")),
        ux.open_grid(gridpath("mpas", "QU", "oQU480.231010.nc")),
        ux.Grid.from_healpix(3),
        # Node vectors as short as 0.967; bounds must normalize them first.
        ux.open_grid(gridpath("exodus", "mixed", "mixed.exo")),
    ]
    for uxgrid in grids:
        node_min, node_max = _node_lat_range(uxgrid)
        bounds_lat = uxgrid.face_bounds_lat.values
        nt.assert_array_less(bounds_lat[:, 0] - node_min, ERROR_TOLERANCE)
        nt.assert_array_less(node_max - bounds_lat[:, 1], ERROR_TOLERANCE)

    triangles = grids[0].face_bounds_lat.values
    nt.assert_allclose(triangles[:, 0], [75, 50, 58])


def test_large_polar_triangles_without_high_latitude_edges():
    for sign in (1, -1):
        vertices = [[0, sign * 30], [120, sign * 30], [-120, sign * 30]]
        for ring in (vertices, vertices[::-1]):
            grid = ux.Grid.from_face_vertices(ring, latlon=True)
            nt.assert_allclose(grid.face_bounds_lat[0], sorted([sign * 30, sign * 90]))
            nt.assert_allclose(grid.face_bounds_lon[0], [-180, 180])


def test_bounds_include_small_great_circle_bulge():
    grid = ux.Grid.from_face_vertices([[10, 45], [10.1, 45], [10.05, 44]], latlon=True)
    # The normalized midpoint of the equal-latitude edge is its highest point.
    lat = np.arctan(np.tan(np.deg2rad(45)) / np.cos(np.deg2rad(0.05)))
    lat_max = grid.bounds.isel(n_face=0, lat_lon=0, min_max=1)
    nt.assert_allclose(lat_max, lat, rtol=0, atol=1e-14)


def test_pole_vertex_does_not_set_longitude():
    grid = ux.Grid.from_face_vertices([[-130, 70], [-100, 70], [0, 90]], latlon=True)
    nt.assert_allclose(grid.face_bounds_lon[0], [-130, -100])


def test_arc_through_pole_uses_longitudes_of_other_edges():
    vertices = np.array([[0, 60], [180, 60], [-90, 50]])
    for ring in (vertices, vertices[::-1]):
        for i in range(3):
            grid = ux.Grid.from_face_vertices(np.roll(ring, i, axis=0), latlon=True)
            nt.assert_allclose(np.rad2deg(grid.bounds.values[0]), [[50, 90], [180, 0]], atol=1e-12)


def test_pole_latitude_tolerance_is_absolute():
    box = np.array([[-1.0, 1.0], [0.0, 1.0]])
    for sign in (-1, 1):
        for offset in (0.5 * ERROR_TOLERANCE, 2 * ERROR_TOLERANCE):
            lat = sign * (np.pi / 2 - offset)
            updated = insert_pt_in_latlonbox(box, np.array([lat, np.nan]))
            expected = sign * np.pi / 2 if offset < ERROR_TOLERANCE else lat
            assert updated[0][int(sign > 0)] == expected


def test_large_face_with_north_polar_vertex_encloses_south_pole():
    """A face with a vertex near the north pole can still contain the south pole."""
    face = [[0.0, 85.0], [120.0, -82.0], [240.0, -82.0]]
    uxgrid = ux.Grid.from_face_vertices(np.array([face]), latlon=True)
    nt.assert_allclose(uxgrid.face_bounds_lat.values[0], [-90.0, 85.0])
    nt.assert_allclose(uxgrid.face_bounds_lon.values[0], [-180.0, 180.0])


def test_mixed_edge_face_does_not_change_other_faces_bounds():
    """Bounds of an all-great-circle face do not depend on other faces' edge types."""
    faces = [
        [[10.0, -60.0], [10.0, -10.0], [50.0, -10.0], [50.0, -60.0]],
        [[350.0, 60.0], [350.0, 10.0], [50.0, 10.0], [50.0, 60.0]],
        [[210.0, 80.0], [350.0, 60.0], [10.0, 60.0], [30.0, 80.0]],
    ]
    grid = ux.Grid.from_face_vertices(faces, latlon=True)
    all_gca = grid.bounds.values
    is_gca = np.ones((3, 4), dtype=bool)
    is_gca[0] = False
    mixed = _populate_face_bounds(grid, is_face_GCA_list=is_gca, return_array=True).values
    # Face 0 as a lat-lon face stops at -60 degrees; as great-circle arcs its
    # southern edge bows poleward past that.
    assert mixed[0, 0, 0] == np.deg2rad(-60.0) > all_gca[0, 0, 0]
    nt.assert_array_equal(mixed[1:], all_gca[1:])
