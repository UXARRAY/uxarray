import numpy as np
import numpy.testing as nt
import pytest

import uxarray as ux
from uxarray.constants import ERROR_TOLERANCE, INT_FILL_VALUE
from uxarray.grid.coordinates import _lonlat_rad_to_xyz, _normalize_xyz, _xyz_to_lonlat_rad
from uxarray.grid.arcs import extreme_gca_z
from uxarray.grid.bounds import _construct_face_bounds, _populate_face_bounds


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


def _get_cartesian_face_edge_nodes_testcase_helper_latlon_bounds_gca_list(face_nodes_ind, face_edges_ind,
                                                                          edge_nodes_grid, node_x, node_y, node_z):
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


def _get_lonlat_rad_face_edge_nodes_testcase_helper_latlon_bounds_gca_list(face_nodes_ind, face_edges_ind,
                                                                           edge_nodes_grid, node_lon, node_lat):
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


def _get_cartesian_face_edge_nodes_testcase_helper_latlon_bounds_latlonface(face_nodes_ind, face_edges_ind,
                                                                            edge_nodes_grid, node_x, node_y, node_z):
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


def _get_lonlat_rad_face_edge_nodes_testcase_helper_latlon_bounds_latlonface(face_nodes_ind, face_edges_ind,
                                                                             edge_nodes_grid, node_lon, node_lat):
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


def test_populate_bounds_node_on_pole_latlon_bounds_gca():
    vertices_lonlat = [[10.0, 90.0], [10.0, 10.0], [50.0, 10.0], [50.0, 60.0]]
    vertices_lonlat = np.array(vertices_lonlat)

    vertices_rad = np.radians(vertices_lonlat)
    vertices_cart = np.vstack([_lonlat_rad_to_xyz(vertices_rad[:, 0], vertices_rad[:, 1])]).T
    lat_max = np.pi / 2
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


def test_populate_bounds_edge_over_pole_latlon_bounds_gca():
    vertices_lonlat = [[210.0, 80.0], [350.0, 60.0], [10.0, 60.0], [30.0, 80.0]]
    vertices_lonlat = np.array(vertices_lonlat)

    vertices_rad = np.radians(vertices_lonlat)
    vertices_cart = np.vstack([_lonlat_rad_to_xyz(vertices_rad[:, 0], vertices_rad[:, 1])]).T
    lat_max = np.pi / 2
    lat_min = min(np.deg2rad(60.0),
                  np.asin(extreme_gca_z(np.array([vertices_cart[1], vertices_cart[2]]), extreme_type="min")))
    lon_min = np.deg2rad(210.0)
    lon_max = np.deg2rad(30.0)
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


def test_populate_bounds_pole_inside_latlon_bounds_gca():
    vertices_lonlat = [[200.0, 80.0], [350.0, 60.0], [10.0, 60.0], [40.0, 80.0]]
    vertices_lonlat = np.array(vertices_lonlat)

    vertices_rad = np.radians(vertices_lonlat)
    vertices_cart = np.vstack([_lonlat_rad_to_xyz(vertices_rad[:, 0], vertices_rad[:, 1])]).T
    lat_max = np.pi / 2
    lat_min = min(np.deg2rad(60.0),
                  np.asin(extreme_gca_z(np.array([vertices_cart[1], vertices_cart[2]]), extreme_type="min")))
    lon_min = 0.0
    lon_max = 2 * np.pi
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



def test_populate_bounds_node_on_pole_latlon_bounds_gca_list():
    vertices_lonlat = [[10.0, 90.0], [10.0, 10.0], [50.0, 10.0], [50.0, 60.0]]
    vertices_lonlat = np.array(vertices_lonlat)

    lat_max = np.deg2rad(90.0)
    lat_min = np.deg2rad(10.0)
    lon_min = np.deg2rad(10.0)
    lon_max = np.deg2rad(50.0)
    grid = ux.Grid.from_face_vertices(vertices_lonlat, latlon=True)
    face_edges_connectivity_cartesian = _get_cartesian_face_edge_nodes_testcase_helper_latlon_bounds_gca_list(
        grid.face_node_connectivity.values[0],
        grid.face_edge_connectivity.values[0],
        grid.edge_node_connectivity.values, grid.node_x.values,
        grid.node_y.values, grid.node_z.values)
    face_edges_connectivity_lonlat = _get_lonlat_rad_face_edge_nodes_testcase_helper_latlon_bounds_gca_list(
        grid.face_node_connectivity.values[0],
        grid.face_edge_connectivity.values[0],
        grid.edge_node_connectivity.values, grid.node_lon.values,
        grid.node_lat.values)
    expected_bounds = np.array([[lat_min, lat_max], [lon_min, lon_max]])
    bounds = _bounds_from_face_edges(face_edges_connectivity_cartesian, face_edges_connectivity_lonlat,
                                     is_GCA_list=[True, False, True, False])
    np.testing.assert_allclose(bounds, expected_bounds, atol=ERROR_TOLERANCE)


def test_populate_bounds_node_on_pole_latlon_bounds_latlonface():
    vertices_lonlat = [[10.0, 90.0], [10.0, 10.0], [50.0, 10.0], [50.0, 60.0]]
    vertices_lonlat = np.array(vertices_lonlat)

    lat_max = np.deg2rad(90.0)
    lat_min = np.deg2rad(10.0)
    lon_min = np.deg2rad(10.0)
    lon_max = np.deg2rad(50.0)
    grid = ux.Grid.from_face_vertices(vertices_lonlat, latlon=True)
    face_edges_connectivity_cartesian = _get_cartesian_face_edge_nodes_testcase_helper_latlon_bounds_gca_list(
        grid.face_node_connectivity.values[0],
        grid.face_edge_connectivity.values[0],
        grid.edge_node_connectivity.values, grid.node_x.values,
        grid.node_y.values, grid.node_z.values)
    face_edges_connectivity_lonlat = _get_lonlat_rad_face_edge_nodes_testcase_helper_latlon_bounds_gca_list(
        grid.face_node_connectivity.values[0],
        grid.face_edge_connectivity.values[0],
        grid.edge_node_connectivity.values, grid.node_lon.values,
        grid.node_lat.values)
    expected_bounds = np.array([[lat_min, lat_max], [lon_min, lon_max]])
    bounds = _bounds_from_face_edges(face_edges_connectivity_cartesian, face_edges_connectivity_lonlat,
                                     is_latlonface=True)
    np.testing.assert_allclose(bounds, expected_bounds, atol=ERROR_TOLERANCE)


def test_populate_bounds_edge_over_pole_latlon_bounds_gca_list():
    vertices_lonlat = [[210.0, 80.0], [350.0, 60.0], [10.0, 60.0], [30.0, 80.0]]
    vertices_lonlat = np.array(vertices_lonlat)

    vertices_rad = np.radians(vertices_lonlat)
    lat_max = np.pi / 2
    lat_min = np.deg2rad(60.0)
    lon_min = np.deg2rad(210.0)
    lon_max = np.deg2rad(30.0)
    grid = ux.Grid.from_face_vertices(vertices_lonlat, latlon=True)
    face_edges_connectivity_cartesian = _get_cartesian_face_edge_nodes_testcase_helper_latlon_bounds_gca_list(
        grid.face_node_connectivity.values[0],
        grid.face_edge_connectivity.values[0],
        grid.edge_node_connectivity.values, grid.node_x.values,
        grid.node_y.values, grid.node_z.values)
    face_edges_connectivity_lonlat = _get_lonlat_rad_face_edge_nodes_testcase_helper_latlon_bounds_gca_list(
        grid.face_node_connectivity.values[0],
        grid.face_edge_connectivity.values[0],
        grid.edge_node_connectivity.values, grid.node_lon.values,
        grid.node_lat.values)
    expected_bounds = np.array([[lat_min, lat_max], [lon_min, lon_max]])
    bounds = _bounds_from_face_edges(face_edges_connectivity_cartesian, face_edges_connectivity_lonlat,
                                     is_GCA_list=[True, False, True, False])
    np.testing.assert_allclose(bounds, expected_bounds, atol=ERROR_TOLERANCE)


def test_populate_bounds_edge_over_pole_latlon_bounds_latlonface():
    vertices_lonlat = [[210.0, 80.0], [350.0, 60.0], [10.0, 60.0], [30.0, 80.0]]
    vertices_lonlat = np.array(vertices_lonlat)

    vertices_rad = np.radians(vertices_lonlat)
    lat_max = np.pi / 2
    lat_min = np.deg2rad(60.0)
    lon_min = np.deg2rad(210.0)
    lon_max = np.deg2rad(30.0)
    grid = ux.Grid.from_face_vertices(vertices_lonlat, latlon=True)
    face_edges_connectivity_cartesian = _get_cartesian_face_edge_nodes_testcase_helper_latlon_bounds_latlonface(
        grid.face_node_connectivity.values[0],
        grid.face_edge_connectivity.values[0],
        grid.edge_node_connectivity.values, grid.node_x.values,
        grid.node_y.values, grid.node_z.values)
    face_edges_connectivity_lonlat = _get_lonlat_rad_face_edge_nodes_testcase_helper_latlon_bounds_latlonface(
        grid.face_node_connectivity.values[0],
        grid.face_edge_connectivity.values[0],
        grid.edge_node_connectivity.values, grid.node_lon.values,
        grid.node_lat.values)
    expected_bounds = np.array([[lat_min, lat_max], [lon_min, lon_max]])
    bounds = _bounds_from_face_edges(face_edges_connectivity_cartesian, face_edges_connectivity_lonlat,
                                     is_latlonface=True)
    np.testing.assert_allclose(bounds, expected_bounds, atol=ERROR_TOLERANCE)


def test_populate_bounds_pole_inside_latlon_bounds_gca_list():
    vertices_lonlat = [[10.0, 80.0], [100.0, 80.0], [190.0, 80.0], [280.0, 80.0]]
    vertices_lonlat = np.array(vertices_lonlat)

    lat_max = np.deg2rad(90.0)
    lat_min = np.deg2rad(80.0)
    lon_min = np.deg2rad(0.0)
    lon_max = np.deg2rad(360.0)
    grid = ux.Grid.from_face_vertices(vertices_lonlat, latlon=True)
    face_edges_connectivity_cartesian = _get_cartesian_face_edge_nodes_testcase_helper_latlon_bounds_gca_list(
        grid.face_node_connectivity.values[0],
        grid.face_edge_connectivity.values[0],
        grid.edge_node_connectivity.values, grid.node_x.values,
        grid.node_y.values, grid.node_z.values)
    face_edges_connectivity_lonlat = _get_lonlat_rad_face_edge_nodes_testcase_helper_latlon_bounds_gca_list(
        grid.face_node_connectivity.values[0],
        grid.face_edge_connectivity.values[0],
        grid.edge_node_connectivity.values, grid.node_lon.values,
        grid.node_lat.values)
    expected_bounds = np.array([[lat_min, lat_max], [lon_min, lon_max]])
    bounds = _bounds_from_face_edges(face_edges_connectivity_cartesian, face_edges_connectivity_lonlat,
                                     is_GCA_list=[True, True, True, True])
    np.testing.assert_allclose(bounds, expected_bounds, atol=ERROR_TOLERANCE)


def test_populate_bounds_pole_inside_latlon_bounds_latlonface():
    vertices_lonlat = [[10.0, 80.0], [100.0, 80.0], [190.0, 80.0], [280.0, 80.0]]
    vertices_lonlat = np.array(vertices_lonlat)

    lat_max = np.deg2rad(90.0)
    lat_min = np.deg2rad(80.0)
    lon_min = np.deg2rad(0.0)
    lon_max = np.deg2rad(360.0)
    grid = ux.Grid.from_face_vertices(vertices_lonlat, latlon=True)
    face_edges_connectivity_cartesian = _get_cartesian_face_edge_nodes_testcase_helper_latlon_bounds_gca_list(
        grid.face_node_connectivity.values[0],
        grid.face_edge_connectivity.values[0],
        grid.edge_node_connectivity.values, grid.node_x.values,
        grid.node_y.values, grid.node_z.values)
    face_edges_connectivity_lonlat = _get_lonlat_rad_face_edge_nodes_testcase_helper_latlon_bounds_gca_list(
        grid.face_node_connectivity.values[0],
        grid.face_edge_connectivity.values[0],
        grid.edge_node_connectivity.values, grid.node_lon.values,
        grid.node_lat.values)
    expected_bounds = np.array([[lat_min, lat_max], [lon_min, lon_max]])
    bounds = _bounds_from_face_edges(face_edges_connectivity_cartesian, face_edges_connectivity_lonlat,
                                     is_latlonface=True)
    np.testing.assert_allclose(bounds, expected_bounds, atol=ERROR_TOLERANCE)

from uxarray.grid.bounds import _populate_face_bounds


def test_populate_bounds_GCA_mix_latlon_bounds_mix():
    face_1 = [[10.0, 60.0], [10.0, 10.0], [50.0, 10.0], [50.0, 60.0]]
    face_2 = [[350, 60.0], [350, 10.0], [50.0, 10.0], [50.0, 60.0]]
    face_3 = [[210.0, 80.0], [350.0, 60.0], [10.0, 60.0], [30.0, 80.0]]
    face_4 = [[200.0, 80.0], [350.0, 60.0], [10.0, 60.0], [40.0, 80.0]]

    faces = [face_1, face_2, face_3, face_4]

    expected_bounds = [[[0.17453293, 1.07370494], [0.17453293, 0.87266463]],
                       [[0.17453293, 1.10714872], [6.10865238, 0.87266463]],
                       [[1.04719755, 1.57079633], [3.66519143, 0.52359878]],
                       [[1.04719755, 1.57079633], [0., 6.28318531]]]

    grid = ux.Grid.from_face_vertices(faces, latlon=True)
    face_bounds = grid.bounds.values
    for i in range(len(faces)):
        np.testing.assert_allclose(face_bounds[i], expected_bounds[i], atol=ERROR_TOLERANCE)


def test_populate_bounds_LatlonFace_mix_latlon_bounds_mix():
    face_1 = [[10.0, 60.0], [10.0, 10.0], [50.0, 10.0], [50.0, 60.0]]
    face_2 = [[350, 60.0], [350, 10.0], [50.0, 10.0], [50.0, 60.0]]
    face_3 = [[210.0, 80.0], [350.0, 60.0], [10.0, 60.0], [30.0, 80.0]]
    face_4 = [[200.0, 80.0], [350.0, 60.0], [10.0, 60.0], [40.0, 80.0]]

    faces = [face_1, face_2, face_3, face_4]

    expected_bounds = [[[np.deg2rad(10.0), np.deg2rad(60.0)], [np.deg2rad(10.0), np.deg2rad(50.0)]],
                       [[np.deg2rad(10.0), np.deg2rad(60.0)], [np.deg2rad(350.0), np.deg2rad(50.0)]],
                       [[np.deg2rad(60.0), np.pi / 2], [np.deg2rad(210.0), np.deg2rad(30.0)]],
                       [[np.deg2rad(60.0), np.pi / 2], [0., 2 * np.pi]]]

    grid = ux.Grid.from_face_vertices(faces, latlon=True)
    bounds_xarray = _populate_face_bounds(grid, is_latlonface=True, return_array=True)
    face_bounds = bounds_xarray.values
    for i in range(len(faces)):
        np.testing.assert_allclose(face_bounds[i], expected_bounds[i], atol=ERROR_TOLERANCE)


def test_populate_bounds_GCAList_mix_latlon_bounds_mix():
    face_1 = [[10.0, 60.0], [10.0, 10.0], [50.0, 10.0], [50.0, 60.0]]
    face_2 = [[350, 60.0], [350, 10.0], [50.0, 10.0], [50.0, 60.0]]
    face_3 = [[210.0, 80.0], [350.0, 60.0], [10.0, 60.0], [30.0, 80.0]]
    face_4 = [[200.0, 80.0], [350.0, 60.0], [10.0, 60.0], [40.0, 80.0]]

    faces = [face_1, face_2, face_3, face_4]

    expected_bounds = [[[np.deg2rad(10.0), np.deg2rad(60.0)], [np.deg2rad(10.0), np.deg2rad(50.0)]],
                       [[np.deg2rad(10.0), np.deg2rad(60.0)], [np.deg2rad(350.0), np.deg2rad(50.0)]],
                       [[np.deg2rad(60.0), np.pi / 2], [np.deg2rad(210.0), np.deg2rad(30.0)]],
                       [[np.deg2rad(60.0), np.pi / 2], [0., 2 * np.pi]]]

    grid = ux.Grid.from_face_vertices(faces, latlon=True)
    bounds_xarray = _populate_face_bounds(grid, is_face_GCA_list=np.array([[True, False, True, False],
                                                                      [True, False, True, False],
                                                                      [True, False, True, False],
                                                                      [True, False, True, False]]), return_array=True)
    face_bounds = bounds_xarray.values
    for i in range(len(faces)):
        np.testing.assert_allclose(face_bounds[i], expected_bounds[i], atol=ERROR_TOLERANCE)
