import cartopy.crs as ccrs
import numpy as np
import pytest
from spatialpandas.geometry import MultiPolygonArray
import xarray as xr

import uxarray as ux
from uxarray.constants import ERROR_TOLERANCE, INT_FILL_VALUE
from uxarray.grid.coordinates import _lonlat_rad_to_xyz, _normalize_xyz
from uxarray.grid.geometry import haversine_distance, _pole_point_inside_polygon_cartesian
from uxarray.grid.point_in_face import _point_in_face_from_grid
from uxarray.grid.utils import _get_cartesian_face_edge_nodes_array

import numpy.testing as nt


def test_antimeridian_crossing():
    verts = [[[-170, 40], [180, 30], [165, 25], [-170, 20]]]

    uxgrid = ux.open_grid(verts, latlon=True)

    gdf = uxgrid.to_geodataframe(periodic_elements='ignore')

    assert len(uxgrid.antimeridian_face_indices) == 1
    assert len(gdf['geometry']) == 1


def test_antimeridian_point_on():
    verts = [[[-170, 40], [180, 30], [-170, 20]]]

    uxgrid = ux.open_grid(verts, latlon=True)

    assert len(uxgrid.antimeridian_face_indices) == 1


def test_linecollection_execution(gridpath):
    uxgrid = ux.open_grid(gridpath("scrip", "outCSne8", "outCSne8.nc"))
    lines = uxgrid.to_linecollection()


def test_pole_point_inside_polygon_from_vertice_north():
    vertices = [[0.5, 0.5, 0.5], [-0.5, 0.5, 0.5], [-0.5, -0.5, 0.5],
                [0.5, -0.5, 0.5]]

    for i, vertex in enumerate(vertices):
        float_vertex = [float(coord) for coord in vertex]
        vertices[i] = _normalize_xyz(*float_vertex)

    face_edge_cart = np.array([[vertices[0], vertices[1]],
                               [vertices[1], vertices[2]],
                               [vertices[2], vertices[3]],
                               [vertices[3], vertices[0]]])

    result = _pole_point_inside_polygon_cartesian('North', face_edge_cart)
    assert result, "North pole should be inside the polygon"

    result = _pole_point_inside_polygon_cartesian('South', face_edge_cart)
    assert not result, "South pole should not be inside the polygon"


@pytest.mark.parametrize(
    "face, north, south",
    [
        # an edge almost along lon=0, with its nodes on either side of it (issue #1963)
        ([[1e-8, 50], [-1e-8, 40], [5, 45]], False, False),
        # an edge along lon=0
        ([[0, 50], [0, 40], [5, 45]], False, False),
        # one node on lon=0, seen from the side
        ([[0, 50], [5, 40], [5, 60]], False, False),
        # around the pole, with a node on lon=0
        ([[0, 80], [90, 80], [180, 80], [270, 80]], True, False),
        ([[0, -80], [90, -80], [180, -80], [270, -80]], False, True),
        # around one pole and across the equator
        ([[45, 30], [165, 30], [285, -1]], True, False),
        ([[45, -30], [165, -30], [285, 1]], False, True),
        # the pole is a node, or lies on an edge
        ([[0, 90], [10, 80], [40, 80]], True, False),
        ([[0, 80], [180, 80], [90, 70]], True, False),
    ],
)
def test_pole_point_inside_polygon_near_lon_zero(face, north, south):
    lon, lat = np.deg2rad(np.array(face, dtype=float)).T
    xyz = np.stack(_lonlat_rad_to_xyz(lon, lat), axis=1)
    face_edges = np.stack([xyz, np.roll(xyz, -1, axis=0)], axis=1)

    assert _pole_point_inside_polygon_cartesian('North', face_edges) == north
    assert _pole_point_inside_polygon_cartesian('South', face_edges) == south


def test_pole_point_inside_polygon_cartesian_ignores_fill_padding():
    """Regression test for issue with the helper function _pole_point_inside_polygon_cartesian,
    discovered during PR #1929
    """
    vertices = [_normalize_xyz(*v) for v in
                [[0.5, 0.5, 0.5], [-0.5, 0.5, 0.5], [-0.5, -0.5, 0.5], [0.5, -0.5, 0.5]]]
    fill = [float(INT_FILL_VALUE)] * 3
    face_edge_cart = np.array([[vertices[0], vertices[1]],
                               [vertices[1], vertices[2]],
                               [vertices[2], vertices[3]],
                               [vertices[3], vertices[0]],
                               [fill, fill]])  # padding row, as in mixed-size grids

    assert _pole_point_inside_polygon_cartesian('North', face_edge_cart)
    assert not _pole_point_inside_polygon_cartesian('South', face_edge_cart)


def test_pole_point_inside_polygon_from_vertice_south():
    vertices = [[0.5, 0.5, -0.5], [-0.5, 0.5, -0.5], [0.0, 0.0, -1.0]]

    for i, vertex in enumerate(vertices):
        float_vertex = [float(coord) for coord in vertex]
        vertices[i] = _normalize_xyz(*float_vertex)

    face_edge_cart = np.array([[vertices[0], vertices[1]],
                               [vertices[1], vertices[2]],
                               [vertices[2], vertices[0]]])

    result = _pole_point_inside_polygon_cartesian('North', face_edge_cart)
    assert not result, "North pole should not be inside the polygon"

    result = _pole_point_inside_polygon_cartesian('South', face_edge_cart)
    assert result, "South pole should be inside the polygon"


def test_to_gdf_geodataframe(gridpath):
    uxgrid = ux.open_grid(gridpath("ugrid", "outCSne30", "outCSne30.ug"))

    gdf_with_am = uxgrid.to_geodataframe(periodic_elements="split")

    gdf_without_am = uxgrid.to_geodataframe(periodic_elements="exclude")

    assert len(gdf_with_am) >= len(gdf_without_am)


def test_cache_and_override_geodataframe(gridpath):
    uxgrid = ux.open_grid(gridpath("ugrid", "outCSne30", "outCSne30.ug"))

    gdf_a = uxgrid.to_geodataframe(periodic_elements="split")

    gdf_b = uxgrid.to_geodataframe(periodic_elements="split")

    # Should be the same object (cached)
    gdf_c = uxgrid.to_geodataframe(periodic_elements="exclude")

    # Should be different from gdf_a and gdf_b
    gdf_d = uxgrid.to_geodataframe(periodic_elements="exclude")

    gdf_e = uxgrid.to_geodataframe(periodic_elements="exclude", override=True, cache=False)

    gdf_f = uxgrid.to_geodataframe(periodic_elements="exclude")

    # gdf_a and gdf_b should be the same (cached)
    assert gdf_a is gdf_b

    # gdf_c and gdf_d should be the same (cached)
    assert gdf_c is gdf_d

    # gdf_e should be different (no cache)
    assert gdf_e is not gdf_c

    # gdf_f should be the same as gdf_c (cached)
    assert gdf_f is gdf_c


def test_face_at_antimeridian():
    """Test the function `_point_in_face`, where the face crosses the antimeridian"""

    # Generate a face crossing the antimeridian
    vertices_lonlat = [[350, 60.0], [350, 10.0], [50.0, 10.0], [50.0, 60.0]]
    vertices_lonlat = np.array(vertices_lonlat)
    point = np.array(_lonlat_rad_to_xyz(np.deg2rad(25), np.deg2rad(30)))
    grid = ux.Grid.from_face_vertices(vertices_lonlat, latlon=True)
    assert _point_in_face_from_grid(point, grid, fidx=0)


def test_face_at_pole():
    """Test the function `point_in_face`, when the face is at the North Pole"""

    # Generate a face that is at a pole
    vertices_lonlat = [[10.0, 90.0], [10.0, 10.0], [50.0, 10.0], [50.0, 60.0]]
    vertices_lonlat = np.array(vertices_lonlat)
    point = np.array(_lonlat_rad_to_xyz(np.deg2rad(25), np.deg2rad(30)))
    grid = ux.Grid.from_face_vertices(vertices_lonlat, latlon=True)
    assert _point_in_face_from_grid(point, grid, fidx=0)


def test_face_normal_face():
    """Test the function `point_in_face`, where the face is a normal face, not crossing the antimeridian or the
    poles"""

    # Generate a normal face that is not crossing the antimeridian or the poles
    vertices_lonlat = [[10.0, 60.0], [10.0, 10.0], [50.0, 10.0], [50.0, 60.0]]
    vertices_lonlat = np.array(vertices_lonlat)
    point = np.array(_lonlat_rad_to_xyz(np.deg2rad(25), np.deg2rad(30)))
    grid = ux.Grid.from_face_vertices(vertices_lonlat, latlon=True)
    assert _point_in_face_from_grid(point, grid, fidx=0)


def test_haversine_distance_creation():
    """Test the haversine distance function"""
    # Test points
    lon1, lat1 = 0.0, 0.0  # Point 1: (0°, 0°)
    lon2, lat2 = 90.0, 0.0  # Point 2: (90°, 0°)

    # Convert to radians
    lon1_rad, lat1_rad = np.deg2rad(lon1), np.deg2rad(lat1)
    lon2_rad, lat2_rad = np.deg2rad(lon2), np.deg2rad(lat2)

    # Calculate haversine distance
    distance = haversine_distance(lon1_rad, lat1_rad, lon2_rad, lat2_rad)

    # Expected distance is 1/4 of Earth circumference (π/2 radians)
    expected_distance = np.pi / 2

    np.testing.assert_allclose(distance, expected_distance, atol=ERROR_TOLERANCE)


def test_engine_geodataframe(gridpath):
    uxgrid = ux.open_grid(gridpath("ugrid", "geoflow-small", "grid.nc"))
    for engine in ["geopandas", "spatialpandas"]:
        gdf = uxgrid.to_geodataframe(engine=engine)


def test_periodic_elements_geodataframe(gridpath):
    uxgrid = ux.open_grid(gridpath("ugrid", "geoflow-small", "grid.nc"))
    for periodic_elements in ["ignore", "exclude", "split"]:
        gdf = uxgrid.to_geodataframe(periodic_elements=periodic_elements)


def test_geodataframe_crashes_when_nnode_equals_nface():
    """Ensure UxDataArray.to_geodataframe() crashes for non-face-centered data, even if n_node==n_face.
    regression test for issue #1616.
    """
    # Below is a visualization of the example here, with ni node i, fj face j:
    # (n1)----------------(n2)
    #  | %%    f1        =%/|
    #  |  %%           =% / |
    #  |   %%       =%   /  |
    #  |    %%   =%  f2 /   |
    #  |     (n3)----(n4) f3|
    #  | f0  %%  =% f4  \   |
    #  |   %%       =%    \ |
    #  | %%   f5       =%  \|
    # (n0)----------------(n5)
    XA, XB, XC, XF = 0, 10, 20, 30
    YA, YB, YF = 0, 10, 25
    node_lonlat = [
        [XA, YA],  # n0
        [XA, YF],  # n1
        [XF, YF],  # n2
        [XB, YB],  # n3
        [XC, YB],  # n4
        [XF, YA],  # n5
    ]
    node_lon = [n[0] for n in node_lonlat]
    node_lat = [n[1] for n in node_lonlat]
    face_node_connectivity = [
        [0, 1, 3],  # f0
        [1, 3, 2],  # f1
        [3, 4, 2],  # f2
        [4, 5, 2],  # f3
        [3, 5, 4],  # f4
        [0, 5, 3],  # f5
    ]
    # convert to xarray
    ds_vars = {
        'node_lon': xr.DataArray(node_lon, dims=['n_node']),
        'node_lat': xr.DataArray(node_lat, dims=['n_node']),
        'face_node_connectivity': xr.DataArray(face_node_connectivity, dims=['n_face', 'n_max_face_nodes']),
    }
    ds = xr.Dataset(ds_vars)
    # convert to uxarray
    uxgrid = ux.Grid(ds, 'UGRID')  # putting 'UGRID' avoids raising warning but does not affect results.
    assert uxgrid.n_node == uxgrid.n_face
    # make array of values, convert to uxarray
    vals = xr.DataArray([100,200,300,400,500,600], dims=['n_node'])
    uxarr = ux.UxDataArray(vals, uxgrid=uxgrid)
    # ensure to_geodataframe crashes for non-face-centered data, even if n_node==n_face
    with pytest.raises(ValueError):
        uxarr.to_geodataframe()


def test_face_radii():
    """Ensure Grid.max_face_radius and Grid.compute_face_radii() work as expected."""

    # "brute force" check vs. naive, inefficient (but easy to read) python:
    # face radius is the max distance from face center to any of its nodes.
    grid = ux.tutorial.open_grid('mpas-QU-1920')
    assert grid.n_face < 500   # sanity check to avoid long test times
    expected = np.zeros(grid.n_face)
    for i in range(grid.n_face):
        n_nodes = grid.n_nodes_per_face[i].item()
        node_ids = grid.face_node_connectivity[i, 0:n_nodes]
        face_x, face_y, face_z = grid.face_x[i], grid.face_y[i], grid.face_z[i]
        for node in node_ids:
            node_x, node_y, node_z = grid.node_x[node], grid.node_y[node], grid.node_z[node]
            dist = ((node_x - face_x) ** 2 + (node_y - face_y) ** 2 + (node_z - face_z) ** 2)**0.5
            if dist > expected[i]:
                expected[i] = dist

    actual = grid.compute_face_radii()
    nt.assert_allclose(expected, actual, atol=0, rtol=1e-13)
    assert actual.shape == expected.shape == (grid.n_face,)
    assert isinstance(actual, ux.UxDataArray)

    # the test above is reasonably generic; not all face radii are the same.
    assert not np.isclose(actual.max().item(), actual.min().item(), rtol=1e-13)

    # grid.max_face_radius agrees
    assert np.isclose(actual.max().item(), grid.max_face_radius, rtol=1e-13)


def test_build_multipolygon_array_matches_spatialpandas_multipolygon_array(monkeypatch):
    """ensure _build_multipolygon_array is bit-for-bit equal to spatialpandas's MultiPolygonArray,
    specifically as called from _build_geodataframe_with_antimeridian,
    from inside to_geodataframe(), when periodic_elements="split",
    with or without a projection.
    """
    import uxarray.grid.geometry  # will be monkeypatched below

    called = []  # tracker to ensure the mock method was actually used
    def mock_build_multipolygon_array(polygons, shells, antimeridian_face_indices):
        """returns MultiPolygonArray(polygons), instead of using the
        more efficient _build_multipolygon_array implementation.
        """
        called.append((polygons, shells, antimeridian_face_indices))
        return MultiPolygonArray(polygons)

    # produce a a nontrivial example; has some antimeridian-crossing faces
    grid = ux.Grid.from_healpix(zoom=4)
    arr = grid.compute_face_areas(as_uxarray=True) * np.arange(grid.n_face)
    # assert there are actually some antimeridian-crossing faces
    lon_min = grid.face_bounds_lon.isel(min_max=0)
    lon_max = grid.face_bounds_lon.isel(min_max=1)
    n_crosses = np.count_nonzero(lon_min > lon_max)
    assert 0 < n_crosses < grid.n_face

    # test cases with and without a projection
    kws0 = dict(periodic_elements="split", engine="spatialpandas")
    kws1 = dict(**kws0, projection=ccrs.Robinson(), project=False)
    # (project=False because to_geodataframe() otherwise crashes,
    # when periodic_elements="split" and projection is provided.)
    result0_orig = arr.to_geodataframe(**kws0)
    result1_orig = arr.to_geodataframe(**kws1)

    # monkeypatch _build_multipolygon_array to use the mock method.
    monkeypatch.setattr(uxarray.grid.geometry, "_build_multipolygon_array", mock_build_multipolygon_array)

    result0_mock = arr.to_geodataframe(**kws0)
    result1_mock = arr.to_geodataframe(**kws1)

    assert len(called) == 2  # ensure mock method was actually called
    assert result0_orig.equals(result0_mock)
    assert result1_orig.equals(result1_mock)
