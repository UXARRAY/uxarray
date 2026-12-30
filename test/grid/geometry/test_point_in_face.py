import numpy as np
import numpy.testing as nt
import pytest

import uxarray as ux
from uxarray.constants import INT_FILL_VALUE
from uxarray.grid.coordinates import _lonlat_rad_to_xyz
from uxarray.grid.utils import _get_cartesian_face_edge_nodes_array
from uxarray.grid.point_in_face import (
    _LOC_INSIDE,
    _LOC_ON_EDGE,
    _LOC_OUTSIDE,
    _point_in_face,
    _point_in_face_from_grid,
    _point_in_polygon_sphere,
)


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
    # The lon/lat queries convert to float64 XYZ that sit ~1e-7 away from the
    # stored float32 node and edge XYZ. Each must still hit exactly the faces
    # listed in the connectivity, so the on-boundary band has to cover float32
    # rounding without leaking into neighboring faces.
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
    # Vectors with zero components (e.g. poles or axis-aligned points) are valid.
    for valid_point in ([1, 0, 0], [0, 0, 1]):
        valid_indices, valid_counts = grid.get_faces_containing_point(valid_point)
        assert valid_indices.shape[0] == 1 and valid_counts.shape == (1,)
    # Only all-zero vectors and non-finite coordinates are rejected.
    for points in ([0, 0, 0], [[0, 0, 1], [0, 0, 0]], [np.nan, 0, 1], [0, np.inf, 0]):
        with pytest.raises(ValueError, match="finite, nonzero vectors"):
            grid.get_faces_containing_point(points)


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


def _unit(v):
    v = np.asarray(v, dtype=np.float64)
    return v / np.linalg.norm(v, axis=-1, keepdims=True)


def _rotation_taking_x_to(target):
    """Orthogonal matrix R with (1, 0, 0) @ R == target."""
    target = _unit(target)
    helper = np.array([0.0, 1.0, 0.0]) if abs(target[1]) < 0.9 else np.array([1.0, 0.0, 0.0])
    second = _unit(np.cross(target, helper))
    return np.array([target, second, np.cross(target, second)])


class TestPointInFaceGlobal:
    """Containment on standalone rings, checked against independent references."""

    @pytest.mark.parametrize("reverse", [False, True])
    @pytest.mark.parametrize("size", [0.1, 2.0, 10.0])
    def test_triangle_matches_convex_halfspaces_globally(self, reverse, size):
        """Large faces and their antipodal images must not produce false hits."""
        polygon = np.array([[1.0, -size, -size], [1.0, size, -size], [1.0, 0.0, size]])
        polygon = _unit(polygon)
        normals = np.cross(polygon, np.roll(polygon, -1, axis=0))
        normals *= np.sign(normals @ polygon.mean(axis=0))[:, None]
        rng = np.random.default_rng(42)
        points = _unit(rng.normal(size=(10000, 3)))
        expected = np.all(points @ normals.T >= 0, axis=1)
        if reverse:
            polygon = polygon[::-1].copy()
        actual = np.array(
            [_point_in_polygon_sphere(q, polygon) == _LOC_INSIDE for q in points]
        )
        nt.assert_array_equal(actual, expected)
        nodes = np.arange(len(polygon))[::-1]
        indexed = polygon[::-1].copy()
        direct = np.array(
            [_point_in_face(tuple(q), nodes, *indexed.T) for q in points]
        )
        nt.assert_array_equal(direct, expected)
        assert _point_in_polygon_sphere(np.array([-1.0, 0.0, 0.0]), polygon) == _LOC_OUTSIDE

    def test_rotated_quads_match_convex_halfspaces(self):
        """Rotation must not change containment, including around poles and seams."""
        rng = np.random.default_rng(123)
        quad = _unit([[1.0, -0.2, -0.2], [1.0, 0.2, -0.2], [1.0, 0.2, 0.2], [1.0, -0.2, 0.2]])
        # Center the quad on each pole and on the antimeridian, then on random
        # orientations.
        rotations = [
            _rotation_taking_x_to([0.0, 0.0, 1.0]),
            _rotation_taking_x_to([0.0, 0.0, -1.0]),
            _rotation_taking_x_to([-1.0, 0.0, 0.0]),
        ]
        rotations += [np.linalg.qr(rng.normal(size=(3, 3)))[0] for _ in range(7)]
        for pole in ([0.0, 0.0, 1.0], [0.0, 0.0, -1.0]):
            polygon = quad @ rotations[0 if pole[2] > 0 else 1]
            assert _point_in_polygon_sphere(np.array(pole), polygon) == _LOC_INSIDE
        for rotation in rotations:
            polygon = quad @ rotation
            normals = np.cross(polygon, np.roll(polygon, -1, axis=0))
            normals *= np.sign(normals @ polygon.mean(axis=0))[:, None]
            points = _unit(rng.normal(size=(1000, 3)))
            expected = np.all(points @ normals.T >= 0, axis=1)
            actual = np.array(
                [_point_in_polygon_sphere(q, polygon) == _LOC_INSIDE for q in points]
            )
            nt.assert_array_equal(actual, expected)
            nodes = np.arange(len(polygon))[::-1]
            indexed = polygon[::-1].copy()
            direct = np.array(
                [_point_in_face(tuple(q), nodes, *indexed.T) for q in points]
            )
            nt.assert_array_equal(direct, expected)

    @pytest.mark.parametrize("reverse", [False, True])
    def test_concave_ring_matches_gnomonic_planar_crossings(self, reverse):
        """Great-circle edges project to straight edges in a gnomonic chart."""
        vertices = np.array(
            [[-0.3, -0.3], [0.3, -0.3], [0.3, 0.3], [0.0, 0.0], [-0.3, 0.3]]
        )
        polygon = _unit(np.column_stack((np.ones(len(vertices)), vertices)))
        rng = np.random.default_rng(19)
        projected = rng.uniform(-0.5, 0.5, size=(2000, 2))
        expected = np.zeros(len(projected), dtype=bool)
        x, y = projected.T
        for a, b in zip(vertices, np.roll(vertices, -1, axis=0)):
            if a[1] != b[1]:
                crosses = (a[1] > y) != (b[1] > y)
                edge_x = a[0] + (y - a[1]) * (b[0] - a[0]) / (b[1] - a[1])
                expected ^= crosses & (x < edge_x)
        points = _unit(np.column_stack((np.ones(len(projected)), projected)))
        if reverse:
            polygon = polygon[::-1].copy()
        actual = np.array(
            [_point_in_polygon_sphere(q, polygon) == _LOC_INSIDE for q in points]
        )
        nt.assert_array_equal(actual, expected)
        nodes = np.arange(len(polygon))[::-1]
        indexed = polygon[::-1].copy()
        direct = np.array(
            [_point_in_face(tuple(q), nodes, *indexed.T) for q in points]
        )
        nt.assert_array_equal(direct, expected)

    def test_edge_band_is_angular_at_every_edge_length(self):
        """The on-edge band must not widen as edges get shorter.

        Edge a-b lies on the equator; points a small angle d to either side of
        its midpoint must be inside and outside, not on the edge. Checked
        down to edges of 1e-9 rad (6 mm on Earth), where a band measured in
        raw cross-product magnitude would swallow the whole face.
        """
        for length in (1e-3, 1e-6, 1e-9):
            a = _unit([1.0, -length / 2, 0.0])
            b = _unit([1.0, length / 2, 0.0])
            c = _unit([1.0, 0.0, length])
            polygon = np.array([a, b, c])
            d = max(1e-3 * length, 1e-10)
            results = (
                _point_in_polygon_sphere(_unit([1.0, 0.0, d]), polygon),
                _point_in_polygon_sphere(_unit([1.0, 0.0, -d]), polygon),
                _point_in_polygon_sphere(_unit([1.0, 0.0, 0.0]), polygon),
                # Past the end of the edge, on its great circle, is not on the edge.
                _point_in_polygon_sphere(_unit([1.0, length, 0.0]), polygon),
            )
            expected = (_LOC_INSIDE, _LOC_OUTSIDE, _LOC_ON_EDGE, _LOC_OUTSIDE)
            assert results == expected, f"edge length {length}: {results} != {expected}"

    def test_tiny_edge_does_not_capture_the_sphere(self):
        """An edge shorter than any absolute tolerance must not match every point."""
        lon = np.deg2rad([10.0, 10.0 + 1e-12, 10.0])
        lat = np.deg2rad([10.0, 10.0, 10.1])
        polygon = np.c_[np.cos(lat) * np.cos(lon), np.cos(lat) * np.sin(lon), np.sin(lat)]
        rng = np.random.default_rng(0)
        points = _unit(rng.normal(size=(3000, 3)))
        hits = [_point_in_polygon_sphere(q, polygon) != _LOC_OUTSIDE for q in points]
        assert not any(hits)
        # Random sampling won't find the tiny band around the opposite direction.
        assert _point_in_polygon_sphere(-_unit(polygon[0] + polygon[1]), polygon) == _LOC_OUTSIDE

    @pytest.mark.parametrize("scale", [1.0 - 1e-8, 1.0 + 1e-8])
    def test_query_norm_does_not_flip_small_faces(self, scale):
        """Containment must not assume |q| == 1 exactly.

        The kernels are called with raw vectors from other grid code, not only
        through the normalizing `_point_in_face_query`. The winding term
        `(q x a) . (q x b)` keeps its sign for any |q|; a formulation that
        folds in |q| = 1 does not. 1e-8 is the size of error a float32
        coordinate or a lon/lat round trip can introduce.
        """
        d = np.deg2rad(0.009)
        lon = np.array([0.0, d, d / 2])
        lat = np.array([0.0, 0.0, d])
        polygon = np.c_[np.cos(lat) * np.cos(lon), np.cos(lat) * np.sin(lon), np.sin(lat)]
        rng = np.random.default_rng(1)
        qlon = d * rng.uniform(0.3, 0.7, 500)
        qlat = d * rng.uniform(0.1, 0.4, 500)
        points = np.c_[np.cos(qlat) * np.cos(qlon), np.cos(qlat) * np.sin(qlon), np.sin(qlat)]
        inside = [_point_in_polygon_sphere(q * scale, polygon) == _LOC_INSIDE for q in points]
        assert all(inside)
