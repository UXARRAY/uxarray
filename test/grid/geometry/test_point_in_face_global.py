"""Global containment regressions independent of the predicate implementation."""

import numpy as np
import numpy.testing as nt
import pytest

from uxarray.grid.point_in_face import (
    _LOC_INSIDE,
    _LOC_ON_EDGE,
    _LOC_OUTSIDE,
    _point_in_face,
    _point_in_polygon_sphere,
)


@pytest.mark.parametrize("reverse", [False, True])
@pytest.mark.parametrize("size", [0.1, 2.0, 10.0])
def test_triangle_matches_convex_halfspaces_globally(reverse, size):
    """Large faces and their antipodal images must not produce false hits."""
    polygon = np.array([[1.0, -size, -size], [1.0, size, -size], [1.0, 0.0, size]])
    polygon /= np.linalg.norm(polygon, axis=1)[:, None]
    normals = np.cross(polygon, np.roll(polygon, -1, axis=0))
    normals *= np.sign(normals @ polygon.mean(axis=0))[:, None]
    rng = np.random.default_rng(42)
    points = rng.normal(size=(10000, 3))
    points /= np.linalg.norm(points, axis=1)[:, None]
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


def test_rotated_quads_match_convex_halfspaces():
    """Rotation must not change containment, including around poles and seams."""
    rng = np.random.default_rng(123)
    for _ in range(10):
        polygon = np.array(
            [[1.0, -0.2, -0.2], [1.0, 0.2, -0.2],
             [1.0, 0.2, 0.2], [1.0, -0.2, 0.2]]
        )
        polygon /= np.linalg.norm(polygon, axis=1)[:, None]
        rotation, _ = np.linalg.qr(rng.normal(size=(3, 3)))
        polygon = polygon @ rotation
        normals = np.cross(polygon, np.roll(polygon, -1, axis=0))
        normals *= np.sign(normals @ polygon.mean(axis=0))[:, None]
        points = rng.normal(size=(1000, 3))
        points /= np.linalg.norm(points, axis=1)[:, None]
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
def test_concave_ring_matches_gnomonic_planar_crossings(reverse):
    """Great-circle edges project to straight edges in a gnomonic chart."""
    vertices = np.array(
        [[-0.3, -0.3], [0.3, -0.3], [0.3, 0.3], [0.0, 0.0], [-0.3, 0.3]]
    )
    polygon = np.column_stack((np.ones(len(vertices)), vertices))
    polygon /= np.linalg.norm(polygon, axis=1)[:, None]
    rng = np.random.default_rng(19)
    projected = rng.uniform(-0.5, 0.5, size=(2000, 2))
    expected = np.zeros(len(projected), dtype=bool)
    x, y = projected.T
    for a, b in zip(vertices, np.roll(vertices, -1, axis=0)):
        if a[1] != b[1]:
            crosses = (a[1] > y) != (b[1] > y)
            edge_x = a[0] + (y - a[1]) * (b[0] - a[0]) / (b[1] - a[1])
            expected ^= crosses & (x < edge_x)
    points = np.column_stack((np.ones(len(projected)), projected))
    points /= np.linalg.norm(points, axis=1)[:, None]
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


def test_node_index_entry_point_accepts_tuple():
    """The batch API's tuple query retains the same containment semantics."""
    polygon = np.array([[1.0, -0.1, -0.1], [1.0, 0.1, -0.1], [1.0, 0.0, 0.1]])
    polygon /= np.linalg.norm(polygon, axis=1)[:, None]
    nodes = np.arange(3)
    assert _point_in_face((1.0, 0.0, 0.0), nodes, *polygon.T)
    assert not _point_in_face((-1.0, 0.0, 0.0), nodes, *polygon.T)


def _unit(v):
    v = np.asarray(v, dtype=np.float64)
    return v / np.linalg.norm(v, axis=-1, keepdims=True)


@pytest.mark.parametrize("length", [1e-3, 1e-6, 1e-9])
def test_edge_band_is_angular_at_every_edge_length(length):
    """The on-edge band must not widen as edges get shorter.

    Edge a-b lies on the equator; points a small angle d to either side of
    its midpoint must be inside and outside, not on the edge.
    """
    a = _unit([1.0, -length / 2, 0.0])
    b = _unit([1.0, length / 2, 0.0])
    c = _unit([1.0, 0.0, length])
    polygon = np.array([a, b, c])
    d = max(1e-3 * length, 1e-10)
    assert _point_in_polygon_sphere(_unit([1.0, 0.0, d]), polygon) == _LOC_INSIDE
    assert _point_in_polygon_sphere(_unit([1.0, 0.0, -d]), polygon) == _LOC_OUTSIDE
    assert _point_in_polygon_sphere(_unit([1.0, 0.0, 0.0]), polygon) == _LOC_ON_EDGE
    # Past the end of the edge, on its great circle, is not on the edge.
    assert _point_in_polygon_sphere(_unit([1.0, length, 0.0]), polygon) == _LOC_OUTSIDE


def test_tiny_edge_does_not_capture_the_sphere():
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
def test_query_norm_does_not_flip_small_faces(scale):
    """A query a few ulp off the unit sphere stays inside a 1 km face."""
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
