from __future__ import annotations

import math
from typing import TYPE_CHECKING

import numpy as np
from numba import njit, prange

from uxarray.constants import INT_DTYPE, INT_FILL_VALUE, POINT_IN_FACE_CULL_THRESHOLDS
from uxarray.utils.computing import _accucross3, _dot_hilo, _normal_dot
from uxarray.utils.numba_math import _numba_dot3, _numba_norm3, _numba_sub3
from uxarray.utils.parallel import parallel_njit

if TYPE_CHECKING:
    from numpy.typing import ArrayLike

    from uxarray.grid.grid import Grid

# Location codes returned by _classify_polygon_nodes.
_LOC_OUTSIDE = 0
_LOC_INSIDE = 1
_LOC_ON_VERTEX = 2
_LOC_ON_EDGE = 3

# Half-width, in radians, of the band around a vertex or edge within which a
# query counts as "on the boundary". It is an angle rather than a chord or a
# raw cross-product magnitude, so it means the same distance on every edge
# (see _on_edge). 1e-12 rad (6 um on Earth) is far below any mesh spacing yet
# orders of magnitude above the ~1e-16 rounding of a float64 unit vector, so
# a query built from a node's lon/lat still lands on that node. Float32
# coordinates round at ~6e-8, so meshes stored that way get a matching band.
_EDGE_TOL_RAD = 1e-12
_FLOAT32_EDGE_TOL_RAD = 4.0 * np.finfo(np.float32).eps


@njit(cache=True, inline="always")
def _on_edge(angular_tol, orient, n, nl, u, ul, v, vl):
    """True if ``q`` is within ``angular_tol`` radians of the minor arc a -> b.

    All vector inputs are compensated ``(hi, lo)`` cross products:
    ``n = a x b``, ``u = q x a``, ``v = q x b``; ``orient = n . q``. Every
    quantity compared here is |n| times the sine of an angle, so scaling the
    tolerance by |n| gives the same angular band on every edge instead of a
    band that widens as edges get shorter.
    """
    norm = _numba_norm3(n)
    if not norm > 0.0:
        return False  # a and b coincide or are antipodal: no minor arc
    tol = angular_tol * norm
    if abs(orient) > tol:
        return False  # off the great circle through a and b
    # -(q x a) . (a x b) = q.b - (a.b)(q.a): negative means q is before a.
    if -_dot_hilo(u, ul, n, nl) < -tol:
        return False
    # (q x b) . (a x b) = q.a - (a.b)(q.b): negative means q is past b.
    return _dot_hilo(v, vl, n, nl) >= -tol


@njit(cache=True)
def _point_in_polygon_sphere(q, polygon):
    """Classify ``q`` against a standalone ring given as an ``(n, 3)`` array.

    Convenience wrapper over :func:`_classify_polygon_nodes` for callers that
    hold a polygon as its own array of vertices rather than as indices into a
    grid's node arrays, such as the test suite and the benchmarks. Grid code
    calls :func:`_classify_polygon_nodes` directly with indices into the
    grid's node arrays.

    Parameters
    ----------
    q : array_like, shape (3,)
        Query point as a unit vector.
    polygon : np.ndarray, shape (n, 3)
        Ordered unit-vector vertices of a simple ring whose consecutive
        vertices are joined by minor great-circle arcs.

    Returns
    -------
    int
        ``_LOC_OUTSIDE``, ``_LOC_INSIDE``, ``_LOC_ON_VERTEX`` or ``_LOC_ON_EDGE``.
    """
    nodes_idx = np.arange(polygon.shape[0])
    return _classify_polygon_nodes(
        q, nodes_idx, polygon[:, 0], polygon[:, 1], polygon[:, 2]
    )


@njit(cache=True)
def _classify_polygon_nodes(q, nodes_idx, node_x, node_y, node_z):
    """Classify a point using signed spherical winding and compensated predicates.

    The signed solid angle determines the ring orientation, preventing the
    antipodal image from being mistaken for the polygon interior. Faces are
    simple rings representing the smaller spherical region (less than 2*pi).
    Boundary checks precede winding and include both vertices and minor arcs.

    Parameters
    ----------
    q : array_like, shape (3,)
        Query point (unit vector); an array or a tuple.
    nodes_idx : np.ndarray
        Ordered node indices into ``node_x``, ``node_y``, ``node_z``.
    node_x, node_y, node_z : np.ndarray
        Unit-sphere node coordinates.

    Returns
    -------
    int
        Location code: _LOC_OUTSIDE (0), _LOC_INSIDE (1),
        _LOC_ON_VERTEX (2), _LOC_ON_EDGE (3).
    """
    n_nodes = len(nodes_idx)
    if n_nodes < 3:
        return _LOC_OUTSIDE

    # Lon/lat and XYZ can describe the same boundary but round differently
    # when stored in float32. Keep the narrow band for float64 meshes.
    # itemsize is fixed by the array dtype, which numba specializes on, so
    # this branch is resolved at compile time.
    angular_tol = _FLOAT32_EDGE_TOL_RAD if node_x.itemsize == 4 else _EDGE_TOL_RAD
    for i in range(n_nodes):
        idx = nodes_idx[i]
        d = _numba_sub3((node_x[idx], node_y[idx], node_z[idx]), q)
        if _numba_dot3(d, d) < angular_tol * angular_tol:
            return _LOC_ON_VERTEX

    # u = q x a carries over as v = q x b of the previous edge, so each edge
    # costs two compensated cross products.
    i0 = nodes_idx[0]
    u, ul = _accucross3(q, (node_x[i0], node_y[i0], node_z[i0]))
    winding = 0.0
    for i in range(n_nodes):
        ia = nodes_idx[i]
        ib = nodes_idx[(i + 1) % n_nodes]
        a = (node_x[ia], node_y[ia], node_z[ia])
        b = (node_x[ib], node_y[ib], node_z[ib])
        n, nl = _accucross3(a, b)
        numerator = _normal_dot(n, nl, q)
        v, vl = _accucross3(q, b)
        if _on_edge(angular_tol, numerator, n, nl, u, ul, v, vl) and (
            _numba_dot3(q, a) >= 0.0 or _numba_dot3(q, b) >= 0.0
        ):
            # At least one endpoint of a minor arc is within 90 degrees.
            # Sine tests alone cannot separate a sub-tolerance edge from its antipode.
            return _LOC_ON_EDGE
        # (q x a) . (q x b) keeps its sign when |q| is not exactly 1.
        denominator = _dot_hilo(u, ul, v, vl)
        winding += math.atan2(numerator, denominator)
        u, ul = v, vl

    # The ring orientation, independent of q, tells a winding around the
    # interior from one around the antipodal image.
    orientation = _ring_orientation(nodes_idx, node_x, node_y, node_z)
    return _LOC_INSIDE if winding * orientation > math.pi else _LOC_OUTSIDE


@njit(cache=True)
def _ring_orientation(nodes_idx, node_x, node_y, node_z):
    """Orientation of a ring of nodes: ``1`` counterclockwise, ``-1`` clockwise, ``0`` degenerate.

    Counterclockwise means as seen from outside the sphere. The orientation is
    the sign of the ring's spherical area, summed over a fan of triangles from
    its first node with the Van Oosterom-Strackee formula
    ``tan(E / 2) = a . (b x c) / (1 + a . b + b . c + c . a)`` and a
    compensated triple product. Only the sign is used, so the factor of 2 in
    each triangle's solid angle is dropped. This is correct for concave faces
    and for faces with a node on a pole or an edge across one; repeated nodes
    give degenerate triangles that add nothing.

    Parameters
    ----------
    nodes_idx : np.ndarray
        Ordered node indices into ``node_x``, ``node_y``, ``node_z``.
    node_x, node_y, node_z : np.ndarray
        Unit-sphere node coordinates.
    """
    half_area = 0.0
    ia = nodes_idx[0]
    a = (node_x[ia], node_y[ia], node_z[ia])
    for i in range(1, len(nodes_idx) - 1):
        ib = nodes_idx[i]
        ic = nodes_idx[i + 1]
        b = (node_x[ib], node_y[ib], node_z[ib])
        c = (node_x[ic], node_y[ic], node_z[ic])
        n, nl = _accucross3(b, c)
        numerator = _normal_dot(n, nl, a)
        denominator = 1.0 + _numba_dot3(a, b) + _numba_dot3(b, c) + _numba_dot3(c, a)
        half_area += math.atan2(numerator, denominator)
    if half_area > 0.0:
        return 1
    if half_area < 0.0:
        return -1
    return 0


def _point_in_face_from_grid(point: np.ndarray, grid: Grid, fidx: int):
    """Returns whether this point lies within the indicated face of this grid.
    Helper function providing convenient entry point into `_point_in_face`;
    see `_point_in_face` for full docstring.
    """
    n_nodes_in_face = grid.n_nodes_per_face[fidx].item()
    nodes_idx = grid.face_node_connectivity[fidx][:n_nodes_in_face].values
    nodes_x = grid.node_x.values
    nodes_y = grid.node_y.values
    nodes_z = grid.node_z.values
    return _point_in_face(point, nodes_idx, nodes_x, nodes_y, nodes_z)


@njit(cache=True)
def _point_in_face(
    point: np.ndarray | tuple[float, float, float],
    nodes_idx: np.ndarray,
    node_x: np.ndarray,
    node_y: np.ndarray,
    node_z: np.ndarray,
) -> bool:
    """Returns whether this point lies within the face formed by these nodes.

    Uses the signed spherical winding method: the signed central angles
    between successive vertices of the face, as seen from `point`, are summed
    and compared against the orientation of the face itself, so the antipodal
    image of a face is not mistaken for its interior. Points on a node or an
    edge (within a small angular band) also count as inside. See
    `_classify_polygon_nodes` for the location codes behind this boolean.

    Parameters
    ----------
    point : iterable of length 3
        3D unit-vector of the query point on the unit sphere.
    nodes_idx : np.ndarray, shape (n_nodes_in_this_face,)
        Node indices (within node_x, node_y, node_z) for precisely all nodes in this face.
        Likely from `face_node_connectivity[fidx][:n_nodes_per_face[fidx]]`.
    node_x, node_y, node_z : np.ndarray, shape (n_nodes_total,)
        Cartesian coordinates of all nodes.
        (This method only uses the values at indices indicated by nodes_idx.)

    Returns
    -------
    inside : bool
        True if the point is inside the face or lies on a node/edge; False otherwise.
    """
    return (
        _classify_polygon_nodes(point, nodes_idx, node_x, node_y, node_z)
        != _LOC_OUTSIDE
    )


@njit(cache=True)
def _set_faces_containing_point(
    result: np.ndarray,
    i: int,
    point: np.ndarray | tuple[float, float, float],
    candidate_indices: np.ndarray,
    face_node_connectivity: np.ndarray,
    n_nodes_per_face: np.ndarray,
    node_x: np.ndarray,
    node_y: np.ndarray,
    node_z: np.ndarray,
) -> int:
    """
    Test each candidate face to see if it contains the query point,
    setting result[i, j] = candidate_indices[k] for all k where the
    point is inside the face. j starts at 0 and increments by 1 for
    each hit. Returns the total number of hits.

    The row has ``result.shape[1]`` columns, but a point on a node lies in
    every face sharing that node, which can be more faces than the row holds
    (a triangle mesh has width 3 and typically 6 faces per node). Hits beyond
    the row are not written, but they are still counted, and the returned
    count is what lets `_point_in_face_query` detect those points and re-run
    them with a wider row, so no hit is lost.

    Parameters
    ----------
    result : np.ndarray, shape (n_points, width)
        Preallocated array to store face indices for each point.
    point : iterable of length 3
        Cartesian unit-vector of the query point.
    candidate_indices : np.ndarray, shape (k,)
        Array of face indices to test (e.g., from a k-d tree cull).
    face_node_connectivity : np.ndarray, shape (n_faces, max_nodes)
        Node connectivity (node indices) for each face.
    n_nodes_per_face : np.ndarray, shape (n_faces,)
        Number of valid nodes per face.
    node_x, node_y, node_z : np.ndarray, shape (n_nodes,)
        Cartesian coordinates of each grid node.

    Returns
    -------
    n_hits : int
        Number of candidate faces that contain the point.
    """
    width = result.shape[1]
    count = 0
    for k in range(candidate_indices.shape[0]):
        fidx = candidate_indices[k]
        nodes_idx = face_node_connectivity[fidx][: n_nodes_per_face[fidx]]
        if _point_in_face(point, nodes_idx, node_x, node_y, node_z):
            # Numba does not bounds-check, so never write past the row.
            if count < width:
                result[i, count] = fidx
            count += 1
    return count


@parallel_njit
def _batch_point_in_face(
    points: np.ndarray,
    flat_candidate_indices: np.ndarray,
    offsets: np.ndarray,
    face_node_connectivity: np.ndarray,
    n_nodes_per_face: np.ndarray,
    node_x: np.ndarray,
    node_y: np.ndarray,
    node_z: np.ndarray,
    width: int,
) -> tuple[np.ndarray, np.ndarray]:
    """
    Parallel entry-point: for each point, test all candidate faces in batch.

    Parameters
    ----------
    points : np.ndarray, shape (n_points, 3)
        Cartesian coordinates of query points.
    flat_candidate_indices : np.ndarray, shape (total_candidates,)
        Flattened array of all candidate face indices across points.
    offsets : np.ndarray, shape (n_points + 1,)
        Offsets into `flat_candidate_indices` marking each point’s slice.
    face_node_connectivity, n_nodes_per_face, node_x, node_y, node_z
        As in `_get_faces_containing_point`.
    width : int
        Number of result columns per point.

    Returns
    -------
    results : np.ndarray, shape (n_points, width)
        Each row lists face indices containing the corresponding point;
        unused entries are filled with `INT_FILL_VALUE`.
    counts : np.ndarray, shape (n_points,)
        Number of face hits per point. A count above ``width`` means the
        row was truncated.
    """
    n_points = offsets.shape[0] - 1
    results = np.full((n_points, width), INT_FILL_VALUE, dtype=INT_DTYPE)
    counts = np.zeros(n_points, dtype=INT_DTYPE)

    for i in prange(n_points):
        start = offsets[i]
        end = offsets[i + 1]
        p = (points[i][0], points[i][1], points[i][2])
        cands = flat_candidate_indices[start:end]

        n_hits = _set_faces_containing_point(
            results,
            i,
            p,
            cands,
            face_node_connectivity,
            n_nodes_per_face,
            node_x,
            node_y,
            node_z,
        )
        counts[i] = n_hits

    return results, counts


@njit(inline="always", cache=True)
def _point_within_face_radius(point, face_center, face_radius):
    """True if point is within face_radius of face_center.

    point, face_center: iterables of length 3
        the (x,y,z) coordinates of the point and face center
    face_radius: float
        the maximum distance from face center to any point on the face
    """
    diff = _numba_sub3(point, face_center)
    dist2 = _numba_dot3(diff, diff)
    return dist2 <= face_radius * face_radius


@parallel_njit
def _cull_candidates_by_radius(
    pts, flat_cands, offsets, face_x, face_y, face_z, face_radii
):
    """
    Keep only candidates where dist(point, face_center) <= face_radius.

    Returns new flat candidates and new offsets.

    Parameters
    ----------
    pts : np.ndarray, shape (n_pts, 3)
        Cartesian coordinates of query points.
    flat_cands : np.ndarray, shape (total_candidates,)
        Flattened array of all candidate face indices across points.
    offsets : np.ndarray, shape (n_pts + 1,)
        Offsets into `flat_cands` marking each point’s slice.
    face_x, face_y, face_z : np.ndarray, shape (n_faces,)
        Cartesian coordinates of face centers.
    face_radii : np.ndarray, shape (n_faces,)
        Maximum distance from face center to any point on the face.
    """
    n_pts = pts.shape[0]

    # figure out which faces to keep:
    keep = np.zeros(flat_cands.shape[0], dtype=np.bool_)
    for i in prange(n_pts):
        point = pts[i]
        for k in range(offsets[i], offsets[i + 1]):
            f = flat_cands[k]
            face_center = (face_x[f], face_y[f], face_z[f])
            face_radius = face_radii[f]
            keep[k] = _point_within_face_radius(point, face_center, face_radius)

    # count survivors per point
    new_lens = np.empty(n_pts, dtype=np.int64)
    for i in prange(n_pts):
        new_lens[i] = np.count_nonzero(keep[offsets[i] : offsets[i + 1]])

    # build new offsets
    new_offsets = np.empty(n_pts + 1, dtype=np.int64)
    new_offsets[0] = 0
    for i in range(n_pts):  # cheap serial cumsum
        new_offsets[i + 1] = new_offsets[i] + new_lens[i]

    # build new flat candidates
    new_flat = np.empty(new_offsets[n_pts], dtype=np.int64)
    for i in prange(n_pts):
        w = new_offsets[i]
        for k in range(offsets[i], offsets[i + 1]):
            if keep[k]:
                new_flat[w] = flat_cands[k]
                w += 1

    return new_flat, new_offsets


def _point_in_face_query(
    source_grid: Grid, points: ArrayLike
) -> tuple[np.ndarray, np.ndarray]:
    """
    Find grid faces that contain given Cartesian point(s).

    Query points are projected onto the unit sphere before testing, so they
    need not be unit vectors. Only the direction of each point matters.

    Follows these steps:
    (1) Cull candidate faces using a SciPy k-d tree (in Cartesian space),
        checking whether the point is within `max_face_radius` of each face's center
    (2) Maybe cull candidate faces further by checking whether the point is within
        each face's radius of the face center. This cull has a nontrivial cost,
        so it is gated to only run if there are many candidates.
    (3) call the Numba‐accelerated winding‐number tester in parallel.

    Parameters
    ----------
    source_grid : Grid
        UXarray Grid object, which must provide:
        - ._get_scipy_kd_tree(): a SciPy cKDTree over node‐centroids,
        - .max_face_radius: float search radius,
        - .face_node_connectivity, .n_nodes_per_face, .node_x, .node_y, .node_z
          arrays for reconstructing face edges.
    points : array_like, shape (3,) or (n_points, 3)
        Cartesian coordinates of query point(s). Any finite, nonzero vector
        is accepted; each is normalized to the unit sphere.

    Returns
    -------
    face_indices : np.ndarray, shape (n_points, max_candidates)
        2D array of face indices containing each point; unused entries are
        padded with `INT_FILL_VALUE`.
    counts : np.ndarray, shape (n_points,)
        Number of valid face‐hits per point.
    """
    SAFETY = 1.05

    pts = np.asarray(points, dtype=np.float64)
    if pts.ndim == 1:
        pts = pts[np.newaxis, :]

    if not pts.size:
        return np.empty((0, 1), dtype=INT_DTYPE), np.empty(0, dtype=INT_DTYPE)
    # Project queries onto the unit sphere, where the grid nodes already live.
    # Divide by the largest component first so squaring very large or tiny
    # inputs cannot overflow or underflow. A zero vector has no direction.
    scales = np.abs(pts).max(axis=1, keepdims=True)
    if not np.all(np.isfinite(scales)) or np.any(scales == 0):
        raise ValueError("Spherical point queries require finite, nonzero coordinates.")
    pts = pts / scales
    pts /= np.linalg.norm(pts, axis=1, keepdims=True)

    # Cull with k-d tree: a face can only contain a point if
    # the point is within max_face_radius of the face's center.
    kdt = source_grid._get_scipy_kd_tree()
    radius = source_grid.max_face_radius * SAFETY
    cand_lists = kdt.query_ball_point(x=pts, r=radius, workers=-1)

    # Prepare flattened candidates and offsets
    flat_cands = np.concatenate([np.array(lst, dtype=np.int64) for lst in cand_lists])
    lens = np.array([len(lst) for lst in cand_lists], dtype=np.int64)
    offs = np.empty(len(lens) + 1, dtype=np.int64)
    offs[0] = 0
    np.cumsum(lens, out=offs[1:])

    # Cull by face radius: a face can only contain a point if
    # the point is within the face's radius of the face's center.

    # The cull has a nontrivial cost, so for efficiency, gate it to only run if there
    # are "many" candidates, i.e. large (A) n_cands / n_points, and large (B) n_cands / n_face.
    # Large (A) ratio happens in variable-resolution grids (many faces' radii < max_face_radius).
    # Small (B) indicates not enough candidates to make up for compute_face_radii() cost, which
    # scales with n_face. (Could remove gate (B) if compute_face_radii() result was cached.)
    n_cands_per_point = len(flat_cands) / len(pts)
    n_cands_per_face = len(flat_cands) / source_grid.n_face
    if (n_cands_per_point > POINT_IN_FACE_CULL_THRESHOLDS["CANDS_PER_POINT"]) and (
        n_cands_per_face > POINT_IN_FACE_CULL_THRESHOLDS["CANDS_PER_FACE"]
    ):
        radii = source_grid.compute_face_radii().values * SAFETY
        flat_cands, offs = _cull_candidates_by_radius(
            pts,
            flat_cands,
            offs,
            source_grid.face_x.values,
            source_grid.face_y.values,
            source_grid.face_z.values,
            radii,
        )

    # Perform the batch winding‐number test
    grid_arrays = (
        source_grid.face_node_connectivity.values,
        source_grid.n_nodes_per_face.values,
        source_grid.node_x.values,
        source_grid.node_y.values,
        source_grid.node_z.values,
    )
    width = source_grid.n_max_face_nodes
    face_indices, counts = _batch_point_in_face(
        pts, flat_cands, offs, *grid_arrays, width
    )

    # A point on a node can be in more faces than the row holds (count >
    # width, see _set_faces_containing_point); re-run only those points with
    # enough columns and widen the result to fit them.
    over = np.flatnonzero(counts > width)
    if over.size:
        wide = int(counts[over].max())
        sub_cands = np.concatenate([flat_cands[offs[i] : offs[i + 1]] for i in over])
        sub_offs = np.zeros(over.size + 1, dtype=np.int64)
        np.cumsum(offs[over + 1] - offs[over], out=sub_offs[1:])
        sub_indices, _ = _batch_point_in_face(
            pts[over], sub_cands, sub_offs, *grid_arrays, wide
        )
        padded = np.full((counts.size, wide), INT_FILL_VALUE, dtype=INT_DTYPE)
        padded[:, :width] = face_indices
        padded[over] = sub_indices
        face_indices = padded

    return face_indices, counts
