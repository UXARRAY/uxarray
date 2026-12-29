import numpy as np
from numba import njit

from uxarray.errors import DimensionError
from uxarray.grid.coordinates import _normalize_xyz_scalar
from uxarray.grid.integrate import _zonal_face_weights, _zonal_face_weights_robust
from uxarray.grid.intersections import gca_const_lat_intersection
from uxarray.grid.point_in_face import _ring_orientation
from uxarray.grid.utils import _get_cartesian_face_edge_nodes_array_subset
from uxarray.utils.computing import _cdp2, diff_of_products
from uxarray.utils.numba_math import _numba_norm3


def _compute_non_conservative_zonal_mean(uxda, latitudes, use_robust_weights=False):
    """Computes the non-conservative zonal mean across one or more latitudes."""
    import dask.array as da

    uxgrid = uxda.uxgrid
    n_nodes_per_face = uxgrid.n_nodes_per_face.values

    face_axis = uxda.get_axis_num("n_face")

    shape = list(uxda.shape)
    shape[face_axis] = len(latitudes)

    if np.issubdtype(uxda.dtype, np.integer) or np.issubdtype(uxda.dtype, np.bool_):
        # Promote integers/bools so we can represent NaNs
        result_dtype = np.float64
    else:
        # Preserve existing float/complex dtype
        result_dtype = uxda.dtype

    if isinstance(uxda.data, da.Array):
        # Pre-fill with NaNs so empty slices stay missing without extra work
        result = da.full(shape, np.nan, dtype=result_dtype)
    else:
        # Create a NumPy array for storing results
        result = np.full(shape, np.nan, dtype=result_dtype)

    # Grid arrays are read once here and passed to the per-latitude subset
    # builder. The whole-grid (n_face, n_max, 2, 3) edge array is never
    # materialized; only the faces intersecting each latitude are built, so peak
    # memory scales with the candidate count (~1% of n_face) instead of n_face.
    face_node_connectivity = uxgrid.face_node_connectivity.values
    n_max_face_edges = uxgrid.n_max_face_nodes
    node_x = uxgrid.node_x.values
    node_y = uxgrid.node_y.values
    node_z = uxgrid.node_z.values

    bounds = uxgrid.bounds.values

    for i, lat in enumerate(latitudes):
        face_indices = uxda.uxgrid.get_faces_at_constant_latitude(lat)

        idx = [slice(None)] * result.ndim
        idx[face_axis] = i

        if face_indices.size == 0:
            # No intersecting faces for this latitude
            continue

        z = np.sin(np.deg2rad(lat))

        fe = _get_cartesian_face_edge_nodes_array_subset(
            face_indices,
            face_node_connectivity,
            n_nodes_per_face,
            n_max_face_edges,
            node_x,
            node_y,
            node_z,
        )

        nn = n_nodes_per_face[face_indices]
        b = bounds[face_indices]

        if use_robust_weights:
            w = _zonal_face_weights_robust(fe, z, b)["weight"].to_numpy()
        else:
            w = _zonal_face_weights(fe, b, nn, z)

        total = w.sum()

        if total == 0.0 or not np.isfinite(total):
            # If weights collapse to zero, keep the pre-filled NaNs
            continue

        data_slice = uxda.isel(n_face=face_indices, ignore_grid=True).data
        w_shape = [1] * data_slice.ndim
        w_shape[face_axis] = w.size
        w_reshaped = w.reshape(w_shape)
        weighted = (data_slice * w_reshaped).sum(axis=face_axis) / total

        result[tuple(idx)] = weighted

    return result


@njit(cache=True)
def _lon_delta(a, b):
    """Signed longitude change from ``a`` to ``b`` in (-pi, pi].

    Computed from the horizontal projections of the two points, so it is
    unaffected by the antimeridian. Their cross and dot products are
    compensated, so the result is accurate to about an ulp even when the
    longitudes nearly coincide.
    """
    c_hi, c_lo = diff_of_products(a[0], b[1], a[1], b[0])
    d_hi, d_lo = _cdp2(a[0], b[0], a[1], b[1])
    return np.arctan2(c_hi + c_lo, d_hi + d_lo)


@njit(cache=True)
def _gca_z_dlon_integral(a, b):
    """Exact value of the line integral of ``z dlon`` along the minor great-circle arc a -> b.

    The integrals of ``(1 - z) dlon`` and ``(1 + z) dlon`` along the arc are the
    signed spherical excesses ``E_N`` of the triangle (north pole, a, b) and
    ``E_S`` of (south pole, b, a), so the result is ``(E_S - E_N) / 2``. Taking
    each half-excess from the Van Oosterom-Strackee formula and using
    ``c^2 + d^2 = |a_xy|^2 |b_xy|^2``, where ``c`` and ``d`` are the horizontal
    cross and dot products, the difference collapses to a single arctangent::

        atan2(c (a_z |b| + b_z |a|), |a_xy|^2 |b_xy|^2 + d (|a||b| + a_z b_z))

    For a minor arc neither argument subtracts nearly equal terms: the
    latitude factor only cancels where the integral itself vanishes, and it
    is summed with compensated products. The result therefore keeps its
    relative accuracy at the equator and near the poles alike. The norms are
    kept explicit, so ``a`` and ``b`` need not be exactly unit length.
    """
    c_hi, c_lo = diff_of_products(a[0], b[1], a[1], b[0])
    d_hi, d_lo = _cdp2(a[0], b[0], a[1], b[1])
    na = _numba_norm3(a)
    nb = _numba_norm3(b)
    s_hi, s_lo = _cdp2(a[2], nb, b[2], na)
    rho2 = (a[0] * a[0] + a[1] * a[1]) * (b[0] * b[0] + b[1] * b[1])
    return np.arctan2(
        (c_hi + c_lo) * (s_hi + s_lo),
        rho2 + (d_hi + d_lo) * (na * nb + a[2] * b[2]),
    )


@njit(cache=True)
def _on_z_axis(p):
    """Whether ``p`` lies exactly on the z-axis, so that its longitude is undefined.

    This is deliberately an exact test, private to this module, and not a
    general "near a pole" predicate. It needs no tolerance because the overlap
    integral does not: a vertex near, but not on, the axis keeps a well-defined
    longitude, and the ordinary edge path integrates the arcs into and out of it
    accurately, converging to the pole result as the vertex approaches the pole
    (see ``test_pole_vertex_moved_off_axis``). Only an exactly vanishing
    horizontal part needs the explicit turn at the pole.

    The test does not depend on the norm of ``p``, so points on the axis but off
    the unit sphere count too. A horizontal part so small that its square
    underflows also counts; its longitude is then meaningless anyway.
    """
    return p[0] * p[0] + p[1] * p[1] == 0.0


@njit(cache=True)
def _arc_through_pole(a, b):
    """Pole (``1.0`` north, ``-1.0`` south) on the interior of the minor arc a -> b, else ``0.0``.

    The minor arc passes through a pole exactly when the horizontal parts of
    its endpoints point in opposite directions: their cross product is zero (a
    compensated product, so this is exact) and their dot product negative.
    It then runs along one meridian to the pole and down the opposite one. The
    pole it crosses is the nearer one, given by the sign of ``a_z + b_z``.
    Neither endpoint may be on the z-axis.
    """
    c_hi, c_lo = diff_of_products(a[0], b[1], a[1], b[0])
    if c_hi + c_lo != 0.0 or a[0] * b[0] + a[1] * b[1] >= 0.0:
        return 0.0
    # a_z + b_z == 0 means a and b are antipodal and the arc is undefined.
    return np.sign(a[2] + b[2])


@njit(cache=True)
def _pole_turn(q, r, sense):
    """Longitude swept at a pole by a boundary arriving along ``q``'s meridian and leaving along ``r``'s.

    In the equal-area map the pole is the segment ``z = +-1``, and the boundary
    runs along it through the face's interior angle at the pole, eastward if
    ``sense > 0`` and westward if ``sense < 0``. The principal longitude
    difference is therefore shifted by a full turn when it points the other
    way. For an arc straight across the pole the difference is ``+-pi`` with an
    arbitrary sign, which this resolves too.
    """
    d = _lon_delta(q, r)
    if d * sense < 0.0:
        d += sense * 2.0 * np.pi
    return d


@njit(cache=True)
def _chord_sq(p, q):
    """Squared Euclidean distance between ``p`` and ``q``."""
    dx = p[0] - q[0]
    dy = p[1] - q[1]
    dz = p[2] - q[2]
    return dx * dx + dy * dy + dz * dz


@njit(cache=True)
def _edge_band_integral(a, b, z_min, z_max):
    """Line integral of ``(clip(z, z_min, z_max) - z_min) dlon`` along the minor arc a -> b.

    The arc is split where it crosses ``z = z_min`` and ``z = z_max``, using the
    accurate great-circle/constant-latitude intersection
    :func:`~uxarray.grid.intersections.gca_const_lat_intersection` (at most two
    crossings each). On every piece the integrand is then either a constant or
    ``z`` itself, which :func:`_lon_delta` and :func:`_gca_z_dlon_integral`
    integrate exactly. The pieces are put in order along the arc by their chord
    distance from ``a``, which grows monotonically along a minor arc, and each is
    classified by its midpoint, so no angle along the arc is ever computed.

    ``a`` and ``b`` are unit vectors, neither on the z-axis, and the arc does not
    pass through a pole (see :func:`_arc_through_pole`).

    Returns the integral and whether any piece of the arc lies strictly inside
    the band.
    """
    a = (a[0], a[1], a[2])
    b = (b[0], b[1], b[2])
    ab2 = _chord_sq(a, b)
    if ab2 == 0.0:
        return 0.0, False

    # Interior crossings and their chord distances from a. A crossing at (or,
    # within the intersection tolerance, just beyond) an endpoint splits
    # nothing, so it is dropped.
    cuts = np.empty((4, 3), dtype=np.float64)
    keys = np.empty(4, dtype=np.float64)
    n_cut = 0
    for c in (z_min, z_max):
        if c <= -1.0 or c >= 1.0:
            # Only touches the arc at a pole, which it does not contain.
            continue
        pts = gca_const_lat_intersection((a, b), c)
        for p in pts:
            if np.isnan(p[0]):
                continue
            key = _chord_sq(p, a)
            if key <= 0.0 or key >= ab2 or _chord_sq(p, b) >= ab2:
                continue
            # Insertion sort; there are at most four crossings.
            j = n_cut
            while j > 0 and keys[j - 1] > key:
                keys[j] = keys[j - 1]
                cuts[j] = cuts[j - 1]
                j -= 1
            keys[j] = key
            cuts[j, 0] = p[0]
            cuts[j, 1] = p[1]
            cuts[j, 2] = p[2]
            n_cut += 1

    total = 0.0
    inside = False
    p0 = a
    for i in range(n_cut + 1):
        if i == n_cut:
            p1 = b
        else:
            p1 = (cuts[i, 0], cuts[i, 1], cuts[i, 2])

        # Each piece lies entirely below, inside, or above the band; classify it
        # by its midpoint, the normalized chord midpoint. The integrand is
        # continuous in z, so a piece grazing a band edge contributes (almost)
        # the same under either classification. Nothing lies above the north
        # pole or below the south pole, so a band ending at a pole is never
        # left that way, even when a piece passing within rounding of the pole
        # has a midpoint that rounds onto it.
        mx = p0[0] + p1[0]
        my = p0[1] + p1[1]
        mz = p0[2] + p1[2]
        z_mid = mz / np.sqrt(mx * mx + my * my + mz * mz)
        if z_mid > z_min or z_min <= -1.0:
            dlon = _lon_delta(p0, p1)
            if z_mid >= z_max and z_max < 1.0:
                total += (z_max - z_min) * dlon
            else:
                total += _gca_z_dlon_integral(p0, p1) - z_min * dlon
                inside = True
        p0 = p1

    return total, inside


@njit(cache=True)
def _compute_band_overlap_area(face_edges_xyz, z_min, z_max):
    """Compute the exact overlap area between a face and a latitude band.

    The Lambert cylindrical equal-area map ``(lon, z)``, with ``z = sin(lat)``,
    preserves area and sends the band to the strip ``z_min <= z <= z_max``. By
    Green's theorem the area of the part of a face inside that strip is

        -(closed line integral of (clip(z, z_min, z_max) - z_min) dlon)

    taken counterclockwise around the face boundary, which is evaluated exactly
    on each great-circle edge (see :func:`_edge_band_integral`). No
    intersection polygon is constructed, so there is no vertex ordering to get
    wrong, and longitude only enters through local differences, so faces
    spanning the antimeridian need no special handling.

    Orientation: the face's orientation is the sign of its spherical area,
    from :func:`~uxarray.grid.point_in_face._ring_orientation` (the same test
    the point-in-face predicate uses), so clockwise faces give the same result
    as counterclockwise ones.

    Poles: everything here is decided from the boundary itself, so it does not
    change when an edge is subdivided or the vertices are reversed.

    * Where the boundary touches a pole, at a vertex on the z-axis or on an
      edge running straight across the pole, it turns there between meridians.
      In the equal-area map that turn is a segment along ``z = +-1`` spanning
      the face's interior angle at the pole, and it contributes the integrand
      at the pole times the turn (see :func:`_pole_turn`). Its direction
      follows from the orientation: counterclockwise faces turn westward at
      the north pole and eastward at the south pole.
    * A face that encloses a pole winds once around it in longitude. A
      counterclockwise boundary winds eastward around the north pole and
      westward around the south pole, so the winding direction and the
      orientation together say which pole is enclosed. For the north pole the
      face is the strip region above its boundary, which adds
      ``2*pi*(z_max - z_min)``. The longitude changes are the ones the
      integral needs anyway, so the winding costs no extra work. With the
      pole as the query point this is the winding that
      :func:`~uxarray.grid.point_in_face._classify_polygon_nodes` computes,
      but the classifier, and the face bounds built on it, report any pole
      within ``_EDGE_TOL_RAD`` of an edge as on the boundary. Here the
      enclosure decision has to agree with the line integral to the last
      bit, or a pole just inside or just outside an edge would put the face
      on the wrong side of the cap, so the winding is taken from the
      integral's own longitude changes.

    Parameters
    ----------
    face_edges_xyz : ndarray
        Cartesian coordinates of the face's edge nodes, shape (n_edges, 2, 3),
        with the edges in boundary order. Nodes need not be exactly unit
        length; they are normalized here.
    z_min, z_max : float
        Z-coordinate bounds of the latitude band (z = sin(latitude)),
        ``z_min <= z_max``.

    Returns
    -------
    float
        Overlap area between the face and the latitude band.
    """
    n_edges = face_edges_xyz.shape[0]
    orientation = _ring_orientation(
        np.arange(n_edges),
        face_edges_xyz[:, 0, 0],
        face_edges_xyz[:, 0, 1],
        face_edges_xyz[:, 0, 2],
    )
    if orientation == 0:
        # A face with no area overlaps nothing.
        return 0.0

    line_integral = 0.0
    total_dlon = 0.0
    boundary_in_band = False

    for e in range(n_edges):
        a = face_edges_xyz[e, 0]
        b = face_edges_xyz[e, 1]
        a = _normalize_xyz_scalar(a[0], a[1], a[2])
        b = _normalize_xyz_scalar(b[0], b[1], b[2])
        a_pole = _on_z_axis(a)
        b_pole = _on_z_axis(b)

        if a_pole or b_pole:
            # Meridian arc to or from a pole: longitude is constant along it, so
            # it adds nothing to the integral, and z varies monotonically.
            z_lo = min(a[2], b[2])
            z_hi = max(a[2], b[2])
            boundary_in_band |= max(z_lo, z_min) < min(z_hi, z_max)
            if a_pole and not b_pole:
                # Turning at the pole from the incoming to the outgoing meridian.
                # The pole may repeat over consecutive vertices, so the incoming
                # meridian is that of the last vertex before the run.
                k = e - 1
                while k > e - n_edges and _on_z_axis(face_edges_xyz[k, 0]):
                    k -= 1
                pole = np.sign(a[2])
                turn = _pole_turn(face_edges_xyz[k, 0], b, -orientation * pole)
                h_pole = min(max(a[2], z_min), z_max) - z_min
                line_integral += h_pole * turn
                total_dlon += turn
            continue

        pole = _arc_through_pole(a, b)
        if pole != 0.0:
            # Along a meridian to the pole, a turn of pi there, and down the
            # opposite meridian: only the turn contributes.
            if pole > 0.0:
                z_lo, z_hi = min(a[2], b[2]), 1.0
            else:
                z_lo, z_hi = -1.0, max(a[2], b[2])
            boundary_in_band |= max(z_lo, z_min) < min(z_hi, z_max)
            turn = _pole_turn(a, b, -orientation * pole)
            h_pole = min(max(pole, z_min), z_max) - z_min
            line_integral += h_pole * turn
            total_dlon += turn
            continue

        total_dlon += _lon_delta(a, b)
        integral, inside = _edge_band_integral(a, b, z_min, z_max)
        line_integral += integral
        boundary_in_band |= inside

    area = -orientation * line_integral
    winding = int(np.round(total_dlon / (2.0 * np.pi)))
    if winding * orientation > 0:
        # Encloses the north pole: the face is the strip region above its
        # boundary rather than below it.
        area += 2.0 * np.pi * (z_max - z_min)

    if not boundary_in_band:
        # The boundary never enters the band, so the band either misses the
        # face or lies entirely inside it (only possible for a face enclosing a
        # pole). Return that exactly instead of the near-cancelling sum, so a
        # face that merely touches the band gets a weight of exactly zero.
        full_band = 2.0 * np.pi * (z_max - z_min)
        if winding != 0 and area > 0.5 * full_band:
            return full_band
        return 0.0
    return max(area, 0.0)


def _compute_face_band_weights(uxgrid, bands):
    """Compute overlap area between every face and every latitude band.

    Shared geometry kernel used by both zonal_mean and zonal_anomaly so the
    expensive intersection calculations are never duplicated.

    Returns a sparse per-band representation so memory scales with the number
    of faces that overlap each band (typically O(n_face) total) rather than
    O(n_face * n_bands), which would OOM on large grids with fine bands.

    Parameters
    ----------
    uxgrid : Grid
    bands : array-like
        Latitude band edges in degrees, shape (n_bands + 1,). Must be
        monotonic non-decreasing.

    Returns
    -------
    per_band : list of (indices, weights) tuples, length n_bands
        For band ``bi``: ``indices`` is an int ndarray of face indices that
        overlap the band, and ``weights`` is the corresponding overlap-area
        ndarray. Fully-contained faces carry their full face area; partially-
        overlapping faces carry the exact intersection area.
    """
    bands = np.asarray(bands, dtype=float)
    if bands.ndim != 1 or bands.size < 2:
        raise DimensionError(
            "bands must be 1D with at least two values; "
            f"got bands with ndim={bands.ndim}, size={bands.size}."
        )
    if np.any(np.diff(bands) < 0):
        raise ValueError(
            f"bands must be monotonic non-decreasing; got diff(bands)={np.diff(bands)}"
        )

    # Read grid arrays once; the per-band partial-face edge subsets are built
    # on demand below rather than materializing the whole-grid edge array.
    face_node_connectivity = uxgrid.face_node_connectivity.values
    n_max_face_edges = uxgrid.n_max_face_nodes
    node_x = uxgrid.node_x.values
    node_y = uxgrid.node_y.values
    node_z = uxgrid.node_z.values
    n_nodes_per_face = uxgrid.n_nodes_per_face.values
    face_bounds_lat = uxgrid.face_bounds_lat.values
    face_areas = uxgrid.face_areas.values

    nb = bands.size - 1
    per_band = []

    for bi in range(nb):
        lat0 = float(np.clip(bands[bi], -90.0, 90.0))
        lat1 = float(np.clip(bands[bi + 1], -90.0, 90.0))
        if lat0 > lat1:
            lat0, lat1 = lat1, lat0

        z0 = np.sin(np.deg2rad(lat0))
        z1 = np.sin(np.deg2rad(lat1))
        zmin, zmax = (z0, z1) if z0 <= z1 else (z1, z0)

        mask = ~((face_bounds_lat[:, 1] < lat0) | (face_bounds_lat[:, 0] > lat1))
        all_overlapping = np.nonzero(mask)[0]

        if all_overlapping.size == 0:
            per_band.append((np.empty(0, dtype=np.int64), np.empty(0, dtype=float)))
            continue

        fully_contained = uxgrid.get_faces_between_latitudes((lat0, lat1))
        is_fully_contained = np.isin(all_overlapping, fully_contained)

        weights = np.empty(all_overlapping.size, dtype=float)

        fc_mask = is_fully_contained
        fc = all_overlapping[fc_mask]
        weights[fc_mask] = face_areas[fc]

        partial = all_overlapping[~fc_mask]
        partial_pos = np.nonzero(~fc_mask)[0]
        if partial.size:
            # Build edges for only the partially-overlapping faces of this band.
            fe_partial = _get_cartesian_face_edge_nodes_array_subset(
                partial,
                face_node_connectivity,
                n_nodes_per_face,
                n_max_face_edges,
                node_x,
                node_y,
                node_z,
            )
            for k, (pos, f) in enumerate(zip(partial_pos, partial)):
                nedge = n_nodes_per_face[f]
                weights[pos] = _compute_band_overlap_area(
                    fe_partial[k, :nedge], zmin, zmax
                )

        per_band.append((all_overlapping.astype(np.int64), weights))

    return per_band


def _compute_conservative_zonal_mean_bands(uxda, bands):
    """Compute conservative zonal mean over latitude bands.

    Parameters
    ----------
    uxda : UxDataArray
    bands : array-like
        Latitude band edges in degrees

    Returns
    -------
    result : array
        Zonal means for each band, with n_face axis replaced by n_bands
    """
    import dask.array as da

    bands = np.asarray(bands, dtype=float)
    per_band = _compute_face_band_weights(uxda.uxgrid, bands)
    nb = len(per_band)
    face_axis = uxda.get_axis_num("n_face")

    if np.issubdtype(uxda.dtype, np.integer) or np.issubdtype(uxda.dtype, np.bool_):
        result_dtype = np.float64
    else:
        result_dtype = uxda.dtype

    shape = list(uxda.shape)
    shape[face_axis] = nb
    if isinstance(uxda.data, da.Array):
        result = da.full(shape, np.nan, dtype=result_dtype)
    else:
        result = np.full(shape, np.nan, dtype=result_dtype)

    for bi, (overlapping, w) in enumerate(per_band):
        if overlapping.size == 0:
            continue

        total = w.sum()
        if total == 0.0 or not np.isfinite(total):
            continue

        data_slice = uxda.isel(n_face=overlapping, ignore_grid=True).data
        w_shape = [1] * data_slice.ndim
        w_shape[face_axis] = w.size
        weighted = (data_slice * w.reshape(w_shape)).sum(axis=face_axis) / total

        idx = [slice(None)] * result.ndim
        idx[face_axis] = bi
        result[tuple(idx)] = weighted

    return result


def _compute_zonal_anomaly(uxda, bands, conservative=False):
    """Compute zonal anomaly: each face value minus the mean of its latitude band.

    Preserves the input dtype (promoting only integer/bool inputs so NaNs can
    fit), the input shape (n_face axis stays in place even if it is not the
    last axis), and dask laziness when ``uxda`` is chunked.

    Parameters
    ----------
    uxda : UxDataArray
    bands : array-like
        Latitude band edges in degrees. Must be monotonic non-decreasing.
    conservative : bool
        If True, uses area-weighted band means and blends across bands for
        faces that straddle a boundary, reusing the same sparse weight kernel
        as zonal_mean so geometry is computed only once.
        If False, assigns each face to a band by centroid latitude.

    Returns
    -------
    array-like
        Same shape and axis order as ``uxda.data``. Returns a dask array when
        ``uxda.data`` is a dask array; otherwise a numpy array.
    """
    import dask.array as da

    bands = np.asarray(bands, dtype=float)
    if bands.ndim != 1 or bands.size < 2:
        raise DimensionError("Band edges must be 1D with at least two values.")
    if np.any(np.diff(bands) < 0):
        raise ValueError(
            "Band edges must be monotonic non-decreasing; got "
            f"diff(bands)={np.diff(bands)}"
        )

    face_axis = uxda.get_axis_num("n_face")
    n_face = uxda.uxgrid.n_face
    nb = bands.size - 1
    is_dask = isinstance(uxda.data, da.Array)

    if np.issubdtype(uxda.dtype, np.integer) or np.issubdtype(uxda.dtype, np.bool_):
        out_dtype = np.float64
    else:
        out_dtype = uxda.dtype

    reduced_shape = list(uxda.shape)
    reduced_shape.pop(face_axis)

    def _reshape_along_face(w_1d):
        s = [1] * uxda.ndim
        s[face_axis] = w_1d.size
        return w_1d.reshape(s)

    if conservative:
        per_band = _compute_face_band_weights(uxda.uxgrid, bands)

        # Compute per-band means along the n_face axis, preserving other dims.
        # band_means is a list of length nb; entries are arrays with shape
        # reduced_shape (or None when no overlap). They are small relative to
        # uxda, so materializing them is cheap.
        band_means = [None] * nb
        face_totals = np.zeros(n_face, dtype=float)

        for bi, (overlapping, w) in enumerate(per_band):
            if overlapping.size == 0:
                continue
            total = w.sum()
            if total == 0.0 or not np.isfinite(total):
                continue
            face_totals[overlapping] += w
            data_slice = uxda.isel(n_face=overlapping, ignore_grid=True).data
            band_mean = (data_slice * _reshape_along_face(w)).sum(
                axis=face_axis
            ) / total
            if isinstance(band_mean, da.Array):
                band_mean = band_mean.compute()
            band_means[bi] = band_mean.astype(out_dtype, copy=False)

        # face_means_num[..., f, ...] = sum_b W[f,b] * band_mean[b]
        # This is the output-shaped per-face mean field. Built eagerly because
        # the scatter pattern is awkward in dask; uxda.data itself is not
        # touched so its laziness is preserved by the final subtract.
        face_means_num = np.zeros(uxda.shape, dtype=out_dtype)
        for bi, (overlapping, w) in enumerate(per_band):
            if overlapping.size == 0 or band_means[bi] is None:
                continue
            bm_expanded = np.expand_dims(band_means[bi], face_axis)
            contrib = bm_expanded * _reshape_along_face(w)
            idx = [slice(None)] * uxda.ndim
            idx[face_axis] = overlapping
            face_means_num[tuple(idx)] += contrib

        valid = face_totals > 0
        face_means = np.full(uxda.shape, np.nan, dtype=out_dtype)
        if valid.any():
            valid_idx = np.nonzero(valid)[0]
            idx = [slice(None)] * uxda.ndim
            idx[face_axis] = valid_idx
            face_means[tuple(idx)] = face_means_num[tuple(idx)] / _reshape_along_face(
                face_totals[valid_idx]
            )

    else:
        # Centroid-based: fast, no intersection geometry needed.
        face_lats = uxda.uxgrid.face_lat.values
        band_indices = np.clip(np.digitize(face_lats, bands) - 1, 0, nb - 1)

        # Compute per-band mean reducing only over the face axis. Build a
        # stack of shape (nb, *reduced_shape); preserve dask laziness.
        per_band_means = []
        for bi in range(nb):
            sel = np.nonzero(band_indices == bi)[0]
            if sel.size == 0:
                if is_dask:
                    per_band_means.append(
                        da.full(tuple(reduced_shape), np.nan, dtype=out_dtype)
                    )
                else:
                    per_band_means.append(
                        np.full(tuple(reduced_shape), np.nan, dtype=out_dtype)
                    )
            else:
                sub = uxda.isel(n_face=sel, ignore_grid=True).data
                per_band_means.append(sub.mean(axis=face_axis))

        if is_dask:
            band_means = da.stack(per_band_means, axis=0)
            face_means_face_first = band_means[band_indices]
        else:
            band_means = np.stack(per_band_means, axis=0)
            face_means_face_first = np.take(band_means, band_indices, axis=0)
        face_means = np.moveaxis(face_means_face_first, 0, face_axis)

    return uxda.data - face_means
