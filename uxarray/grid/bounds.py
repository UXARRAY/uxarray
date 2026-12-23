import math

import numpy as np
import pandas as pd
import xarray as xr
from numba import njit, prange

from uxarray.constants import ERROR_TOLERANCE, INT_FILL_VALUE
from uxarray.grid.arcs import (
    _PREDICATE_ZERO_TOL,
    extreme_gca_latitude,
    point_within_gca,
)
from uxarray.grid.geometry import pole_point_inside_polygon
from uxarray.grid.point_in_face import (
    _LOC_INSIDE,
    _LOC_OUTSIDE,
    _classify_polygon_nodes,
)
from uxarray.utils.computing import _accucross3
from uxarray.utils.numba_math import (
    _numba_abs3,
    _numba_sub3,
)
from uxarray.utils.parallel import parallel_njit

_NORTH_POLE = (0.0, 0.0, 1.0)
_SOUTH_POLE = (0.0, 0.0, -1.0)

# A unit vector whose horizontal part hypot(x, y) is at most this is treated
# as a pole; _POLE_LAT_DEG is the same criterion for nodes given as latitude
# in degrees. Shares arcs.py's threshold for a compensated cross product of
# unit vectors that counts as zero.
_POLE_TOL = _PREDICATE_ZERO_TOL
_POLE_LAT_DEG = 90.0 - math.degrees(_POLE_TOL)

# A ring's longitude span is accumulated from per-vertex differences, each
# carrying a few ulp of rounding, so a span of exactly half a turn can come
# out just under pi. Allowing this much slack (far below any edge length)
# makes the half-turn screen in _gca_face_bounds err toward running the
# pole test, which only costs time.
_LON_SPAN_TOL = 1e-12


def _populate_face_bounds(
    grid,
    is_latlonface: bool = False,
    is_face_GCA_list=None,
    return_array=False,
    process_intervals=False,
):
    """Populates the spherical bounds for each face in a grid.


    Parameters
    ----------
    is_latlonface : bool, optional
        A global flag that indicates if faces are latlon faces. If True, all faces
        are treated as latlon faces, meaning that all edges are either longitude or
        constant latitude lines. If False, all edges are considered as Great Circle Arcs (GCA).
        Default is False.

    is_face_GCA_list : list or np.ndarray, optional
        A list or an array of boolean values for each face, indicating whether each edge
        in that face is a GCA. The shape of the list or array should be (n_faces, n_edges),
        with each sub-list or sub-array like [True, False, True, False] indicating the
        nature of each edge (GCA or constant latitude line) in a face. This parameter allows
        for mixed face types within the grid by specifying the edge type at the face level.
        If None, all edges are considered as GCA. This parameter, if provided, will overwrite
        the `is_latlonface` attribute for specific faces. Default is None.
    return_array: bool, optional
        Whether to return the bounds array, instead of populating the grid. Default is False
    process_intervals: bool, optional
        Whether to process the latitude intervals. Default is False

    Returns
    -------
    xr.DataArray
        A DataArray containing the latitude and longitude bounds for each face in the grid,
        expressed in radians. The array has dimensions ["n_face", "Two", "Two"], where "Two"
        is a literal dimension name indicating two bounds (min and max) for each of latitude
        and longitude. The DataArray includes attributes detailing its purpose and the mapping
        of latitude intervals to face indices.

        Attributes include:
        - `cf_role`: Describes the role of the DataArray, here indicating face latitude bounds.
        - `_FillValue`: The fill value used in the array, indicating uninitialized or missing data.
        - `long_name`: A descriptive name for the DataArray.
        - `start_index`: The starting index for face indices in the grid.
        - `latitude_intervalsIndex`: An IntervalIndex indicating the latitude intervals, only if
        - `latitude_intervals_name_map`: A DataFrame mapping the latitude intervals to face indices.

    Example
    -------
    Consider a scenario where you have four faces on a grid, each defined by vertices in longitude and latitude degrees:

        face_1 = [[10.0, 60.0], [10.0, 10.0], [50.0, 10.0], [50.0, 60.0]]
        face_2 = [[350, 60.0], [350, 10.0], [50.0, 10.0], [50.0, 60.0]]
        face_3 = [[210.0, 80.0], [350.0, 60.0], [10.0, 60.0], [30.0, 80.0]]
        face_4 = [[200.0, 80.0], [350.0, 60.0], [10.0, 60.0], [40.0, 80.0]]

    After defining these faces, you can create a grid and populate its bounds by treating all faces as latlon faces:

        grid = ux.Grid.from_face_vertices([face_1, face_2, face_3, face_4], latlon=True)
        bounds_dataarray = grid._populate_bounds(is_latlonface=True)

    This will calculate and store the bounds for each face within the grid, adjusting for any special conditions such as crossing the antimeridian, and return them as a DataArray.
    """
    grid.normalize_cartesian_coordinates()

    if not is_latlonface and is_face_GCA_list is None:
        bounds_array = _construct_face_bounds_array_gca(
            grid.face_node_connectivity.values,
            grid.n_nodes_per_face.values,
            grid.node_x.values,
            grid.node_y.values,
            grid.node_z.values,
        )
    else:
        bounds_array = _construct_face_bounds_array(
            grid.face_node_connectivity.values,
            grid.n_nodes_per_face.values,
            grid.node_x.values,
            grid.node_y.values,
            grid.node_z.values,
            grid.node_lon.values,
            grid.node_lat.values,
            is_latlonface,
            is_face_GCA_list,
        )

    bounds_da = xr.DataArray(
        bounds_array,
        dims=["n_face", "lat_lon", "min_max"],
        attrs={
            "cf_role": "face_latlon_bounds",
            "_FillValue": INT_FILL_VALUE,
            "long_name": "Latitude and longitude bounds for each face in radians.",
        },
    )

    if process_intervals:
        intervals_tuple_list = []
        intervals_name_list = []
        for face_idx in range(grid.n_face):
            assert bounds_array[face_idx][0][0] != bounds_array[face_idx][0][1]
            assert bounds_array[face_idx][1][0] != bounds_array[face_idx][1][1]
            lat_array = bounds_array[face_idx][0]
            intervals_tuple_list.append((lat_array[0], lat_array[1]))
            intervals_name_list.append(face_idx)

        intervalsIndex = pd.IntervalIndex.from_tuples(
            intervals_tuple_list, closed="both"
        )
        df_intervals_map = pd.DataFrame(
            index=intervalsIndex, data=intervals_name_list, columns=["face_id"]
        )
        bounds_da.assign_attrs(
            {
                "latitude_intervalsIndex": intervalsIndex,
                "latitude_intervals_name_map": df_intervals_map,
            }
        )

    if return_array:
        return bounds_da
    else:
        grid._ds["bounds"] = bounds_da


@parallel_njit
def _construct_face_bounds_array_gca(
    face_node_connectivity, n_nodes_per_face, node_x, node_y, node_z
):
    """Bounds of faces whose edges are all great-circle arcs.

    Result has shape (n_face, 2, 2) in radians, indexed as
    ``[face, lat/lon, min/max]`` like :func:`_construct_face_bounds_array`.
    Faces with no nodes get NaN bounds.
    """
    n_face = face_node_connectivity.shape[0]
    bounds = np.empty((n_face, 2, 2), dtype=np.float64)
    for face in prange(n_face):
        k = n_nodes_per_face[face]
        if k == 0:
            bounds[face, :, :] = np.nan
            continue
        lat_min, lat_max, lon_min, lon_max = _gca_face_bounds(
            face_node_connectivity[face, :k], node_x, node_y, node_z
        )
        bounds[face, 0, 0], bounds[face, 0, 1] = lat_min, lat_max
        bounds[face, 1, 0], bounds[face, 1, 1] = lon_min, lon_max
    return bounds


@njit(cache=True)
def _gca_face_bounds(nodes_idx, node_x, node_y, node_z):
    """Latitude and longitude bounds of one face with great-circle edges.

    The face is the ring of nodes ``nodes_idx`` (in order, closed implicitly),
    with consecutive nodes joined by minor great-circle arcs. Node coordinates
    are unit vectors, read through ``nodes_idx`` rather than gathered into a
    per-face array (see #1648 for why that matters in this loop).

    Returns ``(lat_min, lat_max, lon_min, lon_max)`` in radians. Latitudes are
    in ``[-pi/2, pi/2]``. Longitudes are in ``[0, 2*pi)`` and ``lon_min`` may
    exceed ``lon_max`` when the face crosses the antimeridian; a face that
    spans all longitudes is returned as ``(0, 2*pi)``.

    The vertices alone do not bound a spherical face: an edge can reach a
    higher latitude than either endpoint, and a face can wrap around a pole.
    So the box is built from the vertices plus two corrections, the latitude
    extremum of each edge and a point-in-polygon test for each pole.

    Longitude is the delicate part. Along a great-circle arc that does not go
    over a pole, longitude is monotonic, so the vertex longitudes are enough;
    they are accumulated as wrapped differences, which handles the
    antimeridian with no special case. A pole has no longitude, so a pole
    vertex, or an edge whose great circle runs over a pole, is treated as a
    cut: the walk starts just after it and that vertex is skipped. If both
    poles are vertices there is no unique minor arc between them, and the
    face is given the full longitude range.
    """
    n = len(nodes_idx)
    lat_min, lat_max = math.pi / 2, -math.pi / 2
    pole_cut = -1  # index of the first vertex after a pole vertex or pole edge
    opposite_poles = False
    for i in range(n):
        ia, ib = nodes_idx[i - 1], nodes_idx[i]
        a = (node_x[ia], node_y[ia], node_z[ia])
        b = (node_x[ib], node_y[ib], node_z[ib])
        r = math.hypot(b[0], b[1])
        lat = math.atan2(b[2], r)
        lat_min, lat_max = min(lat_min, lat), max(lat_max, lat)

        if r <= _POLE_TOL:
            pole_cut = (i + 1) % n
            if math.hypot(a[0], a[1]) <= _POLE_TOL and a[2] * b[2] < 0.0:
                opposite_poles = True

        # The edge contains its great circle's latitude extremum (where the
        # tangent is horizontal) when the forward tangents n x a and n x b
        # have z components of opposite sign; that extremum is at latitude
        # atan2(|n_xy|, |n_z|). Only the signs matter, so short arcs work too.
        n_hi, n_lo = _accucross3(a, b)
        nx, ny, nz = n_hi[0] + n_lo[0], n_hi[1] + n_lo[1], n_hi[2] + n_lo[2]
        start = nx * a[1] - ny * a[0]  # z component of n x a
        end = nx * b[1] - ny * b[0]  # z component of n x b
        if start * end < 0.0 and abs(nz) <= _POLE_TOL * math.hypot(nx, ny):
            pole_cut = i  # normal is horizontal: this edge runs over a pole
        if start > 0.0 and end < 0.0:
            lat_max = max(lat_max, math.atan2(math.hypot(nx, ny), abs(nz)))
        elif start < 0.0 and end > 0.0:
            lat_min = min(lat_min, -math.atan2(math.hypot(nx, ny), abs(nz)))

    # There is no unique minor arc between opposite poles. Longitude cannot
    # exclude candidates for this edge (e.g. a hemisphere in a spatial hash).
    if opposite_poles:
        return -math.pi / 2, math.pi / 2, 0.0, 2 * math.pi

    # Walk the ring starting just after the pole cut, if there is one, so the
    # arbitrary stored longitude of a pole vertex, or the +/-pi tie on an edge
    # over a pole, never seeds or extends the interval. The walk revisits its
    # first vertex only when there is no cut, so that the closing edge is
    # unwrapped too.
    first = max(0, pole_cut)
    lon_min = lon_max = last_lon = unwrapped = 0.0
    seeded = False  # set at the first vertex that has a longitude
    for j in range(n + (pole_cut < 0)):
        ib = nodes_idx[(first + j) % n]
        if math.hypot(node_x[ib], node_y[ib]) <= _POLE_TOL:
            continue  # pole vertex: no longitude
        lon = math.atan2(node_y[ib], node_x[ib])
        if seeded:
            delta = lon - last_lon
            if delta > math.pi:
                delta -= 2 * math.pi
            elif delta < -math.pi:
                delta += 2 * math.pi
            unwrapped += delta
            lon_min, lon_max = min(lon_min, unwrapped), max(lon_max, unwrapped)
        else:
            lon_min = lon_max = unwrapped = lon
            seeded = True
        last_lon = lon
    if not seeded:
        # Degenerate ring with every vertex at a pole: no longitude at all.
        return lat_min, lat_max, 0.0, 2 * math.pi

    # Only a ring spanning at least half a turn can enclose a pole. This
    # screen works for large faces too, regardless of vertex latitudes.
    if lon_max - lon_min >= math.pi - _LON_SPAN_TOL:
        north = _classify_polygon_nodes(_NORTH_POLE, nodes_idx, node_x, node_y, node_z)
        south = _classify_polygon_nodes(_SOUTH_POLE, nodes_idx, node_x, node_y, node_z)
        if north != _LOC_OUTSIDE:
            lat_max = math.pi / 2
        if south != _LOC_OUTSIDE:
            lat_min = -math.pi / 2
        if north == _LOC_INSIDE or south == _LOC_INSIDE:
            return lat_min, lat_max, 0.0, 2 * math.pi
    if lon_max - lon_min >= 2 * math.pi:
        return lat_min, lat_max, 0.0, 2 * math.pi
    return lat_min, lat_max, lon_min % (2 * math.pi), lon_max % (2 * math.pi)


@parallel_njit
def _construct_face_bounds_array(
    face_node_connectivity,
    n_nodes_per_face,
    node_x,
    node_y,
    node_z,
    node_lon,
    node_lat,
    is_latlonface: bool = False,
    is_face_GCA_list=None,
):
    """Computes an array of face bounds.
    Result has shape (n_face, 2, 2), representing (n_face, lat_lon, min_max).

    A face whose edges are all great-circle arcs is bounded by
    :func:`_gca_face_bounds`, so its result does not depend on what kind of
    edges the other faces of the grid have. Faces with a constant-latitude
    edge go through :func:`_construct_face_bounds`.
    """
    n_face = face_node_connectivity.shape[0]
    bounds_array = np.empty((n_face, 2, 2), dtype=np.float64)

    node_lon = np.deg2rad(node_lon)
    node_lat = np.deg2rad(node_lat)

    # Iterate over each face in parallel
    for face_idx in prange(n_face):
        nodes_idx = face_node_connectivity[face_idx][: n_nodes_per_face[face_idx]]

        # TODO: This isn't currently used for the user API, consider updating in the future
        all_gca = not is_latlonface
        if is_face_GCA_list is not None:
            is_GCA_list = is_face_GCA_list[face_idx]
            all_gca = all_gca and np.all(is_GCA_list)
        else:
            is_GCA_list = None

        if all_gca:
            lat_min, lat_max, lon_min, lon_max = _gca_face_bounds(
                nodes_idx, node_x, node_y, node_z
            )
            bounds_array[face_idx, 0, 0] = lat_min
            bounds_array[face_idx, 0, 1] = lat_max
            bounds_array[face_idx, 1, 0] = lon_min
            bounds_array[face_idx, 1, 1] = lon_max
            continue

        (lat_min, lat_max), (lon_min, lon_max) = _construct_face_bounds(
            nodes_idx,
            node_x,
            node_y,
            node_z,
            node_lon,
            node_lat,
            is_latlonface=is_latlonface,
            is_GCA_list=is_GCA_list,
        )
        bounds_array[face_idx, 0, 0] = lat_min
        bounds_array[face_idx, 0, 1] = lat_max
        bounds_array[face_idx, 1, 0] = lon_min
        bounds_array[face_idx, 1, 1] = lon_max

    return bounds_array


@njit(cache=True)
def _construct_face_bounds(
    nodes_idx,
    node_x,
    node_y,
    node_z,
    node_lon,
    node_lat,
    is_latlonface=False,
    is_GCA_list=None,
):
    """Compute the bounds of a single face, returning ((lat_min, lat_max), (lon_min, lon_max)).

    Handles faces with constant-latitude edges (``is_latlonface`` or a
    ``False`` entry in ``is_GCA_list``). For a face whose edges are all
    great-circle arcs use :func:`_gca_face_bounds` instead, which also
    accounts for edge latitude extrema and enclosed poles.

    nodes_idx : np.ndarray, shape (n_nodes_in_this_face,)
        Node indices (within node_x, ...) for precisely all nodes in this face.
        Likely from `face_node_connectivity[fidx][:n_nodes_per_face[fidx]]`.
    node_x, node_y, node_z : np.ndarray, shape (n_nodes_total,)
        Cartesian coordinates of all nodes.
        (This method only uses the values at indices indicated by nodes_idx.)
    node_lon, node_lat : np.ndarray, shape (n_nodes_total,)
        Spherical coordinates of all nodes in radians.
        (This method only uses the values at indices indicated by nodes_idx.)
    """
    n_nodes = len(nodes_idx)  # number of nodes in this face
    max_i_node = n_nodes - 1

    # Check if face_edges contains pole points
    has_north_pole = pole_point_inside_polygon(1, nodes_idx, node_x, node_y, node_z)
    has_south_pole = pole_point_inside_polygon(-1, nodes_idx, node_x, node_y, node_z)

    # Initialize latlonbox result: ((lat_min, lat_max), (lon_min, lon_max))
    llb = ((np.nan, np.nan), (np.nan, np.nan))

    if has_north_pole or has_south_pole:
        # Initial assumption that the pole point is inside the face
        is_center_pole = True

        if has_north_pole:
            pole_point_xyz = (0.0, 0.0, 1.0)
            new_pt_latlon = (np.pi / 2, np.nan)
        else:
            pole_point_xyz = (0.0, 0.0, -1.0)
            new_pt_latlon = (-np.pi / 2, np.nan)

        for i in range(n_nodes):
            # edge is formed by nodes at (i1, i2)
            i1 = nodes_idx[i]
            i2 = nodes_idx[i + 1] if i < max_i_node else nodes_idx[0]
            n1_cart = (node_x[i1], node_y[i1], node_z[i1])
            n2_cart = (node_x[i2], node_y[i2], node_z[i2])
            n1_lon = node_lon[i1]
            n1_lat = node_lat[i1]

            # Determine if the edge's extreme latitudes need to be considered
            if is_GCA_list is not None:
                is_GCA = is_GCA_list[i]
            else:
                is_GCA = not is_latlonface or n1_cart[2] != n2_cart[2]

            # Check if the node matches the pole point or if the pole point is within the edge
            max_abs_diff = max(_numba_abs3(_numba_sub3(n1_cart, pole_point_xyz)))
            if max_abs_diff <= ERROR_TOLERANCE or point_within_gca(
                pole_point_xyz,
                n1_cart,
                n2_cart,
            ):
                is_center_pole = False
                llb = insert_pt_in_latlonbox(llb, new_pt_latlon)

            # Insert the current node's lat/lon into the latlonbox
            llb = insert_pt_in_latlonbox(llb, (n1_lat, n1_lon))

            # Determine extreme latitudes for GCA edges
            if is_GCA:
                n2_lon = node_lon[i2]
                n2_lat = node_lat[i2]
                n1_lonlat = (n1_lon, n1_lat)
                n2_lonlat = (n2_lon, n2_lat)
                lat_max = extreme_gca_latitude(
                    (n1_cart, n2_cart), (n1_lonlat, n2_lonlat), "max"
                )
                lat_min = extreme_gca_latitude(
                    (n1_cart, n2_cart), (n1_lonlat, n2_lonlat), "min"
                )
            else:
                lat_max = n1_lat
                lat_min = n1_lat

            # Insert latitudinal extremes based on pole presence
            if has_north_pole:
                llb = insert_pt_in_latlonbox(llb, (lat_min, n1_lon))
                # Upper latitude bound = pi/2 (North Pole)
                llb = ((llb[0][0], np.pi / 2), (llb[1][0], llb[1][1]))
            else:
                llb = insert_pt_in_latlonbox(llb, (lat_max, n1_lon))
                # Lower latitude bound = -pi/2 (South Pole)
                llb = ((-np.pi / 2, llb[0][1]), (llb[1][0], llb[1][1]))

        # Adjust longitude bounds globally if the pole is centrally inside the polygon
        if is_center_pole:
            llb = ((llb[0][0], llb[0][1]), (0.0, 2 * np.pi))

    else:
        # Normal Face
        for i in range(n_nodes):
            # edge is formed by nodes at (i1, i2)
            i1 = nodes_idx[i]
            i2 = nodes_idx[i + 1] if i < max_i_node else nodes_idx[0]
            n1_cart = (node_x[i1], node_y[i1], node_z[i1])
            n2_cart = (node_x[i2], node_y[i2], node_z[i2])
            n1_lon = node_lon[i1]
            n1_lat = node_lat[i1]

            # Determine if the edge's extreme latitudes need to be considered
            if is_GCA_list is not None:
                is_GCA = is_GCA_list[i]
            else:
                is_GCA = not is_latlonface or n1_cart[2] != n2_cart[2]

            # The node itself is always inside the box.
            llb = insert_pt_in_latlonbox(llb, (n1_lat, n1_lon))

            # A great circle arc can reach a latitude beyond both of its
            # endpoints; that interior extreme widens the box.
            if is_GCA:
                n2_lon = node_lon[i2]
                n2_lat = node_lat[i2]
                n1_lonlat = (n1_lon, n1_lat)
                n2_lonlat = (n2_lon, n2_lat)
                lat_max = extreme_gca_latitude(
                    (n1_cart, n2_cart), (n1_lonlat, n2_lonlat), "max"
                )
                lat_min = extreme_gca_latitude(
                    (n1_cart, n2_cart), (n1_lonlat, n2_lonlat), "min"
                )
                if (
                    abs(n1_lat - lat_max) > ERROR_TOLERANCE
                    and abs(n2_lat - lat_max) > ERROR_TOLERANCE
                ):
                    llb = insert_pt_in_latlonbox(llb, (lat_max, n1_lon))
                if (
                    abs(n1_lat - lat_min) > ERROR_TOLERANCE
                    and abs(n2_lat - lat_min) > ERROR_TOLERANCE
                ):
                    llb = insert_pt_in_latlonbox(llb, (lat_min, n1_lon))

    return llb


def _face_bounds_lat_degrees(bounds):
    """Per-face ``[min, max]`` latitude in degrees from the radian bounds array."""
    return np.sort(np.rad2deg(bounds[:, 0, :]), axis=-1)


def _face_bounds_lon_degrees(bounds):
    """Per-face ``[min, max]`` longitude in degrees on ``[-180, 180)``.

    A face that spans every longitude (it contains a pole) is stored as
    ``[0, 2*pi]`` in radians, which normalizes to ``[0, 0]``; it is returned
    as ``[-180, 180]``.
    """
    bounds_lon = (np.rad2deg(bounds[:, 1, :]) + 180.0) % 360.0 - 180.0
    spans_all_lon = (bounds_lon[:, 0] == 0) & (bounds_lon[:, 1] == 0)
    bounds_lon[spans_all_lon] = [-180.0, 180.0]
    return bounds_lon


@parallel_njit
def _faces_with_nodes_within_box(
    face_node_connectivity,
    n_nodes_per_face,
    node_lon,
    node_lat,
    lon_min,
    lon_max,
    lat_min,
    lat_max,
):
    """Mask of the faces whose every node lies inside a longitude/latitude box.

    A face's bounds contain each of its nodes, so this is a necessary
    condition for the bounds to lie inside the box: it screens candidates
    for :func:`_construct_face_bounds_array_gca` without missing any face that
    the exact test on bounds keeps. Longitudes are normalized to
    ``[-180, 180)`` as the bounds are. The one exception to "bounds contain
    every node" is a node at a pole: :func:`_gca_face_bounds` ignores its
    stored longitude, which is arbitrary there, so the screen must ignore it
    too or it would drop faces whose bounds do lie in the box.

    ``lon_min > lon_max`` is a box that crosses the antimeridian, as in
    :func:`~uxarray.grid.intersections.faces_within_lon_bounds`. Such a box
    is the union of two intervals, ``[lon_min, 180)`` and ``[-180, lon_max]``,
    and a node is inside when it lies in either one; equivalently it is
    outside only when ``lon_max < lon < lon_min``, the gap between them.
    For example ``[170, -170]`` admits 175 and -175 but not 0.

    The box is widened by ``ERROR_TOLERANCE`` so that round-off in the exact
    bounds' degree-radian-degree round trip cannot exclude a face the exact
    test keeps.
    """
    n_face = face_node_connectivity.shape[0]
    within = np.zeros(n_face, dtype=np.bool_)

    crosses_antimeridian = lon_min > lon_max
    lon_min = lon_min - ERROR_TOLERANCE
    lon_max = lon_max + ERROR_TOLERANCE
    lat_min = lat_min - ERROR_TOLERANCE
    lat_max = lat_max + ERROR_TOLERANCE

    for face_idx in prange(n_face):
        inside = True
        for i in range(n_nodes_per_face[face_idx]):
            node = face_node_connectivity[face_idx, i]
            lat = node_lat[node]
            if lat < lat_min or lat > lat_max:
                inside = False
                break
            if abs(lat) >= _POLE_LAT_DEG:
                continue  # pole vertex: same criterion as _gca_face_bounds
            lon = (node_lon[node] + 180.0) % 360.0 - 180.0
            if crosses_antimeridian:
                # outside only in the gap between the two intervals
                if lon < lon_min and lon > lon_max:
                    inside = False
                    break
            elif lon < lon_min or lon > lon_max:
                inside = False
                break
        within[face_idx] = inside

    return within


@njit(cache=True)
def insert_pt_in_latlonbox(old_box, new_pt, is_lon_periodic=True):
    """Update the latitude-longitude box to include a new point in radians.

    Parameters
    ----------
    old_box : np.ndarray or iterable of 2 length-2 iterables
        The original latitude-longitude box in radians: ((lat_min, lat_max), (lon_min, lon_max)).
    new_pt : np.ndarray or iterable of length 2
        The new latitude-longitude point in radians: (lat, lon).
    is_lon_periodic : bool, optional
        Flag indicating if the latitude-longitude box is periodic in longitude (default is True).

    Returns
    -------
    tuple of 2 length-2 tuples
        Updated latitude-longitude box including the new point in radians:
        ((lat_min, lat_max), (lon_min, lon_max)).

    Raises
    ------
    Exception
        If logic errors occur in the calculation process.
    """
    lat_min, lat_max = old_box[0]
    lon_min, lon_max = old_box[1]
    lat_pt = new_pt[0]
    lon_pt = new_pt[1]

    # No changes needed if the new point is a fill value
    if np.isnan(lat_pt) and np.isnan(lon_pt):
        return ((lat_min, lat_max), (lon_min, lon_max))

    # Normalize the longitude if it's not a fill value
    if not np.isnan(lon_pt):
        lon_pt = lon_pt % (2.0 * np.pi)

    # Check if the latitude range is uninitialized and update it
    if np.isnan(lat_min) and np.isnan(lat_max):
        lat_min = lat_pt
        lat_max = lat_pt
    else:
        # Update latitude range
        lat_min = min(lat_min, lat_pt)
        lat_max = max(lat_max, lat_pt)

    # Check if the longitude range is uninitialized and update it
    if np.isnan(lon_min) and np.isnan(lon_max):
        lon_min = lon_pt
        lon_max = lon_pt
    else:
        # Validate longitude point
        if not np.isnan(lon_pt) and (lon_pt < 0.0 or lon_pt > 2.0 * np.pi):
            raise ValueError("Longitude point out of range (<0 or >2*pi)")
            # (numba complains about f-strings, so don't put `lon_pt` value in message.)

        # Check for pole points
        NORTH_POLE_LAT = 0.5 * np.pi
        SOUTH_POLE_LAT = -0.5 * np.pi
        is_north_pole = False
        is_south_pole = False
        if np.isnan(lon_pt):
            is_north_pole = np.isclose(
                lat_pt, NORTH_POLE_LAT, rtol=0.0, atol=ERROR_TOLERANCE
            )
            if not is_north_pole:
                is_south_pole = np.isclose(
                    lat_pt, SOUTH_POLE_LAT, rtol=0.0, atol=ERROR_TOLERANCE
                )

        if is_north_pole:
            lat_max = NORTH_POLE_LAT
        elif is_south_pole:
            lat_min = SOUTH_POLE_LAT
        else:
            # Update longitude range based on periodicity
            if not is_lon_periodic:
                # Non-periodic: straightforward min and max updates
                lon_min = min(lon_min, lon_pt)
                lon_max = max(lon_max, lon_pt)
            else:
                # Periodic longitude handling
                # Determine if the new point extends the current longitude range
                # considering the periodic boundary at 2*pi
                left_lon = lon_min
                right_lon = lon_max

                # Check if the current box wraps around
                wraps_around = left_lon > right_lon

                if wraps_around:
                    # If the box wraps around, check if the new point is outside the current range
                    if not (left_lon <= lon_pt or lon_pt <= right_lon):
                        # Decide to extend either the left or the right
                        # Calculate the new width for both possibilities
                        # Option 1: Extend the left boundary to lon_pt
                        d_width_a = _get_lon_width(lon_pt, right_lon)
                        # Option 2: Extend the right boundary to lon_pt
                        d_width_b = _get_lon_width(left_lon, lon_pt)
                        # Ensure widths are non-negative
                        if (d_width_a < 0.0) or (d_width_b < 0.0):
                            raise AssertionError(
                                "Logic error in longitude box width calculation: computed negative width"
                            )
                        # Choose the box with the smaller width
                        if d_width_a < d_width_b:
                            lon_min = lon_pt
                        else:
                            lon_max = lon_pt
                else:
                    # If the box does not wrap around, simply update min or max longitude
                    if lon_pt < left_lon or lon_pt > right_lon:
                        # Calculate the new width for both possibilities
                        # Option 1: Extend the left boundary to lon_pt
                        d_width_a = _get_lon_width(lon_pt, right_lon)
                        # Option 2: Extend the right boundary to lon_pt
                        d_width_b = _get_lon_width(left_lon, lon_pt)
                        # Ensure widths are non-negative
                        if (d_width_a < 0.0) or (d_width_b < 0.0):
                            raise AssertionError(
                                "Logic error in longitude box width calculation: computed negative width"
                            )
                        # Choose the box with the smaller width
                        if d_width_a < d_width_b:
                            lon_min = lon_pt
                        else:
                            lon_max = lon_pt

    return ((lat_min, lat_max), (lon_min, lon_max))


@njit(cache=True)
def _get_lon_width(lon0, lon1):
    """Calculate the width of a longitude range in radians, accounting for periodicity.

    Non-Periodic Longitude: This is the usual case where longitude values are considered within a fixed range,
            typically between -180 and 180 degrees, or 0 and 360 degrees.
            Here, the longitude does not "wrap around" when it reaches the end of this range.

    Periodic Longitude: In this case, the longitude is considered to wrap around the globe.
            This means that if you have a longitude range from 350 to 10 degrees,
            it is understood to cross the 0-degree meridian and actually represents a 20-degree span
            (350 to 360 degrees, then 0 to 10 degrees).

    Parameters
    ----------
    lon0: float
        The "left" side of the box, in radians
    lon1: float
        The "right" side of the box, in radians

    Returns
    -------
    float
        The width of the latitude-longitude box in radians.

    Raises
    ------
    Exception
        If the input longitude range is invalid.

    Warning
        If the input longitude range is flagged as periodic but in the form [lon0, lon1] where lon0 < lon1.
        The function will automatically use the is_lon_periodic=False instead.
    """
    if lon0 != INT_FILL_VALUE:
        lon0 = np.mod(lon0, 2 * np.pi)
    if lon1 != INT_FILL_VALUE:
        lon1 = np.mod(lon1, 2 * np.pi)
    if (lon0 < 0.0 or lon0 > 2.0 * np.pi) and lon0 != INT_FILL_VALUE:
        # -1 used for exception
        return -1

    if lon0 <= lon1:
        return lon1 - lon0
    else:
        # Adjust for periodicity
        return 2 * np.pi - lon0 + lon1
