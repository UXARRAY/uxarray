import math

import numpy as np
import pandas as pd
import xarray as xr
from numba import njit, prange

from uxarray.constants import ERROR_TOLERANCE, INT_FILL_VALUE
from uxarray.grid.arcs import (
    extreme_gca_latitude,
    point_within_gca,
)
from uxarray.grid.geometry import pole_point_inside_polygon
from uxarray.grid.point_in_face import (
    _LOC_INSIDE,
    _LOC_OUTSIDE,
    _point_in_polygon_sphere,
)
from uxarray.grid.utils import (
    _get_cartesian_face_edge_nodes,
    _get_spherical_face_edge_nodes,
    all_elements_nan,
    any_close_lat,
)
from uxarray.utils.computing import accucross
from uxarray.utils.parallel import parallel_njit

_NORTH_POLE = np.array([0.0, 0.0, 1.0])
_SOUTH_POLE = np.array([0.0, 0.0, -1.0])


@njit(cache=True)
def _gca_face_bounds(verts):
    """Latitude and longitude bounds in radians of an ordered minor-arc ring."""
    lat_min, lat_max = math.pi / 2, -math.pi / 2
    pole_cut = -1
    opposite_poles = False
    for i in range(len(verts)):
        a, b = verts[i - 1], verts[i]
        r = math.hypot(b[0], b[1])
        lat = math.atan2(b[2], r)
        lat_min, lat_max = min(lat_min, lat), max(lat_max, lat)

        if r <= 1e-15:
            pole_cut = (i + 1) % len(verts)
            if math.hypot(a[0], a[1]) <= 1e-15 and a[2] * b[2] < 0.0:
                opposite_poles = True

        # n x a and n x b are the forward tangents at the endpoints. If
        # their z components have opposite signs, the arc contains the
        # latitude extremum of its great circle. Keep it even on short arcs.
        nx, ny, nz, lx, ly, lz = accucross(a[0], a[1], a[2], b[0], b[1], b[2])
        nx, ny, nz = nx + lx, ny + ly, nz + lz
        start = nx * a[1] - ny * a[0]
        end = nx * b[1] - ny * b[0]
        if start * end < 0.0 and abs(nz) <= 1e-15 * math.hypot(nx, ny):
            pole_cut = i  # this edge runs over a pole
        if start > 0.0 and end < 0.0:
            lat_max = max(lat_max, math.atan2(math.hypot(nx, ny), abs(nz)))
        elif start < 0.0 and end > 0.0:
            lat_min = min(lat_min, -math.atan2(math.hypot(nx, ny), abs(nz)))

    # There is no unique minor arc between opposite poles. Longitude cannot
    # exclude candidates for this edge (e.g. a hemisphere in a spatial hash).
    if opposite_poles:
        return -math.pi / 2, math.pi / 2, 0.0, 2 * math.pi

    # Longitude is monotone on each minor arc except at a pole, where it
    # is undefined. Start just after such a cut if present: the other edges
    # determine which longitude interval is covered, not the arbitrary
    # longitude of a pole vertex or the +/-pi tie on an edge over a pole.
    lon_min = lon_max = last_lon = unwrapped = 0.0
    have_lon = False
    for j in range(len(verts) + (pole_cut < 0)):
        b = verts[(max(0, pole_cut) + j) % len(verts)]
        if math.hypot(b[0], b[1]) <= 1e-15:
            continue
        lon = math.atan2(b[1], b[0])
        if have_lon:
            delta = lon - last_lon
            if delta > math.pi:
                delta -= 2 * math.pi
            elif delta < -math.pi:
                delta += 2 * math.pi
            unwrapped += delta
            lon_min, lon_max = min(lon_min, unwrapped), max(lon_max, unwrapped)
        else:
            lon_min = lon_max = unwrapped = lon
            have_lon = True
        last_lon = lon

    # A ring in an open longitude semicircle cannot enclose a pole. This
    # screen works for large faces too, regardless of their vertex latitudes.
    if lon_max - lon_min >= math.pi - 1e-12:
        north = _point_in_polygon_sphere(_NORTH_POLE, verts)
        south = _point_in_polygon_sphere(_SOUTH_POLE, verts)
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
def _construct_face_bounds_array_gca(
    face_node_connectivity, n_nodes_per_face, node_x, node_y, node_z
):
    """Bounds for faces with great-circle edges, in radians, shaped (face, lat/lon, min/max)."""
    n_face = face_node_connectivity.shape[0]
    bounds = np.empty((n_face, 2, 2), dtype=np.float64)
    for face in prange(n_face):
        k = n_nodes_per_face[face]
        if k == 0:
            bounds[face, :, :] = np.nan
            continue
        verts = np.empty((k, 3))
        vi = 0
        for node in face_node_connectivity[face]:
            if node != INT_FILL_VALUE:
                verts[vi, 0] = node_x[node]
                verts[vi, 1] = node_y[node]
                verts[vi, 2] = node_z[node]
                vi += 1
        lo, hi, west, east = _gca_face_bounds(verts)
        bounds[face, 0, 0], bounds[face, 0, 1] = lo, hi
        bounds[face, 1, 0], bounds[face, 1, 1] = west, east
    return bounds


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
        # Pure GCA grid: include arc extrema and any enclosed pole.
        bounds_array = _construct_face_bounds_array_gca(
            grid.face_node_connectivity.values,
            grid.n_nodes_per_face.values,
            grid.node_x.values,
            grid.node_y.values,
            grid.node_z.values,
        )
    else:
        # Latlon or mixed-edge grids: use the existing path.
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
    """Computes an array of face bounds."""
    n_face = face_node_connectivity.shape[0]
    bounds_array = np.empty((n_face, 2, 2), dtype=np.float64)

    node_lon = np.deg2rad(node_lon)
    node_lat = np.deg2rad(node_lat)

    # Iterate over each face in parallel
    for face_idx in prange(n_face):
        # 1) Create the Cartesian Face Edge Nodes for the current face
        cur_face_edge_nodes_cartesian = _get_cartesian_face_edge_nodes(
            face_idx, face_node_connectivity, n_nodes_per_face, node_x, node_y, node_z
        )
        # 2) Create the Spherical Face Edge Nodes for the current face
        cur_face_edge_nodes_spherical = _get_spherical_face_edge_nodes(
            face_idx, face_node_connectivity, n_nodes_per_face, node_lon, node_lat
        )

        # TODO: This isn't currently used for the user API, consider updating in the future
        if is_face_GCA_list is not None:
            is_GCA_list = is_face_GCA_list[face_idx]
        else:
            is_GCA_list = None

        # 3) Populate the bounds for the current face
        bounds_array[face_idx] = _construct_face_bounds(
            cur_face_edge_nodes_cartesian,
            cur_face_edge_nodes_spherical,
            is_latlonface=is_latlonface,
            is_GCA_list=is_GCA_list,
        )

    return bounds_array


@njit(cache=True)
def _construct_face_bounds(
    face_edges_xyz,
    face_edges_lonlat,
    is_latlonface=False,
    is_GCA_list=None,
):
    """Compute the bounds of a single face."""
    # Check if face_edges contains pole points
    has_north_pole = pole_point_inside_polygon(1, face_edges_xyz, face_edges_lonlat)
    has_south_pole = pole_point_inside_polygon(-1, face_edges_xyz, face_edges_lonlat)

    # Initialize face_latlon_array with INT_FILL_VALUE
    face_latlon_array = np.full((2, 2), np.nan, dtype=np.float64)

    if has_north_pole or has_south_pole:
        # Initial assumption that the pole point is inside the face
        is_center_pole = True

        pole_point_xyz = np.zeros(3, dtype=np.float64)
        pole_point_lonlat = np.zeros(2, dtype=np.float64)
        new_pt_latlon = np.zeros(2, dtype=np.float64)

        if has_north_pole:
            pole_point_xyz[2] = 1.0  # [0.0, 0.0, 1.0]
            pole_point_lonlat[1] = np.pi / 2  # [0.0, pi/2]
            new_pt_latlon[0] = np.pi / 2  # [pi/2, nan]
            new_pt_latlon[1] = np.nan
        else:
            pole_point_xyz[2] = -1.0  # [0.0, 0.0, -1.0]
            pole_point_lonlat[1] = -np.pi / 2  # [0.0, -pi/2]
            new_pt_latlon[0] = -np.pi / 2  # [-pi/2, nan]
            new_pt_latlon[1] = np.nan

        for i in range(face_edges_xyz.shape[0]):
            edge_xyz = face_edges_xyz[i]
            edge_lonlat = face_edges_lonlat[i]

            # Skip processing if the edge is marked as a dummy with a fill value
            if np.any(edge_xyz == INT_FILL_VALUE):
                continue

            # Extract cartesian coordinates of the edge's endpoints
            n1_cart = edge_xyz[0]
            n2_cart = edge_xyz[1]
            n1_lonlat = edge_lonlat[0]
            n2_lonlat = edge_lonlat[1]

            # Extract latitudes and longitudes of the nodes
            node1_lon_rad = n1_lonlat[0]
            node1_lat_rad = n1_lonlat[1]

            # Determine if the edge's extreme latitudes need to be considered
            if is_GCA_list is not None:
                is_GCA = is_GCA_list[i]
            else:
                is_GCA = not is_latlonface or n1_cart[2] != n2_cart[2]

            # Check if the node matches the pole point or if the pole point is within the edge
            max_abs_diff = np.max(np.abs(n1_cart - pole_point_xyz))
            if max_abs_diff <= ERROR_TOLERANCE or point_within_gca(
                pole_point_xyz,
                n1_cart,
                n2_cart,
            ):
                is_center_pole = False
                face_latlon_array = insert_pt_in_latlonbox(
                    face_latlon_array, new_pt_latlon
                )

            # Insert the current node's lat/lon into the latlonbox
            face_latlon_array = insert_pt_in_latlonbox(
                face_latlon_array, np.array([node1_lat_rad, node1_lon_rad])
            )

            # Determine extreme latitudes for GCA edges
            if is_GCA:
                lat_max = extreme_gca_latitude(
                    (n1_cart, n2_cart), (n1_lonlat, n2_lonlat), "max"
                )
                lat_min = extreme_gca_latitude(
                    (n1_cart, n2_cart), (n1_lonlat, n2_lonlat), "min"
                )
            else:
                lat_max = node1_lat_rad
                lat_min = node1_lat_rad

            # Insert latitudinal extremes based on pole presence
            if has_north_pole:
                face_latlon_array = insert_pt_in_latlonbox(
                    face_latlon_array, np.array([lat_min, node1_lon_rad])
                )
                face_latlon_array[0, 1] = np.pi / 2  # Upper latitude bound
            else:
                face_latlon_array = insert_pt_in_latlonbox(
                    face_latlon_array, np.array([lat_max, node1_lon_rad])
                )
                face_latlon_array[0, 0] = -np.pi / 2  # Lower latitude bound

        # Adjust longitude bounds globally if the pole is centrally inside the polygon
        if is_center_pole:
            face_latlon_array[1, 0] = 0.0
            face_latlon_array[1, 1] = 2 * np.pi

    else:
        # Normal Face
        for i in range(face_edges_xyz.shape[0]):
            edge_xyz = face_edges_xyz[i]
            edge_lonlat = face_edges_lonlat[i]

            # Skip processing if the edge is marked as a dummy with a fill value
            if np.any(edge_xyz == INT_FILL_VALUE):
                continue

            # Extract cartesian coordinates of the edge's endpoints
            n1_cart = edge_xyz[0]
            n2_cart = edge_xyz[1]
            n1_lonlat = edge_lonlat[0]
            n2_lonlat = edge_lonlat[1]

            # Extract latitudes and longitudes of the nodes
            node1_lon_rad = n1_lonlat[0]
            node1_lat_rad = n1_lonlat[1]
            # node2_lon_rad = n2_lonlat[0]
            node2_lat_rad = n2_lonlat[1]

            # Determine if the edge's extreme latitudes need to be considered
            if is_GCA_list is not None:
                is_GCA = is_GCA_list[i]
            else:
                is_GCA = not is_latlonface or n1_cart[2] != n2_cart[2]

            # The node itself is always inside the box.
            face_latlon_array = insert_pt_in_latlonbox(
                face_latlon_array, np.array([node1_lat_rad, node1_lon_rad])
            )

            # A great circle arc can reach a latitude beyond both of its
            # endpoints; that interior extreme widens the box.
            if is_GCA:
                lat_max = extreme_gca_latitude(
                    (n1_cart, n2_cart), (n1_lonlat, n2_lonlat), "max"
                )
                lat_min = extreme_gca_latitude(
                    (n1_cart, n2_cart), (n1_lonlat, n2_lonlat), "min"
                )
                if (
                    abs(node1_lat_rad - lat_max) > ERROR_TOLERANCE
                    and abs(node2_lat_rad - lat_max) > ERROR_TOLERANCE
                ):
                    face_latlon_array = insert_pt_in_latlonbox(
                        face_latlon_array, np.array([lat_max, node1_lon_rad])
                    )
                if (
                    abs(node1_lat_rad - lat_min) > ERROR_TOLERANCE
                    and abs(node2_lat_rad - lat_min) > ERROR_TOLERANCE
                ):
                    face_latlon_array = insert_pt_in_latlonbox(
                        face_latlon_array, np.array([lat_min, node1_lon_rad])
                    )

    return face_latlon_array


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
    ``[-180, 180)`` as the bounds are.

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
        for node in face_node_connectivity[face_idx]:
            if node == INT_FILL_VALUE:
                continue
            lat = node_lat[node]
            if lat < lat_min or lat > lat_max:
                inside = False
                break
            if abs(lat) == 90.0:
                continue  # a pole vertex has no longitude to screen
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
    old_box : np.ndarray
        The original latitude-longitude box in radians, a 2x2 array:
        [[min_lat, max_lat],
         [left_lon, right_lon]].
    new_pt : np.ndarray
        The new latitude-longitude point in radians, an array: [lat, lon].
    is_lon_periodic : bool, optional
        Flag indicating if the latitude-longitude box is periodic in longitude (default is True).

    Returns
    -------
    np.ndarray
        Updated latitude-longitude box including the new point in radians.

    Raises
    ------
    Exception
        If logic errors occur in the calculation process.
    """
    # Check if the new point is a fill value
    all_fill = all_elements_nan(new_pt)
    if all_fill:
        return old_box

    # Create a copy of the old box
    latlon_box = np.copy(old_box)

    # Extract latitude and longitude from the new point
    lat_pt = new_pt[0]
    lon_pt = new_pt[1]

    # Normalize the longitude if it's not a fill value
    if not np.isnan(lon_pt):
        lon_pt = lon_pt % (2.0 * np.pi)

    # Check if the latitude range is uninitialized and update it
    if np.isnan(old_box[0, 0]) and np.isnan(old_box[0, 1]):
        latlon_box[0, 0] = lat_pt
        latlon_box[0, 1] = lat_pt
    else:
        # Update latitude range
        latlon_box[0, 0] = min(latlon_box[0, 0], lat_pt)
        latlon_box[0, 1] = max(latlon_box[0, 1], lat_pt)

    # Check if the longitude range is uninitialized and update it
    if np.isnan(old_box[1, 0]) and np.isnan(old_box[1, 1]):
        latlon_box[1, 0] = lon_pt
        latlon_box[1, 1] = lon_pt
    else:
        # Validate longitude point
        if not np.isnan(lon_pt) and (lon_pt < 0.0 or lon_pt > 2.0 * np.pi):
            raise ValueError("Longitude point out of range (<0 or >2*pi)")
            # (numba complains about f-strings, so don't put `lon_pt` value in message.)

        # Check for pole points
        if np.isnan(lon_pt) and any_close_lat(lat_pt, ERROR_TOLERANCE):
            if lat_pt > 0.0:
                latlon_box[0, 1] = 0.5 * np.pi
            else:
                latlon_box[0, 0] = -0.5 * np.pi
        else:
            # Update longitude range based on periodicity
            if not is_lon_periodic:
                # Non-periodic: straightforward min and max updates
                latlon_box[1, 0] = min(latlon_box[1, 0], lon_pt)
                latlon_box[1, 1] = max(latlon_box[1, 1], lon_pt)
            else:
                # Periodic longitude handling
                # Determine if the new point extends the current longitude range
                # considering the periodic boundary at 2*pi
                left_lon = latlon_box[1, 0]
                right_lon = latlon_box[1, 1]

                # Check if the current box wraps around
                wraps_around = left_lon > right_lon

                if wraps_around:
                    # If the box wraps around, check if the new point is outside the current range
                    if not (left_lon <= lon_pt or lon_pt <= right_lon):
                        # Decide to extend either the left or the right
                        # Calculate the new width for both possibilities
                        # Option 1: Extend the left boundary to lon_pt
                        box_a = np.copy(latlon_box)
                        box_a[1, 0] = lon_pt
                        d_width_a = _get_latlonbox_width(box_a)

                        # Option 2: Extend the right boundary to lon_pt
                        box_b = np.copy(latlon_box)
                        box_b[1, 1] = lon_pt
                        d_width_b = _get_latlonbox_width(box_b)

                        # Ensure widths are non-negative
                        if (d_width_a < 0.0) or (d_width_b < 0.0):
                            raise AssertionError(
                                "Logic error in longitude box width calculation: computed negative width"
                            )

                        # Choose the box with the smaller width
                        if d_width_a < d_width_b:
                            latlon_box = box_a
                        else:
                            latlon_box = box_b
                else:
                    # If the box does not wrap around, simply update min or max longitude
                    if lon_pt < left_lon or lon_pt > right_lon:
                        # Calculate the new width for both possibilities
                        # Option 1: Extend the left boundary to lon_pt
                        box_a = np.copy(latlon_box)
                        box_a[1, 0] = lon_pt
                        d_width_a = _get_latlonbox_width(box_a)

                        # Option 2: Extend the right boundary to lon_pt
                        box_b = np.copy(latlon_box)
                        box_b[1, 1] = lon_pt
                        d_width_b = _get_latlonbox_width(box_b)

                        # Ensure widths are non-negative
                        if (d_width_a < 0.0) or (d_width_b < 0.0):
                            raise AssertionError(
                                "Logic error in longitude box width calculation: computed negative width"
                            )

                        # Choose the box with the smaller width
                        if d_width_a < d_width_b:
                            latlon_box = box_a
                        else:
                            latlon_box = box_b

    return latlon_box


@njit(cache=True)
def _get_latlonbox_width(latlonbox_rad):
    """Calculate the width of a latitude-longitude box in radians. The box
    should be represented by a 2x2 array in radians and lon0 represent the
    "left" side of the box. while lon1 represent the "right" side of the box.

    This function computes the width of a given latitude-longitude box. It
    accounts for periodicity in the longitude direction.

    Non-Periodic Longitude: This is the usual case where longitude values are considered within a fixed range,
            typically between -180 and 180 degrees, or 0 and 360 degrees.
            Here, the longitude does not "wrap around" when it reaches the end of this range.

    Periodic Longitude: In this case, the longitude is considered to wrap around the globe.
            This means that if you have a longitude range from 350 to 10 degrees,
            it is understood to cross the 0-degree meridian and actually represents a 20-degree span
            (350 to 360 degrees, then 0 to 10 degrees).

    Parameters
    ----------
    latlonbox_rad : np.ndarray
        A latitude-longitude box represented by a 2x2 array in radians and lon0 represent the "left" side of the box.
        while lon1 represent the "right" side of the box:
        [[lat_0, lat_1], [lon_0, lon_1]].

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
    lon0, lon1 = latlonbox_rad[1]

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
