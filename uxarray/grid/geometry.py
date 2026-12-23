import math
import warnings

import numpy as np
from numba import njit, prange

from uxarray.constants import (
    ERROR_TOLERANCE,
    INT_DTYPE,
    INT_FILL_VALUE,
    MACHINE_EPSILON,
)
from uxarray.grid.intersections import (
    gca_gca_intersection,
)
from uxarray.grid.point_in_face import _point_in_face
from uxarray.utils.imports import _raise_hint_if_optional_deps_missing
from uxarray.utils.numba_math import (
    _numba_allclose3,
)
from uxarray.utils.parallel import parallel_njit

POLE_POINTS_XYZ = {
    "North": np.array([0.0, 0.0, 1.0]),
    "South": np.array([0.0, 0.0, -1.0]),
}

REF_POINT_NORTH_XYZ = np.array([0.01745241, 0.0, 0.9998477], dtype=np.float64)
REF_POINT_SOUTH_XYZ = np.array([0.01745241, 0.0, -0.9998477], dtype=np.float64)

POLE_POINTS_LONLAT = {
    "North": np.array([0.0, np.pi / 2]),
    "South": np.array([0.0, -np.pi / 2]),
}

# number of faces/polygons before raising a warning for performance
GDF_POLYGON_THRESHOLD = 100000

REFERENCE_POINT_EQUATOR_XYZ = np.array([1.0, 0.0, 0.0])
REFERENCE_POINT_EQUATOR_LONLAT = np.array([0.0, 0.0])  # TODO ?

POLE_NAME_TO_INT = {"North": 1, "Equator": 0, "South": -1}


@njit(cache=True)
def error_radius(p1, p2):
    """Calculate the error radius between two points in 3D space."""
    numerator = math.sqrt(
        (p1[0] - p2[0]) ** 2 + (p1[1] - p2[1]) ** 2 + (p1[2] - p2[2]) ** 2
    )
    denominator = math.sqrt(p2[0] ** 2 + p2[1] ** 2 + p2[2] ** 2)
    return numerator / denominator


@njit(cache=True)
def _unique_points(points, tolerance=ERROR_TOLERANCE):
    """Identify unique intersection points from a list of points, considering floating point precision errors.

    Parameters
    ----------
    points : np.ndarray
        An array of shape (n_points, 3) containing the intersection points.
    tolerance : float
        The distance threshold within which two points are considered identical.

    Returns
    -------
    np.ndarray
        An array of unique points in Cartesian coordinates.
    """
    n_points = points.shape[0]
    unique_points = np.empty((n_points, 3), dtype=points.dtype)
    unique_count = 0

    for i in range(n_points):
        point = points[i]
        is_unique = True
        for j in range(unique_count):
            unique_point = unique_points[j]
            if error_radius(point, unique_point) < tolerance:
                is_unique = False
                break
        if is_unique:
            unique_points[unique_count] = point
            unique_count += 1

    return unique_points[:unique_count]


@njit(cache=True, nogil=True)
def _pad_closed_face_nodes(
    face_node_connectivity, n_face, n_max_face_nodes, n_nodes_per_face
):
    """Pads a closed array of face nodes by inserting the first element at any
    point a fill value is encountered.

    Ensures each resulting polygon has the same number of vertices.
    """

    closed = np.ones((n_face, n_max_face_nodes + 1), dtype=INT_DTYPE)

    # set final value to the original
    closed[:, :-1] = face_node_connectivity.copy()

    for i, final_node_idx in enumerate(n_nodes_per_face):
        closed[i, final_node_idx:] = closed[i, 0]

    return closed


def _build_polygon_shells(
    node_lon,
    node_lat,
    face_node_connectivity,
    n_face,
    n_max_face_nodes,
    n_nodes_per_face,
    projection=None,
    central_longitude=0.0,
):
    """Builds an array of polygon shells, which can be used with Shapely to
    construct polygons."""
    _raise_hint_if_optional_deps_missing("cartopy")
    import cartopy.crs as ccrs

    closed_face_nodes = _pad_closed_face_nodes(
        face_node_connectivity, n_face, n_max_face_nodes, n_nodes_per_face
    )

    if projection:
        lonlat_proj = projection.transform_points(
            ccrs.PlateCarree(central_longitude=central_longitude), node_lon, node_lat
        )

        node_lon = lonlat_proj[:, 0]
        node_lat = lonlat_proj[:, 1]

    polygon_shells = (
        np.array(
            [node_lon[closed_face_nodes], node_lat[closed_face_nodes]], dtype=np.float32
        )
        .swapaxes(0, 1)
        .swapaxes(1, 2)
    )

    return polygon_shells


def _prime_meridian_of(projection, params):
    """Prime meridian of a projection, in degrees east of Greenwich.

    Returns 0.0 when ``params`` has no ``pm``, and ``None`` when it names a
    meridian (``pm=paris``) that pyproj cannot resolve for this projection.
    """
    pm = params.get("pm")
    if pm is None:
        return 0.0
    try:
        return float(pm)
    except (TypeError, ValueError):
        pass
    # A named prime meridian, as in ``ccrs.Projection(pyproj.CRS("+proj=longlat
    # +pm=paris"))``; pyproj knows its longitude and unit (Paris is in grads).
    try:
        prime = projection.prime_meridian
        return math.degrees(prime.longitude * prime.unit_conversion_factor)
    except AttributeError:
        return None


def _central_longitude_of(projection):
    """Central longitude of a cartopy projection, in degrees.

    Most projections record it as ``lon_0``, but Cartopy 0.26 changed
    ``PlateCarree`` from ``proj=eqc`` to ``proj=latlong``, which carries the
    prime meridian as ``pm`` and has no ``lon_0`` at all. ``ObliqueMercator``
    (``proj=omerc``) stores it as ``lonc``, and ``UTM`` projections (including
    the regional ``EuroPP``) only carry their ``zone``, whose central meridian
    is ``6 * zone - 183``. For any projection that declares none of these, a
    warning is emitted and 0.0 is assumed.

    Projections built from an EPSG code or a pyproj CRS (``ccrs.epsg(...)``,
    ``ccrs.Projection(pyproj.CRS(...))``, ``LambertZoneII``) have empty
    ``proj4_params``, so their PROJ parameters are read from pyproj instead.

    PROJ measures ``lon_0``, ``lonc`` and the UTM zone from the prime meridian
    ``pm``, so a non-Greenwich ``pm`` (``LambertZoneII`` uses ``pm=paris``) is
    added to the result.
    """
    params = projection.proj4_params
    if not params and hasattr(projection, "to_dict"):
        with warnings.catch_warnings():
            # pyproj warns that a PROJ string drops some CRS information; only
            # the longitude keys read below are needed here.
            warnings.simplefilter("ignore", UserWarning)
            params = projection.to_dict()
    # ``lon_0``, ``lonc`` and the UTM zone are measured from the prime meridian
    pm = _prime_meridian_of(projection, params)
    if pm is not None:
        for key in ("lon_0", "lonc"):
            if key in params:
                return float(params[key]) + pm
        if params.get("proj") == "utm" and "zone" in params:
            return 6.0 * int(params["zone"]) - 183.0 + pm
        if "pm" in params:
            return pm
    warnings.warn(
        f"Could not determine the central longitude of the "
        f"{type(projection).__name__} projection; assuming 0.0.",
        UserWarning,
        stacklevel=2,
    )
    return 0.0


def _correct_central_longitude(node_lon, node_lat, projection):
    """Shifts the central longitude of an unstructured grid, which moves the
    antimeridian when visualizing, which is used when projections have a
    central longitude other than 0.0."""
    _raise_hint_if_optional_deps_missing("cartopy")
    import cartopy.crs as ccrs

    if projection:
        central_longitude = _central_longitude_of(projection)
        if central_longitude != 0.0:
            _source_projection = ccrs.PlateCarree(central_longitude=0.0)
            _destination_projection = ccrs.PlateCarree(
                central_longitude=central_longitude
            )

            lonlat_proj = _destination_projection.transform_points(
                _source_projection, node_lon, node_lat
            )

            node_lon = lonlat_proj[:, 0]
    else:
        central_longitude = 0.0

    return node_lon, node_lat, central_longitude


def _grid_to_polygon_geodataframe(grid, periodic_elements, projection, project, engine):
    """Converts the faces of a ``Grid`` into a ``spatialpandas.GeoDataFrame``
    or ``geopandas.GeoDataFrame`` with a geometry column of polygons."""
    _raise_hint_if_optional_deps_missing("geopandas", "spatialpandas")
    import geopandas
    import shapely
    import spatialpandas
    from spatialpandas.geometry import PolygonArray

    node_lon, node_lat, central_longitude = _correct_central_longitude(
        grid.node_lon.values, grid.node_lat.values, projection
    )
    polygon_shells = _build_polygon_shells(
        node_lon,
        node_lat,
        grid.face_node_connectivity.values,
        grid.n_face,
        grid.n_max_face_nodes,
        grid.n_nodes_per_face.values,
        projection=None,
        central_longitude=central_longitude,
    )

    if projection is not None and project:
        projected_polygon_shells = _build_polygon_shells(
            node_lon,
            node_lat,
            grid.face_node_connectivity.values,
            grid.n_face,
            grid.n_max_face_nodes,
            grid.n_nodes_per_face.values,
            projection=projection,
            central_longitude=central_longitude,
        )
    else:
        projected_polygon_shells = None

    antimeridian_face_indices = _build_antimeridian_face_indices(
        polygon_shells[:, :, 0]
    )

    non_nan_polygon_indices = None
    if projection is not None and project:
        shells_d = np.delete(
            projected_polygon_shells, antimeridian_face_indices, axis=0
        )

        # Check for NaN in each sub-array and invert the condition
        does_not_contain_nan = ~np.isnan(shells_d).any(axis=1)

        # Get the indices where NaN is NOT present
        non_nan_polygon_indices = np.where(does_not_contain_nan)[0]

    grid._gdf_cached_parameters["antimeridian_face_indices"] = antimeridian_face_indices

    if periodic_elements == "split":
        gdf = _build_geodataframe_with_antimeridian(
            polygon_shells,
            projected_polygon_shells,
            antimeridian_face_indices,
            engine=engine,
        )
    elif periodic_elements == "ignore":
        if engine == "geopandas":
            # create a geopandas.GeoDataFrame
            if projected_polygon_shells is not None:
                geometry = projected_polygon_shells
            else:
                geometry = polygon_shells

            gdf = geopandas.GeoDataFrame({"geometry": shapely.polygons(geometry)})
        else:
            # create a spatialpandas.GeoDataFrame
            if projected_polygon_shells is not None:
                geometry = PolygonArray.from_exterior_coords(projected_polygon_shells)
            else:
                geometry = PolygonArray.from_exterior_coords(polygon_shells)
            gdf = spatialpandas.GeoDataFrame({"geometry": geometry})

    else:
        gdf = _build_geodataframe_without_antimeridian(
            polygon_shells,
            projected_polygon_shells,
            antimeridian_face_indices,
            engine=engine,
        )
    return gdf, non_nan_polygon_indices


def _build_geodataframe_without_antimeridian(
    polygon_shells, projected_polygon_shells, antimeridian_face_indices, engine
):
    """Builds a ``spatialpandas.GeoDataFrame`` or
    ``geopandas.GeoDataFrame``excluding any faces that cross the
    antimeridian."""
    _raise_hint_if_optional_deps_missing("geopandas", "spatialpandas")
    import geopandas
    import shapely
    import spatialpandas
    from spatialpandas.geometry import PolygonArray

    if projected_polygon_shells is not None:
        # use projected shells if a projection is applied
        shells_without_antimeridian = np.delete(
            projected_polygon_shells, antimeridian_face_indices, axis=0
        )
    else:
        shells_without_antimeridian = np.delete(
            polygon_shells, antimeridian_face_indices, axis=0
        )

    if engine == "geopandas":
        # create a geopandas.GeoDataFrame
        gdf = geopandas.GeoDataFrame(
            {"geometry": shapely.polygons(shells_without_antimeridian)}
        )
    else:
        # create a spatialpandas.GeoDataFrame
        geometry = PolygonArray.from_exterior_coords(shells_without_antimeridian)
        gdf = spatialpandas.GeoDataFrame({"geometry": geometry})

    return gdf


def _build_geodataframe_with_antimeridian(
    polygon_shells,
    projected_polygon_shells,
    antimeridian_face_indices,
    engine,
):
    """Builds a ``spatialpandas.GeoDataFrame`` or ``geopandas.GeoDataFrame``
    including any faces that cross the antimeridian."""
    _raise_hint_if_optional_deps_missing("geopandas", "spatialpandas")
    import geopandas
    import spatialpandas

    polygons = _build_corrected_shapely_polygons(
        polygon_shells, projected_polygon_shells, antimeridian_face_indices
    )
    if engine == "geopandas":
        # Create a geopandas.GeoDataFrame
        gdf = geopandas.GeoDataFrame({"geometry": polygons})
    else:
        # Create a spatialpandas.GeoDataFrame
        # (MultiPolygonArray handles cases where polygons are split across the antimeridian.
        # But, naively building MultiPolygonArray as:
        #   geometry = MultiPolygonArray(polygons)
        # is quite inefficient due to spatialpandas unwrapping every face, without incorporating
        # the fact that only the antimeridian-crossing faces actually need any adjustment.
        # The _build_multipolygon_array() helper provides a more efficient implementation.)
        shells = (
            projected_polygon_shells
            if projected_polygon_shells is not None
            else polygon_shells
        )
        geometry = _build_multipolygon_array(
            polygons, shells, antimeridian_face_indices
        )
        gdf = spatialpandas.GeoDataFrame({"geometry": geometry})

    return gdf


def _build_corrected_shapely_polygons(
    polygon_shells,
    projected_polygon_shells,
    antimeridian_face_indices,
):
    import antimeridian
    from shapely import polygons as Polygons

    if projected_polygon_shells is not None:
        # use projected shells if a projection is applied
        shells = projected_polygon_shells
    else:
        shells = polygon_shells

    # list of shapely Polygons representing each face in our grid
    polygons = Polygons(shells)

    # construct antimeridian polygons
    antimeridian_polygons = Polygons(polygon_shells[antimeridian_face_indices])

    # correct each antimeridian polygon
    corrected_polygons = [antimeridian.fix_polygon(P) for P in antimeridian_polygons]

    # insert correct polygon back into original array
    for i in reversed(antimeridian_face_indices):
        polygons[i] = corrected_polygons.pop()

    return polygons


def _build_multipolygon_array(shapely_polygons, shells, antimeridian_face_indices):
    """Builds a ``spatialpandas`` ``MultiPolygonArray`` without unwrapping every
    face from shapely.

    Faces that were not modified by the antimeridian correction are taken
    directly from the ``shells`` array. Only the (few) corrected faces are read
    back out of their shapely geometries.
    """
    _raise_hint_if_optional_deps_missing("spatialpandas")
    from spatialpandas.geometry import MultiPolygonArray

    # shapely stores coordinates as float64, so use float64 for every face
    shells = shells.astype(np.float64)

    # (n_face, n_nodes, 2) -> (n_face, n_nodes * 2), i.e. x0, y0, x1, y1, ...
    n_face = shells.shape[0]
    flat_rings = shells.reshape(n_face, -1)

    # MultiPolygonArray input: multipolygon -> polygon -> ring -> flat coords.
    # Every uncorrected face is one multipolygon with one polygon with one ring.
    data = [[[ring]] for ring in flat_rings]

    # shapely.polygons() closes any ring whose first/last points differ,
    # so do the same here
    not_closed = ~(shells[:, 0] == shells[:, -1]).all(axis=1)
    for i in np.flatnonzero(not_closed):
        data[i] = [[np.concatenate([flat_rings[i], flat_rings[i, :2]])]]

    # corrected faces come from the shapely output, as before
    for i in antimeridian_face_indices:
        data[i] = _shapely_to_nested_coords(shapely_polygons[i])

    return MultiPolygonArray(data)


def _shapely_to_nested_coords(geometry):
    """Converts a shapely Polygon or MultiPolygon into
    ``[[exterior, *holes], ...]`` where each ring is a flat coordinate array."""
    parts = geometry.geoms if hasattr(geometry, "geoms") else [geometry]
    return [
        [np.asarray(ring.coords).ravel() for ring in (part.exterior, *part.interiors)]
        for part in parts
    ]


def _build_antimeridian_face_indices(shells_x, projection=None):
    """Identifies any face that has an edge that crosses the antimeridian."""

    x_mag = np.abs(np.diff(shells_x))
    x_mag_cross = np.any(x_mag >= 180, axis=1)
    x_cross_indices = np.argwhere(x_mag_cross)

    if x_cross_indices.ndim == 2:
        if x_cross_indices.shape[1] == 1:
            return x_cross_indices[:, 0]
        else:
            return x_cross_indices.squeeze()
    elif x_cross_indices.ndim == 0:
        return np.array([], dtype=INT_DTYPE)
    else:
        return x_cross_indices


def _populate_antimeridian_face_indices(grid):
    """Populates ``Grid.antimeridian_face_indices``"""
    polygon_shells = _build_polygon_shells(
        grid.node_lon.values,
        grid.node_lat.values,
        grid.face_node_connectivity.values,
        grid.n_face,
        grid.n_max_face_nodes,
        grid.n_nodes_per_face.values,
    )

    antimeridian_face_indices = _build_antimeridian_face_indices(
        polygon_shells[:, :, 0]
    )

    return antimeridian_face_indices


def _build_corrected_polygon_shells(polygon_shells):
    """Constructs ``corrected_polygon_shells`` and
    ``Grid.original_to_corrected), representing the polygon shells, with
    antimeridian polygons split.

     Parameters
    ----------
    grid : uxarray.Grid
        Grid Object

    Returns
    -------
    corrected_polygon_shells : np.ndarray
        Array containing polygon shells, with antimeridian polygons split
    _corrected_shells_to_original_faces : np.ndarray
        Original indices used to map the corrected polygon shells to their entries in face nodes
    """
    import antimeridian
    from shapely import Polygon

    # list of shapely Polygons representing each Face in our grid
    polygons = [Polygon(shell) for shell in polygon_shells]

    # List of Polygons (non-split) and MultiPolygons (split across antimeridian)
    corrected_polygons = [
        antimeridian.fix_polygon(P, fix_winding=False) for P in polygons
    ]

    _corrected_shells_to_original_faces = []
    corrected_polygon_shells = []

    for i, polygon in enumerate(corrected_polygons):
        # Convert MultiPolygons into individual Polygon Vertices
        if polygon.geom_type == "MultiPolygon":
            for individual_polygon in polygon.geoms:
                corrected_polygon_shells.append(
                    np.array(
                        [
                            individual_polygon.exterior.coords.xy[0],
                            individual_polygon.exterior.coords.xy[1],
                        ]
                    ).T
                )
                _corrected_shells_to_original_faces.append(i)

        # Convert Shapely Polygon into Polygon Vertices
        else:
            corrected_polygon_shells.append(
                np.array(
                    [polygon.exterior.coords.xy[0], polygon.exterior.coords.xy[1]]
                ).T
            )
            _corrected_shells_to_original_faces.append(i)

    return corrected_polygon_shells, _corrected_shells_to_original_faces


def _grid_to_matplotlib_polycollection(
    grid, periodic_elements, projection=None, **kwargs
):
    """Constructs and returns a ``matplotlib.collections.PolyCollection``"""
    _raise_hint_if_optional_deps_missing("cartopy", "matplotlib")
    import cartopy.crs as ccrs
    from matplotlib.collections import PolyCollection

    # Handle unsupported configuration: splitting periodic elements with projection
    if periodic_elements == "split" and projection is not None:
        raise ValueError(
            'Must not provide `projection` when periodic_elements=="split", '
            "while attempting to create matplotlib polycollection. "
            "Consider using the 'transform' kwarg instead.\n"
            f"(Got projection={projection})"
        )

    # Correct the central longitude and build polygon shells
    node_lon, node_lat, central_longitude = _correct_central_longitude(
        grid.node_lon.values, grid.node_lat.values, projection
    )

    if "transform" not in kwargs:
        if projection is None:
            kwargs["transform"] = ccrs.PlateCarree(central_longitude=central_longitude)
        else:
            kwargs["transform"] = projection

    polygon_shells = _build_polygon_shells(
        node_lon,
        node_lat,
        grid.face_node_connectivity.values,
        grid.n_face,
        grid.n_max_face_nodes,
        grid.n_nodes_per_face.values,
        projection=None,
        central_longitude=central_longitude,
    )

    # Projected polygon shells if a projection is specified
    if projection is not None:
        projected_polygon_shells = _build_polygon_shells(
            node_lon,
            node_lat,
            grid.face_node_connectivity.values,
            grid.n_face,
            grid.n_max_face_nodes,
            grid.n_nodes_per_face.values,
            projection=projection,
            central_longitude=central_longitude,
        )
    else:
        projected_polygon_shells = None

    # Determine indices of polygons crossing the antimeridian
    antimeridian_face_indices = _build_antimeridian_face_indices(
        polygon_shells[:, :, 0]
    )

    # Filter out NaN-containing polygons if projection is applied
    non_nan_polygon_indices = None
    if projected_polygon_shells is not None:
        # Delete polygons at the antimeridian
        shells_d = np.delete(
            projected_polygon_shells, antimeridian_face_indices, axis=0
        )

        # Get the indices of polygons that do not contain NaNs
        does_not_contain_nan = ~np.isnan(shells_d).any(axis=(1, 2))
        non_nan_polygon_indices = np.where(does_not_contain_nan)[0]

    grid._poly_collection_cached_parameters["non_nan_polygon_indices"] = (
        non_nan_polygon_indices
    )
    grid._poly_collection_cached_parameters["antimeridian_face_indices"] = (
        antimeridian_face_indices
    )

    # Select which shells to use: projected or original
    if projected_polygon_shells is not None:
        shells_to_use = projected_polygon_shells
    else:
        shells_to_use = polygon_shells

    # Handle periodic elements: exclude or split antimeridian polygons
    if periodic_elements == "exclude":
        # Remove antimeridian polygons and keep only non-NaN polygons if available
        shells_without_antimeridian = np.delete(
            shells_to_use, antimeridian_face_indices, axis=0
        )

        # Filter the shells using non-NaN indices
        if non_nan_polygon_indices is not None:
            shells_to_use = shells_without_antimeridian[non_nan_polygon_indices]
        else:
            shells_to_use = shells_without_antimeridian

        # Get the corrected indices of original faces
        corrected_to_original_faces = np.delete(
            np.arange(grid.n_face), antimeridian_face_indices, axis=0
        )

        # Create the PolyCollection using the cleaned shells
        return PolyCollection(shells_to_use, **kwargs), corrected_to_original_faces

    elif periodic_elements == "split":
        # Split polygons at the antimeridian
        (
            corrected_polygon_shells,
            corrected_to_original_faces,
        ) = _build_corrected_polygon_shells(polygon_shells)

        # Create PolyCollection using the corrected shells
        return PolyCollection(
            corrected_polygon_shells, **kwargs
        ), corrected_to_original_faces

    else:
        # Default: use original polygon shells
        return PolyCollection(polygon_shells, **kwargs), []


def _get_polygons(grid, periodic_elements, projection=None, apply_projection=True):
    # Correct the central longitude if projection is provided
    node_lon, node_lat, central_longitude = _correct_central_longitude(
        grid.node_lon.values, grid.node_lat.values, projection
    )

    # Build polygon shells without projection
    polygon_shells = _build_polygon_shells(
        node_lon,
        node_lat,
        grid.face_node_connectivity.values,
        grid.n_face,
        grid.n_max_face_nodes,
        grid.n_nodes_per_face.values,
        projection=None,
        central_longitude=central_longitude,
    )

    # If projection is provided, create the projected polygon shells
    if projection and apply_projection:
        projected_polygon_shells = _build_polygon_shells(
            node_lon,
            node_lat,
            grid.face_node_connectivity.values,
            grid.n_face,
            grid.n_max_face_nodes,
            grid.n_nodes_per_face.values,
            projection=projection,
            central_longitude=central_longitude,
        )
    else:
        projected_polygon_shells = None

    # Determine indices of polygons crossing the antimeridian
    antimeridian_face_indices = _build_antimeridian_face_indices(
        polygon_shells[:, :, 0]
    )

    # Filter out NaN-containing polygons if projection is applied
    non_nan_polygon_indices = None
    if projected_polygon_shells is not None:
        # Delete polygons at the antimeridian
        shells_d = np.delete(
            projected_polygon_shells, antimeridian_face_indices, axis=0
        )

        # Get the indices of polygons that do not contain NaNs
        does_not_contain_nan = ~np.isnan(shells_d).any(axis=(1, 2))
        non_nan_polygon_indices = np.where(does_not_contain_nan)[0]

    # Determine which shells to use
    if projected_polygon_shells is not None:
        shells_to_use = projected_polygon_shells
    else:
        shells_to_use = polygon_shells

    # Exclude or handle periodic elements based on the input parameter
    if periodic_elements == "exclude":
        # Remove antimeridian polygons and keep only non-NaN polygons if available
        shells_without_antimeridian = np.delete(
            shells_to_use, antimeridian_face_indices, axis=0
        )

        # Filter the shells using non-NaN indices
        if non_nan_polygon_indices is not None:
            shells_to_use = shells_without_antimeridian[non_nan_polygon_indices]
        else:
            shells_to_use = shells_without_antimeridian

        polygons = _convert_shells_to_polygons(shells_to_use)
    elif periodic_elements == "split":
        # Correct for antimeridian crossings and split polygons as necessary
        polygons = _build_corrected_shapely_polygons(
            polygon_shells, projected_polygon_shells, antimeridian_face_indices
        )
    else:
        # Default: use original polygon shells
        polygons = _convert_shells_to_polygons(polygon_shells)

    return (
        polygons,
        central_longitude,
        antimeridian_face_indices,
        non_nan_polygon_indices,
    )


def _grid_to_matplotlib_linecollection(
    grid, periodic_elements, projection=None, **kwargs
):
    """Constructs and returns a ``matplotlib.collections.LineCollection``"""
    _raise_hint_if_optional_deps_missing("cartopy", "matplotlib")
    import cartopy.crs as ccrs
    from matplotlib.collections import LineCollection

    if periodic_elements == "split" and projection is not None:
        apply_projection = False
    else:
        apply_projection = True

    # do not explicitly project when splitting elements
    polygons, central_longitude, _, _ = _get_polygons(
        grid, periodic_elements, projection, apply_projection
    )

    # Convert polygons to line segments for the LineCollection
    lines = []
    for pol in polygons:
        boundary = pol.boundary
        if boundary.geom_type == "MultiLineString":
            for line in list(boundary.geoms):
                lines.append(np.array(line.coords))
        else:
            lines.append(np.array(boundary.coords))

    if "transform" not in kwargs:
        # Set default transform if one is not provided not provided
        if projection is None or not apply_projection:
            kwargs["transform"] = ccrs.PlateCarree(central_longitude=central_longitude)
        else:
            kwargs["transform"] = projection

    return LineCollection(lines, **kwargs)


def _convert_shells_to_polygons(shells):
    """Convert polygon shells to shapely Polygon or MultiPolygon objects."""
    from shapely import Polygon

    polygons = []
    for shell in shells:
        # Remove NaN values from each polygon shell
        cleaned_shell = shell[~np.isnan(shell[:, 0])]
        if len(cleaned_shell) > 2:  # A valid polygon needs at least 3 points
            polygons.append(Polygon(cleaned_shell))

    return polygons


def _pole_point_inside_polygon_cartesian(pole, face_edges_xyz):
    """Determines if a pole point is inside a polygon.
    This is mostly a thin wrapper around the njit-compiled `pole_point_inside_polygon`,
    which expects face_edges_xyz inputs instead of nodes_idx, node_x, node_y, node_z.
    """
    if isinstance(pole, str):
        pole = POLE_NAME_TO_INT[pole]
    # drop zero-length edges (e.g. padding rows, which may be fill values or
    # fill values converted from lonlat to some arbitrary point)
    keep = ~np.all(face_edges_xyz[:, 0] == face_edges_xyz[:, 1], axis=1)
    face_edges_xyz = face_edges_xyz[keep]
    # construct nodes_idx, node_x, node_y, node_z arrays from face_edges_xyz.
    # (Just need the start node for each edge.)
    nodes_idx = np.arange(face_edges_xyz.shape[0], dtype=INT_DTYPE)
    node_x = face_edges_xyz[:, 0, 0]
    node_y = face_edges_xyz[:, 0, 1]
    node_z = face_edges_xyz[:, 0, 2]
    return pole_point_inside_polygon(pole, nodes_idx, node_x, node_y, node_z)


@njit(cache=True)
def pole_point_inside_polygon(pole, nodes_idx, node_x, node_y, node_z):
    """Determines if a pole point is inside this polygon (the face formed by these nodes).

    pole : int
        1 for North pole, -1 for South pole
    nodes_idx : np.ndarray, shape (n_nodes_in_this_face,)
        Node indices (within node_x, node_y, node_z) for precisely all nodes in this face.
        Likely from `face_node_connectivity[fidx][:n_nodes_per_face[fidx]]`.
    node_x, node_y, node_z : np.ndarray, shape (n_nodes_total,)
        Cartesian coordinates of all nodes.
        (This method only uses the values at indices indicated by nodes_idx.)
    """
    # The idea is to pick a point outside the polygon, draw an edge from there to `pole`
    # and count the number of intersections between that edge and the polygon's edges.
    # The `pole` is inside the polygon if and only if the number of intersections is odd.
    # For fully-north-hemisphere faces and fully-south-hemisphere faces it is easy to pick
    # such a point; just pick the opposite pole.
    # For faces crossing the equator, split the test into two pieces, picking the opposite
    # pole for each piece. (This is a hand-waving explanation but the geometry works out!)

    if pole != 1 and pole != -1:
        raise ValueError("Pole must be 1 (North) or -1 (South)")
        # (numba complains about f-strings, so don't put `pole` value in message.)

    pole_z = 1.0 * pole

    # 1: fully in North hemisphere; -1: fully in South hemisphere; 0: polygon crosses equator
    location = _classify_polygon_location(nodes_idx, node_z)

    if (location == 1 and pole == -1) or (location == -1 and pole == 1):
        return False

    elif location == -1 or location == 1:
        intersection_count = _check_pole_ref_edge_intersection(
            pole_z, nodes_idx, node_x, node_y, node_z, hemisphere_filter=0
        )
        return (intersection_count % 2) != 0

    elif location == 0:  # Equator
        north_intersections = _check_pole_ref_edge_intersection(
            1.0, nodes_idx, node_x, node_y, node_z, hemisphere_filter=1
        )
        south_intersections = _check_pole_ref_edge_intersection(
            -1.0, nodes_idx, node_x, node_y, node_z, hemisphere_filter=-1
        )

        return ((north_intersections + south_intersections) % 2) != 0

    else:
        # (location will always be 1, -1, or 0 from _classify_polygon_location,
        #  so it should always be handled by cases above.)
        raise AssertionError(
            "Internal coding/implementation error: invalid `location`."
        )


@njit(cache=True)
def _classify_polygon_location(nodes_idx, node_z):
    """Classify location of this polygon relative to the North and South hemispheres.
    Returns 1 (-1) if fully in North (South) hemisphere, else 0 (crosses equator).

    nodes_idx : np.ndarray, shape (n_nodes_in_this_face,)
        Node indices (within node_z) for precisely all nodes in this face.
    node_z : np.ndarray, shape (n_nodes_total,)
        Cartesian z-coordinates of all nodes.
    """
    n_nodes = len(nodes_idx)
    north = 0
    south = 0
    for idx in nodes_idx:
        z = node_z[idx]
        if z > 0:
            north += 1
        elif z < 0:
            south += 1
    if north == n_nodes:
        return 1  # North
    elif south == n_nodes:
        return -1  # South
    else:
        return 0  # Crosses equator


@njit(cache=True)
def _check_pole_ref_edge_intersection(
    pole_z,
    nodes_idx,
    node_x,
    node_y,
    node_z,
    hemisphere_filter=0,
):
    """Check the number of intersections of the reference edge with the given edges.
    The reference edge's first point MUST be the North or South pole.

    Parameters
    ----------
    pole_z : float
        z-coordinate of the pole (1.0 for North, -1.0 for South)
    nodes_idx : np.ndarray, shape (n_nodes_in_this_face,)
        Node indices (within node_x, node_y, node_z) for precisely all nodes in this face.
    node_x, node_y, node_z : np.ndarray, shape (n_nodes_total,)
        Cartesian coordinates of all nodes.
    hemisphere_filter : 0, 1, or -1
        Optional filter to include only some of the edges.
        If 0, include all edges. This is the default.
        If 1, only include edges which are at least partially in the North hemisphere.
        If -1, only include edges which are fully in the South hemisphere.

    Returns
    -------
    int
        Count of intersections, or 1 if the pole lies on an edge of the polygon.
    """
    pole_point_xyz = (0.0, 0.0, pole_z)
    REFERENCE_POINT_EQUATOR_XYZ = (1.0, 0.0, 0.0)
    ref_edge_xyz = (pole_point_xyz, REFERENCE_POINT_EQUATOR_XYZ)
    n_nodes = len(nodes_idx)  # number of nodes in this face
    max_i_node = n_nodes - 1

    intersection_count = 0

    for i in range(n_nodes):
        i1 = nodes_idx[i]
        i2 = nodes_idx[i + 1] if i < max_i_node else nodes_idx[0]
        if hemisphere_filter != 0 and not _edge_in_hemisphere(
            (node_z[i1], node_z[i2]), hemisphere_filter
        ):
            continue
        n1_xyz = (node_x[i1], node_y[i1], node_z[i1])
        n2_xyz = (node_x[i2], node_y[i2], node_z[i2])
        edge_xyz = (n1_xyz, n2_xyz)

        intersections_i = gca_gca_intersection(ref_edge_xyz, edge_xyz)
        # (Always 2 length-3 tuples; NaNs represent "no intersection point")

        if math.isfinite(intersections_i[0][0]):
            pointA = intersections_i[0]
            if _numba_allclose3(pointA, pole_point_xyz, atol=ERROR_TOLERANCE):
                return (
                    1  # the pole intersects with this edge! Exit early, for efficiency.
                )
            if intersection_count == 0:
                # allocate array to store intersection points (allocate inside
                # the loop for efficiency; many faces will have zero intersections.)
                max_intersections = n_nodes * 2
                intersection_points = np.empty((max_intersections, 3), dtype=np.float64)
            intersection_points[intersection_count] = pointA
            intersection_count += 1

            if math.isfinite(intersections_i[1][0]):
                # There's a 2nd intersection point!
                pointB = intersections_i[1]
                if _numba_allclose3(pointB, pole_point_xyz, atol=ERROR_TOLERANCE):
                    return 1  # the pole intersects with this edge! Exit early, for efficiency.
                intersection_points[intersection_count] = pointB
                intersection_count += 1

    if intersection_count == 0:
        return 0

    unique_intersection_points = _unique_points(
        intersection_points[:intersection_count], tolerance=ERROR_TOLERANCE
    )
    unique_count = unique_intersection_points.shape[0]

    # If there's only one unique intersection point, check if it matches any edge nodes
    if unique_count == 1:
        intersection_point = unique_intersection_points[0]
        for i in range(n_nodes):
            i1 = nodes_idx[i]
            i2 = nodes_idx[i + 1] if i < max_i_node else nodes_idx[0]
            if hemisphere_filter != 0 and not _edge_in_hemisphere(
                (node_z[i1], node_z[i2]), hemisphere_filter
            ):
                continue
            n1_xyz = (node_x[i1], node_y[i1], node_z[i1])
            n2_xyz = (node_x[i2], node_y[i2], node_z[i2])

            if _numba_allclose3(
                intersection_point, n1_xyz, atol=ERROR_TOLERANCE
            ) or _numba_allclose3(intersection_point, n2_xyz, atol=ERROR_TOLERANCE):
                return 0

    return unique_count


@njit(cache=True)
def _edge_in_hemisphere(edge_z, hemisphere):
    """returns whether the edge with these z coords falls in the given hemisphere.
    Convention: equator-crossing edges are treated as falling in the North hemisphere.
    (This convention ensures such edges are not dropped entirely, during
    _check_pole_ref_edge_intersection.)
    Edges fully on the equator (z=0 for both nodes) fall in neither hemisphere.

    edge_z : iterable of 2 floats
        z coordinates of the edge's two endpoints
    hemisphere : -1 or 1
        -1 for South hemisphere, 1 for North hemisphere
    """
    za, zb = edge_z
    north = za > 0 or zb > 0
    if hemisphere == 1:
        return north
    elif hemisphere == -1:
        return (not north) and (za < 0 or zb < 0)
    else:
        raise ValueError("hemisphere must be 1 (North) or -1 (South)")


def _construct_boundary_edge_indices(edge_face_connectivity):
    """Index the missing edges on a partial grid with holes, that is a region
    of the grid that is not covered by any geometry."""

    # If an edge only has one face saddling it than the mesh has holes in it
    edge_with_holes = np.where(edge_face_connectivity[:, 1] == INT_FILL_VALUE)[0]
    return edge_with_holes


def stereographic_projection(lon, lat, central_lon, central_lat):
    """Projects a point on the surface of the sphere to a plane using stereographic projection

    Parameters
    ----------
    lon: np.ndarray
        Longitude coordinates of point
    lat: np.ndarray
        Latitude coordinate of point
    central_lon: np.ndarray
        Central longitude of projection
    central_lat: np.ndarray
        Central latitude of projection
    Returns
    -------
    x: np.ndarray
        2D x coordinate of projected point
    y: np.ndarray
        2D y coordinate of projected point
    """

    # Convert to radians
    lon = np.deg2rad(lon)
    lat = np.deg2rad(lat)
    central_lon = np.deg2rad(central_lon)
    central_lat = np.deg2rad(central_lat)

    # Calculate constant used for calculation
    k = 2.0 / (
        1.0
        + np.sin(central_lat) * np.sin(lat)
        + np.cos(central_lat) * np.cos(lat) * np.cos(lon - central_lon)
    )

    # Calculate the x and y coordinates
    x = k * np.cos(lat) * np.sin(lon - central_lon)
    y = k * (
        np.cos(central_lat) * np.sin(lat)
        - np.sin(central_lat) * np.cos(lat) * np.cos(lon - central_lon)
    )

    return x, y


def inverse_stereographic_projection(x, y, central_lon, central_lat):
    """Projects a point on a plane to the surface of the sphere using stereographic projection

    Parameters
    ----------
    x: np.ndarray
        2D x coordinates of point
    y: np.ndarray
        2D y coordinate of point
    central_lon: np.ndarray
        Central longitude of projection
    central_lat: np.ndarray
        Central latitude of projection
    Returns
    -------
    lon: np.ndarray
        Longitude of projected point
    lat: np.ndarray
        Latitude of projected point
    """

    # If x and y are zero, the lon and lat will also be zero

    if x == 0 and y == 0:
        return 0, 0

    # Convert to radians
    central_lat = np.deg2rad(central_lat)

    # Calculate constants used for calculation
    p = np.sqrt(x**2 + y**2)

    c = 2 * np.arctan(p / 2)

    # Calculate the lon and lat of the coordinate
    lon = central_lon + np.arctan2(
        x * np.sin(c),
        p * np.cos(central_lat) * np.cos(c) - y * np.sin(central_lat) * np.sin(c),
    )

    lat = np.arcsin(
        np.cos(c) * np.sin(central_lat) + ((y * np.sin(c) * central_lat) / p)
    )

    return lon, lat


def _populate_max_face_radius(grid):
    """Populates `max_face_radius`"""

    face_node_connectivity = grid.face_node_connectivity.values

    node_x = grid.node_x.values
    node_y = grid.node_y.values
    node_z = grid.node_z.values

    face_x = grid.face_x.values
    face_y = grid.face_y.values
    face_z = grid.face_z.values

    face_radii2 = _compute_face_radii(
        face_node_connectivity,
        node_x,
        node_y,
        node_z,
        face_x,
        face_y,
        face_z,
        squared=True,
        # (square root below, instead of on every face, for efficiency)
    )
    return np.sqrt(np.max(face_radii2))


@parallel_njit
def _compute_face_radii(
    face_node_connectivity: np.ndarray,
    node_x: np.ndarray,
    node_y: np.ndarray,
    node_z: np.ndarray,
    face_x: np.ndarray,
    face_y: np.ndarray,
    face_z: np.ndarray,
    squared: bool = False,
) -> np.ndarray:
    """return the radius of each face, defined as
    the maximum distance from the face center to any of its nodes.

    squared: bool
        whether to return squared radius instead (default False).
        squared = True option slightly improves efficiency if can compare values
        before taking the square root, such as in calculating max_face_radius.
    """
    n_faces, n_max_nodes = face_node_connectivity.shape
    # workspace to hold the max squared-distance for each face
    max2_per_face = np.empty(n_faces, dtype=np.float64)

    # parallel outer loop
    for i in prange(n_faces):
        fx = face_x[i]
        fy = face_y[i]
        fz = face_z[i]

        # track the max squared distance for this face
        face_max2 = 0.0

        # loop over all possible node slots
        for j in range(n_max_nodes):
            idx = face_node_connectivity[i, j]
            if idx == INT_FILL_VALUE:
                continue
            dx = node_x[idx] - fx
            dy = node_y[idx] - fy
            dz = node_z[idx] - fz
            d2 = dx * dx + dy * dy + dz * dz
            face_max2 = max(face_max2, d2)

        max2_per_face[i] = face_max2

    if squared:
        return max2_per_face
    else:
        return np.sqrt(max2_per_face)


@njit(cache=True)
def haversine_distance(lon_a, lat_a, lon_b, lat_b):
    """Calculates the haversine distance between two points.

    Parameters
    ----------
    lon_a : np.float64
        The longitude of the first point
    lat_a : np.float64
        The latitude of the first point
    lon_b : np.float64
        The longitude of the second point
    lat_b : np.float64
        The latitude of the second point

    Returns
    -------
    distance :  np.float64
        The distance between the two points
    """

    # Differences in latitudes and longitudes
    dlat = lat_b - lat_a
    dlon = lon_b - lon_a

    # Haversine formula
    equation_in_sqrt = (np.sin(dlat / 2) ** 2) + np.cos(lat_a) * np.cos(lat_b) * (
        np.sin(dlon / 2) ** 2
    )
    distance = 2 * np.arcsin(np.sqrt(equation_in_sqrt))

    # Return the gotten distance
    return distance


@njit(cache=True)
def barycentric_coordinates_cartesian(polygon_xyz, point_xyz):
    """
    Compute the barycentric coordinates of a point inside a convex polygon, using cartesian coordinates.

    Parameters
    ----------
    polygon_xyz: np.array
        Cartesian coordinates of the polygon nodes
    point_xyz: np.array
        Cartesian coordinates of the point.

    Examples
    --------
    A spherical triangle with a vertex on each axis, and the point at its centre:

    >>> import numpy as np
    >>> polygon_xyz = np.array(
    ...     [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]], dtype=np.float64
    ... )
    >>> point_xyz = np.array([1.0, 1.0, 1.0]) / np.sqrt(3)
    >>> weights, nodes = barycentric_coordinates_cartesian(polygon_xyz, point_xyz)
    >>> weights
    array([0.33333333, 0.33333333, 0.33333333])
    >>> nodes
    array([0, 1, 2])

    A quadrilateral around the north pole, evaluated at the pole:

    >>> polygon_xyz = np.array(
    ...     [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [-1.0, 0.0, 0.0], [0.0, -1.0, 0.0]]
    ... )
    >>> weights, nodes = barycentric_coordinates_cartesian(
    ...     polygon_xyz, np.array([0.0, 0.0, 1.0])
    ... )
    >>> weights
    array([0.25, 0.25, 0.25, 0.25])

    Returns
    -------
    weights: np.ndarray
        Barycentric coordinates corresponding to each vertex in the triangle.
    nodes: np.ndarray
        Indices of which nodes of the polygon form the triangle containing the point
    """

    n = len(polygon_xyz)

    # If the polygon is a triangle, we can use the `triangle_line_intersection` algorithm to calculate the weights
    if n == 3:
        # Assign an empty array of size 3 to hold final weights
        weights = np.zeros(3, dtype=np.float64)

        # Calculate the weights
        triangle_weights = _triangle_line_intersection(
            triangle=polygon_xyz, point=point_xyz
        )

        # Using the results, store the weights
        weights[0] = 1 - triangle_weights[1] - triangle_weights[2]
        weights[1] = triangle_weights[1]
        weights[2] = triangle_weights[2]

        # Since all the nodes of the triangle were used, return all 3 nodes
        nodes = np.array([0, 1, 2])

        return weights, nodes

    # If the polygon is a quadrilateral, instead use the `newton_quadrilateral` algorithm to calculate the weights
    elif n == 4:
        # Assign an empty array of size 4 to hold final weights
        weights = np.zeros(4, dtype=np.float64)

        # Calculate the weights
        quadrilateral_weights = _newton_quadrilateral(
            quadrilateral=polygon_xyz, point=point_xyz
        )

        # Using the results, store the weights
        weights[0] = (
            1.0
            - quadrilateral_weights[0]
            - quadrilateral_weights[1]
            + quadrilateral_weights[0] * quadrilateral_weights[1]
        )
        weights[1] = quadrilateral_weights[0] * (1.0 - quadrilateral_weights[1])
        weights[2] = quadrilateral_weights[0] * quadrilateral_weights[1]
        weights[3] = quadrilateral_weights[1] * (1.0 - quadrilateral_weights[0])

        # Since all the nodes of the quadrilateral were used, return all 4 nodes
        nodes = np.array([0, 1, 2, 3])

        return weights, nodes

    # For polygons of any other shape, break it into triangles,
    # find the triangle containing the point,
    # and use`triangle_line_intersection` algorithm to calculate the weights
    else:
        for i in range(n - 2):
            # Get the three points of the triangle
            node_0, node_1, node_2 = (
                polygon_xyz[0],
                polygon_xyz[i + 1],
                polygon_xyz[i + 2],
            )

            node_x = np.array([node_0[0], node_1[0], node_2[0]], dtype=np.float64)
            node_y = np.array([node_0[1], node_1[1], node_2[1]], dtype=np.float64)
            node_z = np.array([node_0[2], node_1[2], node_2[2]], dtype=np.float64)
            nodes_idx = np.array([0, 1, 2])

            # Check to see if the point lies within the current triangle
            contains_point = _point_in_face(
                point_xyz, nodes_idx, node_x, node_y, node_z
            )

            # If the point is in the current triangle, get the weights for that triangle
            if contains_point:
                # Create an empty array of size 3 to hold weights
                weights = np.zeros(3, dtype=np.float64)

                # Create the triangle
                triangle = np.zeros((3, 3), dtype=np.float64)
                triangle[0] = node_0
                triangle[1] = node_1
                triangle[2] = node_2

                # Calculate the weights
                triangle_weights = _triangle_line_intersection(
                    triangle=triangle,
                    point=point_xyz,
                )

                # Assign the weights based off the results
                weights[0] = 1 - triangle_weights[1] - triangle_weights[2]
                weights[1] = triangle_weights[1]
                weights[2] = triangle_weights[2]

                # Assign the current nodes as the nodes to return
                nodes = np.array([0, i + 1, i + 2])

                return weights, nodes

        raise ValueError(
            "Point does not reside in polygon, during "
            "barycentric_coordinates_cartesian(polygon_xyz, point_xyz)"
        )  # (can't do str(float) in numba --> can't include numbers here.)


@njit(cache=True)
def _triangle_line_intersection(triangle, point, threshold=1e12):
    """
    Compute interpolation coefficients for a point relative to a triangle.

    Parameters
    ----------
    triangle: np.array
        Cartesian coordinates for a triangle
    point: np.array
        Cartesian coordinates for a point within the triangle
    threshold: np.array
        Condition number threshold for warning

    Returns
    -------
    triangle_weights: np.array
        ``[t, b1, b2]``, the solution of ``t * point + b1 * v1 + b2 * v2 =
        point - node_0`` with ``v1``, ``v2`` the edges from the first node.
        ``b1`` and ``b2`` are the barycentric weights of the second and third
        node; the weight of the first node is ``1 - b1 - b2``.

    Examples
    --------
    >>> import numpy as np
    >>> tri_xyz = np.array([[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]])
    >>> point_xyz = np.array([0.0, 0.6, 0.8])
    >>> triangle_weights = _triangle_line_intersection(
    ...     triangle=tri_xyz, point=point_xyz
    ... )
    >>> triangle_weights
    array([0.28571429, 0.42857143, 0.57142857])

    Recover the weight of each node:

    >>> weights_t = np.zeros(3)
    >>> weights_t[0] = 1 - triangle_weights[1] - triangle_weights[2]
    >>> weights_t[1] = triangle_weights[1]
    >>> weights_t[2] = triangle_weights[2]
    >>> np.round(weights_t, 8)
    array([0.        , 0.42857143, 0.57142857])
    """

    # triangle: shape (3, 3), point: shape (3,)
    node_0 = triangle[0]
    node_1 = triangle[1]
    node_2 = triangle[2]

    # Construct matrix for barycentric interpolation
    v1 = node_1 - node_0
    v2 = node_2 - node_0
    v = point - node_0

    # Construct the matrix (columns: v1, v2, point - node_0)
    matrix = np.column_stack((point, v1, v2))

    # Estimate condition number (max column-sum norm)
    conditional_number = np.sum(np.abs(matrix), axis=0)

    # Compute inverse of matrix
    det = np.linalg.det(matrix)
    if np.abs(det) < 1e-12:
        # Singular matrix; return NaNs
        return np.full(3, np.nan)

    matrix_inv = np.linalg.inv(matrix)
    matrix_inv_column_sum = np.sum(np.abs(matrix_inv), axis=0)
    cond_est = np.max(conditional_number) * np.max(matrix_inv_column_sum)

    # Check conditioning
    if cond_est > threshold:
        # Still continue, but you might choose to return NaNs
        pass

    # Compute triangle weights
    triangle_weights = matrix_inv @ v

    return triangle_weights


@njit(cache=True)
def _newton_quadrilateral(quadrilateral, point, max_iterations=150):
    """
    Compute interpolation coefficients for a point relative to a quadrilateral.

    Parameters
    ----------
    quadrilateral: np.array
        Cartesian coordinates for a quadrilateral
    point: np.array
        Cartesian coordinates for a point within the triangle
    max_iterations: int
        Maximum number of Newton iterations

    Returns
    -------
    quadrilateral_weights: np.array
        ``[alpha, beta, gamma]``, the bilinear coordinates of ``point`` in the
        quadrilateral and the multiple of ``point`` that reaches its surface.

    Examples
    --------
    A quadrilateral around the north pole, evaluated at the pole:

    >>> import numpy as np
    >>> quad_xyz = np.array(
    ...     [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [-1.0, 0.0, 0.0], [0.0, -1.0, 0.0]]
    ... )
    >>> point_xyz = np.array([0.0, 0.0, 1.0])
    >>> quadrilateral_weights = _newton_quadrilateral(
    ...     quadrilateral=quad_xyz, point=point_xyz
    ... )
    >>> quadrilateral_weights
    array([0.5, 0.5, 1. ])

    Recover the weight of each node:

    >>> weights_q = np.zeros(4, dtype=np.float64)
    >>> weights_q[0] = (
    ...     1.0
    ...     - quadrilateral_weights[0]
    ...     - quadrilateral_weights[1]
    ...     + quadrilateral_weights[0] * quadrilateral_weights[1]
    ... )
    >>> weights_q[1] = quadrilateral_weights[0] * (1.0 - quadrilateral_weights[1])
    >>> weights_q[2] = quadrilateral_weights[0] * quadrilateral_weights[1]
    >>> weights_q[3] = quadrilateral_weights[1] * (1.0 - quadrilateral_weights[0])
    >>> weights_q
    array([0.25, 0.25, 0.25, 0.25])

    """
    # unpack nodes
    node_0 = quadrilateral[0]
    node_1 = quadrilateral[1]
    node_2 = quadrilateral[2]
    node_3 = quadrilateral[3]

    # precompute constant vectors
    A = node_0 - node_1 + node_2 - node_3
    B = node_1 - node_0
    C = node_3 - node_0
    D = point
    E = node_0 - point

    # unknowns [alpha, beta, gamma]
    weights = np.zeros(3, dtype=quadrilateral.dtype)

    for _ in range(max_iterations):
        dA = weights[0]
        dB = weights[1]
        dC = weights[2]

        value_at_x = np.empty(3, dtype=quadrilateral.dtype)
        for i in range(3):
            value_at_x[i] = dA * dB * A[i] + dA * B[i] + dB * C[i] + dC * D[i] + E[i]

        # check convergence
        norm2 = 0.0
        for i in range(3):
            norm2 += value_at_x[i] * value_at_x[i]
        if math.sqrt(norm2) < 1e-15:
            break

        # build Jacobian J[i,j]
        J = np.empty((3, 3), dtype=quadrilateral.dtype)
        for i in range(3):
            J[i, 0] = A[i] * dB + B[i]
            J[i, 1] = A[i] * dA + C[i]
            J[i, 2] = D[i]

        # compute det(J)
        det = (
            J[0, 0] * (J[1, 1] * J[2, 2] - J[1, 2] * J[2, 1])
            - J[0, 1] * (J[1, 0] * J[2, 2] - J[1, 2] * J[2, 0])
            + J[0, 2] * (J[1, 0] * J[2, 1] - J[1, 1] * J[2, 0])
        )

        # if singular (or nearly), bail out
        if abs(det) < MACHINE_EPSILON:
            break

        # adjugate / det
        invJ = np.empty((3, 3), dtype=quadrilateral.dtype)
        invJ[0, 0] = (J[1, 1] * J[2, 2] - J[1, 2] * J[2, 1]) / det
        invJ[0, 1] = -(J[0, 1] * J[2, 2] - J[0, 2] * J[2, 1]) / det
        invJ[0, 2] = (J[0, 1] * J[1, 2] - J[0, 2] * J[1, 1]) / det
        invJ[1, 0] = -(J[1, 0] * J[2, 2] - J[1, 2] * J[2, 0]) / det
        invJ[1, 1] = (J[0, 0] * J[2, 2] - J[0, 2] * J[2, 0]) / det
        invJ[1, 2] = -(J[0, 0] * J[1, 2] - J[0, 2] * J[1, 0]) / det
        invJ[2, 0] = (J[1, 0] * J[2, 1] - J[1, 1] * J[2, 0]) / det
        invJ[2, 1] = -(J[0, 0] * J[2, 1] - J[0, 1] * J[2, 0]) / det
        invJ[2, 2] = (J[0, 0] * J[1, 1] - J[0, 1] * J[1, 0]) / det

        # delta = invJ @ value_at_x
        delta = np.empty(3, dtype=quadrilateral.dtype)
        for i in range(3):
            delta[i] = (
                invJ[i, 0] * value_at_x[0]
                + invJ[i, 1] * value_at_x[1]
                + invJ[i, 2] * value_at_x[2]
            )

        # Newton update
        for i in range(3):
            weights[i] -= delta[i]

    return weights
