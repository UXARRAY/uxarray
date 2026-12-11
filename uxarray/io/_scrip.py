from collections.abc import Sequence
from typing import Any

import numpy as np
import polars as pl
import xarray as xr
from numba import njit

from uxarray.constants import INT_DTYPE, INT_FILL_VALUE
from uxarray.conventions import ugrid
from uxarray.errors import DimensionError, GridInvalidError
from uxarray.grid.connectivity import _replace_fill_values


def _values_in_degrees(data_array):
    """Return data_array's backing array, converting to degrees if necessary,
    i.e., if data_array.attrs["units"] in ["radians", "radian", "rad"].

    Parameters
    ----------
    data_array : xr.DataArray
        Array containing values to be extracted and converted to degrees.
        Values assumed to be in degrees already unless data_array.attrs["units"]
        is present and is one of ["radians", "radian", "rad"].

    Returns
    -------
    numpy.ndarray or dask.array.Array
        data_array's backing array (``.data``, so a lazily-opened array stays
        lazy), converted to degrees if necessary.
    """
    values = data_array.data
    units = data_array.attrs.get("units", "").lower()

    # Check if units indicate radians
    if units in ["radians", "radian", "rad"]:
        return np.rad2deg(values)

    # Otherwise assume degrees (or no units means degrees for SCRIP)
    return values


def _dedup_scrip_nodes_eager(corner_lon, corner_lat):
    """Find unique SCRIP corner coordinates using a NumPy lexicographic sort.

    This eager implementation is used whenever the corner arrays are not
    Dask-backed.

    Parameters
    ----------
    corner_lon, corner_lat : numpy.ndarray
        Flattened (``grid_size * grid_corners``,) corner coordinates.

    Returns
    -------
    unq_lon, unq_lat, unq_inv : numpy.ndarray
        Unique node coordinates in lexicographic ``(lon, lat)`` order and,
        for every input corner, the index into ``unq_lon``/``unq_lat`` of
        the node it maps to.
    """
    # Multi-key dedup by sorting, not by hashing.
    #
    # A Polars hash-join is the faster tool for this in general -- hashing is
    # O(N) against the O(N log N) of a sort, and that is why the join was
    # written here first. What it costs is space: the join must hold the
    # corner table, a hash table keyed on every row of it, and the joined
    # result, all live at the same time. np.lexsort trades the asymptotically
    # better time for a bounded, predictable footprint -- an argsort plus two
    # gathers, working on index arrays rather than building a new index
    # structure.
    #
    # That trade is worth taking here because a SCRIP corner table is the
    # largest thing in the file and the reason large meshes fail to open at
    # all: the mesh this was written for has 3.6 billion corner rows, where
    # "slower but it finishes" beats "faster if it fits". Measured on a
    # 4M-face / 48M-corner grid, peak RSS for the whole open is 13.9 GiB with
    # the join and 3.6 GiB with the sort, at roughly twice the wall time.
    #
    # np.unique(axis=0) is the third obvious spelling and is worse than
    # either: it builds an (n, 2) copy and compares rows as records.
    #
    # The dask path below keeps a hash-based shuffle instead, and should: it
    # never holds the whole table, so it is not paying the cost this sort
    # avoids. Sorting there measured *worse* -- 191 GiB against 118 GiB on the
    # 3.6-billion-row table -- because lexsort must materialize what the
    # shuffle deliberately streams.
    if corner_lon.shape[0] == 0:
        # A grid with no faces (e.g. an empty sub-grid of a multi-grid file)
        # has no nodes; the run detection below needs a first element.
        return corner_lon[:0], corner_lat[:0], np.empty(0, dtype=INT_DTYPE)

    order = np.lexsort((corner_lat, corner_lon))
    sorted_lon = corner_lon[order]
    sorted_lat = corner_lat[order]

    # First element of each run of equal (lon, lat) pairs.
    is_new = np.empty(order.shape[0], dtype=bool)
    is_new[0] = True
    np.logical_or(
        sorted_lon[1:] != sorted_lon[:-1],
        sorted_lat[1:] != sorted_lat[:-1],
        out=is_new[1:],
    )
    # NaN != NaN, so the comparison above makes every NaN corner (a decoded
    # _FillValue) its own node. Treat NaN as equal to NaN, as the dask path
    # does.
    if np.isnan(sorted_lon[-1]) or np.isnan(np.min(sorted_lat)):
        same_lon = (sorted_lon[1:] == sorted_lon[:-1]) | (
            np.isnan(sorted_lon[1:]) & np.isnan(sorted_lon[:-1])
        )
        same_lat = (sorted_lat[1:] == sorted_lat[:-1]) | (
            np.isnan(sorted_lat[1:]) & np.isnan(sorted_lat[:-1])
        )
        np.logical_not(same_lon & same_lat, out=is_new[1:])
        del same_lon, same_lat

    unq_lon = sorted_lon[is_new]
    unq_lat = sorted_lat[is_new]
    # Free the two full-length sorted copies before allocating the two
    # full-length id arrays below, so they are never live at the same time.
    del sorted_lon, sorted_lat

    # Running count of distinct pairs gives each sorted row its node id;
    # scattering through `order` puts those ids back in input order. Counted
    # in place.
    ids = np.cumsum(is_new, dtype=INT_DTYPE)
    del is_new
    ids -= 1
    unq_inv = np.empty_like(ids)
    unq_inv[order] = ids

    return unq_lon, unq_lat, unq_inv


@njit(cache=True, inline="always")
def _lt_nan_last(a, b):
    """``a < b`` in numpy's sort order, which places NaN after every number."""
    return a < b or (np.isnan(b) and not np.isnan(a))


@njit(cache=True, inline="always")
def _eq_nan(a, b):
    """``a == b``, except that NaN equals NaN, as it does in the dedup."""
    return a == b or (np.isnan(a) and np.isnan(b))


@njit(cache=True, nogil=True)
def _search_sorted_pairs(sorted_lon, sorted_lat, lon, lat, out):
    """Binary-search each ``(lon[i], lat[i])`` in a table sorted by (lon, lat).

    Writes the matching row of the table into ``out[i]``, or -1 if the pair
    is absent, and returns how many pairs were absent.
    """
    n = sorted_lon.shape[0]
    missing = 0
    for i in range(lon.shape[0]):
        x = lon[i]
        y = lat[i]
        lo = 0
        hi = n
        while lo < hi:
            mid = (lo + hi) // 2
            mid_lon = sorted_lon[mid]
            if _lt_nan_last(mid_lon, x) or (
                _eq_nan(mid_lon, x) and _lt_nan_last(sorted_lat[mid], y)
            ):
                lo = mid + 1
            else:
                hi = mid
        if lo < n and _eq_nan(sorted_lon[lo], x) and _eq_nan(sorted_lat[lo], y):
            out[i] = lo
        else:
            out[i] = -1
            missing += 1
    return missing


def _lookup_node_ids(lon_block, lat_block, lookup):
    """Map one block of corner coordinates to their unique-node ids.


    Parameters
    ----------
    lon_block, lat_block : numpy.ndarray
        One block of corner coordinates.
    lookup : tuple of numpy.ndarray
        ``(unq_lon, unq_lat)``, one entry per unique node, sorted
        lexicographically by (lon, lat) with NaN last

    Returns
    -------
    numpy.ndarray
    """
    unq_lon, unq_lat = lookup

    # A binary search per corner against the sorted table: O(block * log
    # n_unique), allocating nothing beyond the answer. A per-block hash join
    # looks like the O(block) choice, but it hashes the *table* side.
    #
    # Per lookup the search is the slower of the two -- 1.5x the hash join on
    # a 24M-corner production slice -- and it leans on the corner table being
    # spatially ordered, since consecutive searches then land in cache-warm
    # neighborhoods. That holds widely rather than by luck: a SCRIP corner
    # table is written in face order, and mesh generators number faces by
    # locality (lat-lon row-major, cubed-sphere panel order, MPAS space
    # filling curves), so consecutive faces share corners by construction.
    # Measured as the mean jump between consecutive lookups over the sorted
    # table, normalized by its length (1/3 is the random baseline): 0.0001 on
    # the CONUS RRM grid at five offsets, 0.0003 on a 74M-corner ESMF mesh,
    # 0.0007-0.0028 on regular lat-lon, 0.02-0.08 on MPAS SFC and FESOM.
    # Nothing tested came close to random, and randomizing the corners costs
    # the search 3x. Even then the join is only 2.1x ahead per lookup, which
    # the whole-open numbers swamp: the join rebuilds a hash table of every
    # unique node for each block, so the complete open is 2x slower and 5.2x
    # larger with it.
    ids = np.empty(lon_block.shape[0], dtype=INT_DTYPE)
    missing = _search_sorted_pairs(unq_lon, unq_lat, lon_block, lat_block, ids)

    # A corner absent from the unique table has no valid id. Catch it rather
    # than let the two halves of the dedup disagree silently.
    if missing:
        raise GridInvalidError(
            "a SCRIP corner is absent from the unique-node table; the dedup "
            "and the lookup disagree."
        )
    return ids


def _dedup_scrip_nodes_dask(corner_lon, corner_lat):
    """Find unique SCRIP corner coordinates without materializing the full
    corner table, for dask-backed corner arrays (i.e. the grid was opened
    with ``chunks=``).

    Real meshes share most corners between adjacent faces, so the set of
    *unique* nodes is far smaller than the full *corner* table (which has
    one row per face-corner, duplicated at every shared vertex). This
    exploits that:

    1. ``dask.dataframe``'s shuffle-based ``drop_duplicates`` finds the
       unique ``(lon, lat)`` pairs, processing the corner table
       partition-by-partition (spilling to disk as needed) rather than
       requiring it resident in memory all at once, as the Polars path
       does. Only this small unique-node table is computed eagerly here.
       The shuffle method is left to dask. An earlier version pinned it to
       "disk" on the strength of a 17.9 vs 12.1 GiB measurement, but that
       comparison was between dask's default and an explicit method, not
       between the two methods: the pin was set through ``dask.config``,
       which ``drop_duplicates`` overrides, so the "disk" arm of it was
       never actually a disk shuffle. Measured once the method is passed
       as an argument and so takes effect, disk loses on both axes -- on
       the full 300M-face/3.6B-corner CONUS RRM grid, disk ran 315.5 s at
       86.8 GiB against tasks' 249.1 s at 85.4 GiB, for byte-identical
       connectivity; at 12M faces locally, 2.71 s/7.01 GiB against
       2.25 s/6.54 GiB. Dask's own default matches tasks to within noise.
    2. The inverse index -- which unique node each of the (many) original
       corners maps to -- is built by broadcasting that small table back
       across the corner array's own blocks with ``map_blocks`` (not
       ``dask.dataframe.map_partitions``, whose output has unknown chunk
       sizes -- ``map_blocks`` preserves the input's known chunk structure
       exactly), and is returned as a dask array, not computed here. It
       stays lazy through the rest of ``_to_ugrid`` and is only
       materialized when something downstream (e.g. writing the grid to
       disk) actually needs it.

    Parameters
    ----------
    corner_lon, corner_lat : dask.array.Array
        Flattened (``grid_size * grid_corners``,) corner coordinates.

    Returns
    -------
    unq_lon, unq_lat : numpy.ndarray
        Unique node coordinates.
    unq_inv : dask.array.Array
        For every input corner, the index into ``unq_lon``/``unq_lat`` of
        the node it maps to.
    """
    import dask
    import dask.array as dask_array
    import dask.dataframe as dd

    coords = dask_array.stack([corner_lon, corner_lat], axis=1)
    ddf = dd.from_dask_array(coords, columns=["lon", "lat"])

    # A method the caller configured is passed through as an argument, since
    # drop_duplicates prefers an order-preserving shuffle and otherwise
    # overrides a dask.config setting rather than honoring it. With nothing
    # configured, dask chooses: its default matched the best measured method
    # at every scale tested, and it picks p2p under a distributed client.
    shuffle_method = dask.config.get("dataframe.shuffle.method", None)
    kwargs = {} if shuffle_method is None else {"shuffle_method": shuffle_method}

    unique_pairs = (
        ddf.drop_duplicates(subset=["lon", "lat"], keep="first", **kwargs)
        .compute()
        .reset_index(drop=True)
    )
    # Drop the parent DataFrame as soon as the two columns are extracted.
    # "Small" is relative: on a 226M-face grid the unique-node table is
    # 3.4 GiB, so holding it past its last use is not free.
    unq_lon = unique_pairs["lon"].to_numpy()
    unq_lat = unique_pairs["lat"].to_numpy()
    del unique_pairs

    # drop_duplicates returns the table in hash-partition order; the lookup
    # binary-searches it, so sort it once here. Sorting by (lon, lat) also
    # numbers the nodes exactly as the eager path does. Polars rather than
    # np.lexsort because it sorts on every core: the same order (NaN last),
    # 0.12 s against 2.5 s at 8M unique nodes, for no measurable extra peak.
    order = (
        pl.DataFrame({"lon": unq_lon, "lat": unq_lat})
        .select(pl.arg_sort_by("lon", "lat"))
        .to_series()
        .to_numpy()
    )
    unq_lon = unq_lon[order]
    unq_lat = unq_lat[order]
    del order

    # The same two arrays serve as node coordinates and as the lookup, so
    # the graph holds no extra copy of the unique-node table.
    unq_inv = dask_array.map_blocks(
        _lookup_node_ids,
        corner_lon,
        corner_lat,
        lookup=(unq_lon, unq_lat),
        dtype=INT_DTYPE,
    )

    return unq_lon, unq_lat, unq_inv


@njit(cache=True, nogil=True)
def _collapse_repeated_corners_inplace(face_nodes):
    """Numba kernel for :func:`_collapse_repeated_corners`; edits ``face_nodes``.

    Each row is compacted over its own prefix: an output slot is only written
    after the input slot at that position has been read, so no scratch copy of
    the row is needed.
    """
    n_face, n_corners = face_nodes.shape
    for i in range(n_face):
        # First pass: count distinct valid corners, leaving degenerate rows and
        # rows with nothing to collapse untouched.
        n_distinct = 0
        for c in range(n_corners):
            node = face_nodes[i, c]
            if node == INT_FILL_VALUE:
                continue
            repeat = False
            for e in range(c):
                if face_nodes[i, e] == node:
                    repeat = True
                    break
            if not repeat:
                n_distinct += 1
        if n_distinct < 3 or n_distinct == n_corners:
            continue

        # Second pass: pack the first occurrence of each corner to the left.
        count = 0
        for c in range(n_corners):
            node = face_nodes[i, c]
            if node == INT_FILL_VALUE:
                continue
            repeat = False
            for e in range(count):
                if face_nodes[i, e] == node:
                    repeat = True
                    break
            if not repeat:
                face_nodes[i, count] = node
                count += 1
        for c in range(count, n_corners):
            face_nodes[i, c] = INT_FILL_VALUE


def _collapse_repeated_corners(face_nodes, copy=True):
    """Turn SCRIP's repeated corners back into fill values.

    SCRIP has no fill value for corners, so a face with fewer than
    ``grid_corners`` vertices repeats one of them. Left in place each repeat reads
    as a real vertex, keeping the face full width and adding a zero-length edge.

    Duplicates are dropped keeping the first occurrence, so winding order survives
    and a closed ring (last corner repeating the first) collapses too. Slots that
    are already ``INT_FILL_VALUE`` (corners missing from the file) are padding,
    not vertices. A cell left with fewer than three distinct vertices is
    degenerate in the source file and is returned unchanged rather than packed
    into a one- or two-node face no polygon routine can use.

    Parameters
    ----------
    face_nodes : numpy.ndarray or dask.array.Array
        ``(n_face, n_max_face_nodes)`` node indices, with repeated corners. A
        dask array stays lazy; the collapse runs block by block.
    copy : bool, default=True
        For a NumPy ``INT_DTYPE`` input, ``False`` collapses it in place, saving
        a connectivity-sized copy when the caller owns the array. Dask blocks are
        always copied.

    Returns
    -------
    numpy.ndarray or dask.array.Array
        Connectivity with repeats replaced by ``INT_FILL_VALUE``, packed left.
    """
    import dask.array as dask_array

    def _collapse_block(block, copy=True):
        # The kernel works in place, and a dask block may be a view of its input.
        if copy:
            block = np.array(block, dtype=INT_DTYPE, order="C")
        else:
            block = np.ascontiguousarray(block, dtype=INT_DTYPE)
        _collapse_repeated_corners_inplace(block)
        return block

    if isinstance(face_nodes, dask_array.Array):
        # Rows are independent, but each must sit whole inside one block.
        return face_nodes.rechunk({1: -1}).map_blocks(_collapse_block, dtype=INT_DTYPE)
    return _collapse_block(face_nodes, copy=copy)


def _to_ugrid(in_ds, out_ds):
    """If input dataset (``in_ds``) file is an unstructured SCRIP file,
    function will reassign SCRIP variables to UGRID conventions in output file
    (``out_ds``).
    """

    source_dims_dict = {}

    # Check if any of imask, area or rank are present
    if any(key in in_ds for key in ["grid_imask", "grid_rank", "grid_area"]):
        # Create node_lon & node_lat variables from grid_corner_lat/lon
        # Turn latitude and longitude scrip arrays into 1D
        # Convert to degrees if needed
        corner_lat_raw = _values_in_degrees(in_ds["grid_corner_lat"]).ravel()
        corner_lon_raw = _values_in_degrees(in_ds["grid_corner_lon"]).ravel()

        # Import Dask only when this SCRIP path needs to distinguish lazy arrays;
        # importing it at module load noticeably slows ``import uxarray``.
        import dask.array as dask_array

        lat_lazy = isinstance(corner_lat_raw, dask_array.Array)
        lon_lazy = isinstance(corner_lon_raw, dask_array.Array)
        if lat_lazy or lon_lazy:
            # Lazily opened (chunks= was passed to open_grid): dedup without
            # ever materializing the full corner table. One variable can
            # already be in memory (e.g. a Dataset whose corner_lat was
            # .load()ed); give it the other's chunks, or map_blocks would pass
            # it whole to every block and pair corners with the wrong
            # latitudes.
            if not lat_lazy:
                corner_lat_raw = dask_array.from_array(
                    corner_lat_raw, chunks=corner_lon_raw.chunks
                )
            if not lon_lazy:
                corner_lon_raw = dask_array.from_array(
                    corner_lon_raw, chunks=corner_lat_raw.chunks
                )
            unq_lon, unq_lat, unq_inv = _dedup_scrip_nodes_dask(
                corner_lon_raw, corner_lat_raw
            )
        else:
            # Eagerly opened: unchanged Polars-based path.
            corner_lat = np.asarray(corner_lat_raw)
            corner_lon = np.asarray(corner_lon_raw)
            unq_lon, unq_lat, unq_inv = _dedup_scrip_nodes_eager(corner_lon, corner_lat)

        # Decoded missing corners are padding, not nodes of the face ring.
        valid_corners = np.isfinite(corner_lon_raw) & np.isfinite(corner_lat_raw)
        # Mark them with INT_FILL_VALUE directly: the collapse below skips fill
        # slots, and a -1 would survive it as a valid (wrapping) node index.
        unq_inv = np.where(valid_corners, unq_inv, INT_FILL_VALUE)
        # Reshape face nodes array into original shape for use in 'face_node_connectivity'
        unq_inv = np.reshape(unq_inv, (len(in_ds.grid_size), len(in_ds.grid_corners)))

        # Recover the real face sizes from the corners SCRIP repeats as padding
        # (np.where above allocated it, so the eager path can collapse in place).
        unq_inv = _collapse_repeated_corners(unq_inv, copy=False)

        # Create node_lon & node_lat
        out_ds[ugrid.NODE_COORDINATES[0]] = xr.DataArray(
            unq_lon, dims=[ugrid.NODE_DIM], attrs=ugrid.NODE_LON_ATTRS
        )

        out_ds[ugrid.NODE_COORDINATES[1]] = xr.DataArray(
            unq_lat, dims=[ugrid.NODE_DIM], attrs=ugrid.NODE_LAT_ATTRS
        )

        # Create face_lon & face_lat from grid_center_lat/lon
        # Convert to degrees if needed
        out_ds[ugrid.FACE_COORDINATES[0]] = xr.DataArray(
            _values_in_degrees(in_ds["grid_center_lon"]),
            dims=[ugrid.FACE_DIM],
            attrs=ugrid.FACE_LON_ATTRS,
        )

        out_ds[ugrid.FACE_COORDINATES[1]] = xr.DataArray(
            _values_in_degrees(in_ds["grid_center_lat"]),
            dims=[ugrid.FACE_DIM],
            attrs=ugrid.FACE_LAT_ATTRS,
        )

        # standardize fill values and data type face nodes. The padding here comes
        # from the NaN mask and the collapse above; SCRIP has no fill value of its
        # own.
        face_nodes = _replace_fill_values(
            xr.DataArray(data=unq_inv),
            original_fill=INT_FILL_VALUE,
            new_fill=INT_FILL_VALUE,
            new_dtype=INT_DTYPE,
        )

        # set the face nodes data compiled in "connect" section
        out_ds["face_node_connectivity"] = xr.DataArray(
            data=face_nodes.data,
            dims=ugrid.FACE_NODE_CONNECTIVITY_DIMS,
            attrs=ugrid.FACE_NODE_CONNECTIVITY_ATTRS,
        )

    else:
        raise NotImplementedError("Structured scrip files are not yet supported")

    # populate source dims
    source_dims_dict[in_ds["grid_center_lon"].dims[0]] = "n_face"

    return source_dims_dict


def _read_scrip(ext_ds):
    """Function to reassign lat/lon variables to node variables.

    Currently, supports unstructured SCRIP grid files following traditional SCRIP
    naming practices (grid_corner_lat, grid_center_lat, etc) and SCRIP files with
    UGRID conventions.

    Unstructured grid SCRIP files will have ``grid_rank=1`` and include variables
    ``grid_imask`` and ``grid_area`` in the dataset.

    More information on structured vs unstructured SCRIP files can be found here on the `Earth System Modeling Framework <https://earthsystemmodeling.org/docs/release/ESMF_6_2_0/ESMF_refdoc/node3.html>`_ website.

    Parameters
    ----------
    ext_ds : xarray.Dataset, required
        SCRIP datafile of interest

    Returns
    -------
    ds : xarray.Dataset
        ugrid aware :class:`xarray.Dataset`
    """
    ds = xr.Dataset()

    source_dims_dict = _to_ugrid(ext_ds, ds)

    return ds, source_dims_dict


def _encode_scrip(face_node_connectivity, node_lon, node_lat, face_areas):
    """Function to reassign UGRID formatted variables to SCRIP formatted
    variables.

    Currently, supports creating unstructured SCRIP grid files following traditional
    SCRIP naming practices (grid_corner_lat, grid_center_lat, etc).

    Unstructured grid SCRIP files typically have ``grid_rank=1`` and include variables
    ``grid_imask`` and ``grid_area`` in the dataset.

    More information on structured vs unstructured SCRIP files can be found here on the `Earth System Modeling Framework <https://earthsystemmodeling.org/docs/release/ESMF_6_2_0/ESMF_refdoc/node3.html>`_ website.

    Parameters
    ----------
    outfile : str
        Name of file to be created. Saved to working directory, or to
        specified location if full path to new file is provided.

    face_node_connectivity : xarray.DataArray
        Face-node connectivity. This variable should come from the ``Grid``
        object that calls this function

    node_lon : xarray.DataArray
        Nodes' x values. This variable should come from the ``Grid`` object
        that calls this function

    node_lat : xarray.DataArray
        Nodes' y values. This variable should come from the ``Grid`` object
        that calls this function

    face_areas : numpy.ndarray
        Face areas. This variable should come from the ``Grid`` object
        that calls this function

    Returns
    -------
    ds : xarray.Dataset
        Dataset to be returned by ``_encode_scrip``. The function returns
        the output dataset in SCRIP format for immediate use.
    """
    # Create empty dataset to put new scrip format data into
    ds = xr.Dataset()
    n_face = face_node_connectivity.shape[0]
    n_max_nodes = face_node_connectivity.shape[1]

    conn = face_node_connectivity.values.astype(INT_DTYPE)
    valid_nodes_mask = conn != INT_FILL_VALUE

    # SCRIP has no fill value for corners. A face with fewer than grid_corners
    # vertices is written as a degenerate polygon that repeats its last valid
    # corner. Writing NaN into the padded slots instead makes the reader dedupe
    # them into a phantom NaN node, which both inflates n_node and poisons the
    # node coordinates for every downstream geometry calculation.
    last_valid = np.maximum.accumulate(
        np.where(valid_nodes_mask, np.arange(n_max_nodes), 0), axis=1
    )
    padded_conn = np.take_along_axis(conn, last_valid, axis=1)

    reshp_lon = node_lon.values[padded_conn]
    reshp_lat = node_lat.values[padded_conn]

    # Add data to new scrip output file
    ds["grid_corner_lat"] = xr.DataArray(
        data=reshp_lat,
        dims=["grid_size", "grid_corners"],
        attrs={"units": "degrees"},
    )
    ds["grid_corner_lon"] = xr.DataArray(
        data=reshp_lon,
        dims=["grid_size", "grid_corners"],
        attrs={"units": "degrees"},
    )

    # Create Grid rank, always 1 for unstructured grids
    ds["grid_rank"] = xr.DataArray(data=[1], dims=["grid_rank"])

    # FIX: Correctly set grid_dims to the number of faces
    ds["grid_dims"] = xr.DataArray(data=[n_face], dims=["grid_rank"])

    # Create grid_imask representing active cells
    ds["grid_imask"] = xr.DataArray(data=np.ones(n_face, dtype=int), dims=["grid_size"])

    ds["grid_area"] = xr.DataArray(data=face_areas, dims=["grid_size"])

    # Calculate and create grid center lat/lon using helper function
    center_lat, center_lon = grid_center_lat_lon(ds)

    ds["grid_center_lon"] = xr.DataArray(data=center_lon, dims=["grid_size"])
    ds["grid_center_lat"] = xr.DataArray(data=center_lat, dims=["grid_size"])

    return ds


def grid_center_lat_lon(ds):
    """Using scrip file variables ``grid_corner_lat`` and ``grid_corner_lon``,
    calculates the ``grid_center_lat`` and ``grid_center_lon``.

    Parameters
    ----------
    ds : xarray.Dataset
        Dataset that contains ``grid_corner_lat`` and ``grid_corner_lon``
        data variables

    Returns
    -------
    center_lat : array-like
        The calculated center latitudes of the grid box based on the corner
        points. Preserves chunking when inputs are backed by Dask arrays.
    center_lon : array-like
        The calculated center longitudes of the grid box based on the corner
        points. Preserves chunking when inputs are backed by Dask arrays.
    """

    # Calculate and create grid center lat/lon
    scrip_corner_lon = ds["grid_corner_lon"]
    scrip_corner_lat = ds["grid_corner_lat"]

    # convert to radians
    rad_corner_lon = np.deg2rad(scrip_corner_lon)
    rad_corner_lat = np.deg2rad(scrip_corner_lat)

    # get nodes per face
    nodes_per_face = rad_corner_lat.shape[1]

    # geographic center of each cell
    x = np.sum(np.cos(rad_corner_lat) * np.cos(rad_corner_lon), axis=1) / nodes_per_face
    y = np.sum(np.cos(rad_corner_lat) * np.sin(rad_corner_lon), axis=1) / nodes_per_face
    z = np.sum(np.sin(rad_corner_lat), axis=1) / nodes_per_face

    center_lon = np.rad2deg(np.arctan2(y, x))
    center_lat = np.rad2deg(np.arctan2(z, np.sqrt(x**2 + y**2)))

    # Normalize negative longitudes without forcing eager computation
    center_lon = center_lon.where(center_lon >= 0, center_lon + 360)

    return center_lat.data, center_lon.data


def _detect_multigrid(ds: xr.Dataset) -> tuple[str, dict[str, dict[str, Any]]]:
    """Detect whether a dataset follows single-grid or multi-grid SCRIP format.

    Parameters
    ----------
    ds : xr.Dataset
        Dataset to inspect.

    Returns
    -------
    tuple
        A tuple of (format_type, grids_dict). ``format_type`` is either
        ``\"single_scrip\"`` or ``\"multi_scrip\"``. ``grids_dict`` maps grid
        names to their variable metadata when multi-grid files are detected.
    """

    # Quick exit for canonical single-grid SCRIP files
    if {"grid_corner_lat", "grid_corner_lon"}.issubset(set(ds.variables)):
        return "single_scrip", {"grid": {}}

    # Collect candidate grids from dimension names
    grids: dict[str, dict[str, Any]] = {}
    for dim_name in ds.dims:
        if dim_name.startswith("nc_"):
            info = grids.setdefault(dim_name[3:], {})
            info.setdefault("cell_dims", []).append(dim_name)
            info.setdefault("cell_dim", dim_name)
        elif dim_name.startswith("nv_"):
            grids.setdefault(dim_name[3:], {})["corner_dim"] = dim_name

    def _infer_corner_dim_from_dims(dims: Sequence[str]) -> str | None:
        for dim in dims:
            dim_lower = dim.lower()
            if dim_lower.startswith(("nv", "nvertex", "corner", "corn", "crn")):
                return dim
        return dims[-1] if dims else None

    def _update_grid_dim_metadata(info: dict[str, Any], dims: Sequence[str]) -> None:
        if not dims:
            return

        corner_dim = info.get("corner_dim")
        inferred_corner_dim = _infer_corner_dim_from_dims(dims)
        if corner_dim is None or corner_dim not in dims:
            corner_dim = inferred_corner_dim
        if corner_dim is not None:
            info["corner_dim"] = corner_dim

        cell_dims = [dim for dim in dims if dim != corner_dim]
        if not cell_dims:
            cell_dims = list(dims)

        info["cell_dims"] = list(cell_dims)
        info["cell_dim"] = cell_dims[0]

    corner_lat_suffixes = {"cla", "corner_lat", "cornlat"}
    corner_lon_suffixes = {"clo", "corner_lon", "cornlon"}
    center_lat_suffixes = {"center_lat", "cenlat", "gclat", "clat"}
    center_lon_suffixes = {"center_lon", "cenlon", "gclon", "clon"}

    # Parse OASIS-style <grid>.<var> names
    for var_name in ds.data_vars:
        if "." not in var_name:
            continue
        grid_name, suffix = var_name.split(".", 1)
        info = grids.setdefault(grid_name, {})
        suffix_lower = suffix.lower()

        if suffix_lower in corner_lat_suffixes:
            info["corner_lat"] = var_name
            dims = ds[var_name].dims
            if len(dims) >= 2:
                _update_grid_dim_metadata(info, dims)
        elif suffix_lower in corner_lon_suffixes:
            info["corner_lon"] = var_name
            dims = ds[var_name].dims
            if len(dims) >= 2:
                _update_grid_dim_metadata(info, dims)
        elif suffix_lower in center_lat_suffixes:
            info["center_lat"] = var_name
        elif suffix_lower in center_lon_suffixes:
            info["center_lon"] = var_name

    # Keep only grids that have the required corner variables
    parsed_grids = {
        name: meta
        for name, meta in grids.items()
        if "corner_lat" in meta and "corner_lon" in meta
    }

    if parsed_grids:
        return "multi_scrip", parsed_grids

    return "single_scrip", {}


def _resolve_cell_dims(
    metadata: dict[str, Any],
    data_dims: Sequence[str],
    corner_dim: str | None = None,
) -> list[str]:
    """Determine which dimensions describe cells for a grid variable."""

    dims_from_meta = metadata.get("cell_dims")
    cell_dims: list[str] = []
    if isinstance(dims_from_meta, (list, tuple)):
        cell_dims = [dim for dim in dims_from_meta if dim in data_dims]
    elif "cell_dim" in metadata and metadata["cell_dim"] in data_dims:
        cell_dims = [metadata["cell_dim"]]
    if not cell_dims:
        cell_dims = [dim for dim in data_dims]

    if corner_dim is not None:
        cell_dims = [dim for dim in cell_dims if dim != corner_dim]

    if not cell_dims:
        cell_dims = [dim for dim in data_dims if dim != corner_dim]

    if not cell_dims:
        raise DimensionError("Unable to determine cell dimensions for grid variable.")

    return cell_dims


def _stack_cell_dims(
    data_array: xr.DataArray, cell_dims: Sequence[str], new_dim: str
) -> xr.DataArray:
    """Stack one or more cell dimensions into a single new dimension."""

    dims_in_array = [dim for dim in cell_dims if dim in data_array.dims]
    if not dims_in_array:
        if new_dim in data_array.dims:
            return data_array
        raise DimensionError(
            f"Unable to stack dimensions {cell_dims}; none are present in {data_array.dims}"
        )

    if len(dims_in_array) == 1:
        dim = dims_in_array[0]
        if dim == new_dim:
            return data_array
        return data_array.rename({dim: new_dim})

    stacked = data_array.stack({new_dim: dims_in_array})
    # Remove MultiIndex so grid_size behaves like a standard dimension
    stacked = stacked.reset_index(new_dim, drop=True)
    # Ensure the new dimension is the leading axis for consistency
    remaining_dims = [dim for dim in stacked.dims if dim != new_dim]
    return stacked.transpose(new_dim, *remaining_dims)


def _extract_single_grid(
    ds: xr.Dataset, grid_name: str, metadata: dict[str, Any]
) -> xr.Dataset:
    """Extract a single grid from a multi-grid SCRIP dataset.

    Parameters
    ----------
    ds : xr.Dataset
        The source multi-grid dataset.
    grid_name : str
        Name of the grid to extract.
    metadata : dict
        Mapping that describes the variable and dimension names for the grid.

    Returns
    -------
    xr.Dataset
        Dataset encoded in standard SCRIP single-grid format.
    """

    if "corner_lat" not in metadata or "corner_lon" not in metadata:
        raise GridInvalidError(f"Grid '{grid_name}' is missing corner variables.")

    corner_lat = ds[metadata["corner_lat"]]
    corner_lon = ds[metadata["corner_lon"]]

    dims = list(corner_lat.dims)
    if len(dims) < 2:
        raise DimensionError(
            f"Corner variable for grid '{grid_name}' must be at least 2D."
        )

    corner_dim = metadata.get("corner_dim", dims[-1])
    cell_dims = _resolve_cell_dims(metadata, dims, corner_dim)

    grid_corner_lat = _stack_cell_dims(corner_lat, cell_dims, "grid_size")
    grid_corner_lon = _stack_cell_dims(corner_lon, cell_dims, "grid_size")

    if corner_dim != "grid_corners":
        grid_corner_lat = grid_corner_lat.rename({corner_dim: "grid_corners"})
        grid_corner_lon = grid_corner_lon.rename({corner_dim: "grid_corners"})

    # Convert to degrees if needed and create copies with correct units
    grid_corner_lat_values = _values_in_degrees(grid_corner_lat)
    grid_corner_lon_values = _values_in_degrees(grid_corner_lon)

    result = xr.Dataset()
    result["grid_corner_lat"] = xr.DataArray(
        grid_corner_lat_values, dims=grid_corner_lat.dims, attrs={"units": "degrees"}
    )
    result["grid_corner_lon"] = xr.DataArray(
        grid_corner_lon_values, dims=grid_corner_lon.dims, attrs={"units": "degrees"}
    )

    n_cells = grid_corner_lat.sizes["grid_size"]

    # Center coordinates: use supplied variables if available, otherwise compute
    center_lat = metadata.get("center_lat")
    center_lon = metadata.get("center_lon")

    computed_lat_lon = None

    if center_lat and center_lat in ds:
        stacked_lat = _stack_cell_dims(
            ds[center_lat],
            _resolve_cell_dims(metadata, ds[center_lat].dims),
            "grid_size",
        )
        center_lat_da = xr.DataArray(
            _values_in_degrees(stacked_lat),
            dims=["grid_size"],
            attrs={"units": "degrees"},
        )
    else:
        if computed_lat_lon is None:
            computed_lat_lon = grid_center_lat_lon(result)
        center_lat_da = xr.DataArray(
            computed_lat_lon[0], dims=["grid_size"], attrs={"units": "degrees"}
        )

    if center_lon and center_lon in ds:
        stacked_lon = _stack_cell_dims(
            ds[center_lon],
            _resolve_cell_dims(metadata, ds[center_lon].dims),
            "grid_size",
        )
        center_lon_da = xr.DataArray(
            _values_in_degrees(stacked_lon),
            dims=["grid_size"],
            attrs={"units": "degrees"},
        )
    else:
        if computed_lat_lon is None:
            computed_lat_lon = grid_center_lat_lon(result)
        center_lon_da = xr.DataArray(
            computed_lat_lon[1], dims=["grid_size"], attrs={"units": "degrees"}
        )

    result["grid_center_lat"] = center_lat_da
    result["grid_center_lon"] = center_lon_da

    # Provide minimal auxiliary variables required by the reader
    result["grid_imask"] = xr.DataArray(
        np.ones(n_cells, dtype=np.int32), dims=["grid_size"]
    )
    result["grid_dims"] = xr.DataArray(
        np.array([n_cells], dtype=np.int32), dims=["grid_rank"]
    )

    # Provide a placeholder grid area to satisfy downstream checks
    result["grid_area"] = xr.DataArray(
        np.ones(n_cells, dtype=np.float64), dims=["grid_size"]
    )

    result.attrs.update(ds.attrs)
    result.attrs["grid_name"] = grid_name

    return result
