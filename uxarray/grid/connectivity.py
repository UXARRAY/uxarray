import warnings

import numpy as np
import xarray as xr
from numba import njit, prange

from uxarray.constants import ERROR_TOLERANCE, INT_DTYPE, INT_FILL_VALUE
from uxarray.conventions import ugrid
from uxarray.errors import GridInvalidError
from uxarray.grid.utils import (
    _build_pair_index,
    _count_unique_in_bucket,
    _search_bucket,
    _sort_bucket,
)
from uxarray.utils.parallel import parallel_njit


def close_face_nodes(face_node_connectivity, n_face, n_max_face_nodes):
    """Closes (``face_node_connectivity``) by inserting the first node index
    after the last non-fill-value node.

    Parameters
    ----------
    face_node_connectivity : np.ndarray
        Connectivity array for constructing a face from its nodes
    n_face : constant
        Number of faces
    n_max_face_nodes : constant
        Max number of nodes that compose a face

    Returns
    ----------
    closed : ndarray
        Closed (padded) face_node_connectivity

    Example
    ----------
    Given face nodes with shape [2 x 5]
        [0, 1, 2, 3, FILL_VALUE]
        [4, 5, 6, 7, 8]
    Pads them to the following with shape [2 x 6]
        [0, 1, 2, 3, 0, FILL_VALUE]
        [4, 5, 6, 7, 8, 4]
    """

    # padding to shape [n_face, n_max_face_nodes + 1]
    closed = np.ones((n_face, n_max_face_nodes + 1), dtype=INT_DTYPE) * INT_FILL_VALUE

    # set all non-paded values to original face nodee values
    closed[:, :-1] = face_node_connectivity.copy()

    # instance of first fill value
    first_fv_idx_2d = np.argmax(closed == INT_FILL_VALUE, axis=1)

    # 2d to 1d index for np.put()
    first_fv_idx_1d = first_fv_idx_2d + ((n_max_face_nodes + 1) * np.arange(0, n_face))

    # column of first node values
    first_node_value = face_node_connectivity[:, 0].copy()

    # insert first node column at occurrence of first fill value
    np.put(closed.ravel(), first_fv_idx_1d, first_node_value)

    return closed


def _replace_fill_values(grid_var, original_fill, new_fill, new_dtype=None):
    """Replaces all instances of the current fill value (``original_fill``) in
    (``grid_var``) with (``new_fill``) and converts to the dtype defined by
    (``new_dtype``)

    Parameters
    ----------
    grid_var : xr.DataArray
        Grid variable to be modified
    original_fill : constant
        Original fill value used in (``grid_var``)
    new_fill : constant
        New fill value to be used in (``grid_var``)
    new_dtype : np.dtype, optional
        New data type to convert (``grid_var``) to

    Returns
    -------
    grid_var : xr.DataArray
        Modified DataArray with updated fill values and dtype
    """

    # Identify fill value locations
    if original_fill is not None and np.isnan(original_fill):
        # For NaN fill values
        fill_val_idx = grid_var.isnull()
        # Temporarily replace NaNs with a placeholder if dtype conversion is needed
        if new_dtype is not None and np.issubdtype(new_dtype, np.floating):
            grid_var = grid_var.fillna(0.0)
        else:
            # Choose an appropriate placeholder for non-floating types
            grid_var = grid_var.fillna(new_fill)
    else:
        # For non-NaN fill values
        fill_val_idx = grid_var == original_fill

    # Convert to the new data type if specified
    if new_dtype is not None and new_dtype != grid_var.dtype:
        grid_var = grid_var.astype(new_dtype)

    # Validate that the new_fill can be represented in the new_dtype
    if new_dtype is not None:
        if np.issubdtype(new_dtype, np.integer):
            int_min = np.iinfo(new_dtype).min
            int_max = np.iinfo(new_dtype).max
            if not (int_min <= new_fill <= int_max):
                raise ValueError(
                    f"New fill value: {new_fill} not representable by integer dtype: {new_dtype}"
                )
        elif np.issubdtype(new_dtype, np.floating):
            if not (
                np.isnan(new_fill)
                or (np.finfo(new_dtype).min <= new_fill <= np.finfo(new_dtype).max)
            ):
                raise ValueError(
                    f"New fill value: {new_fill} not representable by float dtype: {new_dtype}"
                )
        else:
            raise ValueError(f"Data type {new_dtype} not supported for grid variables")

    grid_var = grid_var.where(~fill_val_idx, new_fill)

    return grid_var


def _populate_n_nodes_per_face(grid):
    """Constructs the connectivity variable (``n_nodes_per_face``) and stores
    it within the internal (``Grid._ds``) and through the attribute
    (``Grid.n_nodes_per_face``)."""

    n_nodes_per_face = xr.apply_ufunc(
        _build_n_nodes_per_face,
        grid.face_node_connectivity,
        input_core_dims=[[ugrid.N_MAX_FACE_NODES_DIM]],
        dask="parallelized",
        output_dtypes=[INT_DTYPE],
    )

    # add to internal dataset
    grid._ds["n_nodes_per_face"] = xr.DataArray(
        data=n_nodes_per_face.data,
        dims=ugrid.N_NODES_PER_FACE_DIMS,
        attrs=ugrid.N_NODES_PER_FACE_ATTRS,
    )


@njit(cache=True, nogil=True)
def _build_n_nodes_per_face(face_nodes):
    """Constructs ``n_nodes_per_face``, which contains the number of non-fill-
    value nodes for each face in ``face_node_connectivity``"""

    n_face, n_max_face_nodes = face_nodes.shape
    n_nodes_per_face = np.empty(n_face, dtype=INT_DTYPE)
    for i in range(n_face):
        c = 0
        for j in range(n_max_face_nodes):
            if face_nodes[i, j] != INT_FILL_VALUE:
                c += 1
        n_nodes_per_face[i] = c
    return n_nodes_per_face


def _populate_edge_node_connectivity(grid):
    """Constructs the UGRID connectivity variable (``edge_node_connectivity``)
    and stores it within the internal (``Grid._ds``) and through the attribute
    (``Grid.edge_node_connectivity``)."""

    # Both variables written by this pass are numbered in the constructed edge order, so
    # check if face_edge_connectivity is already defined (probably a rare situation)

    if "face_edge_connectivity" in grid._ds:
        warnings.warn(
            "Constructing ``edge_node_connectivity`` on a grid that already has "
            "a ``face_edge_connectivity``, possibly from the original file. "
            "Constructed edges are numbered in lexicographic order by node pair, "
            "which may not match the original order of the edges that ``face_edge_connectivity`` "
            "was indexed by."
        )

    # This is in lieu of an xarray equivalent to `da.compute(a, b)`. We traverse the
    # grid once to gather both variables, possibly as chunks if dask is enabled
    computed = xr.Dataset(
        {
            "face_nodes": grid.face_node_connectivity.variable,
            "n_nodes_per_face": grid.n_nodes_per_face.variable,
        }
    ).compute()

    edge_nodes, face_edges = _build_edge_node_connectivity(
        computed.face_nodes.data, computed.n_nodes_per_face.data, grid.n_node
    )

    grid._ds["edge_node_connectivity"] = xr.DataArray(
        edge_nodes,
        dims=ugrid.EDGE_NODE_CONNECTIVITY_DIMS,
        attrs=ugrid.EDGE_NODE_CONNECTIVITY_ATTRS,
    )

    grid._ds["face_edge_connectivity"] = xr.DataArray(
        face_edges,
        dims=ugrid.FACE_EDGE_CONNECTIVITY_DIMS,
        attrs=ugrid.FACE_EDGE_CONNECTIVITY_ATTRS,
    )


@njit(cache=True, inline="always")
def _canonical_half_edge(face_node_connectivity, face_idx, local_idx, n_edges):
    """The ``(low, high)`` node pair of the half edge leaving face slot ``local_idx``,
    wrapping back to slot 0 after ``n_edges``."""
    start_node = face_node_connectivity[face_idx, local_idx]
    end_node = face_node_connectivity[face_idx, (local_idx + 1) % n_edges]

    if start_node > end_node:
        return end_node, start_node
    return start_node, end_node


@njit(cache=True)
def _count_half_edges_per_node(face_node_connectivity, n_nodes_per_face, n_node):
    """Bucket offsets keyed on each half edge's lower node: bucket ``a`` will occupy
    ``[bucket_offset[a], bucket_offset[a + 1])``."""
    bucket_offset = np.zeros(n_node + 1, dtype=INT_DTYPE)

    for face_idx in range(face_node_connectivity.shape[0]):
        n_edges = n_nodes_per_face[face_idx]
        for local_idx in range(n_edges):
            node_a, _ = _canonical_half_edge(
                face_node_connectivity, face_idx, local_idx, n_edges
            )
            bucket_offset[node_a + 1] += 1

    for n in range(n_node):
        bucket_offset[n + 1] += bucket_offset[n]

    return bucket_offset


@njit(cache=True)
def _scatter_half_edges(
    face_node_connectivity, n_nodes_per_face, bucket_offset, n_half_edge
):
    """Fills every bucket with its half edges, leaving ``bucket_offset`` as it found it.

    Each half edge is identified by ``half_edge_slot``, its flattened position
    ``face_idx * n_max_face_nodes + local_idx`` in the face node connectivity, and keyed on
    ``end_node``, the higher of its two nodes."""
    n_max_face_nodes = face_node_connectivity.shape[1]

    half_edge_slot = np.empty(n_half_edge, dtype=INT_DTYPE)
    end_node = np.empty(n_half_edge, dtype=INT_DTYPE)

    for face_idx in range(face_node_connectivity.shape[0]):
        n_edges = n_nodes_per_face[face_idx]
        for local_idx in range(n_edges):
            node_a, node_b = _canonical_half_edge(
                face_node_connectivity, face_idx, local_idx, n_edges
            )

            slot = bucket_offset[node_a]
            half_edge_slot[slot] = face_idx * n_max_face_nodes + local_idx
            end_node[slot] = node_b
            bucket_offset[node_a] = slot + 1

    # The scatter left each entry at its bucket's end, i.e. one slot right of where the
    # convention above wants it. One backward pass puts it back.
    for n in range(bucket_offset.shape[0] - 1, 0, -1):
        bucket_offset[n] = bucket_offset[n - 1]
    bucket_offset[0] = 0

    return half_edge_slot, end_node


@njit(cache=True)
def _emit_bucket_edges(
    end_node,
    half_edge_slot,
    bucket_start,
    bucket_end,
    node_a,
    first_edge_idx,
    edge_node_connectivity,
    face_edge_flat,
):
    """Numbers a sorted bucket's unique edges from ``first_edge_idx`` and points each of its
    half edges at the edge it belongs to."""
    edge_idx = first_edge_idx - 1
    previous_end_node = INT_FILL_VALUE

    for i in range(bucket_start, bucket_end):
        if end_node[i] != previous_end_node:
            # Duplicate half edges are adjacent, so a new key starts a new edge
            edge_idx += 1
            edge_node_connectivity[edge_idx, 0] = node_a
            edge_node_connectivity[edge_idx, 1] = end_node[i]
            previous_end_node = end_node[i]

        face_edge_flat[half_edge_slot[i]] = edge_idx


@parallel_njit
def _build_edge_node_connectivity(face_node_connectivity, n_nodes_per_face, n_node):
    """Constructs the ``edge_node_connectivity`` variable, which represents the indices of the two nodes that make up
    each edge. Additionally, the ``face_edge_connectivity`` is derived during construction,  which represents the
    indices of the edges that make up each face.

    Each edge is stored as an ascending ``(node_a, node_b)`` pair, and the edges are numbered in lexicographic
    order of that pair.

    Every half edge is bucketed on its lower node, each bucket is sorted on its higher node, and the duplicates
    that this makes adjacent are then collapsed into one edge apiece.

    Parameters
    ----------
    face_node_connectivity : np.ndarray
        Face Node Connectivity
    n_nodes_per_face : np.ndarray
        Number of nodes/edges per face
    n_node : int
        Total number of nodes, used as the number of buckets for the counting sort

    Returns
    -------
    edge_node_connectivity : np.ndarray
        Edge Node Connectivity with shape (n_edge, 2)
    face_edge_connectivity : np.ndarray
        Face Edge Connectivity with shape (n_face, n_max_face_edges)

    """
    # ``np.full`` rather than ``np.full_like``, which would inherit a Fortran-ordered
    # prototype's layout and make the flat view below unobtainable
    face_edge_connectivity = np.full(
        face_node_connectivity.shape, INT_FILL_VALUE, dtype=INT_DTYPE
    )

    n_half_edge = np.sum(n_nodes_per_face)

    if n_half_edge == 0:
        return np.empty((0, 2), dtype=INT_DTYPE), face_edge_connectivity

    bucket_offset = _count_half_edges_per_node(
        face_node_connectivity, n_nodes_per_face, n_node
    )
    half_edge_slot, end_node = _scatter_half_edges(
        face_node_connectivity, n_nodes_per_face, bucket_offset, n_half_edge
    )

    # Sort each bucket and count its unique edges while the bucket is in cache. Buckets are
    # disjoint, so this runs one bucket per thread.
    unique_per_bucket = np.empty(n_node, dtype=INT_DTYPE)
    for n in prange(n_node):
        bucket_start = bucket_offset[n]
        bucket_end = bucket_offset[n + 1]

        _sort_bucket(end_node, half_edge_slot, bucket_start, bucket_end - bucket_start)
        unique_per_bucket[n] = _count_unique_in_bucket(
            end_node, bucket_start, bucket_end
        )

    # Hand each bucket the edge index its first unique edge takes, so the emit below can run
    # one bucket per thread as well
    edge_offset = np.empty(n_node + 1, dtype=INT_DTYPE)
    n_edge = 0
    for n in range(n_node):
        edge_offset[n] = n_edge
        n_edge += unique_per_bucket[n]
    edge_offset[n_node] = n_edge

    edge_node_connectivity = np.empty((n_edge, 2), dtype=INT_DTYPE)
    face_edge_flat = face_edge_connectivity.reshape(-1)

    for n in prange(n_node):
        _emit_bucket_edges(
            end_node,
            half_edge_slot,
            bucket_offset[n],
            bucket_offset[n + 1],
            n,
            edge_offset[n],
            edge_node_connectivity,
            face_edge_flat,
        )

    return edge_node_connectivity, face_edge_connectivity


def _populate_edge_face_connectivity(grid):
    """Constructs the UGRID connectivity variable (``edge_node_connectivity``)
    and stores it within the internal (``Grid._ds``) and through the attribute
    (``Grid.edge_node_connectivity``)."""
    edge_faces = _build_edge_face_connectivity(
        grid.face_edge_connectivity.values, grid.n_nodes_per_face.values, grid.n_edge
    )

    grid._ds["edge_face_connectivity"] = xr.DataArray(
        data=edge_faces,
        dims=ugrid.EDGE_FACE_CONNECTIVITY_DIMS,
        attrs=ugrid.EDGE_FACE_CONNECTIVITY_ATTRS,
    )


@njit(cache=True, nogil=True)
def _build_edge_face_connectivity(face_edges, n_nodes_per_face, n_edge):
    """Helper for (``edge_faces``) construction."""
    edge_faces = np.full((n_edge, 2), INT_FILL_VALUE, dtype=INT_DTYPE)

    for face_idx, (cur_face_edges, n_edges) in enumerate(
        zip(face_edges, n_nodes_per_face)
    ):
        # obtain all the edges that make up a face (excluding fill values)
        edges = cur_face_edges[:n_edges]
        for edge_idx in edges:
            if edge_faces[edge_idx, 0] == INT_FILL_VALUE:
                edge_faces[edge_idx, 0] = face_idx
            else:
                edge_faces[edge_idx, 1] = face_idx

    return edge_faces


def _populate_face_edge_connectivity(grid):
    """Constructs the UGRID connectivity variable (``face_edge_connectivity``)
    and stores it within the internal (``Grid._ds``) and through the attribute
    (``Grid.face_edge_connectivity``)."""

    if "edge_node_connectivity" not in grid._ds:
        # Constructing the edges derives this variable in the same pass
        _populate_edge_node_connectivity(grid)
        return

    # In lieu of an xarray equivalent to `da.compute(a, b)`, we can batch these variables as
    # an xarray Dataset and re-extract after graph traversal.
    computed = xr.Dataset(
        {
            "face_nodes": grid.face_node_connectivity.variable,
            "n_nodes_per_face": grid.n_nodes_per_face.variable,
            "edge_nodes": grid.edge_node_connectivity.variable,
        }
    ).compute()

    face_edges = _build_face_edge_connectivity(
        computed.face_nodes.data,
        computed.n_nodes_per_face.data,
        computed.edge_nodes.data,
        grid.n_node,
    )

    grid._ds["face_edge_connectivity"] = xr.DataArray(
        face_edges,
        dims=ugrid.FACE_EDGE_CONNECTIVITY_DIMS,
        attrs=ugrid.FACE_EDGE_CONNECTIVITY_ATTRS,
    )


@parallel_njit
def _build_face_edge_connectivity(
    face_node_connectivity, n_nodes_per_face, edge_node_connectivity, n_node
):
    """Constructs the ``face_edge_connectivity`` variable, which represents the indices of the edges that make up
    each face, by looking each face's edges up in an existing ``edge_node_connectivity``. The edges keep the
    numbering they arrived with.

    Edges are bucketed on their lower node so that each of a face's edges can be found by a binary search of one
    bucket. Edges already in the canonical order that :func:`_build_edge_node_connectivity` emits are bucketed
    without being sorted again.

    Parameters
    ----------
    face_node_connectivity : np.ndarray
        Face Node Connectivity
    n_nodes_per_face : np.ndarray
        Number of nodes/edges per face
    edge_node_connectivity : np.ndarray
        Edge Node Connectivity with shape (n_edge, 2), in any order or orientation
    n_node : int
        Total number of nodes, used as the number of buckets

    Returns
    -------
    face_edge_connectivity : np.ndarray
        Face Edge Connectivity with shape (n_face, n_max_face_edges). Edges of a face that are absent from
        ``edge_node_connectivity`` are left as ``INT_FILL_VALUE``, as are the padding slots of a face with
        fewer than ``n_max_face_edges`` edges.

    """
    face_edge_connectivity = np.full(
        face_node_connectivity.shape, INT_FILL_VALUE, dtype=INT_DTYPE
    )

    bucket_offset, end_node, edge_id = _build_pair_index(edge_node_connectivity, n_node)

    for face_idx in prange(face_node_connectivity.shape[0]):
        n_edges = n_nodes_per_face[face_idx]
        for local_idx in range(n_edges):
            node_a, node_b = _canonical_half_edge(
                face_node_connectivity, face_idx, local_idx, n_edges
            )
            face_edge_connectivity[face_idx, local_idx] = _search_bucket(
                end_node,
                edge_id,
                bucket_offset[node_a],
                bucket_offset[node_a + 1],
                node_b,
            )

    return face_edge_connectivity


def _rows_with_repeated_node(face_node_connectivity):
    """Boolean mask of the rows in which some node index appears more than once,
    ignoring ``INT_FILL_VALUE`` padding."""
    ordered = np.sort(face_node_connectivity, axis=1)
    return (
        (ordered[:, 1:] == ordered[:, :-1]) & (ordered[:, 1:] != INT_FILL_VALUE)
    ).any(axis=1)


def _collapse_repeated_face_corners(
    face_node_connectivity,
    canonical_values=None,
    row_offset=0,
    raise_on_nonconsecutive=True,
):
    """Collapse consecutive (cyclically) repeated corners in each face row.

    A face stored with one of its corners repeated is really a smaller face.
    This happens in two ways:

    - Remapping two originally-distinct, now-coincident corners of the same
      face to a single canonical node, e.g. a quad (A, P, P, B) at a merged
      pole -- a triangle stored as a 4-column row with one corner repeated.
    - SCRIP, which has no fill value for corners, pads a short face by
      repeating one of its corners.

    Either way the row is packed back down, (A, P, B, FILL), so it is treated
    as the face it actually is. ``INT_FILL_VALUE`` slots are padding wherever
    they sit in the row. Rows with fewer than three distinct corners are left
    unchanged: some SCRIP/OASIS grids intentionally encode collapsed pole rows.

    Parameters
    ----------
    face_node_connectivity : np.ndarray
        ``(n_face, n_max_face_nodes)`` corner indices, padded with
        ``INT_FILL_VALUE``.
    canonical_values : np.ndarray, optional
        1-D array of the canonical node indices that absorbed a duplicate
        during coincident-node merging. Only rows containing one of them are
        inspected, since no other row can have gained a repeat from the remap.
        ``None`` inspects every row that repeats a node.
    row_offset : int, default=0
        Global index of the first row, used only so the error message names
        the right face when called on one dask block.
    raise_on_nonconsecutive : bool, default=True
        Whether a row whose repeated corner is not adjacent to its twin, e.g.
        a bowtie (A, B, A, C), raises ``GridInvalidError``. ``False`` leaves
        the row unchanged.

    Returns
    -------
    np.ndarray
        The input is never modified in place. A modified copy is returned if
        any row changed, otherwise the input object itself.
    """
    if canonical_values is None:
        affected_rows = np.flatnonzero(_rows_with_repeated_node(face_node_connectivity))
    elif len(canonical_values) == 0:
        return face_node_connectivity
    else:
        affected_rows = np.flatnonzero(
            np.isin(face_node_connectivity, canonical_values).any(axis=1)
        )
    if len(affected_rows) == 0:
        return face_node_connectivity

    face_node_connectivity = face_node_connectivity.copy()
    for row_index in affected_rows:
        row = face_node_connectivity[row_index]
        valid = row != INT_FILL_VALUE
        n_valid = int(valid.sum())
        if n_valid <= 1:
            continue

        corners = row[valid]
        keep = corners != np.roll(corners, 1)
        compacted = corners[keep]
        n_distinct = len(np.unique(compacted))
        if n_distinct < 3:
            # Some SCRIP/OASIS grids intentionally encode collapsed pole rows.
            # Leave those rows unchanged rather than turning a valid file into
            # a construction error; downstream code already handles them.
            continue
        if n_distinct != len(compacted):
            if not raise_on_nonconsecutive:
                continue
            raise GridInvalidError(
                f"Face {row_offset + row_index} has nonconsecutive repeated corners after "
                "coincident-node merging."
            )
        if keep.all():
            continue

        new_row = np.full_like(row, INT_FILL_VALUE)
        new_row[: len(compacted)] = compacted
        face_node_connectivity[row_index] = new_row

    return face_node_connectivity


def _canonicalize_block(block, lookup, canonical_values, block_info=None):
    """Canonicalize one block of node-index connectivity.

    Parameters
    ----------
    block : np.ndarray
        ``(n_rows, n_cols)`` node indices padded with ``INT_FILL_VALUE``.
    lookup : np.ndarray
        ``(n_node,)`` array where ``lookup[i]`` is the canonical node for ``i``.
    canonical_values : np.ndarray or None
        See ``_collapse_repeated_face_corners``. ``None`` skips the collapse.
    block_info : dict, optional
        Supplied by ``map_blocks``; gives the global row offset of ``block``.

    Returns
    -------
    np.ndarray
        A new array with the same shape and dtype as ``block``.
    """
    # Copy so the in-place remap below does not modify the caller's array.
    out = np.array(block, copy=True)
    valid = out != INT_FILL_VALUE
    out[valid] = lookup[out[valid]]
    if canonical_values is not None:
        row_offset = block_info[0]["array-location"][0][0] if block_info else 0
        out = _collapse_repeated_face_corners(out, canonical_values, row_offset)
    return out


def _canonicalize_connectivity(connectivity, lookup, canonical_values=None):
    """Remap node indices through ``lookup`` and, if ``canonical_values`` is
    given, collapse repeated face corners.

    Both steps are row-local, so dask-backed connectivity is processed
    blockwise and stays lazy with its row chunking preserved.

    ``connectivity`` may be any 2-D node-index connectivity (numpy or dask),
    but ``canonical_values`` should only be passed for
    ``face_node_connectivity``, since the collapse treats rows as closed
    rings. See ``_canonicalize_block`` for ``lookup`` and ``canonical_values``.
    Returns an array of the same type and shape; the input is not modified.
    """
    if not hasattr(connectivity, "map_blocks"):
        return _canonicalize_block(np.asarray(connectivity), lookup, canonical_values)

    import dask

    # A row must not be split across blocks for the corner collapse.
    if connectivity.ndim == 2 and connectivity.numblocks[1] > 1:
        connectivity = connectivity.rechunk({1: -1})
    # Delayed so each array is stored once in the graph, not once per block.
    return connectivity.map_blocks(
        _canonicalize_block,
        dask.delayed(lookup),
        None if canonical_values is None else dask.delayed(canonical_values),
        meta=np.array((), dtype=connectivity.dtype),
    )


# node-index-valued connectivity: safe to remap element-wise in place
_NODE_INDEX_CONNECTIVITY_TO_REMAP = ("face_node_connectivity", "node_node_connectivity")

# connectivity derived from (and referencing) node indices, but whose rows must stay
# unique (e.g. edge_node_connectivity) -- dropped rather than remapped, so the
# existing lazy `@property` getters rebuild them cleanly from the corrected
# face_node_connectivity instead of leaving phantom duplicate rows behind.
_DERIVED_CONNECTIVITY_TO_INVALIDATE = (
    "edge_node_connectivity",
    "face_edge_connectivity",
    "edge_face_connectivity",
    "face_face_connectivity",
    "node_edge_connectivity",
    "node_face_connectivity",
)

# Formats whose node list is generated internally as an already-unique set.
# File formats are not listed: even when their usual layout stores shared
# vertices once, malformed or nonstandard files can still contain coincidences.
_SPECS_WITHOUT_COINCIDENT_NODES = frozenset({"HEALPix"})


def _spec_guarantees_unique_nodes(source_grid_spec):
    """Whether ``source_grid_spec`` names a format that cannot have coincident
    nodes, so the search may be skipped outright.

    Unknown or absent specs answer False: the search is the safe default, and a
    format is only listed here once its node layout has been shown to make
    duplicates impossible.
    """
    return source_grid_spec in _SPECS_WITHOUT_COINCIDENT_NODES


def _merge_coincident_grid_ds_nodes(
    grid_ds, tolerance=ERROR_TOLERANCE, return_duplicate_map=False
):
    """Canonicalize coincident (within ``tolerance``) node indices in a raw grid
    dataset's connectivity, before it is wrapped in a ``Grid``.

    Per issue #865, node coordinate/data arrays are left untouched -- only
    connectivity references to coincident nodes are remapped to a single canonical
    (lowest-indexed) node. Note this differs from TempestRemap and MOAB, which
    delete the redundant nodes and renumber; keeping them preserves round-trip
    fidelity and leaves node-centered data index-aligned, at the cost of leaving
    unreferenced coordinates behind (see ``_live_node_indices``).
    """
    from uxarray.grid.validation import _coincident_node_canonical_indices

    if "face_node_connectivity" not in grid_ds:
        return (grid_ds, {}) if return_duplicate_map else grid_ds

    # Only the 1-D node coordinates are loaded for the spatial search. Dask-backed
    # connectivity is remapped blockwise below, so the corner table stays lazy.
    if "node_lon" in grid_ds and "node_lat" in grid_ds:
        # One graph execution for both coordinates, not one each.
        coords = grid_ds[["node_lon", "node_lat"]].compute()
        lon_rad = np.deg2rad(np.asarray(coords["node_lon"].values, dtype=np.float64))
        lat_rad = np.deg2rad(np.asarray(coords["node_lat"].values, dtype=np.float64))
        # On the dask path these are the only degree copies; drop them first.
        del coords
        n_node = len(lon_rad)
        finite = np.isfinite(lon_rad)
        finite &= np.isfinite(lat_rad)
        if finite.all():
            finite = None
        else:
            referenced = grid_ds["face_node_connectivity"].values
            referenced = referenced[referenced != INT_FILL_VALUE]
            if np.any(~finite[referenced]):
                raise ValueError(
                    "Referenced node XYZ coordinates must contain only finite values."
                )
            del referenced
        # Unused non-finite node coordinates are retained for data alignment, but
        # stay out of the spatial search and map to themselves.
        canonical = _coincident_node_canonical_indices(
            lonlat_rad=(lon_rad, lat_rad), tolerance=tolerance, finite=finite
        )
        del lon_rad, lat_rad, finite
    elif {"node_x", "node_y", "node_z"} <= set(grid_ds.variables):
        points_xyz = np.column_stack(
            (
                grid_ds["node_x"].values,
                grid_ds["node_y"].values,
                grid_ds["node_z"].values,
            )
        ).astype(np.float64, copy=False)
        if not np.isfinite(points_xyz).all():
            raise ValueError("Node XYZ coordinates must contain only finite values.")
        norms = np.hypot(np.hypot(points_xyz[:, 0], points_xyz[:, 1]), points_xyz[:, 2])
        if np.any(norms == 0.0):
            # Cartesian face-vertex inputs may use the origin in a planar
            # geometry, where spherical coincidence matching is not defined.
            return (grid_ds, {}) if return_duplicate_map else grid_ds
        points_xyz /= norms[:, np.newaxis]
        del norms
        n_node = points_xyz.shape[0]
        canonical = _coincident_node_canonical_indices(points_xyz, tolerance)
        del points_xyz
    else:
        # Defensive: Grid construction validates minimum UGRID (node_lon,
        # node_lat, face_node_connectivity) before reaching here, so this is
        # unreachable on that path. Return unchanged rather than raising, so
        # foreign datasets without coordinates round-trip untouched, but warn
        # so a caller never mistakes "not merged" for "no duplicates".
        warnings.warn(
            "Coincident nodes were not merged: the dataset has neither "
            "node_x/node_y/node_z nor node_lon/node_lat, so node locations are "
            "unknown. Connectivity is returned unchanged and may still "
            "reference coincident nodes.",
            RuntimeWarning,
        )
        return (grid_ds, {}) if return_duplicate_map else grid_ds

    moved = canonical != np.arange(n_node, dtype=INT_DTYPE)
    duplicate_node_map = {
        INT_DTYPE(index): INT_DTYPE(canonical[index]) for index in np.flatnonzero(moved)
    }
    if not duplicate_node_map:
        # No coincident nodes: return ``grid_ds`` untouched. Everything below --
        # the ``_NODE_INDEX_CONNECTIVITY_TO_REMAP`` remap, the face-ring collapse
        # and the ``_DERIVED_CONNECTIVITY_TO_INVALIDATE`` drop -- only runs when
        # duplicates were actually found.
        return (grid_ds, {}) if return_duplicate_map else grid_ds

    grid_ds = grid_ds.copy(deep=False)

    lookup = canonical
    absorbed = np.zeros(n_node, dtype=bool)
    absorbed[canonical[moved]] = True
    canonical_values = np.flatnonzero(absorbed)

    for name in _NODE_INDEX_CONNECTIVITY_TO_REMAP:
        if name not in grid_ds:
            continue
        # Why only face_node_connectivity is collapsed. The remap can make two
        # entries of a row identical wherever a row referenced both a duplicate
        # and its canonical node. The three groups of node-index connectivity
        # differ in what that means:
        #
        # 1. face_node_connectivity is a closed ring, so a repeat changes the
        #    geometry: a quad (A, P, P, B) at a merged pole is really the
        #    triangle (A, P, B) and must be stored as such, or area, bounds and
        #    edge construction all see a zero-length side. Hence the collapse.
        # 2. node_node_connectivity is an unordered neighbor list padded with
        #    fill, not a ring. A repeat there is a redundant listing that names
        #    the same neighbor twice; it does not change what the row means, and
        #    cyclic collapsing would be the wrong operation for it (dedup would
        #    be). UXarray cannot construct this variable, so it only exists when
        #    read from a file, and nothing downstream consumes it.
        # 3. Everything in _DERIVED_CONNECTIVITY_TO_INVALIDATE (edge_node,
        #    face_edge, edge_face, face_face, node_edge, node_face) is dropped a
        #    few lines below and rebuilt lazily from the corrected rings, so a
        #    repeat introduced by the remap never survives.
        collapse = canonical_values if name == "face_node_connectivity" else None
        grid_ds[name] = grid_ds[name].copy(
            data=_canonicalize_connectivity(grid_ds[name].data, lookup, collapse)
        )

    for name in _DERIVED_CONNECTIVITY_TO_INVALIDATE:
        if name in grid_ds:
            grid_ds = grid_ds.drop_vars(name)

    if "n_edge" in grid_ds.dims:
        grid_ds = grid_ds.drop_dims("n_edge")

    if "n_nodes_per_face" in grid_ds:
        grid_ds = grid_ds.drop_vars("n_nodes_per_face")

    if return_duplicate_map:
        return grid_ds, duplicate_node_map
    return grid_ds


def _populate_node_face_connectivity(grid):
    """Constructs the UGRID connectivity variable (``node_face_connectivity``)
    and stores it within the internal (``Grid._ds``) and through the attribute
    (``Grid.node_face_connectivity``)."""

    node_faces, _n_max_faces_per_node = _build_node_face_connectivity(
        grid.face_node_connectivity.values, grid.n_node
    )

    grid._ds["node_face_connectivity"] = xr.DataArray(
        node_faces,
        dims=ugrid.NODE_FACE_CONNECTIVITY_DIMS,
        attrs=ugrid.NODE_FACE_CONNECTIVITY_ATTRS,
    )


def _build_node_face_connectivity(face_nodes, n_node):
    """Builds the `Grid.node_faces_connectivity`: integer DataArray of size
    (n_node, n_max_faces_per_node) (optional) A DataArray of indices indicating
    faces that are neighboring each node.

    This function converts the face-node connectivity data into a sparse matrix, and then constructs the node-face
    connectivity by iterating over each node in the mesh and retrieving the set of neighboring faces.

    Raises
    ------
    RuntimeError
        If the Mesh object does not contain a 'face_node_connectivity' variable.
    """

    node_face_conn = {node_i: [] for node_i in range(n_node)}
    for face_i, nodes in enumerate(face_nodes):
        for node_i in nodes:
            if node_i != INT_FILL_VALUE:
                node_face_conn[node_i].append(face_i)

    n_max_node_faces = -1
    for face_indicies in node_face_conn.values():
        n_max_node_faces = max(n_max_node_faces, len(face_indicies))

    node_face_connectivity = np.full(
        (n_node, n_max_node_faces), INT_FILL_VALUE, dtype=INT_DTYPE
    )

    for node_idx, face_indices in enumerate(node_face_conn.values()):
        n_faces = len(face_indices)
        node_face_connectivity[node_idx, 0:n_faces] = face_indices

    return node_face_connectivity, n_max_node_faces


def _face_nodes_to_sparse_matrix(dense_matrix: np.ndarray) -> tuple:
    """Converts a given dense matrix connectivity to a sparse matrix format
    where the locations of non fill-value entries are stored using COO
    (coordinate list) standard. It is represented by three arrays: row indices,
    column indices, and non-filled element flags.

    Parameters
    ----------
    dense_matrix : np.ndarray
        The dense matrix to be converted.
    Returns
    -------
    tuple
        A tuple containing three arrays:
        - face_indices : np.ndarray
            Array containing the face indices for each non fill-value element.
        - node_indices : np.ndarray
            Array containing the node indices for each non fill-value element.
        - non_filled_elements_flag : np.ndarray
            Array containing flags indicating if a non fill-value element is present in the corresponding row and column
            index.
    Example
    -------
    >>> face_nodes_conn = np.array(
    ...     [
    ...         [3, 4, 5, INT_FILL_VALUE],
    ...         [3, 0, 2, 5],
    ...         [3, 4, 1, 0],
    ...         [0, 1, 2, INT_FILL_VALUE],
    ...     ]
    ... )
    >>> face_indices, nodes_indices, non_filled_flag = _face_nodes_to_sparse_matrix(
    ...     face_nodes_conn
    ... )
    >>> face_indices
    array([0, 0, 0, 1, 1, 1, 1, 2, 2, 2, 2, 3, 3, 3])
    >>> nodes_indices
    array([3, 4, 5, 3, 0, 2, 5, 3, 4, 1, 0, 0, 1, 2])
    >>> non_filled_flag
    array([1., 1., 1., 1., 1., 1., 1., 1., 1., 1., 1., 1., 1., 1.])
    """
    n_rows, n_cols = dense_matrix.shape
    flattened_matrix = dense_matrix.ravel()
    valid_node_mask = flattened_matrix != INT_FILL_VALUE
    face_indices = np.repeat(np.arange(n_rows), n_cols)[valid_node_mask]
    node_indices = flattened_matrix[valid_node_mask]
    non_filled_element_flags = np.ones(len(node_indices))
    return face_indices, node_indices, non_filled_element_flags


def get_face_node_partitions(n_nodes_per_face):
    """Returns the indices of how to partition `face_node_connectivity` by
    element size."""

    # sort number of nodes per face in ascending order
    n_nodes_per_face_sorted_ind = np.argsort(n_nodes_per_face)

    # unique element sizes and their respective counts
    element_sizes, size_counts = np.unique(n_nodes_per_face, return_counts=True)
    element_sizes_sorted_ind = np.argsort(element_sizes)

    # sort elements by their size
    element_sizes = element_sizes[element_sizes_sorted_ind]
    size_counts = size_counts[element_sizes_sorted_ind]

    # find the index at the point where the geometry changes from one shape to another
    change_ind = np.cumsum(size_counts)
    change_ind = np.concatenate((np.array([0]), change_ind))

    return change_ind, n_nodes_per_face_sorted_ind, element_sizes, size_counts


def _populate_face_face_connectivity(grid):
    """Constructs the UGRID connectivity variable (``face_face_connectivity``)
    and stores it within the internal (``Grid._ds``) and through the attribute
    (``Grid.face_face_connectivity``)."""
    face_face = _build_face_face_connectivity(
        grid.edge_face_connectivity.values, grid.n_face, grid.n_max_face_nodes
    )

    grid._ds["face_face_connectivity"] = xr.DataArray(
        data=face_face,
        dims=ugrid.FACE_FACE_CONNECTIVITY_DIMS,
        attrs=ugrid.FACE_FACE_CONNECTIVITY_ATTRS,
    )


@njit(cache=True, nogil=True)
def _build_face_face_connectivity(edge_face_connectivity, n_face, n_max_face_nodes):
    face_face_connectivity = np.full(
        (n_face, n_max_face_nodes), INT_FILL_VALUE, INT_DTYPE
    )
    face_index_position = np.zeros(n_face, dtype=INT_DTYPE)

    for edge_faces in edge_face_connectivity:
        face_a, face_b = edge_faces
        if face_a != INT_FILL_VALUE and face_b != INT_FILL_VALUE:
            face_face_connectivity[face_a, face_index_position[face_a]] = face_b
            face_index_position[face_a] += 1

            face_face_connectivity[face_b, face_index_position[face_b]] = face_a
            face_index_position[face_b] += 1

    return face_face_connectivity


def _populate_node_edge_connectivity(grid):
    """Constructs the UGRID connectivity variable (``edge_node_connectivity``)
    and stores it within the internal (``Grid._ds``) and through the attribute
    (``Grid.edge_node_connectivity``)."""
    node_edge_connectivity = _build_node_edge_connectivity(
        grid.edge_node_connectivity.values, grid.n_node
    )

    grid._ds["node_edge_connectivity"] = xr.DataArray(
        data=node_edge_connectivity,
        dims=ugrid.NODE_EDGE_CONNECTIVITY_DIMS,
        attrs=ugrid.NODE_EDGE_CONNECTIVITY_ATTRS,
    )


@njit(cache=True, nogil=True)
def _build_node_edge_connectivity(edge_nodes, n_node):
    """Constructs the Node Edge Connectivity, which stores the indices of the edges that are shared by each node."""
    n_edge, nodes_per_edge = edge_nodes.shape

    # count how many edges touch each node
    counts = np.zeros(n_node, dtype=INT_DTYPE)
    for e in range(n_edge):
        for j in range(nodes_per_edge):
            node = edge_nodes[e, j]
            if node != INT_FILL_VALUE:
                counts[node] += 1

    # find the maximum
    max_edges = 0
    for i in range(n_node):
        max_edges = max(max_edges, counts[i])

    # allocate output, pad with fill
    node_edge = np.full((n_node, max_edges), INT_FILL_VALUE, dtype=INT_DTYPE)

    ptr = np.zeros(n_node, dtype=INT_DTYPE)

    # fill in
    for e in range(n_edge):
        for j in range(nodes_per_edge):
            node = edge_nodes[e, j]
            if node != INT_FILL_VALUE:
                idx = ptr[node]
                node_edge[node, idx] = e
                ptr[node] += 1

    return node_edge
