import numpy as np
from numba import njit, prange

from uxarray.constants import INT_DTYPE, INT_FILL_VALUE
from uxarray.utils.numba_math import (
    _numba_cross3,
    _numba_dot3,
    _numba_norm3,
    _numba_sub3,
)
from uxarray.utils.parallel import parallel_njit


def _dual_face_indices(grid):
    """Return primal node indices that produce faces in the dual mesh."""
    node_face_connectivity = grid.node_face_connectivity.values
    n_edges = np.sum(node_face_connectivity != INT_FILL_VALUE, axis=1)
    return np.where(n_edges >= 3)[0]


def construct_dual(grid, valid_node_indices=None):
    """Constructs a dual mesh from a given grid, by connecting the face centers
    to make a grid centered over the primal mesh face centers, with the nodes
    of the primal mesh being the face centers of the dual mesh.

    Parameters
    ----------
    grid: Grid
        Primal mesh to construct dual from
    valid_node_indices: ndarray, optional
        Primal node indices that will become dual faces. If omitted, nodes
        incident to at least three faces are selected.

    Returns
    --------
    new_node_face_connectivity : ndarray
        Constructed node_face_connectivity for the dual mesh
    """

    # Get the dual node xyz, which is the face centers
    dual_node_x = grid.face_x.values
    dual_node_y = grid.face_y.values
    dual_node_z = grid.face_z.values

    # Get other information from the grid needed
    node_x = grid.node_x.values
    node_y = grid.node_y.values
    node_z = grid.node_z.values
    node_face_connectivity = grid.node_face_connectivity.values

    # Get an array with the number of edges for each face
    n_edges_mask = node_face_connectivity != INT_FILL_VALUE
    n_edges = np.sum(n_edges_mask, axis=1)
    max_edges = node_face_connectivity.shape[1]

    # Only nodes with 3+ edges can form valid dual faces
    if valid_node_indices is None:
        valid_node_indices = _dual_face_indices(grid)

    construct_node_face_connectivity = np.full(
        (len(valid_node_indices), max_edges), INT_FILL_VALUE, dtype=INT_DTYPE
    )

    # Construct and return the faces
    new_node_face_connectivity = _construct_dual_faces(
        valid_node_indices,
        n_edges,
        dual_node_x,
        dual_node_y,
        dual_node_z,
        node_face_connectivity,
        node_x,
        node_y,
        node_z,
        construct_node_face_connectivity,
    )

    return new_node_face_connectivity


@parallel_njit
def _construct_dual_faces(
    valid_node_indices,
    n_edges,
    dual_node_x,
    dual_node_y,
    dual_node_z,
    node_face_connectivity,
    node_x,
    node_y,
    node_z,
    construct_node_face_connectivity,
):
    """Construct the faces of the dual mesh based on a given
    node_face_connectivity.

    Parameters
    ----------
    valid_node_indices: np.ndarray of shape (n_valid,)
        Array of node indices with at least 3 connections in the primal mesh
    n_edges: np.ndarray
        Array of the number of edges for each node in the primal mesh
    dual_node_x: np.ndarray
        x coordinates for the dual mesh nodes (face centers of primal mesh)
    dual_node_y: np.ndarray
        y coordinates for the dual mesh nodes (face centers of primal mesh)
    dual_node_z: np.ndarray
        z coordinates for the dual mesh nodes (face centers of primal mesh)
    node_face_connectivity: np.ndarray
        Node-to-face connectivity of the primal mesh
    node_x: np.ndarray
        x coordinates of nodes from the primal mesh
    node_y: np.ndarray
        y coordinates of nodes from the primal mesh
    node_z: np.ndarray
        z coordinates of nodes from the primal mesh
    construct_node_face_connectivity: np.ndarray of shape (n_valid, max_edges)
        Pre-allocated array to store the dual mesh connectivity


    Returns
    --------
    construct_node_face_connectivity : ndarray
        Constructed node_face_connectivity for the dual mesh

    Notes
    -----
    In dual mesh construction, the "valid node indices" are face indices from
    the primal mesh's node_face_connectivity that are not fill values. These
    represent the actual faces that each primal node connects to, which become
    the nodes of the dual mesh faces.
    """
    n_valid = valid_node_indices.shape[0]

    for out_idx in prange(n_valid):
        i = valid_node_indices[out_idx]

        # Get the face indices this node connects to (these become dual face nodes)
        connected_faces = node_face_connectivity[i][0 : n_edges[i]]
        i0 = connected_faces[0]
        # _order_nodes assumes any fill values come last, so skip rows
        # with fill value first (to leave the dual face as all fill values).
        # TODO: consider checking for fill values in the middle, too,
        # which currently could give a wrong dual face.
        if i0 == INT_FILL_VALUE:
            continue

        # Order the nodes using the angles so the faces have nodes in counter-clockwise sequence
        node_central = (node_x[i], node_y[i], node_z[i])
        node_0 = (dual_node_x[i0], dual_node_y[i0], dual_node_z[i0])
        # Works directly in the pre-allocated array, to avoid unnecessary copies
        _order_nodes(
            construct_node_face_connectivity[out_idx],
            connected_faces,
            node_0,
            node_central,
            n_edges[i],
            dual_node_x,
            dual_node_y,
            dual_node_z,
        )

    return construct_node_face_connectivity


@njit(cache=True)
def _order_nodes(
    result,
    connected_faces,
    node_0,
    node_central,
    n_edges,
    dual_node_x,
    dual_node_y,
    dual_node_z,
):
    """Correctly order the nodes of this face in a counter-clockwise fashion.
    Result gets stored directly in the pre-allocated `result` array.

    Parameters
    ----------
    result: np.ndarray of shape (max_edges,)
        Pre-allocated array to store the ordered face nodes.
        Should start with all values set to INT_FILL_VALUE.
    connected_faces: np.ndarray of shape (n_edges,)
        The face indices connected to the primal node (these become dual face nodes)
    node_0: iterable of length 3
        Starting node x, y, z
    node_central: iterable of length 3
        Face center x, y, z
    n_edges: int
        Number of edges in the face
    dual_node_x: np.ndarray
        x node coordinates for the dual mesh
    dual_node_y: np.ndarray
        y node coordinates for the dual mesh
    dual_node_z: np.ndarray
        z node coordinates for the dual mesh
    """
    # Add numerical stability check for degenerate cases
    if n_edges < 3:
        return  # keep result unchanged, i.e. full of just INT_FILL_VALUE

    node_zero = _numba_sub3(node_0, node_central)
    node_zero_mag = _numba_norm3(node_zero)

    # Check for numerical stability
    if node_zero_mag < 1e-15:
        return  # keep result unchanged, i.e. full of just INT_FILL_VALUE

    node_cross = _numba_cross3(node_0, node_central)

    d_angles = np.zeros(n_edges, dtype=np.float64)
    d_angles[0] = 0.0
    for j in range(1, n_edges):
        _cur_face_temp_idx = connected_faces[j]

        if _cur_face_temp_idx != INT_FILL_VALUE:
            sub = (
                dual_node_x[_cur_face_temp_idx],
                dual_node_y[_cur_face_temp_idx],
                dual_node_z[_cur_face_temp_idx],
            )
            node_diff = _numba_sub3(sub, node_central)
            node_diff_mag = _numba_norm3(node_diff)

            # Skip if node difference is too small (numerical stability)
            if node_diff_mag < 1e-15:
                d_angles[j] = 0.0
                continue

            d_side = _numba_dot3(node_cross, node_diff)
            d_dot_norm = _numba_dot3(node_zero, node_diff) / (
                node_zero_mag * node_diff_mag
            )

            # Clamp to valid range for arccos to avoid numerical errors
            d_dot_norm = max(-1.0, min(1.0, d_dot_norm))

            d_angles[j] = np.arccos(d_dot_norm)

            if d_side > 0.0:
                d_angles[j] = -d_angles[j] + 2.0 * np.pi

    d_current_angle = 0.0

    result[0] = connected_faces[0]
    for j in range(1, n_edges):
        ix_next_node = -1
        d_next_angle = 2.0 * np.pi

        for k in range(1, n_edges):
            if d_current_angle < d_angles[k] < d_next_angle:
                ix_next_node = k
                d_next_angle = d_angles[k]

        if ix_next_node == -1:
            continue

        result[j] = connected_faces[ix_next_node]

        d_current_angle = d_next_angle
