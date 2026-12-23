import math
import warnings

import numpy as np
import xarray as xr
from numba import njit, prange

from uxarray.constants import INT_FILL_VALUE
from uxarray.conventions.attrs import _drop_value_describing_attrs
from uxarray.core.utils import _apply_1dfunc_with_grid_core_dim
from uxarray.errors import DataCenteringError
from uxarray.utils.parallel import parallel_njit


@njit(cache=True, nogil=True)
def _edge_face_difference_row(data, edge_faces, out):
    """Writes ``|data[f0] - data[f1]|`` for each edge's two saddling faces into
    ``out``, for the 1-D ``data`` (n_face).

    Edges with only one neighboring face (``f1`` is the fill value) get zero.
    Every edge is computed in one pass, with no edge-sized temporaries.
    """
    for e in range(edge_faces.shape[0]):
        f1 = edge_faces[e, 1]
        if f1 == INT_FILL_VALUE:
            out[e] = 0
        else:
            out[e] = abs(data[edge_faces[e, 0]] - data[f1])


@njit(cache=True, nogil=True)
def _edge_face_difference_rows(data, edge_faces, out):
    """Each row of the 2-D ``data`` (rows, n_face) in turn, for dask-backed
    blocks: dask already parallelizes over chunks."""
    for r in range(data.shape[0]):
        _edge_face_difference_row(data[r], edge_faces, out[r])


@parallel_njit
def _edge_face_difference_rows_parallel(data, edge_faces, out):
    """The rows of the 2-D ``data`` in parallel, for in-memory arrays."""
    for r in prange(data.shape[0]):
        _edge_face_difference_row(data[r], edge_faces, out[r])


def _edge_face_difference_block(block, edge_faces, parallel=False):
    """Computes the face-to-edge difference of a NumPy ``block`` with the face
    dimension last, returning the edge dimension last.

    ``parallel`` permits the ``prange`` kernel, which is used only when there
    is more than one row to spread across threads. It must be off for
    dask-backed blocks (see the note on kernels in ``uxarray/grid/neighbors.py``).

    float32 and float64 data are subtracted and returned in their own
    precision, as numpy would. Integer (and boolean) data is subtracted exactly
    in int64 and rounded once into the float64 output: promoting it to float64
    first would round each operand, losing differences between values above
    2**53. Anything else is promoted to float64.
    """
    if block.dtype in (np.float32, np.float64):
        out_dtype = block.dtype
    elif block.dtype.kind in "iub":
        block = block.astype(np.int64, copy=False)
        out_dtype = np.float64
    else:
        block = block.astype(np.float64)
        out_dtype = np.float64
    leading = block.shape[:-1]
    n_edge = edge_faces.shape[0]
    rows = block.reshape(math.prod(leading), block.shape[-1])
    out = np.empty((rows.shape[0], n_edge), dtype=out_dtype)
    if parallel and rows.shape[0] > 1:
        _edge_face_difference_rows_parallel(rows, edge_faces, out)
    else:
        _edge_face_difference_rows(rows, edge_faces, out)
    return out.reshape(*leading, n_edge)


def _edge_face_difference_array(arr, edge_faces, out_dtype):
    """Applies :func:`_edge_face_difference_block` to a NumPy array, or lazily
    to each block of a dask array, with the face dimension last.

    Dask input goes through ``map_blocks`` directly rather than
    ``apply_ufunc(dask="parallelized")``, whose ``apply_gufunc`` adds two more
    tasks per chunk (a reshaping layer and an output transpose).
    """
    if isinstance(arr, np.ndarray):
        return _edge_face_difference_block(arr, edge_faces, parallel=True)
    n_edge = edge_faces.shape[0]
    return arr.map_blocks(
        _edge_face_difference_block,
        edge_faces=edge_faces,
        parallel=False,
        chunks=arr.chunks[:-1] + ((n_edge,),),
        dtype=out_dtype,
        meta=np.empty((0,) * arr.ndim, dtype=out_dtype),
    )


def _calculate_edge_face_difference(uxda):
    """Absolute difference between the data values on the two faces that
    saddle each edge, lazily for dask-backed data.

    Edges with only a single neighbor default to a value of zero. Returns an
    ``xr.DataArray`` with ``n_face`` replaced by ``n_edge`` in place.
    """
    edge_faces = uxda.uxgrid.edge_face_connectivity.values

    # Any face can feed any edge, so n_face has to be a single chunk.
    if uxda.chunks is not None:
        uxda = uxda.chunk({"n_face": -1})

    out_dtype = (
        uxda.dtype if uxda.dtype in (np.float32, np.float64) else np.dtype(np.float64)
    )

    # In-memory data runs the threaded kernel; dask blocks run the serial one,
    # as dask already parallelizes over chunks.
    result = xr.apply_ufunc(
        _edge_face_difference_array,
        uxda,
        kwargs={"edge_faces": edge_faces, "out_dtype": out_dtype},
        input_core_dims=[["n_face"]],
        output_core_dims=[["n_edge"]],
        dask="allowed",
        keep_attrs=False,
    )

    # apply_ufunc appends the core dim last; put n_edge where n_face was.
    dims = tuple("n_edge" if d == "n_face" else d for d in uxda.dims)
    return result if result.dims == dims else result.transpose(*dims)


def _calculate_edge_node_difference(d_var, edge_nodes):
    """Helper function for computing the aboslute difference between the data
    values on each node that saddle each edge."""
    edge_node_diff = d_var[..., edge_nodes[:, 0]] - d_var[..., edge_nodes[:, 1]]

    return np.abs(edge_node_diff)


@njit(cache=True, inline="always")
def _compute_arc_length(lat_a, lat_b, lon_a, lon_b):
    dlat = np.radians(lat_b - lat_a)
    dlon = np.radians(lon_b - lon_a)

    lat_a = np.radians(lat_a)
    lat_b = np.radians(lat_b)

    a = np.sin(dlat / 2) ** 2 + np.cos(lat_a) * np.cos(lat_b) * np.sin(dlon / 2) ** 2
    distance = 2 * np.arcsin(np.sqrt(a))
    return distance


@njit(cache=True)
def _check_face_on_boundary(
    face_idx, face_node_connectivity, node_edge_connectivity, edge_face_connectivity
):
    bool_bdy = False
    for node_idx in face_node_connectivity[face_idx]:
        if node_idx != INT_FILL_VALUE:
            for edge_idx in node_edge_connectivity[node_idx]:
                if (
                    edge_idx != INT_FILL_VALUE
                    and INT_FILL_VALUE in edge_face_connectivity[edge_idx]
                ):
                    bool_bdy = True
    return bool_bdy


@njit(cache=True)
def _check_node_on_boundary_and_gather_node_neighbors(
    node_idx, node_edge_connectivity, edge_face_connectivity, edge_node_connectivity
):
    """Checks whether a node is on the boundary and returns a boolean
    Also, finds the neighboring nodes and returns a np array

    """

    node_neighbors = np.full(
        len(node_edge_connectivity[node_idx]), INT_FILL_VALUE, dtype=np.int64
    )
    num_node_neighbors = 0
    bool_bdy = False

    for edge_idx in node_edge_connectivity[node_idx]:
        if edge_idx != INT_FILL_VALUE:
            if INT_FILL_VALUE in edge_face_connectivity[edge_idx]:
                bool_bdy = True
            else:
                for other_node_idx in edge_node_connectivity[edge_idx]:
                    if other_node_idx != INT_FILL_VALUE and other_node_idx != node_idx:
                        node_neighbors[num_node_neighbors] = other_node_idx
                        num_node_neighbors += 1

    return bool_bdy, node_neighbors[0:num_node_neighbors]


def _compute_gradient(
    data,
    scale_by_radius=True,
    *,
    _with_gradient_attrs=False,
    _keep_value_defining_attrs=False,
    **kw_apply_ufunc,
):
    """returns (zonal_gradient, meridional_gradient) as UxDataArrays, which are the
    zonal and meridional components of the gradient of the input UxDataArray.

    kw_apply_ufunc get passed to apply_ufunc for a function which takes `data` as input,
    and outputs grad_zonal, grad_meridional. E.g. it may be appropriate to provide
    kwargs like dask="parallelized" and output_dtypes=[float, float].

    _with_gradient_attrs: bool
        whether to add gradient-specific attributes to the output UxDataArrays.
        If False, just include units attribute. (False by default to avoid confusion if
        called externally as part of a different method. This adopts the stance that
        attributes should only be included if you are confident that they are appropriate.)
        If True, also include {"derivative": "gradient"}, "long_name", and "description".
    _keep_value_defining_attrs: bool, default False
        whether to keep value-defining attributes (like "standard_name", "long_name",
        "valid_min", "scale_factor"). Likely to produce misleading attributes when True,
        and also possibly data loss on netcdf read-back, so this is False by default.
    """
    uxgrid = data.uxgrid
    # determine output dtype; necessary if inputs are parallelized.
    # also cast to that dtype, which would maybe happen implicitly anyway,
    # but do it explicitly here to avoid any ambiguity / warnings later.
    output_dtype = np.result_type(data.dtype, np.float64)
    kw_apply_ufunc.setdefault("output_dtypes", [output_dtype, output_dtype])
    data = data.astype(output_dtype, copy=False)

    if data._face_centered():
        face_coords = np.array(
            [uxgrid.face_x.values, uxgrid.face_y.values, uxgrid.face_z.values]
        ).T
        face_lat = uxgrid.face_lat.values
        face_lon = uxgrid.face_lon.values

        face_lon_rad = np.deg2rad(face_lon)
        face_lat_rad = np.deg2rad(face_lat)
        normal_lat = np.array(
            [
                -np.cos(face_lon_rad) * np.sin(face_lat_rad),
                -np.sin(face_lon_rad) * np.sin(face_lat_rad),
                np.cos(face_lat_rad),
            ]
        ).T
        normal_lon = np.array(
            [
                -np.sin(face_lon_rad),
                np.cos(face_lon_rad),
                np.zeros_like(face_lon_rad),
            ]
        ).T

        grad_zonal, grad_meridional = _apply_1dfunc_with_grid_core_dim(
            _compute_gradients_on_faces,
            "n_face",
            data,
            other_args=(
                uxgrid.n_face,
                face_coords,
                uxgrid.edge_face_connectivity.values,
                uxgrid.face_node_connectivity.values,
                uxgrid.node_edge_connectivity.values,
                face_lat,
                face_lon,
                normal_lon,
                normal_lat,
                output_dtype,
            ),
            n_outputs=2,
            **kw_apply_ufunc,
        )

    # TODO: Add support for this after merging face-centered implementation
    # elif data._node_centered():
    #     # Gradient of a Node-Centered Data Variable
    #     node_coords = np.array(
    #         [uxgrid.node_x.values, uxgrid.node_y.values, uxgrid.node_z.values]
    #     )
    #     node_lat = uxgrid.node_lat.values
    #     node_lon = uxgrid.node_lon.values
    #
    #     node_lon_rad = np.deg2rad(node_lon)
    #     node_lat_rad = np.deg2rad(node_lat)
    #     normal_lat = np.array(
    #         [
    #             -np.cos(node_lon_rad) * np.sin(node_lat_rad),
    #             -np.sin(node_lon_rad) * np.sin(node_lat_rad),
    #             np.cos(node_lat_rad),
    #         ]
    #     ).T
    #     normal_lon = np.array(
    #         [
    #             -np.sin(node_lon_rad),
    #             np.cos(node_lon_rad),
    #             np.zeros_like(node_lon_rad),
    #         ]
    #     ).T
    #
    #     grad_zonal, grad_meridional = _compute_gradients_on_nodes(
    #         data.values,
    #         uxgrid.n_node,
    #         node_coords,
    #         node_lat,
    #         node_lon,
    #         uxgrid.node_edge_connectivity.values,
    #         uxgrid.edge_face_connectivity.values,
    #         uxgrid.edge_node_connectivity.values,
    #         uxgrid.node_face_connectivity.values,
    #         normal_lat,
    #         normal_lon,
    #     )
    else:
        raise DataCenteringError(
            "_compute_gradient(data) is only supported for face-centered data; got "
            f"data.data_mapping={data.data_mapping!r}, data.sizes={dict(**data.sizes)}"
        )

    has_sphere_radius = "sphere_radius" in uxgrid._ds.attrs
    if scale_by_radius:
        if has_sphere_radius:
            radius = uxgrid.sphere_radius
            grad_zonal = grad_zonal / radius
            grad_meridional = grad_meridional / radius
        else:
            warnings.warn(
                "scale_by_radius=True but the grid has no 'sphere_radius' "
                "attribute; result is left on the unit sphere. Set "
                "uxgrid.sphere_radius or pass scale_by_radius=False.",
                UserWarning,
                stacklevel=2,
            )

    base_units = str(data.attrs.get("units", "1")).strip()
    if "/" in base_units:  # put in (), e.g. (m/s)/m, not m/s/m.
        base_units = f"({base_units})"
    if base_units == "":
        base_units = "1"  # --> e.g., want result like "1/m", not "/m" or "  /m"
    was_scaled = scale_by_radius and has_sphere_radius and uxgrid.sphere_radius != 1.0
    denom_units = "m" if was_scaled else "rad"
    grad_units = f"{base_units}/{denom_units}"

    # Zonal
    grad_zonal_da = grad_zonal.rename("zonal_gradient")
    grad_meridional_da = grad_meridional.rename("meridional_gradient")

    # attrs bookkeeping
    if not _keep_value_defining_attrs:
        grad_zonal_da = _drop_value_describing_attrs(grad_zonal_da)
        grad_meridional_da = _drop_value_describing_attrs(grad_meridional_da)

    grad_zonal_da.attrs["units"] = grad_units
    grad_meridional_da.attrs["units"] = grad_units

    if _with_gradient_attrs:
        longname = data.name if data.name is not None else "unnamed_array"
        zonal_grad_attrs = {
            "long_name": f"Zonal gradient of {longname}",
            "derivative": "gradient",
            "description": f"Zonal component of gradient of {longname}",
        }
        grad_zonal_da = grad_zonal_da.assign_attrs(zonal_grad_attrs)
        meridional_grad_attrs = {
            "long_name": f"Meridional gradient of {longname}",
            "derivative": "gradient",
            "description": f"Meridional component of gradient of {longname}",
        }
        grad_meridional_da = grad_meridional_da.assign_attrs(meridional_grad_attrs)

    return grad_zonal_da, grad_meridional_da


@njit(cache=True)
def _dual_cell_area(sx, sy, sz, angles, n):
    """Spherical area of the contour the Green-Gauss loop integrates around.

    ``sx``/``sy``/``sz`` hold the Cartesian centroids of the faces forming the
    contour in their first ``n`` entries; ``angles`` is a scratch buffer of at
    least ``n`` entries. All four are modified in place.

    The centroids arrive in connectivity order, which is not necessarily the
    order in which they trace the polygon, so they are sorted by azimuth about
    the contour centroid before the area is measured.

    Notes
    -----
    This replaces a call to :func:`uxarray.grid.area.calculate_face_area`, which
    integrated this area with 4th-order Gaussian quadrature: 16 quadrature
    points per fan triangle, each evaluating a spherical Jacobian. For a polygon
    bounded by great-circle arcs that integral has a closed form -- the
    spherical excess, via Van Oosterom and Strackee -- so the quadrature cost
    roughly 80x the exact answer (23.9 us vs 0.3 us per call) and was slightly
    less accurate.

    The fan triangles are summed *signed*, and the magnitude is taken once at
    the end. Dual cells are frequently non-convex -- a HealPix dual cell
    alternates near edge-neighbor centroids with far corner-neighbor centroids
    -- and for a non-convex polygon a fan from vertex 0 sweeps some triangles
    backwards. Those must cancel. The retired quadrature accumulated unsigned
    Jacobians instead, which double-counts the reversed triangles: measured
    against the exact ``d/dlat sin(lat) = cos(lat)`` solution on HealPix, the
    unsigned area leaves a worst-case gradient error of ~19% that does not
    improve with resolution (0.186 / 0.192 / 0.196 at z4 / z5 / z6), while the
    signed sum converges as expected (0.0127 / 0.0088 / 0.0051). Roughly 46% of
    z4 dual cells are affected, by up to 20% in area.

    Scale invariance is preserved from the quadrature, whose Jacobian divided
    the radius out. The excess formula has no such property, so the points are
    normalized onto the unit sphere first: some grids store
    ``face_x``/``face_y``/``face_z`` in meters rather than as unit vectors
    (e.g. the dyamond-30km test subset, at a radius of 6.37e6).
    """
    # The excess formula needs unit vectors; face centroids are not always stored
    # normalized.
    for i in range(n):
        inv_r = 1.0 / np.sqrt(sx[i] * sx[i] + sy[i] * sy[i] + sz[i] * sz[i])
        sx[i] *= inv_r
        sy[i] *= inv_r
        sz[i] *= inv_r

    # Contour centroid, used as the pole of the local azimuthal sort.
    cx = 0.0
    cy = 0.0
    cz = 0.0
    for i in range(n):
        cx += sx[i]
        cy += sy[i]
        cz += sz[i]
    inv_c = 1.0 / np.sqrt(cx * cx + cy * cy + cz * cz)
    cx *= inv_c
    cy *= inv_c
    cz *= inv_c

    # Build a local tangent basis at the centroid.
    if np.abs(cz) < 0.9:
        ax, ay, az = 0.0, 0.0, 1.0
    else:
        ax, ay, az = 1.0, 0.0, 0.0
    ex = ay * cz - az * cy
    ey = az * cx - ax * cz
    ez = ax * cy - ay * cx
    inv_e = 1.0 / np.sqrt(ex * ex + ey * ey + ez * ez)
    ex *= inv_e
    ey *= inv_e
    ez *= inv_e
    fx = cy * ez - cz * ey
    fy = cz * ex - cx * ez
    fz = cx * ey - cy * ex

    for i in range(n):
        angles[i] = np.arctan2(
            sx[i] * fx + sy[i] * fy + sz[i] * fz, sx[i] * ex + sy[i] * ey + sz[i] * ez
        )

    # Insertion sort by azimuth, carrying the coordinates along. n is bounded by
    # n_max_face_nodes * n_max_node_edges (order 10s), so this beats allocating
    # an argsort permutation and a second coordinate buffer per face.
    for i in range(1, n):
        key = angles[i]
        kx = sx[i]
        ky = sy[i]
        kz = sz[i]
        j = i - 1
        while j >= 0 and angles[j] > key:
            angles[j + 1] = angles[j]
            sx[j + 1] = sx[j]
            sy[j + 1] = sy[j]
            sz[j + 1] = sz[j]
            j -= 1
        angles[j + 1] = key
        sx[j + 1] = kx
        sy[j + 1] = ky
        sz[j + 1] = kz

    # Spherical excess of each fan triangle from vertex 0, summed signed so
    # that backward-swept triangles of a non-convex cell cancel.
    area = 0.0
    ax = sx[0]
    ay = sy[0]
    az = sz[0]
    for j in range(1, n - 1):
        bx = sx[j]
        by = sy[j]
        bz = sz[j]
        cx = sx[j + 1]
        cy = sy[j + 1]
        cz = sz[j + 1]
        triple = (
            ax * (by * cz - bz * cy)
            + ay * (bz * cx - bx * cz)
            + az * (bx * cy - by * cx)
        )
        denom = (
            1.0
            + (ax * bx + ay * by + az * bz)
            + (bx * cx + by * cy + bz * cz)
            + (cx * ax + cy * ay + cz * az)
        )
        area += 2.0 * np.arctan2(triple, denom)

    return np.abs(area)


@parallel_njit
def _compute_gradients_on_faces(
    data,
    n_face,
    face_coords,
    edge_face_connectivity,
    face_node_connectivity,
    node_edge_connectivity,
    face_lat,
    face_lon,
    normal_lon,
    normal_lat,
    output_dtype=np.float64,
):
    """
    Computes horizontal gradients on faces averaged over the cell constructed from connecting the centroids of the faces which share a common node with the face.


    Parameters
    ----------
    data : np.ndarray
        Array containing the data to compute gradients on, must be face-centered
    n_face: int
        TODO
    face_coords: np.ndarray
        TODO

    Returns
    -------
    gradient_zonal: np.ndarray
        Zonal component of gradient ...
    gradient_meridional: np.ndarray
        Meridional component of gradient ...

    Notes
    -----

    Combined ideas from:
    - Strategy (3) in Barth, Timothy, and Dennis Jespersen. "The design and application of upwind schemes on unstructured meshes." 27th Aerospace sciences meeting. 1989.
    - Equation (11) in Tomita, Hirofumi, et al. "Shallow water model on a modified icosahedral geodesic grid by using spring dynamics." Journal of Computational Physics 174.2 (2001): 579-613.

    Returns:

        two np.ndarray: (n_face,) for zonal_grad & meridional_grad

    """
    gradient_zonal = np.empty(n_face, dtype=output_dtype)
    gradient_meridional = np.empty(n_face, dtype=output_dtype)

    n_face_nodes = face_node_connectivity.shape[1]
    n_node_edges = node_edge_connectivity.shape[1]
    max_stencil = n_face_nodes * n_node_edges

    # Parallel across faces
    for face_idx in prange(n_face):
        # Centroids of the faces forming the contour, collected as the loop
        # walks it so the normalizing area matches the region integrated over.
        stencil = np.empty(max_stencil, dtype=np.int64)
        stencil_x = np.empty(max_stencil)
        stencil_y = np.empty(max_stencil)
        stencil_z = np.empty(max_stencil)
        angles = np.empty(max_stencil)
        n_stencil = 0

        # Gradient accumulated component-wise to keep the inner loop free of
        # temporary arrays.
        grad_x = 0.0
        grad_y = 0.0
        grad_z = 0.0
        has_contribution = False

        # Green-Gauss only applies to a closed contour. If any edge in this
        # face's node neighborhood is missing a second face, the contour is
        # open and no enclosed area exists.
        contour_closed = True

        data_face = data[face_idx]
        face_x = face_coords[face_idx, 0]
        face_y = face_coords[face_idx, 1]
        face_z = face_coords[face_idx, 2]

        for i in range(n_face_nodes):  # take each node on that face
            node_idx = face_node_connectivity[face_idx, i]
            if node_idx == INT_FILL_VALUE:
                continue

            for j in range(n_node_edges):  # grab each edge connected to that node
                edge_idx = node_edge_connectivity[node_idx, j]
                if edge_idx == INT_FILL_VALUE:
                    continue

                # edge_face_connectivity is always (n_edge, 2), so the two
                # neighbors can be compared directly.
                face1_idx = edge_face_connectivity[edge_idx, 0]
                face2_idx = edge_face_connectivity[edge_idx, 1]

                # Skip edges that lack a second face neighbor instead of
                # NaN-ing the entire face.  Fixes grids where
                # edge_face_connectivity has spurious INT_FILL_VALUE entries
                # (e.g. SCRIP-derived SE grids like ne120np4).  See #1452.
                if face1_idx == INT_FILL_VALUE or face2_idx == INT_FILL_VALUE:
                    contour_closed = False
                    continue

                # skip edges connected to the original face
                if face1_idx == face_idx or face2_idx == face_idx:
                    continue

                face1_x = face_coords[face1_idx, 0]
                face1_y = face_coords[face1_idx, 1]
                face1_z = face_coords[face1_idx, 2]
                face2_x = face_coords[face2_idx, 0]
                face2_y = face_coords[face2_idx, 1]
                face2_z = face_coords[face2_idx, 2]

                # compute normal pointing outwards from face
                cross_x = face1_y * face2_z - face1_z * face2_y
                cross_y = face1_z * face2_x - face1_x * face2_z
                cross_z = face1_x * face2_y - face1_y * face2_x
                norm = np.sqrt(
                    cross_x * cross_x + cross_y * cross_y + cross_z * cross_z
                )
                if (
                    cross_x * (face1_x - face_x)
                    + cross_y * (face1_y - face_y)
                    + cross_z * (face1_z - face_z)
                ) > 0:
                    inv_norm = 1.0 / norm
                else:
                    inv_norm = -1.0 / norm

                # compute arc length between the two faces
                arc_length = _compute_arc_length(
                    face_lat[face1_idx],
                    face_lat[face2_idx],
                    face_lon[face1_idx],
                    face_lon[face2_idx],
                )

                # compute trapezoidal rule
                trapz = (data[face1_idx] + data[face2_idx]) / 2

                # add to the gradient (subtract correction term)
                weight = (trapz - data_face) * arc_length * inv_norm
                grad_x += weight * cross_x
                grad_y += weight * cross_y
                grad_z += weight * cross_z
                has_contribution = True

                for cand in (face1_idx, face2_idx):
                    seen = False
                    for s in range(n_stencil):
                        if stencil[s] == cand:
                            seen = True
                            break
                    if not seen:
                        stencil[n_stencil] = cand
                        stencil_x[n_stencil] = face_coords[cand, 0]
                        stencil_y[n_stencil] = face_coords[cand, 1]
                        stencil_z[n_stencil] = face_coords[cand, 2]
                        n_stencil += 1

        # The contour must be closed, and a polygon, before it encloses an area.
        if not has_contribution or not contour_closed or n_stencil < 3:
            gradient_zonal[face_idx] = np.nan
            gradient_meridional[face_idx] = np.nan
            continue

        area = _dual_cell_area(stencil_x, stencil_y, stencil_z, angles, n_stencil)

        # Normalize and project zonal and meridional components and store the result for the current face
        inv_area = 1.0 / area
        gradient_zonal[face_idx] = (
            grad_x * normal_lon[face_idx, 0]
            + grad_y * normal_lon[face_idx, 1]
            + grad_z * normal_lon[face_idx, 2]
        ) * inv_area
        gradient_meridional[face_idx] = (
            grad_x * normal_lat[face_idx, 0]
            + grad_y * normal_lat[face_idx, 1]
            + grad_z * normal_lat[face_idx, 2]
        ) * inv_area

    return gradient_zonal, gradient_meridional


# TODO: Add support for this after merging face-centered implementation
# @njit(cache=True, parallel=True)
# def _compute_gradients_on_nodes(
#     data,
#     n_node,
#     node_coords,
#     node_lat,
#     node_lon,
#     node_edge_connectivity,
#     edge_face_connectivity,
#     edge_node_connectivity,
#     node_face_connectivity,
#     normal_lat,
#     normal_lon,
# ):
#     """
#     Computes horizontal gradients on nodes averaged over the cell constructed from connecting neighboring nodes which share a common edge with the node.
#
#     Combined ideas from:
#         Strategy (3) in Barth, Timothy, and Dennis Jespersen. "The design and application of upwind schemes on unstructured meshes." 27th Aerospace sciences meeting. 1989.
#
#         Equation (11) in Tomita, Hirofumi, et al. "Shallow water model on a modified icosahedral geodesic grid by using spring dynamics." Journal of Computational Physics 174.2 (2001): 579-613.
#
#     Returns:
#         two np.ndarray: (n_node,) for zonal_grad & meridional_grad
#
#     """
#     gradients_nodes = np.zeros((n_node, 2))
#
#     for node_idx in prange(n_node):
#         gradient = np.zeros(3)
#
#         bool_bdy, node_neighbors = _check_node_on_boundary_and_gather_node_neighbors(
#             node_idx,
#             node_edge_connectivity,
#             edge_face_connectivity,
#             edge_node_connectivity,
#         )
#
#         node_neighbors = node_neighbors.astype(np.int64)
#
#         if not bool_bdy:  # if node is not on the boundary
#             for node1_idx in node_neighbors:
#                 for node2_idx in node_neighbors:
#                     if node1_idx > node2_idx:  # to avoid double counting
#                         if (
#                             np.intersect1d(
#                                 node_face_connectivity[node1_idx],
#                                 node_face_connectivity[node2_idx],
#                             ).size
#                             > 0
#                         ):  # check if nodes have a common face
#                             node1_coords = node_coords[:, node1_idx]
#                             node2_coords = node_coords[:, node2_idx]
#
#                             # compute normal that is pointing outwards from center node
#                             cross = np.cross(node1_coords, node2_coords)
#                             norm = np.linalg.norm(cross)
#                             if (
#                                 np.dot(cross, node1_coords - node_coords[:, node_idx])
#                                 > 0
#                             ):
#                                 normal = cross / norm
#                             else:
#                                 normal = -cross / norm
#
#                             # compute arc length between the two faces
#                             arc_length = _compute_arc_length(
#                                 node_lat[node1_idx],
#                                 node_lat[node2_idx],
#                                 node_lon[node1_idx],
#                                 node_lon[node2_idx],
#                             )
#
#                             # compute trapezoidal rule
#                             trapz = (data[node1_idx] + data[node2_idx]) / 2
#
#                             # add to the gradient (subtract correction term)
#                             gradient = (
#                                 gradient
#                                 + (trapz - data[node_idx]) * arc_length * normal
#                             )
#
#             # Normalize and project zonal and meridional components and store the result for the current node
#             gradients_nodes[node_idx, 0], gradients_nodes[node_idx, 1] = (
#                 _normalize_and_project_gradient(
#                     gradient,
#                     node_idx,
#                     normal_lat,
#                     normal_lon,
#                     node_coords,
#                     node_neighbors,
#                 )
#             )
#
#     return gradients_nodes[:, 0], gradients_nodes[:, 1]
