import numpy as np
import xarray as xr

from uxarray.constants import INT_DTYPE, INT_FILL_VALUE
from uxarray.conventions import ugrid
from uxarray.errors import GridInvalidError
from uxarray.grid.connectivity import _replace_fill_values
from uxarray.grid.coordinates import (
    _ANGULAR_UNITS,
    _LAT_UNITS,
    _LON_UNITS,
    _RADIAN_UNITS,
)


def _units(attrs):
    units = attrs.get("units", "")
    return units.strip().lower() if isinstance(units, str) else ""


def _cf_role(attrs):
    """'lon', 'lat' or None. CF 1.11 4.1/4.2 identify latitude and longitude by
    their units; standard_name is an optional extra."""
    if attrs.get("standard_name") == "longitude" or _units(attrs) in _LON_UNITS:
        return "lon"
    if attrs.get("standard_name") == "latitude" or _units(attrs) in _LAT_UNITS:
        return "lat"
    return None


def _is_geographic(ds, names):
    """Whether coordinates carry no projection metadata (projected standard
    names or length units), so they can be read as longitude and latitude."""
    return all(
        not str(ds[name].attrs.get("standard_name", "")).startswith("projection_")
        and _units(ds[name].attrs) in _ANGULAR_UNITS | {""}
        for name in names
    )


def _read_ugrid(ds):
    """Parses an unstructured grid dataset and encodes it in the UGRID
    conventions."""

    # Extract grid topology attributes
    grid_topology_name = next(iter(ds.filter_by_attrs(cf_role="mesh_topology").keys()))
    ds = ds.rename({grid_topology_name: "grid_topology"})

    coord_dict = {}
    projected_dict = {}
    reserved = {
        *ugrid.CARTESIAN_NODE_COORDINATES,
        *ugrid.CARTESIAN_EDGE_COORDINATES,
        *ugrid.CARTESIAN_FACE_COORDINATES,
    }
    for location in ("node", "edge", "face"):
        attribute = f"{location}_coordinates"
        if attribute not in ds["grid_topology"].attrs:
            continue
        names = ds["grid_topology"].attrs[attribute].split()
        roles = {name: _cf_role(ds[name].attrs) for name in names}
        lons = [name for name in names if roles[name] == "lon"]
        lats = [name for name in names if roles[name] == "lat"]
        if len(lons) == 1 and len(lats) == 1:
            lon_name, lat_name = lons[0], lats[0]
        elif len(names) == 2 and (location == "node" or _is_geographic(ds, names)):
            # Positional, unless the one coordinate that is identified says
            # otherwise. Projected nodes stay on this path so Grid can warn.
            if lats == [names[0]] or lons == [names[1]]:
                lat_name, lon_name = names
            else:
                lon_name, lat_name = names
        elif location == "node":
            raise GridInvalidError(
                "UGRID node_coordinates must identify one longitude and one latitude "
                "(standard_name 'longitude'/'latitude' or units such as "
                "'degrees_east'/'degrees_north'), or name exactly two coordinates."
            )
        else:
            lon_name = lat_name = None
        for name in names:
            if name not in (lon_name, lat_name) and name in reserved:
                projected_dict[name] = f"{name}_projected"
        if lon_name is None:
            continue
        for name, units in ((lon_name, "degrees_east"), (lat_name, "degrees_north")):
            if _units(ds[name].attrs) in _RADIAN_UNITS:
                ds[name] = np.rad2deg(ds[name]).assign_attrs(
                    {**ds[name].attrs, "units": units}
                )
        coord_dict[lon_name] = f"{location}_lon"
        coord_dict[lat_name] = f"{location}_lat"

    coord_dict.update(projected_dict)
    ds = ds.rename(coord_dict)

    conn_dict = {}
    for conn_name in ugrid.CONNECTIVITY_NAMES:
        if conn_name in ds.grid_topology.attrs:
            orig_conn_name = ds.grid_topology.attrs[conn_name]
            conn_dict[orig_conn_name] = conn_name
        elif len(ds.filter_by_attrs(cf_role=conn_name).keys()):
            orig_conn_name = next(iter(ds.filter_by_attrs(cf_role=conn_name).keys()))
            conn_dict[orig_conn_name] = conn_name

    ds = ds.rename(conn_dict)

    for conn_name in conn_dict.values():
        ds = _standardize_connectivity(ds, conn_name)

    dim_dict = {}

    # Rename Core Dims (node, edge, face)
    if "node_dimension" in ds["grid_topology"].attrs:
        dim_dict[ds["grid_topology"].node_dimension] = ugrid.NODE_DIM
    else:
        dim_dict[ds["node_lon"].dims[0]] = ugrid.NODE_DIM

    if "face_dimension" in ds["grid_topology"].attrs:
        dim_dict[ds["grid_topology"].face_dimension] = ugrid.FACE_DIM
    else:
        dim_dict[ds["face_node_connectivity"].dims[0]] = ugrid.FACE_DIM

    if "edge_dimension" in ds["grid_topology"].attrs:
        # edge dimension is not always provided
        dim_dict[ds["grid_topology"].edge_dimension] = ugrid.EDGE_DIM
    else:
        if "edge_lon" in ds:
            dim_dict[ds["edge_lon"].dims[0]] = ugrid.EDGE_DIM

    for conn_name in conn_dict.values():
        # Ensure grid dimension (i.e. 'n_face') is always the first dimension
        da = ds[conn_name]
        dims = da.dims

        for grid_dim in dim_dict:
            if dims[1] == grid_dim:
                ds[conn_name] = da.T

    # The core dims cover only each connectivity's grid element axis; the trailing
    # axis still carries whatever the file called it. One source dimension can
    # serve several connectivities that want different names (FESOM shares one
    # size-3 dim across all three face connectivities), and dim_dict holds only
    # one name per dimension, so the first claim renames it dataset-wide and the
    # rest are renamed per variable below. face_node_connectivity claims first so
    # that variables which are not connectivity keep n_max_face_nodes.
    core_dims = set(dim_dict)  # snapshot before the loop starts adding to it

    # every connectivity, face_node first
    claim_order = ["face_node_connectivity"] + [
        name for name in ugrid.CONNECTIVITY_NAMES if name != "face_node_connectivity"
    ]

    # the connectivities this file actually has
    present_conn_names = set(conn_dict.values())

    # conn name -> {current dim name: wanted dim name}, applied after swap_dims
    per_var_dim_dict = {}
    for conn_name in claim_order:
        if conn_name not in present_conn_names:
            continue

        # the file's name for this connectivity's trailing axis, e.g. 'n2'
        source_dim = ds[conn_name].dims[1]

        # a core dim in the trailing slot means both dims are node, edge or face
        # dims, which no UGRID connectivity has
        if source_dim in core_dims:
            # file's variable name: e.g. 'edge_nodes'
            orig_name = next(k for k, v in conn_dict.items() if v == conn_name)
            # both of its dimensions: e.g. 'edg_n' and 'nod2'
            found = " and ".join(repr(d) for d in ds[conn_name].dims)
            # expected dimensions: e.g. ('n_edge', 'two')
            expected = tuple(ugrid.CONNECTIVITY[conn_name]["dims"])
            raise GridInvalidError(
                f"'{orig_name}' is used as {conn_name}, but its dimensions {found} "
                f"are both node, edge or face dimensions. Expected dimensions like "
                f"{expected}."
            )

        # the name the conventions give that axis, e.g. 'two'
        ugrid_dim = ugrid.CONNECTIVITY[conn_name]["dims"][1]

        if source_dim not in dim_dict:
            dim_dict[source_dim] = ugrid_dim  # unclaimed, so rename dataset-wide
        elif dim_dict[source_dim] != ugrid_dim:
            # claimed by an earlier connectivity under a different name, so this
            # one is renamed on its own. swap_dims runs first, hence the key is
            # the name that claim already gave the dimension.
            per_var_dim_dict[conn_name] = {dim_dict[source_dim]: ugrid_dim}

    ds = ds.swap_dims(dim_dict)

    # the claims dim_dict had no room for: same dimension, a different name.
    # swap_dims just renamed FESOM's n3 to n_max_face_nodes everywhere; this then
    # gives face_edge_connectivity its own n_max_face_edges, and likewise
    # face_face_connectivity its own n_max_face_faces.
    for conn_name, rename_dict in per_var_dim_dict.items():
        ds[conn_name] = ds[conn_name].rename(rename_dict)

    return ds, dim_dict


def _encode_ugrid(ds):
    """Encodes an unstructured grid represented under a ``Grid`` object as a
    ``xr.Dataset`` with an updated grid topology variable."""

    if "grid_topology" in ds:
        ds = ds.drop_vars(["grid_topology"])

    # copy so the additions below never leak into the module-level constant
    grid_topology = dict(ugrid.BASE_GRID_TOPOLOGY_ATTRS)

    if ugrid.EDGE_DIM in ds.dims:
        grid_topology["edge_dimension"] = ugrid.EDGE_DIM

    if "face_lon" in ds:
        grid_topology["face_coordinates"] = "face_lon face_lat"
    if "edge_lon" in ds:
        grid_topology["edge_coordinates"] = "edge_lon edge_lat"

    # TODO: Encode spherical (i.e. node_x) coordinates eventually (need to extend ugrid conventions)

    for conn_name in ugrid.CONNECTIVITY_NAMES:
        if conn_name in ds:
            grid_topology[conn_name] = conn_name

    grid_topology_da = xr.DataArray(data=-1, attrs=grid_topology)

    ds = ds.assign(grid_topology=grid_topology_da)
    # Copy global attributes and convert booleans to integers
    new_attrs = {}
    for key, value in ds.attrs.items():
        if isinstance(value, bool):
            new_attrs[key] = int(value)  # Convert boolean to integer
        else:
            new_attrs[key] = value
    ds.attrs = new_attrs

    return ds


def _standardize_connectivity(ds, conn_name):
    """Standardizes the fill values and data type for a given connectivity
    variable.

    Parameters
    ----------
    ds : xarray.Dataset
        Input Dataset
    conn_name : str
        The name of the connectivity variable to standardize.

    Returns
    -------
    ds : xarray.Dataset
        Input Dataset with standardized connectivity variable.
    """

    # Extract the connectivity variable
    conn = ds[conn_name]

    # Determine the original fill value
    if "_FillValue" in conn.attrs:
        original_fv = conn.attrs["_FillValue"]
    elif conn.isnull().any():
        original_fv = np.nan
    else:
        original_fv = None

    # Check if dtype or fill value needs to be standardized
    if conn.dtype != INT_DTYPE or original_fv != INT_FILL_VALUE:
        # Replace fill values and set the correct dtype
        new_conn = _replace_fill_values(
            grid_var=conn,
            original_fill=original_fv,
            new_fill=INT_FILL_VALUE,
            new_dtype=INT_DTYPE,
        )

        # Check if 'start_index' attribute exists
        if "start_index" in conn.attrs:
            # Retrieve and convert 'start_index'
            start_index = INT_DTYPE(conn.attrs["start_index"])

            # Perform conditional subtraction using `.where()`
            new_conn = new_conn.where(
                new_conn == INT_FILL_VALUE, new_conn - start_index
            )
        else:
            # Identify non-fill value indices
            fill_value_indices = new_conn != INT_FILL_VALUE

            # Compute the minimum start_index from non-fill values
            start_index = new_conn.where(fill_value_indices).min()
            # .item()

            # Convert start_index to the desired integer dtype
            start_index = INT_DTYPE(start_index)

            # Perform conditional subtraction using `.where()`
            new_conn = new_conn.where(
                new_conn == INT_FILL_VALUE, new_conn - start_index
            )

        # Update the connectivity variable in the dataset
        ds = ds.assign({conn_name: new_conn})

        # Update the '_FillValue' attribute
        ds[conn_name].attrs["_FillValue"] = INT_FILL_VALUE

    return ds


def _is_ugrid(ds):
    """Check mesh topology and dimension."""
    node_coords_dv = ds.filter_by_attrs(node_coordinates=lambda v: v is not None)
    face_conn_dv = ds.filter_by_attrs(face_node_connectivity=lambda v: v is not None)
    topo_dim_dv = ds.filter_by_attrs(topology_dimension=lambda v: v is not None)
    mesh_topo_dv = ds.filter_by_attrs(cf_role="mesh_topology")
    return (
        len(mesh_topo_dv) != 0
        and len(topo_dim_dv) != 0
        and len(face_conn_dv) != 0
        and len(node_coords_dv) != 0
    )


def _validate_minimum_ugrid(grid_ds):
    """Checks whether a given ``grid_ds`` meets the requirements for a minimum
    unstructured grid encoded in the UGRID conventions, containing a set of (x,
    y) latlon coordinates and face node connectivity."""
    return (
        ("node_lon" in grid_ds and "node_lat" in grid_ds)
        or ("node_x" in grid_ds and "node_y" in grid_ds and "node_z" in grid_ds)
        and "face_node_connectivity" in grid_ds
    )
