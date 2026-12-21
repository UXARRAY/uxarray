.. currentmodule:: uxarray

.. orphan:

.. _new-grid-format:

Adding Support for a New Grid Format
=====================================

Every grid format is converted into the UGRID conventions when it is read. Supporting
a new format therefore means writing a reader that produces a UGRID-encoded
``xarray.Dataset``, teaching UXarray to detect the format, and dispatching to the
reader. The existing readers in ``uxarray/io/`` (e.g. ``_esmf.py``, ``_icon.py``,
``_mpas.py``) are good templates.

This page is intended for contributors adding a new grid format; most users of
UXarray will not need it.

1. Write a Reader
------------------

Add a module ``uxarray/io/_<format>.py`` with a ``_read_<format>(in_ds)`` function
that takes the source ``xarray.Dataset`` and returns a tuple ``(grid_ds,
source_dims_dict)``:

* ``grid_ds`` must contain node coordinates (``node_lon`` and ``node_lat`` in degrees,
  or ``node_x``, ``node_y`` and ``node_z``) and ``face_node_connectivity``. Otherwise,
  ``Grid`` raises ``GridInvalidError``.
* ``face_node_connectivity`` has dimensions ``("n_face", "n_max_face_nodes")``, is
  zero-based, uses ``uxarray.constants.INT_DTYPE``, and pads faces with fewer nodes
  using ``uxarray.constants.INT_FILL_VALUE``.
* Use the dimension names, variable names and attributes defined in
  ``uxarray/conventions/ugrid.py`` (e.g. ``ugrid.NODE_DIM``, ``ugrid.NODE_LON_ATTRS``,
  ``ugrid.FACE_NODE_CONNECTIVITY_DIMS``, ``ugrid.FACE_NODE_CONNECTIVITY_ATTRS``).
* Parse any other variables the format provides (e.g. ``face_lon``/``face_lat``,
  ``n_nodes_per_face``, other connectivity). Anything missing is constructed on demand
  from the minimum variables above.
* ``source_dims_dict`` maps the source dimension names to UGRID dimension names (e.g.
  ``{"nCells": "n_face"}``). It is stored on the ``Grid`` and used by
  ``ux.open_dataset()`` to rename the dimensions of data variables.

A minimal reader for a format storing one-based connectivity padded with ``-1``:

.. code-block:: python

    import numpy as np
    import xarray as xr

    from uxarray.constants import INT_DTYPE, INT_FILL_VALUE
    from uxarray.conventions import ugrid


    def _myformat_to_ugrid_dims(in_ds):
        return {
            "nVerts": ugrid.NODE_DIM,
            "nCells": ugrid.FACE_DIM,
            "maxVerts": ugrid.N_MAX_FACE_NODES_DIM,
        }


    def _read_myformat(in_ds):
        out_ds = xr.Dataset()
        source_dims_dict = _myformat_to_ugrid_dims(in_ds)

        out_ds[ugrid.NODE_COORDINATES[0]] = xr.DataArray(
            in_ds["vert_lon"].values, dims=[ugrid.NODE_DIM], attrs=ugrid.NODE_LON_ATTRS
        )
        out_ds[ugrid.NODE_COORDINATES[1]] = xr.DataArray(
            in_ds["vert_lat"].values, dims=[ugrid.NODE_DIM], attrs=ugrid.NODE_LAT_ATTRS
        )

        conn = in_ds["cell_verts"].values.astype(INT_DTYPE)
        conn = np.where(conn > 0, conn - 1, INT_FILL_VALUE)
        out_ds["face_node_connectivity"] = xr.DataArray(
            conn,
            dims=ugrid.FACE_NODE_CONNECTIVITY_DIMS,
            attrs=ugrid.FACE_NODE_CONNECTIVITY_ATTRS,
        )

        return out_ds, source_dims_dict

While prototyping, the reader output can be passed directly to ``Grid`` without
registering the format:

.. code-block:: python

    import uxarray as ux

    in_ds = xr.Dataset(
        {
            "vert_lon": ("nVerts", [0.0, 1.0, 1.0, 0.0, 2.0]),
            "vert_lat": ("nVerts", [0.0, 0.0, 1.0, 1.0, 0.0]),
            "cell_verts": (("nCells", "maxVerts"), [[1, 2, 3, 4], [2, 5, 3, -1]]),
        }
    )

    grid_ds, source_dims_dict = _read_myformat(in_ds)
    uxgrid = ux.Grid(
        grid_ds, source_grid_spec="MyFormat", source_dims_dict=source_dims_dict
    )
    uxgrid.validate()

    data = xr.Dataset({"psi": ("nCells", [1.0, 2.0])})
    uxds = ux.open_dataset(uxgrid, data)  # "nCells" is renamed to "n_face"

2. Detect the Format
----------------------

In ``uxarray/io/utils.py``, add an ``_is_<format>(dataset)`` function that returns
``True`` when the dataset contains the variables and dimensions that identify the
format, and add a branch to ``_parse_grid_type()`` that returns the format name
(e.g. ``"MyFormat"``). The checks run in order and the first match wins, so test for
a combination of names that other formats do not share. If the format renames
dimensions, also add it to ``_get_source_dims_dict()`` in the same module so that
``chunks`` given with UGRID dimension names are applied to the source dimensions.

3. Dispatch to the Reader
---------------------------

Import the reader in ``uxarray/grid/grid.py`` and add an ``elif`` branch for the new
format name in ``Grid.from_dataset()``. ``ux.open_grid()`` and ``ux.open_dataset()``
both build grids through ``Grid.from_dataset()``, so no other changes are needed for
reading. The format name is stored as ``Grid.source_grid_spec``.

When the ``Grid`` is constructed, coincident nodes are merged unless the format is
listed in ``_SPECS_WITHOUT_COINCIDENT_NODES`` in ``uxarray/grid/connectivity.py``.
Only add a format there if its node layout makes duplicate nodes impossible.

Writing a grid back to the format is optional. It requires an ``_encode_<format>()``
function and a branch in ``Grid.to_xarray()``.

4. Tests and Documentation
----------------------------

* Add a small sample grid (and data file, if available) under
  ``test/meshfiles/<format>/``.
* Add ``test/io/test_<format>.py``, using the ``gridpath`` and ``datasetpath``
  fixtures from ``test/conftest.py`` to check the parsed dimensions, coordinates and
  connectivity, and loading data with ``ux.open_dataset()``.
* Add the sample file to ``test_parse_grid_type_detects_supported_formats`` in
  ``test/io/test_utils.py`` and to ``IO_READ_TEST_FORMATS`` in
  ``test/io/test_io_common.py``.
* Document the format in ``docs/user-guide/grid-formats.rst``: add it to the list of
  supported formats, add a section with references, and add a column to the
  "Parsed Variables" tables.
