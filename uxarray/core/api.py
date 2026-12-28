from __future__ import annotations

import os
from collections.abc import Hashable, Iterable, Mapping, Sequence
from pathlib import Path
from typing import Any
from warnings import warn

import numpy as np
import pandas as pd
import xarray as xr

from uxarray.core.dataarray import UxDataArray
from uxarray.core.dataset import UxDataset
from uxarray.core.utils import (
    _get_grid,
    _map_dataset_to_ugrid,
    _open_dataset_with_fallback,
    match_chunks_to_ugrid,
)
from uxarray.errors import GridInvalidError, GridsMismatchError, GridStructureError
from uxarray.grid import Grid
from uxarray.io._scrip import (
    _detect_multigrid,
    _extract_single_grid,
    _read_scrip,
    _resolve_cell_dims,
    _stack_cell_dims,
)

__all__ = [
    "list_grid_names",
    "open_dataset",
    "open_grid",
    "open_mfdataset",
    "open_multigrid",
]


def open_grid(
    grid_filename_or_obj: str | os.PathLike[Any] | dict | xr.Dataset,
    chunks=None,
    use_dual: bool = False,
    *,
    return_chunks=False,
    **kwargs: dict[str, Any],
):
    """Constructs and returns a ``Grid`` from a grid file.

    Parameters
    ----------
    grid_filename_or_obj : str | os.PathLike[Any] | dict | xr.dataset
        Specifies the unstructured grid topology.
        Strings and Path objects are interpreted as a path to a grid file.
        Most files are opened via ``xr.open_dataset(..., **kwargs)``.
        Files with special extensions (".shp" or ".geojson") use ``geopandas.read_file`` instead,
        and reject additional kwargs; see also ``Grid.from_file``.
        Dictionaries and xarray Datasets assume that each variable is in the UGRID conventions,
        and will be used to create a ``ux.Grid``.
    chunks : int, dict, 'auto' or None, default: None
        If provided, used to load the grid into dask arrays.

        - ``chunks="auto"`` will use dask ``auto`` chunking taking into account the
          engine preferred chunks.
        - ``chunks=None`` skips using dask, which is generally faster for
          small arrays.
        - ``chunks=-1`` loads the data with dask using a single chunk for all arrays.
        - ``chunks={}`` loads the data with dask using the engine's preferred chunk
          size, generally identical to the format's chunk size. If not available, a
          single chunk for all arrays.

        See dask chunking for more details.
    use_dual : bool, optional
        Specify whether to use the primal (use_dual=False) or dual (use_dual=True) mesh if the file type is MPAS
    return_chunks : bool, default=False
        Whether to also return chunks. If True, returns ``(grid, chunks)``,
        with ``chunks`` usually equivalent to the input ``chunks``,
        but possibly corrected to match the grid's dimensions.
    merge_coincident_nodes : bool, default=True
        Passed through ``**kwargs`` for dataset and file inputs, except for geopandas files
        (where it is silently ignored). Set to False to preserve original node connectivity,
        including faces that would acquire nonconsecutive repeated corners after merging.
        Dual construction still rejects referenced duplicates.
    **kwargs
        Additional arguments passed on to ``xarray.open_dataset``.
        Refer to the :func:`xarray docs <xarray.open_dataset>`
        for accepted keyword arguments.

    Returns
    -------
    uxgrid : uxarray.Grid
        Initialized ``ux.Grid``  object from the provided ``grid_filename_or_obj``

    Examples
    --------
    >>> import uxarray as ux
    >>> grid_path = ux.tutorial.file_path("outCSne30")

    Open a grid from a file path

    >>> uxgrid = ux.open_grid(grid_path)
    >>> uxgrid.n_face
    5400

    Lazily load grid variables using Dask

    >>> uxgrid = ux.open_grid(grid_path, chunks=-1)
    """
    # The actual input value for the chunk_grid kwarg:
    _chunk_grid = kwargs.pop("chunk_grid", True)
    # Whether to do any chunking:
    _chunking = chunks is not None and _chunk_grid

    # geopandas bookkeeping (must handle this before match_chunks_to_ugrid(),
    # which calls xr.open_dataset on the file and fails for geopandas files)
    is_geopandas_file = (
        isinstance(grid_filename_or_obj, (str, os.PathLike))
        and os.path.splitext(grid_filename_or_obj)[1].lower()
        in Grid._GEOPANDAS_FILE_EXTENSIONS
    )
    if is_geopandas_file:
        # crash if any unsupported-for-geopandas kwargs were provided.
        # (intentionally silently ignore merge_coincident_nodes; see docstring)
        kwargs.pop("merge_coincident_nodes", None)
        # special case for chunks/chunk_grid kwargs: ignore if values imply no chunking.
        _got_kw = list(kwargs.keys()) + (["chunks"] if _chunking else [])
        # generic kw handling
        if len(_got_kw) > 0:
            errmsg = (
                f"open_grid() for geopandas files (extension one of: {set(Grid._GEOPANDAS_FILE_EXTENSIONS)}) "
                f"got unexpected keyword argument(s) {_got_kw!r}, when"
            )
            if _chunking:
                errmsg += " chunk_grid=True, chunks is not None, and"
            errmsg += f" filepath={grid_filename_or_obj!r}."
            raise TypeError(errmsg)

    # kwargs bookkeeping
    if chunks is not None and not is_geopandas_file:
        chunks = match_chunks_to_ugrid(grid_filename_or_obj, chunks)
    grid_chunks = chunks if _chunking else None
    merge_coincident_nodes = kwargs.pop("merge_coincident_nodes", True)

    # Special case for FESOM2 ASCII Dataset (stored as a directory)
    if isinstance(grid_filename_or_obj, (str, os.PathLike)) and os.path.isdir(
        grid_filename_or_obj
    ):
        nod2d_path = os.path.join(grid_filename_or_obj, "nod2d.out")
        elem2d_path = os.path.join(grid_filename_or_obj, "elem2d.out")
        if os.path.isfile(nod2d_path) and os.path.isfile(elem2d_path):
            grid = Grid.from_dataset(grid_filename_or_obj)
        else:
            _missing = []
            if not os.path.isfile(nod2d_path):
                _missing.append("'nod2d.out'")
            if not os.path.isfile(elem2d_path):
                _missing.append("'elem2d.out'")
            raise FileNotFoundError(
                "open_grid(directory) expects FESOM2 ASCII dataset with 'nod2d.out' and 'elem2d.out' files, but "
                f"got directory={os.path.abspath(grid_filename_or_obj)!r}, which is missing {' and '.join(_missing)}."
            )

    elif is_geopandas_file:
        # Use geopandas backend to read from file
        if not os.path.exists(grid_filename_or_obj):
            # (explicit FileNotFoundError instead of pyogrio.errors.DataSourceError)
            raise FileNotFoundError(
                f"No such file or directory: {os.path.abspath(grid_filename_or_obj)!r}"
            )
        grid = Grid.from_file(grid_filename_or_obj, backend="geopandas")

    elif isinstance(grid_filename_or_obj, dict):
        # Unpack the dictionary and construct a grid from topology
        grid = Grid.from_topology(**grid_filename_or_obj)

    elif isinstance(grid_filename_or_obj, (list, tuple, np.ndarray, xr.DataArray)):
        # Construct grid from face vertices
        grid = Grid.from_face_vertices(grid_filename_or_obj, **kwargs)

    elif isinstance(grid_filename_or_obj, xr.Dataset):
        # Construct a grid from a dataset file
        grid = Grid.from_dataset(
            grid_filename_or_obj,
            use_dual=use_dual,
            merge_coincident_nodes=merge_coincident_nodes,
        )

    else:
        # Attempt to use Xarray directly for remaining input types
        grid_ds = _open_dataset_with_fallback(
            grid_filename_or_obj, chunks=grid_chunks, **kwargs
        )
        grid = Grid.from_dataset(
            grid_ds,
            use_dual=use_dual,
            merge_coincident_nodes=merge_coincident_nodes,
        )

    if grid.source_grid_spec == "Structured":
        raise GridStructureError(
            f"open_grid() is not intended for structured (lat/lon) grids or data, but "
            f"received a grid with source_grid_spec={grid.source_grid_spec!r}. "
            f"For structured grids, consider ux.Grid.from_structured() instead."
        )

    # Return the grid (and chunks, if requested) in a consistent manner.
    if return_chunks:
        return grid, chunks
    else:
        return grid


type MaskValue = Any | Sequence[Any]
type MaskActiveValue = MaskValue | Mapping[str, MaskValue] | None


def open_multigrid(
    grid_filename_or_obj: str | Path | xr.Dataset,
    gridnames: list[str] | None = None,
    mask_filename: str | Path | xr.Dataset | None = None,
    mask_active_value: MaskActiveValue = 1,
    **kwargs: dict[str, Any],
) -> dict[str, Grid]:
    """Open a multi-grid SCRIP file and construct ``Grid`` objects.

    Parameters
    ----------
    grid_filename_or_obj : str, Path or xr.Dataset
        Path to the multi-grid SCRIP file or an already opened dataset.
    gridnames : list of str, optional
        Specific grid names to load. If ``None``, all grids are loaded.
    mask_filename : str, Path or xr.Dataset, optional
        Optional path to a mask file containing ``<grid>.msk`` variables.
        Defaults to retaining cells where mask value equals 1.
    mask_active_value : scalar, sequence or mapping[str, scalar/sequence], optional
        Mask value(s) treated as active. Provide a scalar or sequence to apply to
        all grids, or a dict keyed by grid name for per-grid overrides. When a
        mapping is provided and a grid name is not found, the fallback is the
        mapping's ``"_default"``/``"default"`` entry if present, otherwise 1.
    **kwargs : dict, optional
        Extra keyword arguments forwarded to :func:`xarray.open_dataset`
        when opening ``grid_filename_or_obj``.

    Returns
    -------
    dict[str, Grid]
        Dictionary mapping grid names to ``Grid`` objects.
    """
    grid_ds_opened = False
    if isinstance(grid_filename_or_obj, xr.Dataset):
        grid_ds = grid_filename_or_obj
    else:
        grid_ds = xr.open_dataset(grid_filename_or_obj, **kwargs)
        grid_ds_opened = True

    mask_ds = None
    mask_ds_opened = False
    if mask_filename is not None:
        if isinstance(mask_filename, xr.Dataset):
            mask_ds = mask_filename
        else:
            mask_ds = xr.open_dataset(mask_filename)
            mask_ds_opened = True

    # human-readable str telling what was provided to open_multigrid(). Useful for error messages.
    if isinstance(grid_filename_or_obj, (str, os.PathLike)):
        _provided_input_str = f"file, {os.path.abspath(grid_filename_or_obj)!r}"
    else:
        _provided_input_str = type(grid_filename_or_obj).__name__

    try:
        active_value_map: Mapping[str, MaskValue] | None = (
            mask_active_value if isinstance(mask_active_value, Mapping) else None
        )
        default_active_value: MaskValue = (
            active_value_map.get("_default", active_value_map.get("default", 1))
            if active_value_map is not None
            else (mask_active_value if mask_active_value is not None else 1)
        )
        if default_active_value is None:
            default_active_value = 1

        active_value_cache: dict[str, np.ndarray] = {}

        def _normalize_active_values(value: MaskValue | None) -> np.ndarray:
            """Normalize mask active values to a 1D numpy array."""
            if value is None:
                value = default_active_value

            if isinstance(value, (str, bytes)) or not np.iterable(value):
                return np.asarray([value])

            return np.asarray(list(value)).ravel()

        def _active_mask_values_for_grid(grid_name: str) -> np.ndarray:
            """Return the active mask value(s) for a grid as a 1D array."""
            cached = active_value_cache.get(grid_name)
            if cached is not None:
                return cached

            if active_value_map is not None:
                value = active_value_map.get(grid_name, default_active_value)
            else:
                value = (
                    mask_active_value
                    if mask_active_value is not None
                    else default_active_value
                )

            active_values = _normalize_active_values(value)
            active_value_cache[grid_name] = active_values
            return active_values

        format_type, grids_dict = _detect_multigrid(grid_ds)

        if format_type == "single_scrip":
            if gridnames is not None and "grid" not in gridnames:
                raise ValueError(
                    f"Requested grids (gridnames={gridnames}) not found in the provided {_provided_input_str}, "
                    "in open_multigrid(). Only 'grid' is available in single-grid SCRIP files."
                )
            grid_ds_ugrid, source_dims_dict = _read_scrip(grid_ds)
            return {
                "grid": Grid(
                    grid_ds_ugrid,
                    source_grid_spec="Scrip",
                    source_dims_dict=source_dims_dict,
                )
            }

        if not grids_dict:
            raise GridInvalidError(
                f"Failed to detect any grids in the provided {_provided_input_str}, in open_multigrid()."
            )

        available_grids = list(grids_dict.keys())

        if gridnames is None:
            grids_to_load = available_grids
        else:
            if isinstance(gridnames, str):
                requested = [gridnames]
            else:
                requested = list(gridnames)

            grids_to_load = []
            for name in requested:
                if name not in grids_dict:
                    raise ValueError(
                        f"open_multigrid() grid '{name}' not found in the provided {_provided_input_str}, "
                        f"in open_multigrid(). Available grids: {available_grids}"
                    )
                grids_to_load.append(name)

        loaded_grids: dict[str, Grid] = {}
        for grid_name in grids_to_load:
            metadata = grids_dict[grid_name]
            scrip_ds = _extract_single_grid(grid_ds, grid_name, metadata)
            grid_ds_ugrid, source_dims_dict = _read_scrip(scrip_ds)

            grid = Grid(
                grid_ds_ugrid,
                source_grid_spec="Scrip",
                source_dims_dict=source_dims_dict,
            )

            if mask_ds is not None:
                mask_var = f"{grid_name}.msk"
                if mask_var in mask_ds:
                    mask_da = mask_ds[mask_var]
                    mask_cell_dims = _resolve_cell_dims(metadata, mask_da.dims)
                    mask_flat = _stack_cell_dims(mask_da, mask_cell_dims, "grid_size")
                    mask_values = np.asarray(mask_flat.values)
                    active_values = _active_mask_values_for_grid(grid_name)
                    active_mask = np.isin(mask_values, active_values)
                    active_indices = np.flatnonzero(active_mask)
                    grid = grid.isel(n_face=active_indices)
                else:
                    _provided_mask_str = (
                        f"file, {os.path.abspath(mask_filename)!r}"
                        if isinstance(mask_filename, (str, os.PathLike))
                        else type(mask_filename).__name__
                    )
                    warn(
                        f"Mask variable {mask_var!r} not found in the provided mask {_provided_mask_str}. "
                        f"Grid {grid_name!r} will be returned without masking."
                    )

            loaded_grids[grid_name] = grid

        return loaded_grids
    finally:
        if grid_ds_opened:
            grid_ds.close()
        if mask_ds is not None and mask_ds_opened:
            mask_ds.close()


def list_grid_names(
    grid_filename_or_obj: str | Path | xr.Dataset, **kwargs: dict[str, Any]
) -> list[str]:
    """List all grid names available within a grid file.

    Parameters
    ----------
    grid_filename_or_obj : str, Path or xr.Dataset
        Path to the grid file or an already opened dataset.
    **kwargs : dict, optional
        Additional keyword arguments forwarded to :func:`xarray.open_dataset`.

    Returns
    -------
    list[str]
        ``['grid']`` for single-grid files or the detected grid names for
        multi-grid files.
    """
    grid_ds_opened = False
    if isinstance(grid_filename_or_obj, xr.Dataset):
        grid_ds = grid_filename_or_obj
    else:
        grid_ds = xr.open_dataset(grid_filename_or_obj, **kwargs)
        grid_ds_opened = True

    try:
        format_type, grids_dict = _detect_multigrid(grid_ds)
        names = list(grids_dict.keys())
        if format_type == "single_scrip":
            return names or ["grid"]
        return names
    finally:
        if grid_ds_opened:
            grid_ds.close()


def open_dataset(
    grid_filename_or_obj: str | os.PathLike[Any] | dict | xr.Dataset | Grid,
    filename_or_obj: str | os.PathLike[Any] | xr.Dataset | None = None,
    chunks=None,
    chunk_grid: bool = True,
    use_dual: bool = False,
    grid_kwargs: dict[str, Any] | None = None,
    **kwargs: dict[str, Any],
) -> UxDataset:
    """Wraps ``xarray.open_dataset()`` for loading data paired with an unstructured grid.

    Parameters
    ----------
    grid_filename_or_obj : str | os.PathLike[Any] | dict | xr.Dataset | Grid
        Specifies the unstructured grid toplogy.

        - Strings and Path objects are interpreted as a path to a grid file.
          A path to a directory containing grid files (e.g. a FESOM2 ASCII grid) is also accepted.
          but only when ``filename_or_obj`` is also provided to separately specify the dataset data.
        - A dict must specify UGRID variables ``node_lon``, ``node_lat``, and ``face_node_connectivity``,
          as per :meth:`uxarray.Grid.from_topology`.
        - An ``xarray.Dataset`` must contain grid information in any supported unstructured format.
        - An existing ``ux.Grid`` is attached directly without reconstructing or modifying it,
          allowing its cached properties to be shared across datasets.

        Also specifies the dataset data if ``filename_or_obj`` is not provided. This single-argument
        form requires ``grid_filename_or_obj`` to be a string, Path, or ``xarray.Dataset``, and causes
        the resulting dataset to be populated with all variables it contains, including grid variables.
    filename_or_obj : str | os.PathLike[Any] | xr.Dataset, optional
        String or Path object as a path to a netCDF file or an OpenDAP URL that
        stores the actual data set, or an already-open ``xarray.Dataset``. It
        is the same ``filename_or_obj`` in ``xarray.open_dataset``. If omitted,
        ``grid_filename_or_obj`` is also used as the data source instead.
    chunks : int, dict, 'auto' or None, default: None
        If provided, used to load file-based data into dask arrays. For an
        ``xarray.Dataset`` data input, this parameter is applied when
        ``grid_filename_or_obj`` is an existing ``Grid``. In that case, the
        chunks apply to the returned ``UxDataset``; the input dataset retains
        its original dimensions, values, and chunking.

        - ``chunks="auto"`` will use dask ``auto`` chunking taking into account the
          engine preferred chunks.
        - ``chunks=None`` skips using dask, which is generally faster for
          small arrays.
        - ``chunks=-1`` loads the data with dask using a single chunk for all arrays.
        - ``chunks={}`` loads the data with dask using the engine's preferred chunk
          size, generally identical to the format's chunk size. If not available, a
          single chunk for all arrays.

    chunk_grid : bool, default: True
        If valid chunks are passed in, determines whether to also apply the same
        chunks when constructing a ``Grid``. An existing ``Grid`` is reused
        unchanged, including its chunking. With an existing ``Grid``, passing
        non-None ``chunks`` and ``chunk_grid=True`` raises ``ValueError``.
        Set ``chunk_grid=False`` to chunk only the data, or call ``Grid.chunk()``
        explicitly before opening data to change the grid's chunking.
    use_dual : bool, optional
        Specify whether to use the primal (use_dual=False) or dual (use_dual=True) mesh if the file type is MPAS.
        ``use_dual=True`` is not supported for an existing ``Grid``; select
        the desired mesh when constructing the grid.
    grid_kwargs : dict, optional
        Additional arguments passed on to ``ux.open_grid`` when opening up a Grid File.
        Must be empty or ``None`` when passing an existing ``Grid``.
    **kwargs
        Additional arguments passed on to ``xarray.open_dataset``.
        Refer to the :func:`xarray docs <xarray.open_dataset>`
        for accepted keyword arguments.

    Returns
    -------
    uxds : uxarray.UxDataset
        Dataset with linked `uxgrid` property of type `Grid`.

    Raises
    ------
    ValueError
        If ``filename_or_obj`` is omitted and ``grid_filename_or_obj`` is a directory.
    TypeError
        If ``filename_or_obj`` is omitted and ``grid_filename_or_obj`` is not a path or ``xarray.Dataset``.
    uxarray.errors.GridInvalidError
        If no supported grid format can be detected in the grid input.

    Notes
    -----
    The grid need not be a complete or fully UGRID-compliant mesh, nor represent
    a spherical/Earth-science domain. A partial grid can be opened; operations
    requiring information absent from the file will raise when used, but
    unrelated functionality remains available.

    Examples
    --------
    >>> import uxarray as ux
    >>> grid_path = ux.tutorial.file_path("outCSne30-vortex", "grid")
    >>> data_path = ux.tutorial.file_path("outCSne30-vortex", "data")
    >>> combined_path = ux.tutorial.file_path("mpas-QU-oQU480", "grid")
    >>> other_path = ux.tutorial.file_path("outCSne30-timeseries", "data")

    1. Open a dataset with a grid file and data file

    >>> ux_ds = ux.open_dataset(grid_path, data_path)
    >>> ux_ds["psi"].dims
    ('n_face',)

    2. Open a dataset stored in a single combined grid-and-data file

    >>> ux_ds = ux.open_dataset(combined_path)
    >>> "bottomDepth" in ux_ds
    True

    Or from an already-open combined ``xarray.Dataset``

    >>> import xarray as xr
    >>> ux_ds = ux.open_dataset(xr.open_dataset(combined_path))
    >>> "bottomDepth" in ux_ds
    True

    3. Reuse one grid for two data files on the same mesh

    >>> uxgrid = ux.open_grid(grid_path)
    >>> vortex = ux.open_dataset(uxgrid, data_path)
    >>> other = ux.open_dataset(uxgrid, other_path)
    >>> vortex.uxgrid is other.uxgrid
    True
    """
    if grid_kwargs is None:
        grid_kwargs = {}

    if filename_or_obj is None:
        if isinstance(grid_filename_or_obj, (str, os.PathLike)):
            if os.path.isdir(grid_filename_or_obj):
                raise ValueError(
                    "ux.open_dataset(arg0) with no other arguments and arg0 a single directory is not supported, "
                    f"but got arg0 indicating path to directory: {os.path.abspath(grid_filename_or_obj)!r}."
                    "Supply a path to a grid file instead. Directory-based grids (e.g. a "
                    "FESOM2 ASCII grid) are only recognized when a separate data file is "
                    "also provided, i.e. ux.open_dataset(grid_directory, data_file)."
                )

            ds = _open_dataset_with_fallback(
                grid_filename_or_obj,
                chunks=match_chunks_to_ugrid(grid_filename_or_obj, chunks),
                **kwargs,
            )
        elif isinstance(grid_filename_or_obj, xr.Dataset):
            ds = grid_filename_or_obj
        else:
            raise TypeError(
                "Expected grid_filename_or_obj to be a file path or xarray.Dataset when filename_or_obj "
                f"is not provided, but got type(grid_filename_or_obj)={type(grid_filename_or_obj)}, "
                "in ux.open_dataset(grid_filename_or_obj, filename_or_obj=None)."
            )

        uxgrid, _ = _get_grid(
            ds, chunks, chunk_grid, use_dual, grid_kwargs, _fname="ux.open_dataset"
        )
        filename_or_obj = grid_filename_or_obj
    else:
        # Construct a Grid, validate parameters, and correct chunks
        uxgrid, corrected_chunks = _get_grid(
            grid_filename_or_obj,
            chunks,
            chunk_grid,
            use_dual,
            grid_kwargs,
            _fname="ux.open_dataset",
        )

        # Load the data as a Xarray Dataset
        if isinstance(filename_or_obj, xr.Dataset):
            ds = filename_or_obj
            if isinstance(grid_filename_or_obj, Grid) and corrected_chunks is not None:
                data_chunks = corrected_chunks
                if isinstance(data_chunks, dict):
                    data_chunks = {
                        dim: size for dim, size in data_chunks.items() if dim in ds.dims
                    }
                ds = ds.chunk(data_chunks)
        else:
            ds = _open_dataset_with_fallback(
                filename_or_obj, chunks=corrected_chunks, **kwargs
            )

    # Map original dimensions to the UGRID conventions
    ds = _map_dataset_to_ugrid(ds, uxgrid, _fname="ux.open_dataset")

    # Create a UXarray Dataset by linking the Xarray Dataset with a UXarray Grid
    source_datasets = (
        None if isinstance(filename_or_obj, xr.Dataset) else str(filename_or_obj)
    )

    return UxDataset(ds, uxgrid=uxgrid, source_datasets=source_datasets)


def open_mfdataset(
    grid_filename_or_obj: str | os.PathLike[Any] | dict | xr.Dataset | Grid,
    paths: str | os.PathLike,
    chunks=None,
    chunk_grid: bool = True,
    use_dual: bool = False,
    grid_kwargs: dict[str, Any] | None = None,
    **kwargs: dict[str, Any],
) -> UxDataset:
    """Wraps ``xarray.open_mfdataset()`` to support reading in a grid and
    multiple data files together.

    Parameters
    ----------
    grid_filename_or_obj : str | os.PathLike[Any] | dict | xr.Dataset | Grid
        Specifies the unstructured grid topology.

        - Strings and Path objects are interpreted as a path to a grid file.
        - A dict must specify UGRID variables ``node_lon``, ``node_lat``, and ``face_node_connectivity``,
          as per :meth:`uxarray.Grid.from_topology`.
        - An ``xarray.Dataset`` must contain grid information in any supported unstructured format.
        - An existing ``ux.Grid`` is attached directly without reconstructing or modifying it,
          allowing its cached properties to be shared across datasets.

    paths : string, required
        Either a string glob in the form ``"path/to/my/files/*.nc"`` or an explicit
        list of files to open. It is the same ``paths`` in ``xarray.open_mfdataset``.
    chunks : int, dict, 'auto' or None, default: None
        If provided, used to load the data into dask arrays.

        - ``chunks="auto"`` will use dask ``auto`` chunking taking into account the
          engine preferred chunks.
        - ``chunks=None`` skips using dask, which is generally faster for
          small arrays.
        - ``chunks=-1`` loads the data with dask using a single chunk for all arrays.
        - ``chunks={}`` loads the data with dask using the engine's preferred chunk
          size, generally identical to the format's chunk size. If not available, a
          single chunk for all arrays.

    chunk_grid : bool, default: True
        If valid chunks are passed in, determines whether to also apply the same
        chunks when constructing a ``Grid``. An existing ``Grid`` is reused
        unchanged, including its chunking. With an existing ``Grid``, passing
        non-None ``chunks`` and ``chunk_grid=True`` raises ``ValueError``.
        Set ``chunk_grid=False`` to chunk only the data, or call ``Grid.chunk()``
        explicitly before opening data to change the grid's chunking.
    use_dual : bool, optional
        Specify whether to use the primal (use_dual=False) or dual (use_dual=True) mesh if the file type is MPAS.
        ``use_dual=True`` is not supported for an existing ``Grid``; select
        the desired mesh when constructing the grid.
    grid_kwargs : dict, optional
        Additional arguments passed on to ``ux.open_grid`` when opening up a Grid File.
        Must be empty or ``None`` when passing an existing ``Grid``.
    **kwargs
        Additional arguments passed on to ``xarray.open_mfdataset``.
        Refer to the :func:`xarray docs <xarray.open_mfdataset>`
        for accepted keyword arguments.

    Returns
    -------
    uxds : uxarray.UxDataset
        Dataset with the unstructured grid.

    Examples
    --------
    Open grid file along with multiple data files (two or more)

    >>> import uxarray as ux
    >>> grid_path = ux.tutorial.file_path("quad-hexagon-random", "grid")
    >>> data_paths = ux.tutorial.file_paths("quad-hexagon-random")
    >>> data_dir = data_paths[0].parent

    1. Open from an explicit list of files containing different variables

    >>> ux_ds = ux.open_mfdataset(grid_path, data_paths)
    >>> sorted(ux_ds.data_vars)
    ['random_data_edge', 'random_data_face', 'random_data_node']

    2. Open from a string glob matching the same files

    >>> ux_ds = ux.open_mfdataset(grid_path, f"{data_dir}/random-*-data.nc")
    >>> sorted(ux_ds.data_vars)
    ['random_data_edge', 'random_data_face', 'random_data_node']

    3. Reuse an existing grid with the same data files

    >>> uxgrid = ux.open_grid(grid_path)
    >>> ux_ds = ux.open_mfdataset(uxgrid, data_paths)
    >>> ux_ds.uxgrid is uxgrid
    True
    """
    if grid_kwargs is None:
        grid_kwargs = {}

    # Construct a Grid, validate parameters, and correct chunks
    uxgrid, corrected_chunks = _get_grid(
        grid_filename_or_obj,
        chunks,
        chunk_grid,
        use_dual,
        grid_kwargs,
        _fname="ux.open_mfdataset",
    )

    # Load the data as a Xarray Dataset
    ds = xr.open_mfdataset(paths, chunks=corrected_chunks, **kwargs)

    # Map original dimensions to the UGRID conventions
    ds = _map_dataset_to_ugrid(ds, uxgrid, _fname="ux.open_mfdataset")

    # Create a UXarray Dataset by linking the Xarray Dataset with a UXarray Grid
    return UxDataset(ds, uxgrid=uxgrid, source_datasets=str(paths))


def concat(
    objs: Iterable[UxDataArray | UxDataset],
    dim: Hashable | xr.Variable | xr.DataArray | pd.Index,
    **kwargs: dict[str, Any],
):
    """concatenate uxarray objects along a new or existing dimension.

    Parameters
    ----------
    objs : iterable of UxDataArray or UxDataset
        uxarray objects to concatenate together. Each object is expected to
        consist of variables and coordinates with matching shapes except for
        along the concatenated dimension, and to have underlying grids which
        compare as equal. The first object's uxgrid is attached to the result.
    dim : Hashable or Variable or DataArray or pandas.Index
        Name of the dimension to concatenate along. This can either be a new
        dimension name, in which case it is added along axis=0, or an existing
        dimension name, in which case the location of the dimension is
        unchanged. If dimension is provided as a Variable, DataArray or Index, its name
        is used as the dimension to concatenate along and the values are added
        as a coordinate.
    **kwargs : dict, optional
        All additional kwargs forwarded directly to :func:`xarray.concat`.

    Returns
    -------
    concatenated: type of objs
        Concatenated uxarray object with the same type as the input objects.
    """
    objs = tuple(objs)
    try:
        ref_obj = objs[0]
    except IndexError as err:
        raise ValueError("concat requires at least one object to concatenate.") from err

    result_type = type(ref_obj)
    if not (
        issubclass(result_type, (UxDataArray, UxDataset))
        and all(isinstance(obj, result_type) for obj in objs)
    ):
        _types = {type(obj) for obj in objs}
        raise TypeError(
            "concat(objs, ...) expected either all UxDataArray "
            f"or all UxDataset objs, but got types: {_types}."
        )

    result_uxgrid = ref_obj.uxgrid
    for i, obj in enumerate(objs[1:], start=1):
        if result_uxgrid != obj.uxgrid:
            raise GridsMismatchError(
                "concat(objs, ...) expects equivalent grids for all objs, "
                f"but got objs[{i}].uxgrid != objs[0].uxgrid."
            )

    xarray_objs = [obj.to_xarray() for obj in objs]

    return result_type(xr.concat(xarray_objs, dim=dim, **kwargs), uxgrid=result_uxgrid)
