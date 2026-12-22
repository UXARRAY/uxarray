from __future__ import annotations

import warnings
from collections.abc import Hashable, Iterable, Mapping
from html import escape
from typing import TYPE_CHECKING, Any, Literal
from warnings import warn

import numpy as np
import xarray as xr
from xarray.core import dtypes
from xarray.core.options import OPTIONS
from xarray.core.utils import UncachedAccessor

from uxarray.constants import GRID_DIMS
from uxarray.conventions.attrs import _drop_value_describing_attrs
from uxarray.core.aggregation import _uxda_grid_aggregate
from uxarray.core.arithmetic import UxSupportsArithmetic
from uxarray.core.azimuthal import _compute_azimuthal_mean
from uxarray.core.gradient import (
    _calculate_edge_face_difference,
    _calculate_edge_node_difference,
    _compute_gradient,
)
from uxarray.core.utils import (
    _map_dims_to_ugrid,
    _resolve_coordinate_labels_to_indices,
    _validate_indexers,
)
from uxarray.core.zonal import (
    _compute_conservative_zonal_mean_bands,
    _compute_non_conservative_zonal_mean,
    _compute_zonal_anomaly,
)
from uxarray.cross_sections import UxDataArrayCrossSectionAccessor
from uxarray.errors import (
    DataCenteringError,
    DimensionError,
    GridInvalidError,
    GridsMismatchError,
)
from uxarray.formatting_html import array_repr
from uxarray.grid import Grid
from uxarray.grid.area import _integration_face_areas
from uxarray.grid.dual import _dual_face_indices
from uxarray.grid.neighbors import DataArrayNeighborhood, Neighborhood
from uxarray.grid.validation import _check_duplicate_nodes_indices
from uxarray.io._healpix import get_zoom_from_cells
from uxarray.plot.accessor import UxDataArrayPlotAccessor
from uxarray.remap.accessor import RemapAccessor
from uxarray.subset import DataArraySubsetAccessor
from uxarray.utils.coords import (
    _assert_grid_dim_coord_consistent_if_in_both,
    _assign_grid_dim_indexer_coords_if_appropriate,
    _crash_if_1d_xarray_indexer_dim_in_uxarray_obj,
    _preserve_valid_coords,
)
from uxarray.utils.imports import _raise_hint_if_optional_deps_missing

if TYPE_CHECKING:
    import cartopy.crs as ccrs
    from cartopy.mpl.geoaxes import GeoAxes

    from uxarray.core.dataset import UxDataset


class UxDataArray(UxSupportsArithmetic, xr.DataArray):
    """Grid informed ``xarray.DataArray`` with an attached ``Grid`` accessor
    and grid-specific functionality.

    Parameters
    ----------
    uxgrid : uxarray.Grid
        The `Grid` object that makes this array aware of the unstructured
        grid topology it belongs to.
        Providing `None` is possible but intended for internal use only;
        if `None`, must set self.uxgrid before using any grid-aware methods.

    Other Parameters
    ----------------
    *args:
        Arguments for the ``xarray.DataArray`` class
    **kwargs:
        Keyword arguments for the ``xarray.DataArray`` class

    Notes
    -----
    See `xarray.DataArray <https://docs.xarray.dev/en/stable/generated/xarray.DataArray.html>`__
    for further information about DataArrays.

    Grid-Aware Accessor Methods
    ---------------------------
    The following methods return specialized accessors that preserve grid information:

    - ``groupby``: Groups data by dimension/coordinate
    - ``groupby_bins``: Groups data by bins
    - ``resample``: Resamples timeseries data
    - ``rolling``: Rolling window operations
    - ``coarsen``: Coarsens data by integer factors
    - ``weighted``: Weighted operations
    - ``rolling_exp``: Exponentially weighted rolling (requires numbagg)
    - ``cumulative``: Cumulative operations

    All these methods work identically to xarray but maintain the uxgrid attribute
    throughout operations.
    """

    # expected instance attributes, required for subclassing with xarray (as of v0.13.0)
    __slots__ = ("_uxgrid",)

    def __init__(self, *args, uxgrid: Grid | None = None, **kwargs):
        # Note: allowing uxgrid=None is not desirable (see issue #1620)
        #   but it is the default, to simplify subclassing from xarray.
        # E.g., self.isel() uses self._replace(), which goes to xarray.DataArray._replace(),
        #   which returns type(self)(...) with explicit kwargs only (no **kwargs),
        #   making it very challenging to pass uxgrid at time of construction.
        # Workaround here: clarified in docstring, and allow initial uxgrid=None,
        #   but crash with GridInvalidError upon accessing self.uxgrid, if still None.

        # Need self._uxgrid if None; self.uxgrid ensures value is actually a Grid.
        if uxgrid is None:
            self._uxgrid = uxgrid
        else:
            self.uxgrid = uxgrid
        super().__init__(*args, **kwargs)

    # declare various accessors
    plot = UncachedAccessor(UxDataArrayPlotAccessor)
    subset = UncachedAccessor(DataArraySubsetAccessor)
    remap = UncachedAccessor(RemapAccessor)
    cross_section = UncachedAccessor(UxDataArrayCrossSectionAccessor)

    def _repr_html_(self) -> str:
        if OPTIONS["display_style"] == "text":
            return f"<pre>{escape(repr(self))}</pre>"
        return array_repr(self)

    @classmethod
    def _construct_direct(cls, *args, **kwargs):
        """Override to make the result a ``uxarray.UxDataArray`` class."""
        return cls(xr.DataArray._construct_direct(*args, **kwargs))

    def _copy(self, **kwargs):
        """Override to make the result a complete instance of
        ``uxarray.UxDataArray``."""
        copied = super()._copy(**kwargs)

        deep = kwargs.get("deep", None)

        if deep:
            # Reinitialize the uxgrid assessor
            copied._uxgrid = self._uxgrid.copy()  # deep copy
        else:
            # Point to the existing uxgrid object
            copied._uxgrid = self._uxgrid

        return copied

    def _replace(self, *args, **kwargs):
        """Override to make the result a complete instance of
        ``uxarray.UxDataArray``."""
        da = super()._replace(*args, **kwargs)

        if isinstance(da, UxDataArray):
            da._uxgrid = self._uxgrid
        else:
            da = UxDataArray(da, uxgrid=self._uxgrid)

        return da

    @property
    def uxgrid(self) -> Grid:
        """Linked unstructured grid (``uxarray.Grid``) which the data resides on."""
        # _uxgrid=None should only cause crash during grid-aware operations.
        # So, internally: use self._uxgrid for non-grid-aware operations like _copy() or _replace(),
        # but self.uxgrid for everything else, like integrate().
        if self._uxgrid is None:
            # (comment in self.__init__ describes why this possibility exists.)
            raise GridInvalidError(
                f"Expected a uxarray.Grid; got {type(self).__name__}.uxgrid = None. "
                "Maybe you forgot to provide uxgrid when initializing this UxDataArray?"
            )
        return self._uxgrid

    @uxgrid.setter
    def uxgrid(self, ugrid_obj: Grid):
        if not isinstance(ugrid_obj, Grid):
            raise TypeError(
                f"Expected a uxarray.Grid; got value with type={type(ugrid_obj)} "
                f"(while setting {type(self).__name__}.uxgrid = value)."
            )
        self._uxgrid = ugrid_obj

    @property
    def _grid_dims(self) -> set[str]:
        """set of all grid dimensions associated with self.
        This is a (possibly-empty) subset of {"n_face", "n_edge", "n_node"}.
        """
        return {d for d in GRID_DIMS if d in self.dims}

    @property
    def _grid_dim(self) -> str:
        """name of the single grid dimension associated with self.
        This is "n_face", "n_edge", or "n_node" if exactly one is present in self.dims,
        else raises DataCenteringError.
        """
        grid_dims = self._grid_dims
        if len(grid_dims) == 1:
            return grid_dims.pop()
        else:
            if len(grid_dims) == 0:
                grid_dims = "none"
            raise DataCenteringError(
                f"Expected {type(self).__name__} with exactly 1 grid dimension, but got {grid_dims}, "
                f"in self.dims={self.dims}. Known grid dimensions are: {GRID_DIMS}."
            )

    @property
    def data_mapping(self):
        """Returns which grid element a data variable is mapped to.

        The mapping is inferred from the grid dimension present in the data
        variable:

        - ``"faces"`` if the data contains the ``n_face`` dimension
        - ``"edges"`` if the data contains the ``n_edge`` dimension
        - ``"nodes"`` if the data contains the ``n_node`` dimension
        - ``None`` if the data is not mapped to the grid

        Notes
        -----
        Additional locations described in the UGRID/spectral-element ecosystem
        (e.g. ``"face_average"``, ``"edge_orthogonal"``, ``"edge_parallel"``,
        ``"cgll"``, ``"dgll"``) cannot be inferred from a data variable's
        dimensions alone and are not currently distinguished here.

        Returns
        -------
        str or None
            One of ``"faces"``, ``"edges"``, ``"nodes"``, or ``None``.
        """
        if self._face_centered():
            return "faces"
        elif self._edge_centered():
            return "edges"
        elif self._node_centered():
            return "nodes"
        else:
            return None

    def to_geodataframe(
        self,
        periodic_elements: str = "exclude",
        projection=None,
        cache: bool = True,
        override: bool = False,
        engine: str = "spatialpandas",
        project: bool = True,
    ):
        """Constructs a ``GeoDataFrame`` consisting of polygons representing
        the faces of the current ``Grid`` with a face-centered data variable
        mapped to them.

        Periodic polygons (i.e. those that cross the antimeridian) can be handled using the ``periodic_elements``
        parameter. Setting ``periodic_elements='split'`` will split each periodic polygon along the antimeridian.
        Setting ``periodic_elements='exclude'`` will exclude any periodic polygon from the computed GeoDataFrame.
        Setting ``periodic_elements='ignore'`` will compute the GeoDataFrame assuming no corrections are needed, which
        is best used for grids that do not initially include any periodic polygons.

        Parameters
        ----------
        periodic_elements : str, optional
            Method for handling periodic elements. One of ['exclude', 'split', or 'ignore']:
            - 'exclude': Periodic elements will be identified and excluded from the GeoDataFrame
            - 'split': Periodic elements will be identified and split using the ``antimeridian`` package
            - 'ignore': No processing will be applied to periodic elements.
        projection: ccrs.Projection, optional
            Geographic projection used to transform polygons. Only supported when periodic_elements is set to
            'ignore' or 'exclude'
        cache: bool, optional
            Flag used to select whether to cache the computed GeoDataFrame
        override: bool, optional
            Flag used to select whether to ignore any cached GeoDataFrame
        engine: str, optional
            Selects what library to use for creating a GeoDataFrame. One of ['spatialpandas', 'geopandas']. Defaults
            to spatialpandas
        project: bool, optional
            Flag to select whether to project the polygons using the provided projection.
            If False, the projection is only used to determine the central coordinates.
            Cannot combine project=True (the default), with periodic_elements='split'
            and a non-None `projection`.

        Returns
        -------
        gdf : spatialpandas.GeoDataFrame or geopandas.GeoDataFrame
            The output ``GeoDataFrame`` with a filled out "geometry" column of polygons and a data column with the
            same name as the ``UxDataArray`` (or named ``var`` if no name exists)
        """

        if self.ndim > 1:
            # data is multidimensional, must be a 1D slice
            raise DimensionError(
                f"to_geodataframe() expected 1D data, got {self.ndim}D data with dims={self.dims}."
            )

        if self._face_centered():
            gdf, non_nan_polygon_indices = self.uxgrid.to_geodataframe(
                periodic_elements=periodic_elements,
                projection=projection,
                project=project,
                cache=cache,
                override=override,
                return_non_nan_polygon_indices=True,
                engine=engine,
            )

            # set a default variable name if the data array is not named
            var_name = self.name if self.name is not None else "var"

            if periodic_elements == "exclude":
                # index data to ignore data mapped to periodic elements
                _data = np.delete(
                    self.values,
                    self.uxgrid._gdf_cached_parameters["antimeridian_face_indices"],
                    axis=0,
                )
            else:
                _data = self.values

            if non_nan_polygon_indices is not None:
                # index data to ignore NaN polygons
                _data = _data[non_nan_polygon_indices]

            gdf[var_name] = _data

        else:
            raise DataCenteringError(
                f"to_geodataframe() expects data mapped to faces; got data_mapping={self.data_mapping!r} "
                f"(with sizes={dict(**self.sizes)}). Consider running "
                "``UxDataArray.topological_mean(destination='face')`` to aggregate the data onto faces."
            )

        return gdf

    def to_polycollection(
        self,
        periodic_elements: str = "exclude",
        projection: ccrs.Projection | None = None,
        return_indices: bool = False,
        cache: bool = True,
        override: bool = False,
        **kwargs,
    ):
        """Constructs a ``matplotlib.collections.PolyCollection``` consisting
        of polygons representing the faces of the current ``UxDataArray`` with
        a face-centered data variable mapped to them.

        Parameters
        ----------
        periodic_elements : str, optional
            Method for handling periodic elements. One of ['exclude', 'split', or 'ignore']:
            - 'exclude': Periodic elements will be identified and excluded from the GeoDataFrame
            - 'split': Periodic elements will be identified and split using the ``antimeridian`` package
            - 'ignore': No processing will be applied to periodic elements.
        projection: ccrs.Projection
            Cartopy geographic projection to use
        return_indices: bool
            Flag to indicate whether to return the indices of corrected polygons, if any exist
        cache: bool
            Flag to indicate whether to cache the computed PolyCollection
        override: bool
            Flag to indicate whether to override a cached PolyCollection, if it exists
        """
        # data is multidimensional, must be a 1D slice
        if self.ndim > 1:
            raise DimensionError(
                f"to_polycollection() expected 1D data, got {self.ndim}D data with dims={self.dims}."
            )

        if self._face_centered():
            poly_collection, corrected_to_original_faces = (
                self.uxgrid.to_polycollection(
                    override=override,
                    cache=cache,
                    periodic_elements=periodic_elements,
                    return_indices=True,
                    projection=projection,
                    **kwargs,
                )
            )

            if periodic_elements == "exclude":
                # index data to ignore data mapped to periodic elements
                _data = np.delete(
                    self.values,
                    self.uxgrid._poly_collection_cached_parameters[
                        "antimeridian_face_indices"
                    ],
                    axis=0,
                )
            elif periodic_elements == "split":
                _data = self.values[corrected_to_original_faces]
            else:
                _data = self.values

            if (
                self.uxgrid._poly_collection_cached_parameters[
                    "non_nan_polygon_indices"
                ]
                is not None
            ):
                # index data to ignore NaN polygons
                _data = _data[
                    self.uxgrid._poly_collection_cached_parameters[
                        "non_nan_polygon_indices"
                    ]
                ]

            poly_collection.set_array(_data)

            if return_indices:
                return poly_collection, corrected_to_original_faces
            else:
                return poly_collection
        else:
            raise DataCenteringError(
                f"to_polycollection() expects face-centered data; got data with data_mapping={self.data_mapping!r} "
                f"(with sizes={dict(**self.sizes)}). Consider running "
                "``UxDataArray.topological_mean(destination='face')`` to aggregate the data onto faces."
            )

    def to_raster(
        self,
        ax: GeoAxes,
        *,
        pixel_ratio: float | None = None,
        pixel_mapping: xr.DataArray | np.ndarray | None = None,
        return_pixel_mapping: bool = False,
    ):
        """
        Rasterizes a data variable stored on the faces of an unstructured grid onto the pixels of the provided Cartopy GeoAxes.

        Parameters
        ----------
        ax : GeoAxes
            A Cartopy :class:`~cartopy.mpl.geoaxes.GeoAxes` onto which the data will be rasterized.
            Each pixel in this axes will be sampled against the unstructured grid's face geometry.
        pixel_ratio : float, default=1.0
            A scaling factor to adjust the resolution of the rasterization.
            A value greater than 1 increases the resolution (sharpens the image),
            while a value less than 1 will result in a coarser rasterization.
            The resolution also depends on what the figure's DPI setting is
            prior to calling :meth:`to_raster`.
            You can control DPI with the ``dpi`` keyword argument when creating the figure,
            or by using :meth:`~matplotlib.figure.Figure.set_dpi` after creation.
        pixel_mapping : xr.DataArray or array-like, optional
            Precomputed mapping from pixels within the Cartopy GeoAxes boundary
            to grid face indices (1-dimensional).
        return_pixel_mapping : bool, default=False
            If ``True``, the pixel mapping will be returned in addition to the raster,
            and then you can pass it via the `pixel_mapping` parameter for future rasterizations
            using the same or equivalent :attr:`uxgrid` and `ax`.
            Note that this is also specific to the pixel ratio setting.

        Returns
        -------
        raster : numpy.ndarray, shape (ny, nx)
            Array of resampled data values corresponding to each pixel.
        pixel_mapping : xr.DataArray, shape (n,)
            If ``return_pixel_mapping=True``, the computed pixel mapping is returned
            so that you can reuse it.
            Axes and pixel ratio info are included as attributes.

        Notes
        -----
        - This method currently employs a nearest-neighbor resampling approach. For every pixel in the GeoAxes,
          it finds the face of the unstructured grid that contains the pixel's geographic coordinate and colors
          that pixel with the face's data value.
        - If a pixel does not intersect any face (i.e., lies outside the grid domain),
          it will be left empty (transparent).

        Examples
        --------
        >>> import cartopy.crs as ccrs
        >>> import matplotlib.pyplot as plt

        Create a :class:`~cartopy.mpl.geoaxes.GeoAxes` with a Robinson projection and global extent

        >>> fig, ax = plt.subplots(subplot_kw={"projection": ccrs.Robinson()})
        >>> ax.set_global()

        Rasterize data onto the GeoAxes

        >>> import uxarray as ux
        >>> uxds = ux.tutorial.open_dataset("outCSne30-vortex")
        >>> raster = uxds["psi"].to_raster(ax=ax)

        Use :meth:`~cartopy.mpl.geoaxes.GeoAxes.imshow` to visualize the raster

        >>> _ = ax.imshow(raster, origin="lower", extent=ax.get_xlim() + ax.get_ylim())

        """
        _raise_hint_if_optional_deps_missing("cartopy")
        from cartopy.mpl.geoaxes import GeoAxes

        from uxarray.constants import INT_DTYPE
        from uxarray.plot.matplotlib import (
            _ensure_dimensions,
            _nearest_neighbor_resample,
            _RasterAxAttrs,
        )

        data = _ensure_dimensions(self)

        if not isinstance(ax, GeoAxes):
            raise TypeError(
                f"to_raster(ax) expected `ax` to be an instance of cartopy.mpl.geoaxes.GeoAxes; "
                f"got type(ax)={type(ax)}"
            )

        pixel_ratio_set = pixel_ratio is not None
        if not pixel_ratio_set:
            pixel_ratio = 1.0
        if pixel_mapping is not None:
            input_ax_attrs = _RasterAxAttrs.from_ax(ax, pixel_ratio=pixel_ratio)
            if isinstance(pixel_mapping, xr.DataArray):
                pixel_ratio_input = pixel_ratio
                pixel_ratio = pixel_mapping.attrs["pixel_ratio"]
                if pixel_ratio_set and pixel_ratio_input != pixel_ratio:
                    warn(
                        "Pixel ratio mismatch: "
                        f"pixel_ratio (={pixel_ratio_input}) != pixel_mapping['pixel_ratio'] (={pixel_ratio})."
                        f"Defaulting to pixel_ratio=pixel_mapping['pixel_ratio'] (={pixel_ratio})",
                        stacklevel=2,
                    )
                input_ax_attrs = _RasterAxAttrs.from_ax(ax, pixel_ratio=pixel_ratio)
                pm_ax_attrs = _RasterAxAttrs.from_xr_attrs(pixel_mapping.attrs)
                if input_ax_attrs != pm_ax_attrs:
                    raise ValueError(
                        "Provided pixel_mapping values incompatible with ax raster attrs: "
                        + input_ax_attrs._value_comparison_message(pm_ax_attrs)
                    )
            pixel_mapping = np.asarray(pixel_mapping, dtype=INT_DTYPE)
        else:

            def _is_default_extent() -> bool:
                return ax.get_autoscale_on()

            if _is_default_extent():
                try:
                    _raise_hint_if_optional_deps_missing("cartopy")
                    import cartopy.crs as ccrs

                    lon_min = float(self.uxgrid.node_lon.min(skipna=True).values)
                    lon_max = float(self.uxgrid.node_lon.max(skipna=True).values)
                    lat_min = float(self.uxgrid.node_lat.min(skipna=True).values)
                    lat_max = float(self.uxgrid.node_lat.max(skipna=True).values)
                    ax.set_extent(
                        (lon_min, lon_max, lat_min, lat_max),
                        crs=ccrs.PlateCarree(),
                    )
                    warn(
                        "Axes extent was default; auto-setting from grid lon/lat bounds for rasterization. "
                        "Set the extent explicitly to control this, e.g. via ax.set_global(), "
                        "ax.set_extent(...), or ax.set_xlim(...) + ax.set_ylim(...).",
                        stacklevel=2,
                    )
                except Exception as e:  # noqa: BLE001
                    warn(
                        f"Failed to auto-set extent from grid bounds: {e}",
                        stacklevel=2,
                    )
            input_ax_attrs = _RasterAxAttrs.from_ax(ax, pixel_ratio=pixel_ratio)

        raster, pixel_mapping_np = _nearest_neighbor_resample(
            data,
            ax,
            pixel_ratio=pixel_ratio,
            pixel_mapping=pixel_mapping,
        )
        if return_pixel_mapping:
            pixel_mapping_da = xr.DataArray(
                pixel_mapping_np,
                name="pixel_mapping",
                dims=("n_pixel",),
                attrs={
                    "long_name": "pixel_mapping",
                    "description": (
                        "Mapping from raster pixels within a Cartopy GeoAxes "
                        "to nearest grid face index."
                    ),
                    **input_ax_attrs.to_xr_attrs(),
                },
            )
            return raster, pixel_mapping_da
        else:
            return raster

    def to_dataset(
        self,
        dim: Hashable = None,
        *,
        name: Hashable = None,
        promote_attrs: bool = False,
    ) -> UxDataset:
        """Convert a ``UxDataArray`` to a ``UxDataset``.

        Parameters
        ----------
        dim : Hashable, optional
            Name of the dimension on this array along which to split this array
            into separate variables. If not provided, this array is converted
            into a Dataset of one variable.
        name : Hashable, optional
            Name to substitute for this array's name. Only valid if ``dim`` is
            not provided.
        promote_attrs : bool, default: False
            Set to True to shallow copy attrs of UxDataArray to returned UxDataset.

        Returns
        -------
        uxds: UxDataSet
        """
        from uxarray.core.dataset import UxDataset

        xrds = super().to_dataset(dim=dim, name=name, promote_attrs=promote_attrs)
        uxds = UxDataset(xrds, uxgrid=self._uxgrid)

        return uxds

    def to_xarray(self) -> xr.DataArray:
        """returns a shallow copy of this ``UxDataArray`` as a plain ``xr.DataArray``."""
        # Equivalent to the "naive" xr.DataArray(self), but internally here
        # uses _construct_direct() for efficiency, to avoid validation checks,
        # since a valid UxDataArray is already guaranteed to be a valid xr.DataArray.
        variable = self._variable.copy(deep=False)
        variable.encoding = {}  # matches xr.DataArray(self) behavior
        coords = {k: v.copy(deep=True) for k, v in self._coords.items()}
        # ^ also matches xr.DataArray(self) behavior, which copies coords deeply.
        return xr.DataArray._construct_direct(
            variable,
            coords,
            self._name,
            dict(self._indexes),
        )

    def astype(self, dtype, **kw_super):
        """Copy of this uxarray object, with data cast to a specified type.
        Leaves coordinate dtype unchanged.

        Behaves just like :meth:`xarray.DataArray.astype`, except that
        the returned object is a UxDataArray with same uxgrid as the input.
        """
        da = super().astype(dtype, **kw_super)
        return type(self)(da, uxgrid=self._uxgrid)

    def _binary_op(self, other, f, reflexive=False, **kw_super):
        """returns f(self, other) (or f(other, self), if `reflexive`) for f a binary operation,
        such as adding or multiplying. Like super()._binary_op, except that
        if `other` is an xarray.Dataset, convert the result to a UxDataset.

        (UxDataArray needs to handle this to ensure UxDataArray + xr.Dataset --> UxDataset,
        rather than returning xr.Dataset.)

        (It is not possible to handle the xr.Dataset + UxDataArray --> UxDataset case without
        touching xarray code directly, but all other combinations should behave as expected,
        i.e. result is uxarray-typed whenever either input is uxarray-typed.)
        """
        if isinstance(other, xr.Dataset) and not isinstance(
            other, UxSupportsArithmetic
        ):
            from uxarray.core.dataset import UxDataset

            result = other._binary_op(self, f, reflexive=not reflexive, **kw_super)
            # e.g. self - other --> result = other.__rsub__(self).
            result = UxDataset(result, uxgrid=self.uxgrid)
        else:
            result = super()._binary_op(other, f, reflexive=reflexive, **kw_super)
        return result

    def integrate(
        self, quadrature_rule: str = "triangular", order: int = 4
    ) -> UxDataArray:
        """Computes the integral of a data variable.

        Parameters
        ----------
        quadrature_rule : str, optional
            Quadrature rule used to compute the face areas, one of
            ``"triangular"`` (default) or ``"gaussian"``. See
            :meth:`~uxarray.Grid.compute_face_areas` for what these mean and
            which orders each supports.
        order : int, optional
            Order of the quadrature rule. Defaults to 4.

        Returns
        -------
        uxda : UxDataArray
            UxDataArray containing the integrated data variable

        Notes
        -----
        The default ``quadrature_rule="triangular"`` with ``order=4`` reuses the
        cached :attr:`~uxarray.Grid.face_areas`. Any other combination computes
        the areas fresh, which for a HEALPix grid integrates the polygonal face
        representation rather than the theoretical equal pixel areas.

        Examples
        --------
        Open a UXarray dataset and compute the integral

        >>> import uxarray as ux
        >>> uxds = ux.tutorial.open_dataset("outCSne30-vortex")
        >>> integral = uxds["psi"].integrate()

        Integrate with a higher-order quadrature rule

        >>> integral = uxds["psi"].integrate(order=8)
        """
        return self._integrate(quadrature_rule, order)

    def _integrate(self, quadrature_rule, order, face_areas=None):
        # face_areas lets UxDataset.integrate compute the areas once for all
        # variables.
        # TODO: support integration regardless of n_face dimension position,
        #    and remove the self.dims[-1] == "n_face" check.
        #    (uxarray/xarray features should be agnostic to dimension positions.)
        if self._face_centered() and self.dims[-1] == "n_face":
            if face_areas is None:
                face_areas = _integration_face_areas(
                    self.uxgrid, quadrature_rule, order
                )

            # dot product between face areas and the face dimension of the data
            if isinstance(self.data, np.ndarray):
                # eager data: a direct einsum avoids xr.dot's per-call overhead
                integral = np.einsum("i,...i", face_areas.values, self.values)
            else:
                # dask-backed data: xr.dot keeps the reduction lazy
                integral = xr.dot(self, face_areas, dim="n_face")

        elif not self._face_centered():
            raise DataCenteringError(
                "Integration of non-face-centered data is not yet supported. "
                f"(Got data with data_mapping={self.data_mapping!r}, sizes={dict(**self.sizes)}.) "
                "Consider applying .topological_mean('face') to aggregate data onto faces."
            )

        else:
            raise DimensionError(
                "Integration of data with n_face not as the final dimension is not yet supported. "
                f"Got face-centered data, but the final dimension was {self.dims[-1]}, not 'n_face'."
            )

        # construct a uxda with integrated quantity
        uxda = UxDataArray(
            integral, uxgrid=self.uxgrid, dims=self.dims[:-1], name=self.name
        )

        return uxda

    def zonal_mean(self, lat=(-90, 90, 10), conservative: bool = False, **kwargs):
        """Returns averages of face-centered variables along lines or bands of constant latitude.

        The weighting method and the output size depend on the ``conservative`` flag:

        - ``conservative=False``: weight contributions by each face's overlap with a given
          line of constant latitude. ``lat`` indicates which lines to use.
          (E.g., the default lat=(-90, 90, 10) produces a result with 19 latitudes,
          -90, -80, ..., 90, corresponding to means at -90, -80, ..., 90 degrees.)
        - ``conservative=True``: weight contributions by each face's overlap with a given
          band of latitude. ``lat`` indicates the edges of the bands to use.
          (E.g., the default lat=(-90, 90, 10) produces a result with 18 latitudes,
          -85, -75, ..., 85, corresponding to means over the bands from
          -90 to -80, -80 to -70, ..., and 80 to 90 degrees.)
          Using ``conservative=True`` preserves integral quantities.

        Parameters
        ----------
        lat : int, float, tuple of length 3, list, or np.ndarray, default=(-90, 90, 10)
            Latitudes at which to compute means, either as latitude lines (conservative=False)
            or latitude band edges (conservative=True). If int or float, treated as [lat] instead.
            If tuple of (start, end, step), treated as np.arange(start, end+step, step) instead.
        conservative : bool, default=False
            If True, performs conservative (area-weighted) zonal averaging over latitude bands.
            If False, performs non-conservative (intersection-weighted) averaging at latitude lines.

        Returns
        -------
        xr.DataArray
            Contains zonal means values, with a new 'latitudes' dimension and coordinates.
            Name will be original_name + '_zonal_mean' or 'zonal_mean' if unnamed.

        Examples
        --------
        >>> import uxarray as ux
        >>> uxds = ux.tutorial.open_dataset("outCSne30-vortex")

        Non-conservative averaging from -90° to 90° at 10° intervals by default

        >>> dict(uxds["psi"].zonal_mean().sizes)
        {'latitudes': 19}

        Single latitude (non-conservative) over 30° latitude

        >>> zm = uxds["psi"].zonal_mean(lat=30.0)

        Conservative averaging over latitude bands

        >>> zm = uxds["psi"].zonal_mean(lat=(-60, 60, 10), conservative=True)

        Conservative with explicit band edges

        >>> zm = uxds["psi"].zonal_mean(lat=[-90, -30, 0, 30, 90], conservative=True)

        Notes
        -----
        Only supported for face-centered data variables.

        Conservative averaging preserves integral quantities and is recommended for
        physical analysis. Non-conservative averaging samples at latitude lines.

        References
        ----------
        Chen, H., Ullrich, P. A., and Panetta, J. (2026). Fast and accurate
        intersections on a sphere. SIAM Journal on Scientific Computing, 48(2),
        B208-B232. https://doi.org/10.1137/25M1737614
        """
        if not self._face_centered():
            raise DataCenteringError(
                "zonal_mean() of non-face-centered data is not currently supported. "
                f"(Got data with data_mapping={self.data_mapping!r}, sizes={dict(**self.sizes)}.) "
                "Consider applying .topological_mean('face') to aggregate data onto faces."
            )

        face_axis = self.dims.index("n_face")

        if not conservative:
            # Non-conservative (traditional) zonal averaging
            if isinstance(lat, tuple):
                start, end, step = lat
                if step <= 0:
                    raise ValueError(
                        f"Expected step>0 when lat=(min_lat, max_lat, step); got step={step}"
                    )
                if step < 0.1:
                    warnings.warn(
                        f"Very small step size ({step}°) may lead to performance issues...",
                        UserWarning,
                        stacklevel=2,
                    )
                num_points = round((end - start) / step) + 1
                latitudes = np.linspace(start, end, num_points)
                latitudes = np.clip(latitudes, -90, 90)
            elif isinstance(lat, (float, int)):
                latitudes = [lat]
            elif isinstance(lat, (list, np.ndarray)):
                latitudes = np.asarray(lat)
            else:
                raise TypeError(
                    "Expected lat to be a scalar, tuple of (min_lat, max_lat, step), or array-like; "
                    f"got type(lat)={type(lat)}, during .zonal_mean(lat, conservative=False)."
                )

            res = _compute_non_conservative_zonal_mean(
                uxda=self, latitudes=latitudes, **kwargs
            )

            dims = list(self.dims)
            dims[face_axis] = "latitudes"

            # Assign coords from `self` to the result except one that corresponds to `dims[face_axis]`
            new_coords = _preserve_valid_coords(self, "n_face")
            # Add latitudes to the resulting coords
            new_coords["latitudes"] = latitudes

            return xr.DataArray(
                res,
                dims=dims,
                coords=new_coords,
                name=self.name + "_zonal_mean"
                if self.name is not None
                else "zonal_mean",
                attrs={"zonal_mean": True, "conservative": False},
            )

        else:
            # Conservative zonal averaging
            if isinstance(lat, tuple):
                start, end, step = lat
                if step <= 0:
                    raise ValueError(
                        f"Expected step>0 when lat=(min_lat, max_lat, step); got step={step}"
                    )
                if step < 0.1:
                    warnings.warn(
                        f"Very small step size ({step}°) may lead to performance issues...",
                        UserWarning,
                        stacklevel=2,
                    )
                num_points = round((end - start) / step) + 1
                edges = np.linspace(start, end, num_points)
                edges = np.clip(edges, -90, 90)
            elif isinstance(lat, (list, np.ndarray)):
                edges = np.asarray(lat, dtype=float)
            else:
                raise TypeError(
                    "Expected lat to be a tuple of (min_lat, max_lat, step), or array-like of band edges; "
                    f"got type(lat)={type(lat)}, during .zonal_mean(lat, conservative=True)."
                )

            if edges.ndim != 1 or edges.size < 2:
                raise DimensionError(
                    "Band edges must be 1D with at least two values; "
                    f"got edges with ndim={edges.ndim}, size={edges.size}."
                )

            res = _compute_conservative_zonal_mean_bands(self, edges)

            # Use band centers as coordinate values
            centers = 0.5 * (edges[:-1] + edges[1:])

            dims = list(self.dims)
            dims[face_axis] = "latitudes"

            # Assign coords from `self` to the result except one that corresponds to `dims[face_axis]`
            new_coords = _preserve_valid_coords(self, "n_face")
            # Add latitudes to the resulting coords
            new_coords["latitudes"] = centers

            return xr.DataArray(
                res,
                dims=dims,
                coords=new_coords,
                name=self.name + "_zonal_mean"
                if self.name is not None
                else "zonal_mean",
                attrs={
                    "zonal_mean": True,
                    "conservative": True,
                    "lat_band_edges": edges,
                },
            )

    def zonal_average(self, lat=(-90, 90, 10), conservative: bool = False, **kwargs):
        """Alias of zonal_mean; prefer `zonal_mean` for primary API.

        See Also
        --------
        zonal_mean : Full docstring, including algorithm references.
        """
        return self.zonal_mean(lat=lat, conservative=conservative, **kwargs)

    def zonal_anomaly(self, lat=(-90, 90, 10), conservative: bool = False):
        """Compute the zonal anomaly: each face value minus the mean of its latitude band.

        Returns a new ``UxDataArray`` with the same dimensions as the input,
        where each face holds its original value minus the zonal mean of the
        latitude band it belongs to.

        Parameters
        ----------
        lat : tuple or array-like, default=(-90, 90, 10)
            Latitude band specification:
                - tuple (start, end, step): band edges via np.linspace(start, end, n)
                - array-like: explicit band edges in degrees
        conservative : bool, default=False
            If True, uses area-weighted band means and blends across bands for
            faces that straddle a band boundary, reusing the face-band weight
            matrix computed for zonal_mean so no geometry is duplicated.
            If False, assigns each face to a band by its centroid latitude.

        Returns
        -------
        UxDataArray
            Same dimensions as input with per-face band mean subtracted.

        Examples
        --------
        >>> import uxarray as ux
        >>> uxds = ux.tutorial.open_dataset("outCSne30-vortex")
        >>> anom = uxds["psi"].zonal_anomaly()
        >>> anom = uxds["psi"].zonal_anomaly(lat=(-60, 60, 5), conservative=True)

        See Also
        --------
        zonal_mean : Underlying zonal averaging algorithm and references.
        """
        if not self._face_centered():
            raise DataCenteringError(
                "zonal_anomaly() of non-face-centered data is not currently supported. "
                f"(Got data with data_mapping={self.data_mapping!r}, sizes={dict(**self.sizes)}.) "
                "Consider applying .topological_mean('face') to aggregate data onto faces."
            )

        if isinstance(lat, tuple):
            start, end, step = lat
            if step <= 0:
                raise ValueError(
                    f"Expected step>0 when lat=(min_lat, max_lat, step); got step={step}"
                )
            num_points = round((end - start) / step) + 1
            edges = np.linspace(start, end, num_points)
            edges = np.clip(edges, -90, 90)
        elif isinstance(lat, (list, np.ndarray)):
            edges = np.asarray(lat, dtype=float)
        else:
            raise TypeError(
                "Expected lat to be a tuple of (min_lat, max_lat, step), or array-like of band edges; "
                f"got type(lat)={type(lat)}, during .zonal_anomaly(lat, ...)."
            )

        if edges.ndim != 1 or edges.size < 2:
            raise DimensionError(
                "Band edges must be 1D with at least two values; "
                f"got edges with ndim={edges.ndim}, size={edges.size}."
            )

        res = _compute_zonal_anomaly(self, edges, conservative=conservative)

        return UxDataArray(
            res,
            dims=self.dims,
            coords=self.coords,
            name=self.name + "_zonal_anomaly"
            if self.name is not None
            else "zonal_anomaly",
            attrs={"zonal_anomaly": True, "conservative": conservative},
            uxgrid=self.uxgrid,
        )

    def azimuthal_mean(
        self,
        center_coord,
        outer_radius: float,
        radius_step: float,
        return_hit_counts: bool = False,
    ):
        """Compute averages along circles of constant great-circle distance from a point.

        Parameters
        ----------
        center_coord: tuple, list, ndarray
            Longitude and latitude of the center of the bounding circle
        outer_radius: scalar, int, float
            The maximum radius, in great-circle degrees, at which the azimuthal mean will be computed.
        radius_step: scalar, int, float
            Means will be computed at intervals of `radius_step` on the interval [0, outer_radius]
        return_hit_counts: bool, false
            Indicates whether to return the number of hits at each radius

        Returns
        -------
        azimuthal_mean: xr.DataArray
            Contains a variable with a dimension 'radius' corresponding to the azimuthal average.
        hit_counts: xr.DataArray
            The number of hits at each radius


        Examples
        --------
        >>> import uxarray as ux
        >>> uxds = ux.tutorial.open_dataset("outCSne30-vortex")

        Range from 0° to 5° at 0.5° intervals, around the central point lon,lat=10,50

        >>> az = uxds["psi"].azimuthal_mean(
        ...     center_coord=(10, 50), outer_radius=5.0, radius_step=0.5
        ... )
        >>> dict(az.sizes)
        {'radius': 11}

        Notes
        -----
        Only supported for face-centered data variables. Candidate faces are determined
        using bounding circles - for radii = [r1, r2, r3, ...] faces whose centers lie at distance d,
        r2 < d <= r3 are included in calculations for r3.

        Dask-backed data is reduced lazily, one input ``n_face`` chunk at a time,
        so no task gathers every face inside ``outer_radius``. Other lazily loaded
        data is read as contiguous slices covering at most twice the faces inside
        ``outer_radius``.
        """
        from uxarray.grid.coordinates import _lonlat_rad_to_xyz

        if not self._face_centered():
            raise DataCenteringError(
                "azimuthal_mean() of non-face-centered data is not currently supported. "
                f"(Got data with data_mapping={self.data_mapping!r}, sizes={dict(**self.sizes)}.) "
                "Consider applying .topological_mean('face') to aggregate data onto faces."
            )

        if outer_radius <= 0:
            raise ValueError(
                f"outer_radius must be a positive scalar during azimuthal_mean(); got outer_radius={outer_radius}"
            )

        lon_deg, lat_deg = map(float, np.asarray(center_coord))
        center_xyz = np.array(
            _lonlat_rad_to_xyz(np.deg2rad(lon_deg), np.deg2rad(lat_deg))
        )

        radii_deg = np.arange(0.0, outer_radius + radius_step, radius_step, dtype=float)
        radii_rad = np.deg2rad(radii_deg)
        chord_radii = 2.0 * np.sin(radii_rad / 2.0)

        means, hit_count = _compute_azimuthal_mean(self, center_xyz, chord_radii)

        hit_count = xr.DataArray(
            data=hit_count, dims="radius", coords={"radius": radii_deg}
        )

        # Assign coords from `self` to the result except those on n_face
        new_coords = _preserve_valid_coords(self, "n_face")
        # Add radii_deg to the resulting coords
        new_coords["radius"] = radii_deg

        uxda = xr.DataArray(
            means.data,
            dims=means.dims,
            coords=new_coords,
            name=self.name + "_azimuthal_mean"
            if self.name is not None
            else "azimuthal_mean",
            attrs={
                "azimuthal_mean": True,
                "center_lon": lon_deg,
                "center_lat": lat_deg,
                "radius_units": "degrees",
            },
        )

        if return_hit_counts:
            return uxda, hit_count
        else:
            return uxda

    azimuthal_average = azimuthal_mean

    def weighted_mean(self, weights=None):
        """Returns a weighted mean. If weights are not provided:

        - For face-centered data, use face areas as weights (i.e., area-weighted mean).
        - For edge-centered data, use edge lengths as weights.
        - For node-centered data, crash with DataCenteringError.

        If weights are provided, they are treated as weights along the grid dimension,
        ("n_face", "n_edge", or "n_node") and must be 1D with appropriate length.

        Mathematically equivalent to sum(self * weights) / sum(weights),
        where the first sum is taken along the grid dimension.

        Parameters
        ----------
        weights : array-like or None, optional
            1D array of weights to apply along the data's grid dimension.
            If None, use face areas, edge lengths, or crash, as described above.
            If xr.DataArray, the dimension must match the data's grid dimension.

        Returns
        -------
        UxDataArray
            A new `UxDataArray` object representing the weighted mean of the input variable. The
            result's `uxgrid` matches the input's uxgrid, even though the result does not have a
            grid dimension anymore and the result's data does not lie on a grid. This can cause
            issues with functionality like result.plot(); consider calling result.to_xarray() as
            a workaround. (Might be updated in a future release to return xr.DataArray instead.)

        Example
        -------
        >>> import uxarray as ux
        >>> uxds = ux.tutorial.open_dataset("quad-hexagon")
        >>> weighted_mean = uxds["t2m"].weighted_mean()

        Raises
        ------
        DataCenteringError (subclass of ValueError)
            If the data is node-centered and no weights are provided.
        DimensionError (subclass of ValueError)
            If provided weights which are not 1D, or incompatible with the data due to
            having wrong size or (if xr.DataArray) wrong dimension name.
        """
        # self, or its copy aligned with xr.DataArray weights below
        aligned = self
        if weights is None:
            if self._face_centered():
                weights = self.uxgrid.face_areas.data
            elif self._edge_centered():
                weights = self.uxgrid.edge_node_distances.data
            else:
                raise DataCenteringError(
                    "weighted_mean() cannot automatically infer weights for node-centered data. "
                    "Consider providing weights or re-centering the data first."
                )
        else:
            # user-defined weights
            if not hasattr(weights, "ndim"):  # not yet numpy, xarray, dask, etc.
                weights = np.asanyarray(weights)
            if weights.ndim != 1:
                raise DimensionError(f"Expected 1D weights, got ndim={weights.ndim}.")
            if isinstance(weights, xr.DataArray):
                if weights.dims[0] != self._grid_dim:
                    raise DimensionError(
                        f"Expected xr.DataArray weights dimension to match the data's grid dimension "
                        f"({self._grid_dim!r}), but got weights with dimension {weights.dims[0]!r}."
                    )
                # if weights and self both have coords on grid dim, ensure exact alignment,
                # otherwise xarray silently only keeps locations where coords agree.
                try:
                    aligned, weights = xr.align(self, weights, join="exact")
                except xr.AlignmentError as err:
                    raise DimensionError(
                        f"For DataArray weights, expected alignment with data's grid dimension "
                        f"({self._grid_dim!r}), but got mismatch in sizes and/or coords."
                    ) from err

        if not isinstance(weights, xr.DataArray):
            # convert to xr.DataArray to ensure operations below align dims properly
            weights = xr.DataArray(weights, dims=(aligned._grid_dim,))

        grid_dim = aligned._grid_dim
        total_weight = weights.sum()
        # xr.dot fuses the multiply into the reduction, so no (..., grid_dim)
        # product is ever held, wherever grid_dim sits among the dims.
        # NaN data or weights add nothing to the weighted sum but still count
        # toward the total weight, as in a skipna sum of the product.
        if aligned.chunks is None and weights.chunks is None:
            # eager: the result is small, so check it rather than the input, and
            # copy the input with NaN zeroed only when it held a NaN
            weighted_sum = xr.dot(aligned, weights, dim=grid_dim)
            if weighted_sum.isnull().any():
                weighted_sum = xr.dot(
                    _nan_to_zero(aligned), _nan_to_zero(weights), dim=grid_dim
                )
        else:
            # lazy: the zeroing runs per chunk ahead of the dot
            weighted_sum = xr.dot(
                _nan_to_zero(aligned), _nan_to_zero(weights), dim=grid_dim
            )
        weighted_mean = weighted_sum / total_weight
        return type(aligned)(weighted_mean, uxgrid=aligned.uxgrid)

    def topological_mean(
        self,
        destination: Literal["node", "edge", "face"],
        **kwargs,
    ):
        """Performs a topological mean aggregation.

        See Also
        --------
        numpy.mean
        dask.array.mean
        xarray.DataArray.mean

        Parameters
        ----------
        destination: str,
            Destination grid dimension for aggregation.

            Node-Centered Variable:
            - ``destination='edge'``: Aggregation is applied on the nodes that saddle each edge, with the result stored
            on each edge
            - ``destination='face'``: Aggregation is applied on the nodes that surround each face, with the result stored
            on each face.

            Edge-Centered Variable:
            - ``destination='node'``: Aggregation is applied on the edges that intersect each node, with the result stored
            on each node.
            - ``Destination='face'``: Aggregation is applied on the edges that surround each face, with the result stored
            on each face.

            Face-Centered Variable:
            - ``destination='node'``: Aggregation is applied on the faces that saddle each node, with the result stored
            on each node.
            - ``Destination='edge'``: Aggregation is applied on the faces that saddle each edge, with the result stored
            on each edge.


        Returns
        -------
        reduced: UxDataArray
            New UxDataArray with ``mean`` applied to its data.
        """
        return _uxda_grid_aggregate(self, destination, "mean", **kwargs)

    def topological_min(
        self,
        destination=None,
        **kwargs,
    ):
        """Performs a topological min aggregation.

        See Also
        --------
        numpy.min
        dask.array.min
        xarray.DataArray.min

        Parameters
        ----------
        destination: str,
            Destination grid dimension for Aggregation.

            Node-Centered Variable:
            - ``destination='edge'``: Aggregation is applied on the nodes that saddle each edge, with the result stored
            on each edge
            - ``destination='face'``: Aggregation is applied on the nodes that surround each face, with the result stored
            on each face.

            Edge-Centered Variable:
            - ``destination='node'``: Aggregation is applied on the edges that intersect each node, with the result stored
            on each node.
            - ``Destination='face'``: Aggregation is applied on the edges that surround each face, with the result stored
            on each face.

            Face-Centered Variable:
            - ``destination='node'``: Aggregation is applied on the faces that saddle each node, with the result stored
            on each node.
            - ``Destination='edge'``: Aggregation is applied on the faces that saddle each edge, with the result stored
            on each edge.


        Returns
        -------
        reduced: UxDataArray
            New UxDataArray with ``min`` applied to its data.
        """
        return _uxda_grid_aggregate(self, destination, "min", **kwargs)

    def topological_max(
        self,
        destination=None,
        **kwargs,
    ):
        """Performs a topological max aggregation.

        See Also
        --------
        numpy.max
        dask.array.max
        xarray.DataArray.max

        Parameters
        ----------
        destination: str,
            Destination grid dimension for Aggregation.

            Node-Centered Variable:
            - ``destination='edge'``: Aggregation is applied on the nodes that saddle each edge, with the result stored
            on each edge
            - ``destination='face'``: Aggregation is applied on the nodes that surround each face, with the result stored
            on each face.

            Edge-Centered Variable:
            - ``destination='node'``: Aggregation is applied on the edges that intersect each node, with the result stored
            on each node.
            - ``Destination='face'``: Aggregation is applied on the edges that surround each face, with the result stored
            on each face.

            Face-Centered Variable:
            - ``destination='node'``: Aggregation is applied on the faces that saddle each node, with the result stored
            on each node.
            - ``Destination='edge'``: Aggregation is applied on the faces that saddle each edge, with the result stored
            on each edge.


        Returns
        -------
        reduced: UxDataArray
            New UxDataArray with ``max`` applied to its data.
        """

        return _uxda_grid_aggregate(self, destination, "max", **kwargs)

    def topological_median(
        self,
        destination=None,
        **kwargs,
    ):
        """Performs a topological median aggregation.

        See Also
        --------
        numpy.median
        dask.array.median
        xarray.DataArray.median

        Parameters
        ----------

        destination: str,
            Destination grid dimension for Aggregation.

            Node-Centered Variable:
            - ``destination='edge'``: Aggregation is applied on the nodes that saddle each edge, with the result stored
            on each edge
            - ``destination='face'``: Aggregation is applied on the nodes that surround each face, with the result stored
            on each face.

            Edge-Centered Variable:
            - ``destination='node'``: Aggregation is applied on the edges that intersect each node, with the result stored
            on each node.
            - ``Destination='face'``: Aggregation is applied on the edges that surround each face, with the result stored
            on each face.

            Face-Centered Variable:
            - ``destination='node'``: Aggregation is applied on the faces that saddle each node, with the result stored
            on each node.
            - ``Destination='edge'``: Aggregation is applied on the faces that saddle each edge, with the result stored
            on each edge.


        Returns
        -------
        reduced: UxDataArray
            New UxDataArray with ``median`` applied to its data.
        """
        return _uxda_grid_aggregate(self, destination, "median", **kwargs)

    def topological_std(
        self,
        destination=None,
        **kwargs,
    ):
        """Performs a topological std aggregation.

        See Also
        --------
        numpy.std
        dask.array.std
        xarray.DataArray.std

        Parameters
        ----------
        destination: str,
            Destination grid dimension for Aggregation.

            Node-Centered Variable:
            - ``destination='edge'``: Aggregation is applied on the nodes that saddle each edge, with the result stored
            on each edge
            - ``destination='face'``: Aggregation is applied on the nodes that surround each face, with the result stored
            on each face.

            Edge-Centered Variable:
            - ``destination='node'``: Aggregation is applied on the edges that intersect each node, with the result stored
            on each node.
            - ``Destination='face'``: Aggregation is applied on the edges that surround each face, with the result stored
            on each face.

            Face-Centered Variable:
            - ``destination='node'``: Aggregation is applied on the faces that saddle each node, with the result stored
            on each node.
            - ``Destination='edge'``: Aggregation is applied on the faces that saddle each edge, with the result stored
            on each edge.


        Returns
        -------
        reduced: UxDataArray
            New UxDataArray with ``std`` applied to its data.
        """
        return _uxda_grid_aggregate(self, destination, "std", **kwargs)

    def topological_var(
        self,
        destination=None,
        **kwargs,
    ):
        """Performs a topological var aggregation.

        See Also
        --------
        numpy.var
        dask.array.var
        xarray.DataArray.var

        Parameters
        ----------

        destination: str,
            Destination grid dimension for Aggregation.

            Node-Centered Variable:
            - ``destination='edge'``: Aggregation is applied on the nodes that saddle each edge, with the result stored
            on each edge
            - ``destination='face'``: Aggregation is applied on the nodes that surround each face, with the result stored
            on each face.

            Edge-Centered Variable:
            - ``destination='node'``: Aggregation is applied on the edges that intersect each node, with the result stored
            on each node.
            - ``Destination='face'``: Aggregation is applied on the edges that surround each face, with the result stored
            on each face.

            Face-Centered Variable:
            - ``destination='node'``: Aggregation is applied on the faces that saddle each node, with the result stored
            on each node.
            - ``Destination='edge'``: Aggregation is applied on the faces that saddle each edge, with the result stored
            on each edge.


        Returns
        -------
        reduced: UxDataArray
            New UxDataArray with ``var`` applied to its data.
        """
        return _uxda_grid_aggregate(self, destination, "var", **kwargs)

    def topological_sum(
        self,
        destination=None,
        **kwargs,
    ):
        """Performs a topological sum aggregation.

        See Also
        --------
        numpy.sum
        dask.array.sum
        xarray.DataArray.sum

        Parameters
        ----------
        destination: str,
            Destination grid dimension for Aggregation.

            Node-Centered Variable:
            - ``destination='edge'``: Aggregation is applied on the nodes that saddle each edge, with the result stored
            on each edge
            - ``destination='face'``: Aggregation is applied on the nodes that surround each face, with the result stored
            on each face.

            Edge-Centered Variable:
            - ``destination='node'``: Aggregation is applied on the edges that intersect each node, with the result stored
            on each node.
            - ``Destination='face'``: Aggregation is applied on the edges that surround each face, with the result stored
            on each face.

            Face-Centered Variable:
            - ``destination='node'``: Aggregation is applied on the faces that saddle each node, with the result stored
            on each node.
            - ``Destination='edge'``: Aggregation is applied on the faces that saddle each edge, with the result stored
            on each edge.


        Returns
        -------
        reduced: UxDataArray
            New UxDataArray with ``sum`` applied to its data.
        """
        return _uxda_grid_aggregate(self, destination, "sum", **kwargs)

    def topological_prod(
        self,
        destination=None,
        **kwargs,
    ):
        """Performs a topological prod aggregation.

        See Also
        --------
        numpy.prod
        dask.array.prod
        xarray.DataArray.prod

        Parameters

        destination: str,
            Destination grid dimension for Aggregation.

            Node-Centered Variable:
            - ``destination='edge'``: Aggregation is applied on the nodes that saddle each edge, with the result stored
            on each edge
            - ``destination='face'``: Aggregation is applied on the nodes that surround each face, with the result stored
            on each face.

            Edge-Centered Variable:
            - ``destination='node'``: Aggregation is applied on the edges that intersect each node, with the result stored
            on each node.
            - ``Destination='face'``: Aggregation is applied on the edges that surround each face, with the result stored
            on each face.

            Face-Centered Variable:
            - ``destination='node'``: Aggregation is applied on the faces that saddle each node, with the result stored
            on each node.
            - ``Destination='edge'``: Aggregation is applied on the faces that saddle each edge, with the result stored
            on each edge.


        Returns
        -------
        reduced: UxDataArray
            New UxDataArray with ``prod`` applied to its data.
        """
        return _uxda_grid_aggregate(self, destination, "prod", **kwargs)

    def topological_all(
        self,
        destination=None,
        **kwargs,
    ):
        """Performs a topological all aggregation.

        See Also
        --------
        numpy.all
        dask.array.all
        xarray.DataArray.all

        Parameters
        ----------
        destination: str,
            Destination grid dimension for Aggregation.

            Node-Centered Variable:
            - ``destination='edge'``: Aggregation is applied on the nodes that saddle each edge, with the result stored
            on each edge
            - ``destination='face'``: Aggregation is applied on the nodes that surround each face, with the result stored
            on each face.

            Edge-Centered Variable:
            - ``destination='node'``: Aggregation is applied on the edges that intersect each node, with the result stored
            on each node.
            - ``Destination='face'``: Aggregation is applied on the edges that surround each face, with the result stored
            on each face.

            Face-Centered Variable:
            - ``destination='node'``: Aggregation is applied on the faces that saddle each node, with the result stored
            on each node.
            - ``Destination='edge'``: Aggregation is applied on the faces that saddle each edge, with the result stored
            on each edge.


        Returns
        -------
        reduced: UxDataArray
            New UxDataArray with ``all`` applied to its data.
        """
        return _uxda_grid_aggregate(self, destination, "all", **kwargs)

    def topological_any(
        self,
        destination=None,
        **kwargs,
    ):
        """Performs a topological any aggregation.

        See Also
        --------
        numpy.any
        dask.array.any
        xarray.DataArray.any

        Parameters
        ----------
        destination: str,
            Destination grid dimension for Aggregation.

            Node-Centered Variable:
            - ``destination='edge'``: Aggregation is applied on the nodes that saddle each edge, with the result stored
            on each edge
            - ``destination='face'``: Aggregation is applied on the nodes that surround each face, with the result stored
            on each face.

            Edge-Centered Variable:
            - ``destination='node'``: Aggregation is applied on the edges that intersect each node, with the result stored
            on each node.
            - ``Destination='face'``: Aggregation is applied on the edges that surround each face, with the result stored
            on each face.

            Face-Centered Variable:
            - ``destination='node'``: Aggregation is applied on the faces that saddle each node, with the result stored
            on each node.
            - ``Destination='edge'``: Aggregation is applied on the faces that saddle each edge, with the result stored
            on each edge.


        Returns
        -------
        reduced: UxDataArray
            New UxDataArray with ``any`` applied to its data.
        """
        return _uxda_grid_aggregate(self, destination, "any", **kwargs)

    def gradient(self, scale_by_radius: bool = True) -> UxDataset:
        """
        Computes the gradient of this UxDataArray
        in the horizontal direction (i.e., along the unstructured grid dimension).

        Parameters
        ----------
        scale_by_radius : bool, default=True
            Whether to divide unit-sphere derivatives by ``uxgrid.sphere_radius``.
            When ``True`` (and the grid's ``sphere_radius`` is set correctly),
            the result carries physical units: [u units]/meter
            (e.g. result has units of 1/s if u represents velocity).
            When ``False`` (or if the grid's ``sphere_radius`` is set to 1.0),
            the result carries per-radian units: [u units]/radian.
            (e.g. result has units of (m/s)/rad if u represents velocity).

            CAUTION: this scaling does not account for any radius increases
            due to vertical levels; it simply divides by ``uxgrid.sphere_radius``.

        Returns
        -------
        gradient: UxDataset
            UxDataset with data_vars "zonal_gradient" and "meridional_gradient".
            Units determined by ``scale_by_radius``.

        Notes
        -----
        The Green-Gauss theorem is utilized, where a closed control volume around each cell
        is formed connecting centroids of the neighboring cells. The surface integral is
        approximated using the trapezoidal rule. The sum of the contributions is then
        normalized by the cell volume.

        By default the raw unit-sphere (per-radian) gradient is divided by
        ``uxgrid.sphere_radius`` to yield physical per-meter values. For Earth
        (radius ~6.37e6 m) this scales magnitudes down by ~1/6.37e6 relative to
        the unit-sphere result.

        Example
        -------
        >>> import uxarray as ux
        >>> uxds = ux.tutorial.open_dataset("outCSne30-vortex")
        >>> grad = uxds["psi"].gradient(scale_by_radius=False)
        >>> list(grad.data_vars)
        ['zonal_gradient', 'meridional_gradient']
        """
        from uxarray import UxDataset

        # Compute the zonal and meridional gradient components of the stored data variable
        grad_zonal_da, grad_meridional_da = _compute_gradient(
            self,
            scale_by_radius=scale_by_radius,
            _with_gradient_attrs=True,
        )

        # Create a dataset containing both gradient components
        return UxDataset(
            {
                "zonal_gradient": grad_zonal_da,
                "meridional_gradient": grad_meridional_da,
            },
            uxgrid=self.uxgrid,
            attrs={"derivative": "gradient"},
            coords=self.coords,
        )

    def curl(
        self,
        other: UxDataArray,
        scale_by_radius: bool = True,
    ) -> UxDataArray:
        """
        Computes the curl of the vector field defined by this UxDataArray and ``other``,
        in the horizontal direction (i.e., along the unstructured grid dimension).

        The formula is: curl(u,v) = ∂v/∂x - ∂u/∂y + u·tan(φ)/a,
        where u, x correspond to the zonal direction; v, y the meridional direction;
        φ=latitude; and a=sphere radius.

        Parameters
        ----------
        self : UxDataArray
            The zonal (u) component of the vector field. Data must be face-centered.
        other : UxDataArray
            The meridional (v) component of the vector field. Data must be face-centered,
            and must have ``other.uxgrid == self.uxgrid``.
        scale_by_radius : bool, default=True
            Whether to divide unit-sphere derivatives by ``uxgrid.sphere_radius``.
            When ``True`` (and the grid's ``sphere_radius`` is set correctly),
            the result carries physical units: [u units]/meter
            (e.g. result has units of 1/s if u represents velocity).
            When ``False`` (or if the grid's ``sphere_radius`` is set to 1.0),
            the result carries per-radian units: [u units]/radian.
            (e.g. result has units of (m/s)/rad if u represents velocity).

            CAUTION: this scaling does not account for any radius increases
            due to vertical levels; it simply divides by ``uxgrid.sphere_radius``.

        Returns
        -------
        curl : UxDataArray
            The curl of the vector field (self, other), as a UxDataArray.
            Units determined by ``scale_by_radius``.

        Notes
        -----
        The curl is computed using the existing gradient infrastructure.
        For a 2D vector field (u, v), the curl is a scalar field representing
        the rotation or circulation density at each point.

        Example
        -------
        Use the Gaussian and inverse Gaussian as illustrative vector components.

        >>> import uxarray as ux
        >>> uxds = ux.tutorial.open_dataset("mpas-dyamond-30km-gradient")
        >>> u_component = uxds["gaussian"]
        >>> v_component = uxds["inverse_gaussian"]
        >>> curl_field = u_component.curl(v_component)
        >>> curl_field.dims
        ('n_face',)
        """
        # Input validation
        if not isinstance(other, UxDataArray):
            raise TypeError(
                f"u.curl(v) expected UxDataArray v; got type(v)={type(other)}"
            )

        if self.uxgrid != other.uxgrid:
            raise GridsMismatchError(
                "Both vector components must be on the same grid "
                "during u.curl(v), but got u.uxgrid != v.uxgrid."
            )

        if not (self._face_centered() and other._face_centered()):
            _wrong_locs = []
            if not self._face_centered():
                _wrong_locs.append(
                    f"u.data_mapping={self.data_mapping!r}, u.sizes={dict(**self.sizes)}"
                )
            if not other._face_centered():
                _wrong_locs.append(
                    f"v.data_mapping={other.data_mapping!r}, v.sizes={dict(**other.sizes)}"
                )
            raise DataCenteringError(
                "u.curl(v) is only supported for face-centered data; got "
                + ", ".join(_wrong_locs)
            )

        # Validate coordinate alignment up-front so a misaligned input fails
        # before the (potentially expensive) gradient call.
        u, v = xr.align(self, other, join="exact", copy=False)

        # Compute gradients of both components
        _grad_u_zonal, grad_u_meridional = _compute_gradient(
            u, scale_by_radius=scale_by_radius
        )
        grad_v_zonal, _grad_v_meridional = _compute_gradient(
            v, scale_by_radius=scale_by_radius
        )

        # Compute curl = ∂v/∂x - ∂u/∂y + u·tan(φ)/a
        #
        # The trailing term is the spherical metric term. Dropping it is only
        # valid on a plane; on the sphere it costs a factor of two on
        # solid-body rotation. When the derivatives have been divided by the
        # radius the term carries the same 1/a factor.
        u_without_value_attrs = _drop_value_describing_attrs(self)
        lat_without_attrs = self.uxgrid.face_lat.drop_attrs()
        metric = u_without_value_attrs * np.tan(np.deg2rad(lat_without_attrs))
        if scale_by_radius and self.uxgrid.sphere_radius != 1.0:
            metric = metric / self.uxgrid.sphere_radius
        result = grad_v_zonal - grad_u_meridional + metric

        # bookkeeping for name & attrs
        result = result.rename("curl")
        self_longname = self.name if self.name is not None else "unnamed_array"
        other_longname = other.name if other.name is not None else "unnamed_array"
        attrs = {
            "long_name": f"Curl of ({self_longname}, {other_longname})",
            "units": grad_u_meridional.attrs["units"],
            "derivative": "curl",
            "description": (
                "Curl of vector field computed as ∂v/∂x - ∂u/∂y + u·tan(φ)/a, "
                "with u, x zonal; v, y meridional; φ=latitude; a=sphere radius."
            ),
        }
        result = result.assign_attrs(attrs)
        return result

    def divergence(
        self, other: UxDataArray, scale_by_radius: bool = True, **kw_unused
    ) -> UxDataArray:
        """
        Computes the divergence of the vector field defined by this UxDataArray and ``other``,
        in the horizontal direction (i.e., along the unstructured grid dimension).

        The formula is: div(u, v) = ∂u/∂x + ∂v/∂y - v·tan(φ)/a,
        where u, x correspond to the zonal direction; v, y the meridional direction;
        φ=latitude; and a=sphere radius.

        Parameters
        ----------
        self : UxDataArray
            The zonal (u) component of the vector field. Data must be face-centered.
        other : UxDataArray
            The meridional (v) component of the vector field. Data must be face-centered,
            and must have ``other.uxgrid == self.uxgrid``.
        scale_by_radius : bool, default=True
            Whether to divide unit-sphere derivatives by ``uxgrid.sphere_radius``.
            When ``True`` (and the grid's ``sphere_radius`` is set correctly),
            the result carries physical units: [u units]/meter
            (e.g. result has units of 1/s if u represents velocity).
            When ``False`` (or if the grid's ``sphere_radius`` is set to 1.0),
            the result carries per-radian units: [u units]/radian.
            (e.g. result has units of (m/s)/rad if u represents velocity).

            CAUTION: this scaling does not account for any radius increases
            due to vertical levels; it simply divides by ``uxgrid.sphere_radius``.

        **kw_unused
            Currently unused; passing "units" will emit a FutureWarning,
            while passing anything else will raise a TypeError.

        Returns
        -------
        divergence : UxDataArray
            The divergence of the vector field (self, other), as a UxDataArray.
            Units determined by ``scale_by_radius``.

        Notes
        -----
        The divergence is computed using the finite volume method.
        The implementation uses edge-centered gradients and face-centered divergence calculation
        following the discrete divergence theorem.

        Example
        -------
        Use the Gaussian and inverse Gaussian as illustrative vector components.

        >>> import uxarray as ux
        >>> uxds = ux.tutorial.open_dataset("mpas-dyamond-30km-gradient")
        >>> u_component = uxds["gaussian"]
        >>> v_component = uxds["inverse_gaussian"]
        >>> div_field = u_component.divergence(v_component)
        >>> div_field.dims
        ('n_face',)
        """
        if not isinstance(other, UxDataArray):
            raise TypeError(
                f"u.divergence(v) expected UxDataArray v; got type(v)={type(other)}"
            )

        if self.uxgrid != other.uxgrid:
            raise GridsMismatchError(
                "Both vector components must be on the same grid "
                "during u.divergence(v), but got u.uxgrid != v.uxgrid."
            )

        if not (self._face_centered() and other._face_centered()):
            _wrong_locs = []
            if not self._face_centered():
                _wrong_locs.append(
                    f"u.data_mapping={self.data_mapping!r}, u.sizes={dict(**self.sizes)}"
                )
            if not other._face_centered():
                _wrong_locs.append(
                    f"v.data_mapping={self.data_mapping!r}, v.sizes={dict(**self.sizes)}"
                )
            raise DataCenteringError(
                "u.divergence(v) is only supported for face-centered data; got "
                + ", ".join(_wrong_locs)
            )

        if "units" in kw_unused:
            warn(
                (
                    "The ``units`` parameter in divergence() was deprecated in October 2026. "
                    "Use scale_by_radius=True/False to control the units, "
                    "or set result.attrs['units'] manually to set the units attribute after the call."
                ),
                FutureWarning,
            )
            kw_unused.pop("units")
        if len(kw_unused) > 0:
            raise TypeError(
                f"divergence() got unexpected keyword argument(s): {list(kw_unused.keys())}"
            )

        # Validate coordinate alignment up-front so a misaligned input fails
        # before the (potentially expensive) gradient call.
        u, v = xr.align(self, other, join="exact", copy=False)

        # Compute gradients of both components
        grad_u_zonal, _grad_u_meridional = _compute_gradient(
            u, scale_by_radius=scale_by_radius
        )
        _grad_v_zonal, grad_v_meridional = _compute_gradient(
            v, scale_by_radius=scale_by_radius
        )

        # For divergence: div(V) = ∂u/∂x + ∂v/∂y - v·tan(φ)/a
        # The trailing term is the spherical metric term, the companion
        # of the one in curl(). Omitting it is only valid on a plane.
        v_without_value_attrs = _drop_value_describing_attrs(other)
        lat_without_attrs = self.uxgrid.face_lat.drop_attrs()
        metric = v_without_value_attrs * np.tan(np.deg2rad(lat_without_attrs))
        if scale_by_radius and self.uxgrid.sphere_radius != 1.0:
            metric = metric / self.uxgrid.sphere_radius
        result = grad_u_zonal + grad_v_meridional - metric

        # bookkeeping for name & attrs
        result = result.rename("divergence")
        self_longname = self.name if self.name is not None else "unnamed_array"
        other_longname = other.name if other.name is not None else "unnamed_array"
        attrs = {
            "long_name": f"Divergence of ({self_longname}, {other_longname})",
            "units": grad_u_zonal.attrs["units"],
            "derivative": "divergence",
            "description": (
                "Divergence of vector field computed as ∂u/∂x + ∂v/∂y - v·tan(φ)/a, "
                "with u, x zonal; v, y meridional; φ=latitude; a=sphere radius."
            ),
        }
        result = result.assign_attrs(attrs)
        return result

    def laplacian(self, *, scale_by_radius: bool = True) -> UxDataArray:
        """
        Computes the Laplacian of this UxDataArray in the horizontal direction
        (i.e., along the unstructured grid dimension).

        The formula is: laplacian(q) = div(grad(q)) = ∂²q/∂x² + ∂²q/∂y² - (∂q/∂y)·tan(φ)/a,
        where q is a scalar field, φ=latitude, and a=sphere radius.
        where x corresponds to the zonal direction and y the meridional direction.

        Parameters
        ----------
        scale_by_radius : bool, default=True
            Whether to divide unit-sphere derivatives by ``uxgrid.sphere_radius``.
            When ``True`` (and the grid's ``sphere_radius`` is set correctly),
            the result carries physical units: [q units]/meter^2
            (e.g. result has units of 1/(m*s) if q represents velocity).
            When ``False`` (or if the grid's ``sphere_radius`` is set to 1.0),
            the result carries per-radian^2 units: [q units]/radian^2.
            (e.g. result has units of (m/s)/rad^2 if q represents velocity).

            CAUTION: this scaling does not account for any radius increases
            due to vertical levels; it simply divides by ``uxgrid.sphere_radius``.

        Returns
        -------
        laplacian : UxDataArray
            The Laplacian of the scalar field, as a UxDataArray.
            Units determined by ``scale_by_radius``.

        Example
        -------
        >>> import uxarray as ux
        >>> uxds = ux.tutorial.open_dataset("mpas-dyamond-30km-gradient")
        >>> lap = uxds["gaussian"].laplacian()
        >>> lap.dims
        ('n_face',)
        """
        # Compute the gradient of the scalar field
        grad_q_zonal, grad_q_meridional = _compute_gradient(
            self, scale_by_radius=scale_by_radius
        )

        # Compute the divergence of the gradient to get the Laplacian
        result = grad_q_zonal.divergence(
            grad_q_meridional, scale_by_radius=scale_by_radius
        )

        # bookkeeping for units
        units = grad_q_zonal.attrs["units"]  # ends with "/m" or "/rad".
        u_numer, u_denom = units.rsplit("/", 1)
        units = f"{u_numer}/{u_denom}^2"  # e.g., input has "K", output has "K/m^2".

        # bookkeeping for name & attrs
        result = result.rename("laplacian")
        self_longname = self.name if self.name is not None else "unnamed_array"
        attrs = {
            "long_name": f"Laplacian of {self_longname}",
            "units": units,
            "derivative": "laplacian",
            "description": (
                "Laplacian of scalar field q computed as div(grad(q)) "
                "== ∂²q/∂x² + ∂²q/∂y² - (∂q/∂y)·tan(φ)/a, "
                "with x zonal; y meridional; φ=latitude; a=sphere radius."
            ),
        }
        result = result.assign_attrs(attrs)
        return result

    def scalardotgradient(self, v: UxDataArray, q: UxDataArray) -> UxDataArray:
        """
        Compute the dot product between a vector field and the gradient of a scalar field.
        The formula is: scalar_dot_gradient = u * (dq/dx) + v * (dq/dy),
        where u, x correspond to the zonal direction; v, y the meridional direction;
        and q is the scalar field.

        Parameters
        ----------
        self : UxDataArray
            The zonal (u) component of the vector field.
        v : UxDataArray
            The meridional (v) component of the vector field.
        q : UxDataArray
            Scalar field whose gradient is dotted with the vector field.

        Returns
        -------
        scalar_dot_gradient : UxDataArray
            The dot product (self,v) dot grad(q), as a UxDataArray.
        """
        if not isinstance(v, UxDataArray):
            raise TypeError(
                f"u.scalardotgradient(v, q) expected UxDataArray v; got type(v)={type(v)}"
            )

        if not isinstance(q, UxDataArray):
            raise TypeError(
                f"u.scalardotgradient(v, q) expected UxDataArray q; got type(q)={type(q)}"
            )

        if self.uxgrid != v.uxgrid or self.uxgrid != q.uxgrid:
            raise GridsMismatchError(
                "All UxDataArrays must have the same grid during u.scalardotgradient(v, q), "
                "but u.uxgrid, v.uxgrid, and q.uxgrid are not all the same."
            )

        if not (self._face_centered() and v._face_centered() and q._face_centered()):
            _wrong_locs = []
            if not self._face_centered():
                _wrong_locs.append(
                    f"u.data_mapping={self.data_mapping!r}, u.sizes={dict(**self.sizes)}"
                )
            if not v._face_centered():
                _wrong_locs.append(
                    f"v.data_mapping={v.data_mapping!r}, v.sizes={dict(**v.sizes)}"
                )
            if not q._face_centered():
                _wrong_locs.append(
                    f"q.data_mapping={q.data_mapping!r}, q.sizes={dict(**q.sizes)}"
                )
            raise DataCenteringError(
                "u.scalardotgradient(v, q) is only supported for face-centered data; got "
                + ", ".join(_wrong_locs)
            )

        # Validate coordinate alignment up-front so a misaligned input fails
        # before the (potentially expensive) gradient call.
        u_aligned, v_aligned, q_aligned = xr.align(self, v, q, join="exact", copy=False)

        grad_q_zonal, grad_q_meridional = _compute_gradient(
            q_aligned, scale_by_radius=True
        )
        result = (u_aligned * grad_q_zonal) + (v_aligned * grad_q_meridional)

        # drop any value-describing attrs which might be incorrect after taking a derivative
        # (also intentionally drops units attr from gradient; result units != grad(q) units,
        # because u and v may carry units of their own)
        result = _drop_value_describing_attrs(result)

        # bookkeeping for name & attrs
        result = result.rename("scalardotgradient")
        u_longname = self.name if self.name is not None else "unnamed_array"
        v_longname = v.name if v.name is not None else "unnamed_array"
        q_longname = q.name if q.name is not None else "unnamed_array"
        attrs = {
            "long_name": f"Scalar dot gradient: ({u_longname}, {v_longname}) dot grad({q_longname})",
            # "units": ... no promises about units yet; would need to consider units of u, v, and q...
            "derivative": "scalardotgradient",
            "description": (
                "Dot product of vector field (u, v) with the gradient of scalar field q, "
                "computed as u * (dq/dx) + v * (dq/dy), with u, x zonal; v, y meridional."
            ),
        }
        result = result.assign_attrs(attrs)
        return result

    def difference(self, destination: str = "edge"):
        """Computes the absolute difference of a data variable.

        The difference for a face-centered data variable can be computed on each edge using the ``edge_face_connectivity``,
        specified by ``destination='edge'``.

        The difference for a node-centered data variable can be computed on each edge using the ``edge_node_connectivity``,
        specified by ``destination='edge'``.

        Computing the difference for an edge-centered data variable is not yet supported.

        Note
        ----
        Not to be confused with the ``.diff()`` method from xarray.
        https://docs.xarray.dev/en/stable/generated/xarray.DataArray.diff.html

        Parameters
        ----------
        destination: {‘node’, ‘edge’, ‘face’}, default='edge''
            The desired destination for computing the difference across and storing on
        """

        if destination not in ["node", "edge", "face"]:
            raise ValueError(
                f"Invalid destination '{destination}'. Must be one of ['node', 'edge', 'face']"
            )

        dims = list(self.dims)
        var_name = str(self.name) + "_" if self.name is not None else " "

        if self._face_centered():
            if destination == "edge":
                _difference = _calculate_edge_face_difference(
                    self.values,
                    self.uxgrid.edge_face_connectivity.values,
                    self.uxgrid.n_edge,
                )
                dims[-1] = "n_edge"
                name = f"{var_name}edge_face_difference"
            elif destination == "face":
                raise DataCenteringError(
                    "difference() for face-centered data does not permit destination='face'."
                )
            elif destination == "node":
                raise DataCenteringError(
                    "difference() for face-centered data with destination='node' is not yet supported."
                )

        elif self._node_centered():
            if destination == "edge":
                _difference = _calculate_edge_node_difference(
                    self.values, self.uxgrid.edge_node_connectivity.values
                )
                dims[-1] = "n_edge"
                name = f"{var_name}edge_node_difference"
            elif destination == "node":
                raise DataCenteringError(
                    "difference() for node-centered data does not permit destination='node'."
                )

            elif destination == "face":
                raise DataCenteringError(
                    "difference() for node-centered data with destination='face' is not yet supported."
                )

        elif self._edge_centered():
            raise NotImplementedError("difference() for edge-centered data")

        else:
            raise DataCenteringError(
                "Expected data mapped to faces, nodes, or edges; "
                f"got data with data_mapping={self.data_mapping!r}, in difference()"
            )

        uxda = UxDataArray(
            _difference,
            uxgrid=self.uxgrid,
            name=name,
            dims=dims,
        )

        return uxda

    def _face_centered(self) -> bool:
        """Returns whether the data stored is Face Centered (i.e. contains the
        "n_face" dimension)"""
        return "n_face" in self.dims

    def _node_centered(self) -> bool:
        """Returns whether the data stored is Node Centered (i.e. contains the
        "n_node" dimension)"""
        return "n_node" in self.dims

    def _edge_centered(self) -> bool:
        """Returns whether the data stored is Edge Centered (i.e. contains the
        "n_edge" dimension)"""
        return "n_edge" in self.dims

    def isel(
        self,
        indexers: Mapping[Any, Any] | None = None,
        drop: bool = False,
        missing_dims: str = "raise",
        ignore_grid: bool = False,
        inverse_indices: bool = False,
        **indexers_kwargs,
    ):
        """Return a new UxDataArray indexed along the specified dimension(s).
        The data is indexed, as well as the underlying grid when applicable.

        Grid dimensions ('n_node', 'n_edge', 'n_face') are treated specially
        when `ignore_grid=False` (this is the default). Any one of them can be indexed,
        regardless of data location, and the result will be sliced to form the minimal grid
        of faces containing all the nodes, edges, or faces specified. For example,
        using n_edge=7 selects just the two faces touching edge 7. For data on 'n_face',
        the result would have 'n_face' with just those two faces. For data on 'n_edge',
        the result would have 'n_edge' with all edges located on either of those two faces.

        Grid dimension indexers cannot have more than 1 dimension (such as a 2D DataArray).
        Grid dimensions are never renamed (even if indexed by 1D DataArray with different dim name).
        Grid dimension indexer cannot have a non-grid dimension which exists in the original UxDataArray.

        Parameters
        ----------
        indexers : Mapping[Any, Any], optional
            A dict with keys matching dimensions and values given
            by integers, slice objects or arrays.
            indexer can be a integer, slice, array-like or DataArray.
            If DataArrays are passed as indexers, xarray-style indexing will be
            carried out. See :ref:`indexing` for the details.
            One of indexers or indexers_kwargs must be provided.
        drop : bool, default=False
            If ``drop=True``, drop coordinates variables indexed by integers
            instead of making them scalar.
        missing_dims : {'raise', 'warn', 'ignore'}, default='raise'
            What to do if dimensions that should be selected from are not present in the
            UxDataArray:
            - "raise": raise an exception
            - "warn": raise a warning, and ignore the missing dimensions
            - "ignore": ignore the missing dimensions
        ignore_grid : bool, default=False
            If False (default), slice the underlying UXarray grid appropriately too,
            ensuring the resulting data actually lies on the result's underlying grid.
            If True, slice the data only; attach self.uxgrid to the result, unchanged.
            CAUTION: using ignore_grid=True will cause the result's data to be
            inconsistent with its underlying grid, if any grid dimensions were sliced.
        inverse_indices : bool, default=False
            For grid-based slicing, pass this flag to `Grid.isel` to invert indices
            when selecting (useful for staggering or reversing order).
        **indexers_kwargs : dimension=indexer pairs, optional
            Alternative syntax for specifying `indexers` via keyword arguments.

        Returns
        -------
        UxDataArray
            A new UxDataArray indexed according to `indexers` and updated grid if applicable.
            If indexer DataArrays have coordinates that do not conflict with
            this object, then these coordinates will be attached,
            except that 1D coordinates of indexers applied along a grid dimension will
            only be included if it is 'n_face' and the data also has 'n_face' dimension.

        Raises
        ------
        DimensionError (subclass of ValueError)
            If more than one grid dimension is selected and `ignore_grid=False`.
        ValueError
            If parameters are invalid for xarray's .isel(), such as if
            slicing by a nonexistent dimension, or using invalid indexers.
        """
        indexers, grid_dims = _validate_indexers(
            indexers, indexers_kwargs, "isel", ignore_grid
        )

        if ignore_grid or len(grid_dims) == 0:
            # no grid dims, or ignore_grid=True --> just call xarray's isel
            return type(self)(
                super().isel(
                    indexers=indexers or None,
                    drop=drop,
                    missing_dims=missing_dims,
                ),
                uxgrid=self.uxgrid,
            )
        elif len(grid_dims) == 1:
            # pop off the one grid‐dim indexer
            grid_dim = grid_dims.pop()
            indexers = indexers.copy()  # don't modify the original dict
            grid_indexer = indexers.pop(grid_dim)

            _crash_if_1d_xarray_indexer_dim_in_uxarray_obj(self, grid_dim, grid_indexer)

            if "n_edge" in self.dims:
                # ensure uxgrid.face_edge_connectivity exists, otherwise uxgrid.isel()
                # silently fails to populate _subgrid_edge_indices, causing confusing
                # errors later (see issue #1758)
                _ = self.uxgrid.face_edge_connectivity

            sliced_grid = self.uxgrid.isel(
                **{grid_dim: grid_indexer}, inverse_indices=inverse_indices
            )

            result = self._slice_from_grid(sliced_grid)

            result = _assign_grid_dim_indexer_coords_if_appropriate(
                result, grid_dim, grid_indexer
            )

            # if there are any remaining indexers, apply them
            if indexers:
                result = super(UxDataArray, result).isel(
                    indexers=indexers, drop=drop, missing_dims=missing_dims
                )
                # re‐wrap so the grid sticks around
                result = type(self)(result, uxgrid=sliced_grid)

            return result
        else:  # len(grid_dims)>1; _validate_indexers should have crashed.
            raise AssertionError("internal implementation error if reached this line")

    def sel(
        self,
        indexers: Mapping[Any, Any] | None = None,
        method: str | None = None,
        tolerance: float | Iterable[float] | None = None,
        drop: bool = False,
        **indexers_kwargs: Any,
    ):
        """Returns a new array indexed by labels, instead of indices, along the specified dimension(s).

        Grid dimensions ('n_node', 'n_edge', 'n_face') are treated specially. Any one of them
        can be indexed, regardless of data location, and the result will be sliced to form the
        minimal grid of faces containing all the nodes, edges, or faces specified. For example,
        using n_edge=7 selects just the two faces touching edge 7. For data on 'n_face',
        the result would have 'n_face' with just those two faces. For data on 'n_edge',
        the result would have 'n_edge' with all edges located on either of those two faces.

        Grid dimension indexers cannot have more than 1 dimension (such as a 2D DataArray).
        Grid dimensions are never renamed (even if indexed by 1D DataArray with different dim name).
        Grid dimension indexer cannot have a non-grid dimension which exists in the original UxDataArray.

        By default, grid dims do not have coordinates assigned. But, if they have
        been assigned, `.sel()` respects them in the intuitive way. For example,
        using `.sel(n_face=30)` for data with `n_face` coordinates [0,10,20,30,40]
        would be equivalent to using `.isel(n_face=3)`. Meanwhile, if the data
        does not contain the specified grid dim (as in the n_edge=7 example above),
        it also cannot contain coordinates along that grid dim,
        so in that case `.sel()` performs index-based selection just like `.isel()`.

        Under the hood, this method is powered by using pandas's powerful Index
        objects. This makes label based indexing essentially just as fast as
        using integer indexing.

        It also means this method uses pandas's (well documented) logic for
        indexing. This means you can use string shortcuts for datetime indexes
        (e.g., '2000-01' to select all values in January 2000). It also means
        that slices are treated as inclusive of both the start and stop values,
        unlike normal Python indexing, for any dimensions with coordinate labels.
        (Dimensions without coordinates treat slices normally.)

        Parameters
        ----------
        indexers : dict, optional
            A dict with keys matching dimensions and values given
            by scalars, slices or arrays of tick labels. For dimensions with
            multi-index, the indexer may also be a dict-like object with keys
            matching index level names.
            If DataArrays are passed as indexers, xarray-style indexing will be
            carried out. See :ref:`indexing` for the details.
            One of indexers or indexers_kwargs must be provided.
        method : {None, "nearest", "pad", "ffill", "backfill", "bfill"}, optional
            Method to use for inexact matches:

            * None (default): only exact matches
            * pad / ffill: propagate last valid index value forward
            * backfill / bfill: propagate next valid index value backward
            * nearest: use nearest valid index value

            Can only provide ``method`` if all indexed dims actually have coords,
            else raises ValueError (consistent with xarray sel() behavior).
        tolerance : optional
            Maximum distance between original and new labels for inexact
            matches. The values of the index at the matching locations must
            satisfy the equation ``abs(index[indexer] - target) <= tolerance``.
            Can only provide ``tolerance`` if all indexed dims actually have coords,
            else raises ValueError (consistent with xarray sel() behavior).
        drop : bool, optional
            If ``drop=True``, drop coordinates variables in `indexers` instead
            of making them scalar.
        **indexers_kwargs : {dim: indexer, ...}, optional
            The keyword arguments form of ``indexers``.
            One of indexers or indexers_kwargs must be provided.

        Returns
        -------
        obj : UxDataArray
            A new UxDataArray with each dimension is indexed appropriately,
            and the uxgrid indexed appropriately as well, if indexing any grid dim.
            If indexer DataArrays have coordinates that do not conflict with
            this object, then these coordinates will be attached,
            except that 1D coordinates of indexers applied along a grid dimension will
            only be included if it is 'n_face' and the data also has 'n_face' dimension.
            In general, the result's data will be a view of the data in this array,
            unless indexing along a grid dimension or otherwise
            triggering vectorized indexing by using an array indexer,
            in which case the data will be a copy.
        """
        indexers, grid_dims = _validate_indexers(
            indexers, indexers_kwargs, "sel", ignore_grid=False
        )  # (sel doesn't support ignore_grid=True option)

        if len(grid_dims) == 0:
            # no grid dims --> just call xarray's sel
            return type(self)(
                self.to_xarray().sel(
                    indexers=indexers,
                    method=method,
                    tolerance=tolerance,
                    drop=drop,
                ),
                uxgrid=self.uxgrid,
            )
        elif len(grid_dims) == 1:
            # pop off the one grid‐dim indexer
            grid_dim = next(iter(grid_dims))
            indexers = indexers.copy()  # don't modify the original dict
            grid_indexer = indexers.pop(grid_dim)
            if grid_dim in self.coords:  # label-based indexing
                grid_indices = _resolve_coordinate_labels_to_indices(
                    grid_dim,
                    grid_indexer,
                    self.coords[grid_dim],
                    method=method,
                    tolerance=tolerance,
                )
            else:  # index-based indexing
                # crash if provided `method` or `tolerance`, as promised in docstring;
                if method is not None or tolerance is not None:
                    options = {"method": method, "tolerance": tolerance}
                    raise ValueError(
                        f"cannot supply selection options {options} "
                        f"for dimension {grid_dim!r} that has no associated coordinate or index"
                    )
                grid_indices = grid_indexer

            # offload the grid-indexing work to isel():
            result = self.isel({grid_dim: grid_indices}, drop=drop)

            # special case: if grid_dim in indexer and result.coords, ensure consistency.
            # (all other coords' consistency checks already occurred in isel().)
            _assert_grid_dim_coord_consistent_if_in_both(result, grid_dim, grid_indexer)

            # index by other dims if any remain:
            ds = result.to_xarray().sel(
                indexers=indexers,  # (grid_dim indexer was popped)
                method=method,
                tolerance=tolerance,
                drop=drop,
            )

            return type(self)(ds, uxgrid=result.uxgrid)
        else:  # len(grid_dims)>1; _validate_indexers should have crashed.
            raise AssertionError("internal implementation error if reached this line")

    @classmethod
    def from_xarray(
        cls, da: xr.DataArray, uxgrid: Grid, ugrid_dims: dict | None = None
    ):
        """
        Converts a ``xarray.DataArray`` into a ``uxarray.UxDataArray`` paired with a user-defined ``Grid``

        Parameters
        ----------
        da : xr.DataArray
            An Xarray data array containing data residing on an unstructured grid
        uxgrid : Grid
            ``Grid`` object representing an unstructured grid
        ugrid_dims : dict, optional
            A dictionary mapping data array dimensions to UGRID dimensions.

        Returns
        -------
        cls
            A ``ux.UxDataArray`` with data from the ``xr.DataArray`` paired with a ``ux.Grid``
        """
        if ugrid_dims is None:
            ugrid_dims = uxgrid._source_dims_dict

        # map each dimension to its UGRID equivalent
        da = _map_dims_to_ugrid(
            da, ugrid_dims, uxgrid, _fname="UxDataArray.from_xarray"
        )

        return cls(da, uxgrid=uxgrid)

    @classmethod
    def from_healpix(
        cls,
        da: xr.DataArray,
        pixels_only: bool = True,
        face_dim: str = "cell",
        **kwargs,
    ):
        """
        Loads a data array represented in the HEALPix format into a ``ux.UxDataArray``, paired
        with a ``Grid`` containing information about the HEALPix definition.

        Parameters
        ----------
        da: xr.DataArray
            Reference to a HEALPix DataArray
        pixels_only : bool, optional
            Whether to only compute pixels (`face_lon`, `face_lat`) or to also construct boundaries (`face_node_connectivity`, `node_lon`, `node_lat`)
        face_dim: str, optional
            Data dimension corresponding to the HEALPix face mapping. Typically, is set to "cell", but may differ.

        Returns
        -------
        cls
            A ``ux.UxDataArray`` instance
        """

        if not isinstance(da, xr.DataArray):
            raise TypeError(
                f"UxDataArray.from_healpix(da) expected xr.DataArray da, got type(da)={type(da)}"
            )

        if face_dim not in da.dims:
            raise DimensionError(
                f"face_dim={face_dim!r} is not present in the provided array, which has dims {da.dims}. "
                "Please set face_dim to the dimension corresponding to the HEALPix face mapping "
                "(typically 'cell', but could be something else)."
            )

        # Attach a HEALPix Grid
        uxgrid = Grid.from_healpix(
            zoom=get_zoom_from_cells(da.sizes[face_dim]),
            pixels_only=pixels_only,
            **kwargs,
        )

        return cls.from_xarray(da, uxgrid, {face_dim: "n_face"})

    def _slice_from_grid(self, sliced_grid):
        """Slices a  ``UxDataArray`` from a sliced ``Grid``, using cached
        indices to correctly slice the data variable."""

        def _indexer(name):
            # index with the underlying arrays, so coordinates on the sliced grid
            # (e.g. a stray ``time``) aren't aligned against, or attached to, the data
            indices = sliced_grid._ds[name].data
            # an empty integer array can make some lazy backends (e.g. older
            # netCDF4) return the wrong shape on load, so use an empty slice
            return slice(0, 0) if indices.size == 0 else indices

        if self._face_centered():
            da_sliced = self.isel(
                n_face=_indexer("_subgrid_face_indices"), ignore_grid=True
            )

        elif self._edge_centered():
            da_sliced = self.isel(
                n_edge=_indexer("_subgrid_edge_indices"), ignore_grid=True
            )

        elif self._node_centered():
            da_sliced = self.isel(
                n_node=_indexer("_subgrid_node_indices"), ignore_grid=True
            )

        else:
            raise DataCenteringError(
                "Expected data mapped to faces, nodes, or edges; "
                f"got data with data_mapping={self.data_mapping!r}, in _slice_from_grid()"
            )

        return type(self)(da_sliced, uxgrid=sliced_grid)

    def get_dual(self):
        """Compute the dual mesh for a data array, returns a new data array
        object.

        Returns
        --------
        dual : uxda
            Dual Mesh `uxda` constructed

        Raises
        ------
        GridInvalidError
            If any face still references a coincident duplicate node.
        """
        grid = self.uxgrid
        if _check_duplicate_nodes_indices(grid):
            raise GridInvalidError(
                "Duplicate nodes found in UxDataArray's uxgrid; cannot get_dual()"
            )

        if grid.partial_sphere_coverage:
            warn(
                "This mesh is partial, which could cause inconsistent results and data will be lost",
                Warning,
            )

        # Get dual mesh node face connectivity and the primal nodes represented
        # by its faces.
        dual_face_indices = _dual_face_indices(grid)
        dual = grid.get_dual()

        # Dictionary to swap dimensions
        dim_map = {"n_face": "n_node", "n_node": "n_face"}

        data = self
        if "n_node" in data.dims:
            data = data.isel(n_node=dual_face_indices, ignore_grid=True)

        # Get correct dimensions for the dual
        dims = [dim_map.get(dim, dim) for dim in data.dims]

        # Construct the new data array
        uxda = type(self)(uxgrid=dual, data=data.data, dims=dims, name=self.name)

        return uxda

    def _neighborhood_location(self, caller: str) -> str:
        """Grid location this data is mapped to, in ``Neighborhood`` terms."""
        if self._face_centered():
            return "face centers"
        if self._node_centered():
            return "nodes"
        if self._edge_centered():
            return "edge centers"
        raise DataCenteringError(
            f"`{caller}()` requires data mapped to nodes, edges, or faces, "
            f"but the dimensions {self.dims!r} do not match any grid dimension "
            f"{GRID_DIMS}."
        )

    def neighborhood(self, r: float = 1.0) -> DataArrayNeighborhood:
        """Groups this data by the elements within ``r`` degrees of each grid
        element, to be reduced over by a method of the returned
        :class:`DataArrayNeighborhood`.

        Each reduction replaces the value at every grid element with a
        reduction of all elements within a circular neighborhood of radius
        ``r``, as in a smoothing filter.

        Parameters
        ----------
        r : float, default=1.
            Radius of the neighborhood, in degrees.

        Returns
        -------
        DataArrayNeighborhood
            Bound to this data, so its reduction methods take only the
            parameters of the reduction: ``mean()``, ``sum()``, ``min()``,
            ``max()``, ``median()``, ``ptp()``, ``std(ddof)``, ``var(ddof)``,
            ``quantile(q)``, ``percentile(q)``, or ``reduce(func)`` for
            anything else. Each returns a ``UxDataArray`` of float64.

        Raises
        ------
        DataCenteringError (subclass of ValueError)
            If the data is not mapped to nodes, edges, or faces.

        Notes
        -----
        ``r`` is a great-circle distance in degrees. An element's neighborhood
        overlaps those of the elements around it, and every element is its own
        neighbor at distance 0, so ``r = 0`` returns the data unchanged and the
        result never contains spurious ``NaN``.

        Building this queries the grid for neighbors, which usually costs more
        than the reduction itself. That query is what the returned object holds
        on to, so several reductions at one radius should share one call rather
        than repeat it. To share it across variables too, build the
        neighborhood from the grid instead, with :meth:`Grid.neighborhood`.

        A neighborhood may span the whole grid, so the grid dimension cannot be
        chunked; it is collapsed to a single chunk (with a warning) for
        dask-backed data. The remaining dimensions stay chunked and lazy, so
        chunk along ``time`` rather than the grid dimension.

        Examples
        --------
        Apply a mean filter with a 5-degree radius:

        >>> import uxarray as ux
        >>> uxds = ux.tutorial.open_dataset("outCSne30-vortex")
        >>> uxda = uxds["psi"]
        >>> smoothed = uxda.neighborhood(r=5.0).mean()

        Reductions taking a parameter receive it as a keyword argument:

        >>> p90 = uxda.neighborhood(r=5.0).percentile(90)
        >>> spread = uxda.neighborhood(r=5.0).std(ddof=1)

        Several reductions at one radius share the neighbor query:

        >>> nb = uxda.neighborhood(r=5.0)
        >>> smoothed, spread = nb.mean(), nb.std()

        See Also
        --------
        DataArrayNeighborhood : The reductions available on the returned object.
        Grid.neighborhood : Neighborhood shared across several variables.
        UxDataArray.topological_mean : Aggregate values across neighboring grid element types.
        UxDataArray.zonal_mean : Average over latitude bands.
        UxDataArray.azimuthal_mean : Average over rings of constant great-circle distance.
        """
        neighborhood = Neighborhood(
            self.uxgrid,
            r=r,
            on=self._neighborhood_location("neighborhood"),
        )
        return DataArrayNeighborhood(neighborhood, self)

    def __getattribute__(self, name):
        """Intercept accessor method calls to return Ux-aware accessors."""
        # Lazy import to avoid circular imports
        from uxarray.core.accessors import DATAARRAY_ACCESSOR_METHODS

        if name in DATAARRAY_ACCESSOR_METHODS:
            from uxarray.core import accessors

            # Get the accessor class by name
            accessor_class = getattr(accessors, DATAARRAY_ACCESSOR_METHODS[name])

            # Get the parent method
            parent_method = super().__getattribute__(name)

            # Create a wrapper method
            def method(*args, **kwargs):
                # Call the parent method
                result = parent_method(*args, **kwargs)
                # Wrap the result with our accessor
                return accessor_class(result, self._uxgrid)

            # Copy the docstring from the parent method
            method.__doc__ = parent_method.__doc__
            method.__name__ = name

            return method

        # For all other attributes, use the default behavior
        return super().__getattribute__(name)

    def where(self, cond: Any, other: Any = dtypes.NA, drop: bool = False):
        return UxDataArray(super().where(cond, other, drop), uxgrid=self._uxgrid)

    where.__doc__ = xr.DataArray.where.__doc__

    def fillna(self, value: Any):
        return UxDataArray(super().fillna(value), uxgrid=self._uxgrid)

    fillna.__doc__ = xr.DataArray.fillna.__doc__


def _nan_to_zero(da: xr.DataArray) -> xr.DataArray:
    """``da`` with NaN replaced by zero; as is when its dtype cannot hold NaN."""
    if np.issubdtype(da.dtype, np.inexact):
        return da.fillna(0)
    return da
