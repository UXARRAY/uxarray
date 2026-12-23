from __future__ import annotations

import warnings
from collections.abc import Sequence
from typing import TYPE_CHECKING, Any

import pandas as pd

import uxarray.plot.utils
from uxarray.errors import DataCenteringError

if TYPE_CHECKING:
    from uxarray.core.dataarray import UxDataArray
    from uxarray.core.dataset import UxDataset
    from uxarray.grid import Grid

from uxarray.grid.geometry import _central_longitude_of
from uxarray.plot.utils import backend as plotting_backend
from uxarray.utils.imports import _raise_hint_if_optional_deps_missing

# import speedup trick:
#   code here uses obj.hvplot, which requires import hvplot.pandas and/or hvplot.xarray.
#   But, those lines are "slow", so instead of doing them at top-level here,
#   only run them when actually creating a plot accessor, inside the code later in this file.
# (timing test: import uxarray takes ~1.7 seconds before change; 0.7 seconds after change.)

_IMPORTED_HVPLOT = False


def _ensure_hvplot_imported() -> None:
    """Import hvplot.pandas and hvplot.xarray if not already imported.
    (importing hvplot.pandas may output horizontal gray bar(s) in Jupyter, so only ever do it once.)
    """
    global _IMPORTED_HVPLOT
    if not _IMPORTED_HVPLOT:
        _raise_hint_if_optional_deps_missing("holoviews", "hvplot")
        # workaround for hvplot issue #1735;
        #  import hvplot.pandas and hvplot.xarray always adjust the hvplot.extension().
        # To respect previously-setup extension value, need to remember and restore it.
        # NB: the active backend lives on holoviews.Store (hvplot has no ``Store``),
        #  and we only restore a backend that was actually loaded -- on a fresh import
        #  Store.current_backend defaults to "matplotlib" while Store.registry is empty,
        #  and restoring that unloaded backend would break rendering.
        from holoviews import Store as _store

        _backend_orig = _store.current_backend
        import hvplot.pandas
        import hvplot.xarray

        if _backend_orig in _store.registry:
            _store.set_current_backend(_backend_orig)

        _IMPORTED_HVPLOT = True


class GridPlotAccessor:
    """Plotting accessor for :class:`Grid`.

    You can call :func:`Grid.plot`
    which plots the edges, or you can specify a routine.
    For example:

    - :func:`Grid.plot.edges`
    - :func:`Grid.plot.nodes`
    - :func:`Grid.plot.face_centers`

    See examples in :doc:`/user-guide/plotting`.
    """

    _uxgrid: Grid
    __slots__ = ("_uxgrid",)

    def __init__(self, uxgrid: Grid) -> None:
        _ensure_hvplot_imported()
        self._uxgrid = uxgrid

    def __call__(self, **kwargs) -> Any:
        return self.edges(**kwargs)

    def points(self, element="nodes", backend=None, **kwargs):
        """Generate a point plot based on the specified grid element type
        (nodes, faces, or edges).

        This function retrieves longitude and latitude values for the specified element type
        from the grid (e.g., node, face, or edge locations), converts them into a pandas
        DataFrame, and creates a point plot using `hvplot`. The backend for plotting can
        also be specified, and additional plotting options are accepted through `kwargs`.

        Parameters
        ----------
        element : str, optional, default="nodes"
            The type of grid element for which to retrieve points. Options include:
            - "nodes" or "corner nodes" or "node_latlon" for grid nodes,
            - "faces" or "face centers" or "face_latlon" for grid face centers,
            - "edges" or "edge centers" or "edge_latlon" for grid edges.
        backend : str or None, optional
            Plotting backend to use. One of ['matplotlib', 'bokeh']. Equivalent to running holoviews.extension(backend)
        **kwargs : dict
            Additional keyword arguments passed to `hvplot.points`. For a full list of supported arguments, please
            refer to https://hvplot.holoviz.org/user_guide/Customization.html

        Returns
        -------
        gdf.hvplot.points : hvplot.points
            A point plot of the selected coordinate

        Raises
        ------
        ValueError
            If the provided `element` is not one of the accepted options.
        """

        plotting_backend.assign(backend)

        if element in ["nodes", "corner nodes", "node_latlon"]:
            lon, lat = self._uxgrid.node_lon.values, self._uxgrid.node_lat.values
        elif element in ["faces", "face centers", "face_latlon"]:
            lon, lat = self._uxgrid.face_lon.values, self._uxgrid.face_lat.values
        elif element in ["edges", "edge centers", "edge_latlon"]:
            lon, lat = self._uxgrid.edge_lon.values, self._uxgrid.edge_lat.values
        else:
            raise ValueError(f"Unsupported element {element}")

        verts = {"lon": lon, "lat": lat}

        points_df = pd.DataFrame.from_dict(verts)

        return points_df.hvplot.points("lon", "lat", **kwargs)

    def nodes(self, backend=None, **kwargs):
        """Generate a point plot for the grid corner nodes.

        This function is a convenience wrapper around the `points` method, specifically
        for plotting the grid nodes. It retrieves the longitude and latitude values
        corresponding to the grid nodes and generates a point plot using `hvplot`. The
        backend for plotting can also be specified, and additional plotting options
        are accepted through `kwargs`.

        Parameters
        ----------
        backend : str or None, optional
            Plotting backend to use. One of ['matplotlib', 'bokeh']. Equivalent to running holoviews.extension(backend)
        **kwargs : dict
            Additional keyword arguments passed to `hvplot.points`. For a full list of supported arguments, please
            refer to https://hvplot.holoviz.org/user_guide/Customization.html

        Returns
        -------
        gdf.hvplot.points : hvplot.points
            A point plot of the corner node coordinates
        """

        return self.points(element="nodes", backend=backend, **kwargs)

    def node_coords(self, backend=None, **kwargs):
        return self.points(element="nodes", backend=backend, **kwargs)

    node_coords.__doc__ = nodes.__doc__

    def corner_nodes(self, backend=None, **kwargs):
        return self.points(element="nodes", backend=backend, **kwargs)

    corner_nodes.__doc__ = nodes.__doc__

    def edge_coords(self, backend=None, **kwargs):
        """Wrapper for ``Grid.plot.points(element='edge centers')``

        Parameters
        ----------
        backend : str or None, optional
            Plotting backend to use. One of ['matplotlib', 'bokeh']. Equivalent to running holoviews.extension(backend)
        **kwargs : dict
            Additional keyword arguments passed to `hvplot.points`. For a full list of supported arguments, please
            refer to https://hvplot.holoviz.org/user_guide/Customization.html

        Returns
        -------
        gdf.hvplot.points : hvplot.points
            A point plot of the edge center coordinates
        """
        return self.points(element="edges", backend=backend, **kwargs)

    def edge_centers(self, backend=None, **kwargs):
        return self.points(element="edges", backend=backend, **kwargs)

    edge_centers.__doc__ = edge_coords.__doc__

    def face_coords(self, backend=None, **kwargs):
        """Wrapper for ``Grid.plot.points(element='face centers')``

        Parameters
        ----------
        backend : str or None, optional
            Plotting backend to use. One of ['matplotlib', 'bokeh']. Equivalent to running holoviews.extension(backend)
        **kwargs : dict
            Additional keyword arguments passed to `hvplot.points`. For a full list of supported arguments, please
            refer to https://hvplot.holoviz.org/user_guide/Customization.html

        Returns
        -------
        gdf.hvplot.points : hvplot.points
            A point plot of the face center coordinates
        """
        return self.points(element="faces", backend=backend, **kwargs)

    def face_centers(self, backend=None, **kwargs):
        return self.points(element="faces", backend=backend, **kwargs)

    face_centers.__doc__ = face_coords.__doc__

    def edges(
        self,
        periodic_elements="exclude",
        backend=None,
        engine="spatialpandas",
        **kwargs,
    ):
        """Plots the edges of a Grid.

        This function plots the edges of the grid as geographical paths using `hvplot`.
        The plot can ignore, exclude, or split periodic elements based on the provided option.
        It automatically sets default values for rasterization, projection, and labeling,
        which can be overridden by passing additional keyword arguments. The backend for
        plotting can also be specified.

        Parameters
        ----------
        periodic_elements : str, optional, default="exclude"
            Specifies whether to include or exclude periodic elements in the grid.
            Options are:
            - "exclude": Exclude periodic elements,
            - "ignore": Include periodic elements without any corrections
            - "split": Split periodic elements.
        backend : str or None, optional
            Plotting backend to use. One of ['matplotlib', 'bokeh']. Equivalent to running holoviews.extension(backend)
        engine: str, optional
            Engine to use for GeoDataFrame construction. One of ['spatialpandas', 'geopandas']
        **kwargs : dict
            Additional keyword arguments passed to `hvplot.paths`. These can include:
            - "rasterize" (bool): Whether to rasterize the plot (default: False),
            - "projection" (ccrs.Projection): The map projection to use (default: `ccrs.PlateCarree()`),
            - "clabel" (str): Label for the edges (default: "edges"),
            - "crs" (ccrs.Projection): Coordinate reference system for the plot (default: `ccrs.PlateCarree()`).
            A full list can be found at https://hvplot.holoviz.org/user_guide/Customization.html

        Returns
        -------
        gdf.hvplot.paths : hvplot.paths
            A paths plot of the edges of the unstructured grid
        """
        _raise_hint_if_optional_deps_missing("cartopy")
        import cartopy.crs as ccrs

        plotting_backend.assign(backend)

        if "rasterize" not in kwargs:
            kwargs["rasterize"] = False
        if "projection" not in kwargs:
            kwargs["projection"] = ccrs.PlateCarree()
        if "clabel" not in kwargs:
            kwargs["clabel"] = "edges"
        if "color" not in kwargs and "line_color" not in kwargs:
            kwargs["color"] = "black"
        if "crs" not in kwargs:
            if "projection" in kwargs:
                central_longitude = _central_longitude_of(kwargs["projection"])
            else:
                central_longitude = 0.0
            kwargs["crs"] = ccrs.PlateCarree(central_longitude=central_longitude)

        gdf = self._uxgrid.to_geodataframe(
            periodic_elements=periodic_elements,
            projection=kwargs.get("projection"),
            engine=engine,
            project=False,
        )

        return gdf.hvplot.paths(geo=True, **kwargs)

    def mesh(self, periodic_elements="exclude", backend=None, **kwargs):
        return self.edges(periodic_elements, backend, **kwargs)

    mesh.__doc__ = edges.__doc__

    def face_degree_distribution(
        self,
        backend=None,
        xlabel="Number of Nodes per Face",
        ylabel="Count",
        title="Face Degree Distribution",
        show_grid=True,
        xaxis="bottom",
        yaxis="left",
        xrotation=0,
        **kwargs,
    ):
        """Plots the distribution of the number of nodes per face as a bar
        plot."""

        plotting_backend.assign(backend)

        n_nodes_per_face = self._uxgrid.n_nodes_per_face.values

        nodes_series = pd.Series(n_nodes_per_face, name="number_of_nodes")
        counts = nodes_series.value_counts().sort_index()
        df = counts.reset_index()
        df.columns = ["number_of_nodes", "count"]
        df["number_of_nodes"] = df["number_of_nodes"].astype(str)

        return df.hvplot.bar(
            x="number_of_nodes",
            y="count",
            xlabel=xlabel,
            ylabel=ylabel,
            title=title,
            **kwargs,
        ).opts(
            xrotation=xrotation,
            show_grid=show_grid,
            xaxis=xaxis,
            yaxis=yaxis,
        )

    def face_area_distribution(
        self,
        backend=None,
        xlabel="Face Area",
        ylabel="Count",
        title="Face Area Distribution",
        show_grid=True,
        xaxis="bottom",
        yaxis="left",
        xrotation=0,
        bins=30,  # Number of bins for the histogram
        **kwargs,
    ):
        """Plots a histogram of the face areas using hvplot."""
        # Assign the plotting backend if provided
        plotting_backend.assign(backend)

        # Extract face areas from the grid
        face_areas = self._uxgrid.face_areas.values

        # Create a pandas Series from face areas
        face_areas_series = pd.Series(face_areas, name="face_area")

        # Plot the histogram using hvplot
        histogram = face_areas_series.hvplot.hist(
            bins=bins, xlabel=xlabel, ylabel=ylabel, title=title, **kwargs
        ).opts(
            xrotation=xrotation,
            show_grid=show_grid,
            xaxis=xaxis,
            yaxis=yaxis,
        )

        return histogram


class UxDataArrayPlotAccessor:
    """Plotting Accessor for :class:`UxDataArray`.

    You can call :func:`UxDataArray.plot`
    which auto-selects polygons for face-centered data
    or points for node- and edge-centered data,
    or you can specify a routine:

    - :func:`UxDataArray.plot.polygons`
    - :func:`UxDataArray.plot.points`
    - :func:`UxDataArray.plot.contour`
    - :func:`UxDataArray.plot.line`
    - :func:`UxDataArray.plot.scatter`

    See examples in :doc:`/user-guide/plotting`.
    """

    _uxda: UxDataArray
    __slots__ = ("_uxda",)

    def __init__(self, uxda: UxDataArray) -> None:
        _ensure_hvplot_imported()
        self._uxda = uxda

    def __call__(self, **kwargs) -> Any:
        if self._uxda._face_centered():
            # polygons for face-centered data
            return self.polygons(**kwargs)
        else:
            # points for node and edge centered data
            return self.points(**kwargs)

    def __getattr__(self, name: str) -> Any:
        """When a function that isn't part of the class is invoked (i.e.
        uxda.plot.hist), an attempt is made to try and call Xarray's
        implementation of that function if it exsists."""

        # reference to xr.DataArray.plot accessor
        xarray_plot_accessor = super(type(self._uxda), self._uxda).plot

        if hasattr(xarray_plot_accessor, name):
            # call xarray plot method if it exists
            # use inline backend to reset configuration if holoviz methods were called before
            uxarray.plot.utils.backend.reset_mpl_backend()
            return getattr(xarray_plot_accessor, name)
        else:
            raise AttributeError(f"Unsupported Plotting Method: '{name}'")

    def polygons(
        self,
        periodic_elements: str = "split",
        backend: str | None = None,
        engine: str = "spatialpandas",
        rasterize: bool = True,
        dynamic: bool = False,
        projection=None,
        xlabel: str | None = "Longitude",
        ylabel: str | None = "Latitude",
        *args,
        **kwargs,
    ):
        """Generated a shaded polygon plot.

        This function plots the faces of an unstructured grid shaded with a face-centered data variable using hvplot.
        It allows for rasterization, projection settings, and labeling of the data variable to be
        customized through keyword arguments. The backend for plotting can also be specified.
        If a data array has a name, its name is used for color label.

        Parameters
        ----------
        periodic_elements : str, optional, default="split"
            Specifies whether to split, ignore, or exclude periodic elements in the grid.
            Options are:
            - "split": Split periodic elements.
            - "exclude": Exclude periodic elements,
            - "ignore": Include periodic elements without any corrections
        backend : str or None, optional
            Plotting backend to use. One of ['matplotlib', 'bokeh']. Equivalent to running holoviews.extension(backend)
        engine: str, optional
            Engine to use for GeoDataFrame construction. One of ['spatialpandas', 'geopandas']
        rasterize: bool, optional
            Whether to rasterize the plot (default: True)
        projection: ccrs.Projection, optional
            The map projection to use.
        *args : tuple
            Additional positional arguments to be passed to `hvplot.polygons`.
        **kwargs : dict
            Additional keyword arguments passed to `hvplot.polygons`. For additional customization, please refer to https://hvplot.holoviz.org/user_guide/Customization.html

        Returns
        -------
        gdf.hvplot.polygons : hvplot.polygons
            A shaded polygon plot
        """
        _raise_hint_if_optional_deps_missing("cartopy")
        import cartopy.crs as ccrs

        plotting_backend.assign(backend)

        if dynamic and (projection is not None or kwargs.get("geo", None) is True):
            warnings.warn(
                "Projections with dynamic plots may display incorrectly or update improperly. "
                "Consider using static plots instead. See: github.com/holoviz/geoviews/issues/762"
            )

        if projection is not None:
            kwargs["projection"] = projection
            kwargs["geo"] = True
            if "crs" not in kwargs:
                central_longitude = _central_longitude_of(projection)
                kwargs["crs"] = ccrs.PlateCarree(central_longitude=central_longitude)

        if "clabel" not in kwargs and self._uxda.name is not None:
            kwargs["clabel"] = self._uxda.name

        gdf = self._uxda.to_geodataframe(
            periodic_elements=periodic_elements,
            projection=kwargs.get("projection"),
            engine=engine,
            project=False,
        )

        # import datashader  # no need to import explicitly, but gets used below when rasterize=True.
        # (commented here for future reference, since datashader appears in uxarray dependency list,
        #    but it isn't imported explicitly anywhere in uxarray. For more details see PR #1548.)
        return gdf.hvplot.polygons(
            *args,
            c=self._uxda.name if self._uxda.name is not None else "var",
            rasterize=rasterize,
            dynamic=dynamic,
            xlabel=xlabel,
            ylabel=ylabel,
            **kwargs,
        )

    def points(self, backend=None, *args, **kwargs):
        """Generate a point plot based on the specified grid element type
        (nodes, faces, or edges) shaded with the data mapped to those elements.

        This function retrieves longitude and latitude values for the specified element type
        from the grid (e.g., node, face, or edge locations), converts them into a pandas
        DataFrame, and creates a point plot using `hvplot`. The points are shaded with the data that is mapped
        to the selected element.

        Parameters
        ----------
        backend : str or None, optional
            Plotting backend to use. One of ['matplotlib', 'bokeh']. Equivalent to running holoviews.extension(backend)
        **kwargs : dict
            Additional keyword arguments passed to `hvplot.points`. For a full list of supported arguments, please
            refer to https://hvplot.holoviz.org/user_guide/Customization.html

        Returns
        -------
        gdf.hvplot.points : hvplot.points
            A shaded point plot

        Raises
        ------
        DataCenteringError (subclass of ValueError)
            If the data is not mapped to the nodes, edges, or faces.
        """

        plotting_backend.assign(backend)

        uxgrid = self._uxda.uxgrid
        data_mapping = self._uxda.data_mapping

        if data_mapping == "nodes":
            lon, lat = uxgrid.node_lon.values, uxgrid.node_lat.values
        elif data_mapping == "faces":
            lon, lat = uxgrid.face_lon.values, uxgrid.face_lat.values
        elif data_mapping == "edges":
            lon, lat = uxgrid.edge_lon.values, uxgrid.edge_lat.values
        else:
            raise DataCenteringError(
                "Data is not mapped to the nodes, edges, or faces of the grid."
            )

        verts = {"lon": lon, "lat": lat, "z": self._uxda.values}

        points_df = pd.DataFrame.from_dict(verts)

        return points_df.hvplot.points("lon", "lat", *args, c="z", **kwargs)

    def contour(
        self,
        levels: int | Sequence[float] = 7,
        method: str | None = None,
        backend: str | None = None,
        projection=None,
        labels: bool | float = True,
        hover: bool = True,
        **kwargs,
    ):
        """Generate a contour line plot.

        The contour lines are computed on the unstructured grid itself, without
        regridding the data.

        See examples in :doc:`/examples/visualization/contour-demos`.

        Parameters
        ----------
        levels : int or sequence of float, default=7
            If an integer, roughly that many contour levels are chosen at round
            values within the range of the data. If a sequence, contour lines are
            drawn at those values; a value given twice gets one set of lines.
        method : str, optional
            How the contour lines are computed. Defaults to "edges" for
            face-centered data and "interpolated" for node-centered data.
            Options are:

            - "edges": Lines follow the edges of the grid that separate faces
              above a level from faces at or below it, without interpolation.
              Supported for face-centered data.
            - "interpolated": The data is linearly interpolated between the
              locations it is defined on, which gives smooth lines. Supported for
              face-centered and node-centered data.
        backend : str or None, optional
            Plotting backend to use. One of ['matplotlib', 'bokeh']. Equivalent to running holoviews.extension(backend)
        projection : ccrs.Projection, optional
            The map projection to use. Pass the same projection as the plot the
            contours are overlaid on, if one was used for a plot below.
        labels : bool or float, default=True
            Whether the lines are labeled with their level. Each level is labeled
            at the middle of its longest lines. A number between 0 and 1 labels
            that fraction of the levels, spread evenly from the lowest one:
            ``0.5`` labels every second level. ``0`` is the same as ``False``.
        hover : bool, default=True
            Whether the level of a line is shown when the pointer is over it. This
            applies to the Bokeh backend; Matplotlib plots are static images.
        **kwargs : dict
            Additional options for the lines, such as ``color``, ``line_width`` or ``cmap``.
            As with the other plot methods, options are given with their Bokeh names on both backends.

        Returns
        -------
        contours : hv.Overlay, hv.Contours or gv.Contours
            The contour lines, one path per level with the level as its value
            and its lines separated by NaN, overlaid with their labels. With
            ``labels=False`` the lines alone are an ``hv.Contours``, or a
            ``gv.Contours`` if a ``projection`` is given. Those lines are already
            in the coordinates of the projection, which is their ``crs``.

        Raises
        ------
        DataCenteringError (subclass of ValueError)
            If the data is not mapped to the faces or nodes of the grid, or if
            ``method="edges"`` is used with data that is not face-centered.
        DimensionError (subclass of ValueError)
            If the data has more than one dimension that is not of length 1.
        ValueError
            If an option in ``**kwargs`` is not an option of the lines, or if
            ``labels`` is not ``True``, ``False`` or a number between 0 and 1.

        Notes
        -----
        Contour lines are split where they cross the antimeridian.

        Lines stop where neighbouring faces do not share their nodes, as on
        grids that store the same node more than once (for example along the
        panel seams of some cubed-sphere grids).

        Data that has no grid dimension, such as a mean over the faces, is passed
        to :meth:`xarray.DataArray.plot.contour` with ``levels`` and ``**kwargs``.

        Examples
        --------
        Overlay black contour lines on a shaded plot of the same variable

        >>> import uxarray as ux
        >>> uxds = ux.tutorial.open_dataset("outCSne30-vortex")
        >>> uxds["psi"].plot() * uxds["psi"].plot.contour(color="black")
        :Overlay
           .Image.I    :Image   [x,y]   (x_y psi)
           .Contours.I :Contours   [x,y]   (psi)
           .Labels.I   :Labels   [x,y]   (text)

        Draw smooth contours of one variable over another, at chosen levels

        >>> uxds["wind"].plot() * uxds["mslp"].plot.contour(  # doctest: +SKIP
        ...     levels=[980, 990, 1000, 1010], method="interpolated", color="black"
        ... )
        """
        if not {"n_face", "n_node", "n_edge"}.intersection(self._uxda.dims):
            # not on the grid any more: plotted by xarray, as before this method existed
            uxarray.plot.utils.backend.reset_mpl_backend()
            xarray_plot_accessor = super(type(self._uxda), self._uxda).plot
            return xarray_plot_accessor.contour(levels=levels, **kwargs)

        _raise_hint_if_optional_deps_missing("holoviews")
        import holoviews as hv

        from uxarray.plot.contour import (
            _apply_options,
            _compute_contours,
            _grid_extents,
            _label_fraction,
            _label_points,
            _paths_by_level,
            _project_lines,
            _projected_contours,
        )

        label_fraction = _label_fraction(labels)
        plotting_backend.assign(backend)

        contours = _compute_contours(self._uxda, levels=levels, method=method)
        labeled = contours
        if projection is not None:
            _raise_hint_if_optional_deps_missing("cartopy", "geoviews")
            contours, on_map = _project_lines(contours, projection)
            labeled = [line for line, shown in zip(labeled, on_map) if shown]

        # The level has a fixed name, so data named "x" or "y" cannot replace a
        # coordinate; the name of the data is what hover and the colorbar show.
        name = self._uxda.name
        level_dim = hv.Dimension("level", label="level" if name is None else str(name))
        if kwargs.get("color") == level_dim.label:
            kwargs["color"] = level_dim.name
        kdims = [
            hv.Dimension("x", label="Longitude"),
            hv.Dimension("y", label="Latitude"),
        ]
        paths = _paths_by_level(contours, level_dim.name)
        label_x, label_y, label_text = _label_points(labeled, label_fraction)
        label_data = {"x": label_x, "y": label_y, "text": label_text}
        extents = _grid_extents(self._uxda.uxgrid)

        if projection is not None:
            import cartopy.crs as ccrs
            import geoviews as gv
            from geoviews.util import project_extents

            # The lines are already projected, so the area of the grid is projected
            # as GeoViews projects the extents of an element in longitude and latitude
            extents = project_extents(extents, ccrs.PlateCarree(), projection)
            lines = _projected_contours()(
                paths, kdims=kdims, vdims=[level_dim], crs=projection, extents=extents
            )
            text = gv.Labels(
                label_data, kdims=kdims, vdims=["text"], crs=ccrs.PlateCarree()
            )
        else:
            lines = hv.Contours(paths, kdims=kdims, vdims=[level_dim], extents=extents)
            text = hv.Labels(label_data, kdims=kdims, vdims=["text"])

        # On their own, the lines get the frame that .plot() gives the data: the area of
        # the grid (set as the extents of the lines) with no margin, and equal axis
        # scaling on a map (otherwise a world map is squeezed into HoloViews' default
        # 300 x 300 frame) or 700 x 300 without a projection. Overlaid on a shaded plot
        # that comes first, its frame is kept; options passed here win over both.
        defaults = {"padding": 0}
        if projection is not None:
            defaults["data_aspect"] = 1
            # HoloViews frames the projected lines by their data, which reach closer
            # to the antimeridian than the shaded faces, unless the area is a limit
            defaults.update(xlim=extents[0::2], ylim=extents[1::2])
        else:
            defaults.update(width=700, height=300)
        kwargs = {**defaults, **kwargs}

        if hover and "hover" not in kwargs.get("tools", []):
            kwargs["tools"] = [*kwargs.get("tools", []), "hover"]
        lines = _apply_options(lines, kwargs)
        if projection is not None:
            lines = lines.opts(projection=projection)
        if label_fraction == 0:
            return lines

        # the labels sit just above the lines, in their color if they have a single one
        color = kwargs.get("color")
        color = color if isinstance(color, str) and color != level_dim.name else "black"
        if hv.Store.current_backend == "bokeh":
            text = text.opts(
                text_color=color, text_font_size="8pt", text_baseline="bottom"
            )
        else:
            text = text.opts(color=color, size=8, verticalalignment="bottom")
        if projection is not None:
            text = text.opts(projection=projection)

        return lines * text

    def line(self, backend=None, *args, **kwargs):
        """Wrapper for ``hvplot.line()``"""

        plotting_backend.assign(backend)
        da = self._uxda.to_xarray()
        return da.hvplot.line(*args, **kwargs)

    def scatter(self, backend=None, *args, **kwargs):
        """Wrapper for ``hvplot.scatter()``"""

        plotting_backend.assign(backend)
        da = self._uxda.to_xarray()
        return da.hvplot.scatter(*args, **kwargs)


class UxDatasetPlotAccessor:
    """Plotting accessor for :class:`UxDataset`."""

    _uxds: UxDataset
    __slots__ = ("_uxds",)

    def __init__(self, uxds: UxDataset) -> None:
        _ensure_hvplot_imported()
        self._uxds = uxds

    def __call__(self, **kwargs) -> Any:
        raise ValueError(
            "UxDataset.plot cannot be called directly. Use an explicit plot method, "
            "e.g uxds.plot.scatter(...)"
        )

    def __getattr__(self, name: str) -> Any:
        """When a function that isn't part of the class is invoked (i.e.
        uxds.plot.scatter), an attempt is made to try and call Xarray's
        implementation of that function if it exists."""

        # reference to xr.Dataset.plot accessor
        xarray_plot_accessor = super(type(self._uxds), self._uxds).plot

        if hasattr(xarray_plot_accessor, name):
            # call xarray plot method if it exists
            # # use inline backend to reset configuration if holoviz methods were called before
            uxarray.plot.utils.backend.reset_mpl_backend()

            return getattr(xarray_plot_accessor, name)
        else:
            raise AttributeError(f"Unsupported Plotting Method: '{name}'")
