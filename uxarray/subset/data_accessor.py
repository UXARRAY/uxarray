from __future__ import annotations

import warnings
from typing import TYPE_CHECKING

import numpy as np

from uxarray.errors import DataCenteringError

if TYPE_CHECKING:
    from uxarray.core.dataarray import UxDataArray
    from uxarray.core.dataset import UxDataset


class DataSubsetAccessor:
    """Accessor for performing unstructured grid subsetting with data
    in a ``UxDataArray`` or ``UxDataset``, accessed via ``ux_obj.subset``.
    """

    def __init__(self, ux_obj: UxDataArray | UxDataset):
        self.ux_obj = ux_obj

    def __repr__(self):
        prefix = f"<uxarray.{type(self.ux_obj).__name__}.subset>\n"
        methods_heading = "Supported Methods:\n"

        methods_heading += "  * nearest_neighbor(center_coord, k, element)\n"
        methods_heading += "  * bounding_circle(center_coord, r, element)\n"
        methods_heading += "  * bounding_box(lon_bounds, lat_bounds)\n"
        methods_heading += "  * constant_latitude(lat, lon_range)\n"
        methods_heading += "  * constant_longitude(lon, lat_range)\n"
        methods_heading += "  * latitude_interval(lats)\n"
        methods_heading += "  * longitude_interval(lons)\n"

        return prefix + methods_heading

    def _build_face_edge_connectivity_if_needed(self):
        """Builds ``face_edge_connectivity`` for edge-centered data, since the
        subset grid only stores the ``_subgrid_edge_indices`` used to slice
        that data when the connectivity exists (see #1888)."""
        if "n_edge" in self.ux_obj.dims:
            _ = self.ux_obj.uxgrid.face_edge_connectivity

    def bounding_box(
        self,
        lon_bounds: tuple | list | np.ndarray,
        lat_bounds: tuple | list | np.ndarray,
        inverse_indices: list[str] | set[str] | bool = False,
    ) -> UxDataArray | UxDataset:
        """Subsets data on an unstructured grid between two latitude and longitude
        points which form a bounding box.

        A bounding box may span the antimeridian, when the pair of longitude points is given in descending order (
        i.e. the first longitude point is greater than the second).

        Parameters
        ----------
        lon_bounds: tuple, list, np.ndarray
            (lon_left, lon_right) where lon_left < lon_right when the bounding box does not span
            the antimeridian, otherwise lon_left > lon_right, both between [-180, 180]
        lat_bounds: tuple, list, np.ndarray
            (lat_bottom, lat_top) where lat_top > lat_bottom and between [-90, 90]
        method: str
            Bounding Box Method, currently supports 'coords', which ensures the coordinates of the corner nodes,
            face centers, or edge centers lie within the bounds.
        element: str
            Element for use with `coords` comparison, one of `nodes`, `face centers`, or `edge centers`
        inverse_indices : list[str] | set[str] | bool, optional
            Controls storage of original grid indices. Options:
            - True: Stores original face indices
            - list/set of strings: Stores specified index types (valid values: "face", "edge", "node")
            - False: No index storage (default)
        """
        self._build_face_edge_connectivity_if_needed()
        grid = self.ux_obj.uxgrid.subset.bounding_box(
            lon_bounds, lat_bounds, inverse_indices=inverse_indices
        )

        return self.ux_obj._slice_from_grid(grid)

    def bounding_circle(
        self,
        center_coord: tuple | list | np.ndarray,
        r: float,
        element: str = "face centers",
        inverse_indices: list[str] | set[str] | bool = False,
        **kwargs,
    ) -> UxDataArray | UxDataset:
        """Subsets data on an unstructured grid by returning all elements within some
        radius (in degrees) from a center coord.

        Parameters
        ----------
        center_coord : tuple, list, np.ndarray
            Longitude and latitude of the center of the bounding circle
        r: scalar, int, float
            Radius of bounding circle (in degrees)
        element: str
            Element for use with `coords` comparison, one of `nodes`, `face centers`, or `edge centers`
        inverse_indices : list[str] | set[str] | bool, optional
            Controls storage of original grid indices. Options:
            - True: Stores original face indices
            - list/set of strings: Stores specified index types (valid values: "face", "edge", "node")
            - False: No index storage (default)
        """
        self._build_face_edge_connectivity_if_needed()
        grid = self.ux_obj.uxgrid.subset.bounding_circle(
            center_coord, r, element, inverse_indices=inverse_indices, **kwargs
        )
        return self.ux_obj._slice_from_grid(grid)

    def nearest_neighbor(
        self,
        center_coord: tuple | list | np.ndarray,
        k: int,
        element: str = "face centers",
        inverse_indices: list[str] | set[str] | bool = False,
        **kwargs,
    ):
        """Subsets data on an unstructured grid by returning the ``k`` closest
        neighbors from a center coordinate.

        Parameters
        ----------
        center_coord : tuple, list, np.ndarray
            Longitude and latitude of the center of the bounding circle
        k: int
            Number of neighbors to query
        element: str
            Element for use with `coords` comparison, one of `nodes`, `face centers`, or `edge centers`
        inverse_indices : list[str] | set[str] | bool, optional
            Controls storage of original grid indices. Options:
            - True: Stores original face indices
            - list/set of strings: Stores specified index types (valid values: "face", "edge", "node")
            - False: No index storage (default)
        """

        self._build_face_edge_connectivity_if_needed()
        grid = self.ux_obj.uxgrid.subset.nearest_neighbor(
            center_coord, k, element, inverse_indices=inverse_indices, **kwargs
        )

        return self.ux_obj._slice_from_grid(grid)

    def _ensure_face_centered_data(self, methodname):
        """ensures self.ux_obj represents face_centered data, raising DataCenteringError if not.
        methodname can be any string, it's just used in error messages if anything gets raised.
        """
        from uxarray.core.dataarray import UxDataArray
        from uxarray.core.dataset import UxDataset

        obj = self.ux_obj
        methodname = f"{type(obj).__name__}.subset.{methodname}"
        if isinstance(obj, UxDataArray):
            if not obj._face_centered():
                raise DataCenteringError(
                    f"{methodname} expects face-centered data; got data with data_mapping={obj.data_mapping!r} "
                    "(with sizes={dict(**obj.sizes)}). Consider running "
                    "``UxDataArray.topological_mean(destination='face')`` to aggregate the data onto faces."
                )
        elif isinstance(obj, UxDataset):
            obj._ensure_can_apply_across_data_vars(methodname, grid_dims=["n_face"])

    def constant_latitude(
        self,
        lat: float,
        inverse_indices: list[str] | set[str] | bool = False,
    ) -> UxDataArray | UxDataset:
        """Extracts a subset of the data across a line of constant-latitude.

        Parameters
        ----------
        lat : float
            The latitude at which to extract the subset, in degrees.
            Must be between -90.0 and 90.0
        inverse_indices : list[str] | set[str] | bool, optional
            Controls storage of original grid indices. Options:
            - True: Stores original face indices
            - list/set of strings: Stores specified index types (valid values: "face", "edge", "node")
            - False: No index storage (default)

        Returns
        -------
        uxarray.UxDataArray or uxarray.UxDataset
            A subset of the original data, containing only the faces that intersect
            with the line of constant latitude.

        Raises
        ------
        DataCenteringError (subclass of ValueError)
            If the data variable is not face-centered.
        ValueError
            If no intersections are found at the specified latitude.

        Examples
        --------
        >>> # Extract data at 15.5°S latitude
        >>> cross_section = uxda.subset.constant_latitude(lat=-15.5)

        """
        self._ensure_face_centered_data("constant_latitude")

        faces = self.ux_obj.uxgrid.get_faces_at_constant_latitude(lat)

        if len(faces) == 0:
            raise ValueError(
                f"No faces found that intersect a line of constant latitude at {lat} degrees."
            )

        da = self.ux_obj.isel(n_face=faces, inverse_indices=inverse_indices)

        da = da.assign_attrs({"cross_section": True, "constant_latitude": lat})

        return da

    def constant_longitude(
        self,
        lon: float,
        inverse_indices: list[str] | set[str] | bool = False,
    ) -> UxDataArray | UxDataset:
        """Extracts a subset of the data across a line of constant-longitude.

        Parameters
        ----------
        lon : float
            The longitude at which to extract the subset, in degrees.
            Must be between -180.0 and 180.0
        inverse_indices : list[str] | set[str] | bool, optional
            Controls storage of original grid indices. Options:
            - True: Stores original face indices
            - list/set of strings: Stores specified index types (valid values: "face", "edge", "node")
            - False: No index storage (default)

        Returns
        -------
        uxarray.UxDataArray or uxarray.UxDataset
            A subset of the original data, containing only the faces that intersect
            with the line of constant longitude.

        Raises
        ------
        DataCenteringError (subclass of ValueError)
            If the data variable is not face-centered.
        ValueError
            If no intersections are found at the specified longitude.

        Examples
        --------
        >>> # Extract data at 0° longitude
        >>> cross_section = uxda.subset.constant_longitude(lon=0.0)
        """
        self._ensure_face_centered_data("constant_longitude")

        faces = self.ux_obj.uxgrid.get_faces_at_constant_longitude(
            lon,
        )

        if len(faces) == 0:
            raise ValueError(
                f"No faces found that intersect a line of constant longitude at {lon} degrees."
            )

        da = self.ux_obj.isel(n_face=faces, inverse_indices=inverse_indices)

        da = da.assign_attrs({"cross_section": True, "constant_longitude": lon})

        return da

    def latitude_interval(
        self,
        lats: tuple[float, float],
        inverse_indices: list[str] | set[str] | bool = False,
    ) -> UxDataArray | UxDataset:
        """Extracts a subset of data by selecting all faces that
        are within a specified latitude interval.

        Parameters
        ----------
        lats : tuple[float, float]
            The latitude interval (min_lat, max_lat) at which to extract the subset,
            in degrees. Values must be between -90.0 and 90.0
        inverse_indices : list[str] | set[str] | bool, optional
            Controls storage of original grid indices. Options:
            - True: Stores original face indices
            - list/set of strings: Stores specified index types (valid values: "face", "edge", "node")
            - False: No index storage (default)

        Returns
        -------
        uxarray.UxDataArray or uxarray.UxDataset
            A subset of the original data, containing only the faces that intersect
            with the specified latitude interval.

        Raises
        ------
        ValueError
            If no faces are found within the specified latitude interval.

        Examples
        --------
        >>> # Extract data between 30°S and 30°N latitude
        >>> cross_section = uxda.subset.latitude_interval(lats=(-30.0, 30.0))
        """
        faces = self.ux_obj.uxgrid.get_faces_between_latitudes(lats)

        return self.ux_obj.isel(n_face=faces, inverse_indices=inverse_indices)

    def longitude_interval(
        self,
        lons: tuple[float, float],
        inverse_indices: list[str] | set[str] | bool = False,
    ):
        """Extracts a subset of data by selecting all faces that
        are within a specified longitude interval.

        Parameters
        ----------
        lons : tuple[float, float]
            The longitude interval (min_lon, max_lon) at which to extract the subset,
            in degrees. Values must be between -180.0 and 180.0
        inverse_indices : list[str] | set[str] | bool, optional
            Controls storage of original grid indices. Options:
            - True: Stores original face indices
            - list/set of strings: Stores specified index types (valid values: "face", "edge", "node")
            - False: No index storage (default)

        Returns
        -------
        uxarray.UxDataArray or uxarray.UxDataset
            A subset of the original data, containing only the faces that intersect
            with the specified longitude interval.

        Raises
        ------
        ValueError
            If no faces are found within the specified longitude interval.

        Examples
        --------
        >>> # Extract data between 0° and 45° longitude
        >>> cross_section = uxda.subset.longitude_interval(lons=(0.0, 45.0))
        """
        faces = self.ux_obj.uxgrid.get_faces_between_longitudes(lons)

        return self.ux_obj.isel(n_face=faces, inverse_indices=inverse_indices)

    def constant_latitude_interval(
        self,
        lats: tuple[float, float],
        inverse_indices: list[str] | set[str] | bool = False,
    ) -> UxDataArray | UxDataset:
        """Deprecated form of ``latitude_interval``. Use ``latitude_interval`` instead."""
        warnings.warn(
            f"{type(self.ux_obj).__name__}.subset.constant_latitude_interval was deprecated "
            "in December 2026 and may be removed in a future release. Use latitude_interval instead.",
            FutureWarning,
        )
        return self.latitude_interval(lats, inverse_indices=inverse_indices)

    def constant_longitude_interval(
        self,
        lons: tuple[float, float],
        inverse_indices: list[str] | set[str] | bool = False,
    ) -> UxDataArray | UxDataset:
        """Deprecated form of ``longitude_interval``. Use ``longitude_interval`` instead."""
        warnings.warn(
            f"{type(self.ux_obj).__name__}.subset.constant_longitude_interval was deprecated "
            "in December 2026 and may be removed in a future release. Use longitude_interval instead.",
            FutureWarning,
        )
        return self.longitude_interval(lons, inverse_indices=inverse_indices)
