import numpy as np
import pytest

import uxarray as ux
from uxarray.conventions.attrs import _VALUE_DESCRIBING_ATTRS
import xarray as xr
import numpy.testing as nt


# TODO: pytest fixtures


class TestGradientQuadHex:

    def test_gradient_output_format(self, gridpath, datasetpath):
        """Tests the output format of gradient functionality"""
        uxds = ux.open_dataset(gridpath("ugrid", "quad-hexagon", "grid.nc"), datasetpath("ugrid", "quad-hexagon", "data.nc"))
        uxarr = uxds['t2m']

        grad = uxarr.gradient()
        VARS = ["zonal_gradient", "meridional_gradient"]

        assert isinstance(grad, ux.UxDataset)
        assert VARS[0] in grad
        assert VARS[1] in grad
        assert grad.attrs["derivative"] == "gradient"
        assert uxds["t2m"].sizes == grad.sizes
        assert grad["zonal_gradient"].attrs["long_name"] == "Zonal gradient of t2m"
        assert grad["meridional_gradient"].attrs["long_name"] == "Meridional gradient of t2m"
        assert grad["zonal_gradient"].attrs["description"].startswith("Zonal component")
        assert grad["meridional_gradient"].attrs["description"].startswith("Meridional component")

        # units attr checks:
        assert uxarr.attrs["units"] == "K"
        assert grad[VARS[0]].attrs["units"] == "K/m"
        assert grad[VARS[1]].attrs["units"] == "K/m"
        grad_no_scaling = uxarr.gradient(scale_by_radius=False)
        assert grad_no_scaling[VARS[0]].attrs["units"] == "K/rad"
        assert grad_no_scaling[VARS[1]].attrs["units"] == "K/rad"
        uxarr_no_units = uxarr.copy()
        uxarr_no_units.attrs.pop("units")
        grad_no_units_yes_scaling = uxarr_no_units.gradient()
        assert grad_no_units_yes_scaling[VARS[0]].attrs["units"] == "1/m"
        assert grad_no_units_yes_scaling[VARS[1]].attrs["units"] == "1/m"
        grad_no_units_no_scaling = uxarr_no_units.gradient(scale_by_radius=False)
        assert grad_no_units_no_scaling[VARS[0]].attrs["units"] == "1/rad"
        assert grad_no_units_no_scaling[VARS[1]].attrs["units"] == "1/rad"
        uxarr_ratio_units = uxarr.assign_attrs({"units": "K/s"})
        grad_ratio_units = uxarr_ratio_units.gradient()
        assert grad_ratio_units[VARS[0]].attrs["units"] == "(K/s)/m"
        assert grad_ratio_units[VARS[1]].attrs["units"] == "(K/s)/m"
        # blank units input should become 1/m or 1/rad, not "/m" or "/rad"
        for blank in ["", " ", "  \t ", "\n"]:
            uxarr_blank_units = uxarr.assign_attrs({"units": blank})
            grad_blank_units = uxarr_blank_units.gradient()
            assert grad_blank_units[VARS[0]].attrs["units"] == "1/m"
            assert grad_blank_units[VARS[1]].attrs["units"] == "1/m"
            grad_blank_units_no_scaling = uxarr_blank_units.gradient(scale_by_radius=False)
            assert grad_blank_units_no_scaling[VARS[0]].attrs["units"] == "1/rad"
            assert grad_blank_units_no_scaling[VARS[1]].attrs["units"] == "1/rad"
        # units of None, False, or 0 should become None/m, False/m, or 0/m, not 1/m.
        # (similarly for rad, but just spot-checking m for brevity.)
        for zero in [None, False, 0]:
            uxarr_zero_units = uxarr.assign_attrs({"units": zero})
            grad_zero_units = uxarr_zero_units.gradient()
            assert grad_zero_units[VARS[0]].attrs["units"] == f"{zero}/m"
            assert grad_zero_units[VARS[1]].attrs["units"] == f"{zero}/m"

        # other attrs checks - spot check for handling None names:
        # use "unnamed_array" in long_name. (data_vars array names always come from
        # keys (e.g. "zonal_gradient") regardless of the input array's name.)
        uxarr_noname = uxarr.rename(None)
        grad_noname = uxarr_noname.gradient()
        assert grad_noname["zonal_gradient"].name == "zonal_gradient"
        assert grad_noname["meridional_gradient"].name == "meridional_gradient"
        assert grad_noname["zonal_gradient"].attrs["long_name"] == "Zonal gradient of unnamed_array"
        assert grad_noname["meridional_gradient"].attrs["long_name"] == "Meridional gradient of unnamed_array"

        # other attrs checks - spot check that value-describing attrs get removed:
        uxarr_with_more_attrs = uxarr.copy()
        uxarr_with_more_attrs.attrs["missing_value"] = -1e7
        uxarr_with_more_attrs.attrs["non-value-describing-attr"] = "wow what a cool attr"
        grad_with_more_attrs = uxarr_with_more_attrs.gradient()
        assert "missing_value" not in grad_with_more_attrs[VARS[0]].attrs
        assert "missing_value" not in grad_with_more_attrs[VARS[1]].attrs
        assert "non-value-describing-attr" in grad_with_more_attrs[VARS[0]].attrs
        assert "non-value-describing-attr" in grad_with_more_attrs[VARS[1]].attrs

        # more comprehensive check that value-describing attrs get removed:
        for attr in _VALUE_DESCRIBING_ATTRS:
            uxarr_with_more_attrs.attrs[attr] = "test"
        grad_with_more_attrs = uxarr_with_more_attrs.gradient()
        for attr in _VALUE_DESCRIBING_ATTRS:
            if attr in ("long_name", "units", "description"):
                continue  # gradient defines these; see above!
            assert attr not in grad_with_more_attrs[VARS[0]].attrs
            assert attr not in grad_with_more_attrs[VARS[1]].attrs


    def test_gradient_all_boundary_faces(self, gridpath, datasetpath):
        """Quad hexagon grid has 4 faces, all touching the boundary.

        Green-Gauss needs a closed contour to divide by the area it
        encloses. Every face here sits on the mesh boundary, so no closed
        contour exists and NaN is the honest answer rather than a value
        normalized by an area that was never integrated over.
        """
        uxds = ux.open_dataset(gridpath("ugrid", "quad-hexagon", "grid.nc"), datasetpath("ugrid", "quad-hexagon", "data.nc"))

        grad = uxds['t2m'].gradient()

        assert np.isnan(grad['meridional_gradient']).all()
        assert np.isnan(grad['zonal_gradient']).all()

    def test_gradient_partial_boundary_still_finite(self, gridpath):
        """Interior faces of a SCRIP-derived grid keep finite gradients.

        Regression guard for #1452: the boundary handling must not go back
        to NaN-ing an entire grid.
        """
        uxgrid = ux.open_grid(gridpath("scrip", "ne30pg2", "grid.nc"))
        lat = np.deg2rad(uxgrid.face_lat.values)
        phi = ux.UxDataArray(np.sin(lat), dims=["n_face"], uxgrid=uxgrid, name="phi")

        grad = phi.gradient(scale_by_radius=False)

        assert np.isfinite(grad["meridional_gradient"].values).mean() > 0.95


class TestGradientMPASOcean:

    def test_gradient(self, gridpath, datasetpath):
        uxds = ux.open_dataset(gridpath("mpas", "QU", "480", "grid.nc"), datasetpath("mpas", "QU", "480", "data.nc"))

        grad = uxds['bottomDepth'].gradient()

        # There should be some boundary faces
        assert np.isnan(grad['meridional_gradient']).any()
        assert np.isnan(grad['zonal_gradient']).any()

        # Not every face is on the boundary, ensure there are valid values
        assert not np.isnan(grad['meridional_gradient']).all()
        assert not np.isnan(grad['zonal_gradient']).all()


class TestGradientDyamondSubset:

    center_fidx = 153
    left_fidx   = 100
    right_fidx  = 164
    top_fidx    = 154
    bottom_fidx = 66

    def test_lat_field(self, gridpath, datasetpath):
        """Gradient of a latitude field. All vectors should be pointing east."""
        uxds =  ux.open_dataset(
            gridpath("mpas", "dyamond-30km", "gradient_grid_subset.nc"),
            datasetpath("mpas", "dyamond-30km", "gradient_data_subset.nc")
        )
        grad = uxds['face_lat'].gradient()
        zg, mg = grad.zonal_gradient, grad.meridional_gradient
        assert mg.max() > zg.max()

        assert mg.min() > zg.max()


    def test_lon_field(self, gridpath, datasetpath):
        """Gradient of a longitude field. All vectors should be pointing north."""
        uxds =  ux.open_dataset(
            gridpath("mpas", "dyamond-30km", "gradient_grid_subset.nc"),
            datasetpath("mpas", "dyamond-30km", "gradient_data_subset.nc")
        )
        grad = uxds['face_lon'].gradient()
        zg, mg = grad.zonal_gradient, grad.meridional_gradient
        assert zg.max() > mg.max()

        assert zg.min() > mg.max()

    def test_gaussian_field(self, gridpath, datasetpath):
        """Gradient of a gaussian field. All vectors should be pointing toward the center"""
        uxds =  ux.open_dataset(
            gridpath("mpas", "dyamond-30km", "gradient_grid_subset.nc"),
            datasetpath("mpas", "dyamond-30km", "gradient_data_subset.nc")
        )
        grad = uxds['gaussian'].gradient(scale_by_radius=False)
        zg, mg = grad.zonal_gradient, grad.meridional_gradient
        mag = np.hypot(zg, mg)
        angle = np.arctan2(mg, zg)

        # Ensure a valid range for min/max
        assert zg.min() < 0
        assert zg.max() > 0
        assert mg.min() < 0
        assert mg.max() > 0

        # The Magnitude at the center is less than the corners
        assert mag[self.center_fidx] < mag[self.left_fidx]
        assert mag[self.center_fidx] < mag[self.right_fidx]
        assert mag[self.center_fidx] < mag[self.top_fidx]
        assert mag[self.center_fidx] < mag[self.bottom_fidx]

        # Pointing Towards Center
        assert angle[self.left_fidx] < 0
        assert angle[self.right_fidx] > 0
        assert angle[self.top_fidx] < 0
        assert angle[self.bottom_fidx] > 0



    def test_inverse_gaussian_field(self, gridpath, datasetpath):
        """Gradient of an inverse gaussian field. All vectors should be pointing outward from the center."""
        uxds =  ux.open_dataset(
            gridpath("mpas", "dyamond-30km", "gradient_grid_subset.nc"),
            datasetpath("mpas", "dyamond-30km", "gradient_data_subset.nc")
        )
        grad = uxds['inverse_gaussian'].gradient(scale_by_radius=False)
        zg, mg = grad.zonal_gradient, grad.meridional_gradient
        mag = np.hypot(zg, mg)
        angle = np.arctan2(mg, zg)

        # Ensure a valid range for min/max
        assert zg.min() < 0
        assert zg.max() > 0
        assert mg.min() < 0
        assert mg.max() > 0

        # The Magnitude at the center is less than the corners
        assert mag[self.center_fidx] < mag[self.left_fidx]
        assert mag[self.center_fidx] < mag[self.right_fidx]
        assert mag[self.center_fidx] < mag[self.top_fidx]
        assert mag[self.center_fidx] < mag[self.bottom_fidx]

        # Pointing Away from Center
        assert angle[self.left_fidx] > 0
        assert angle[self.right_fidx] < 0
        assert angle[self.top_fidx] > 0
        assert angle[self.bottom_fidx] < 0

    def test_gradient_scales_by_radius(self, gridpath, datasetpath):
        uxds = ux.open_dataset(
            gridpath("mpas", "dyamond-30km", "gradient_grid_subset.nc"),
            datasetpath("mpas", "dyamond-30km", "gradient_data_subset.nc"),
        )
        radius = uxds.uxgrid.sphere_radius

        grad_scaled = uxds["gaussian"].gradient()
        grad_unit = uxds["gaussian"].gradient(scale_by_radius=False)

        nt.assert_allclose(
            grad_scaled["zonal_gradient"],
            grad_unit["zonal_gradient"] / radius,
            equal_nan=True,
        )
        nt.assert_allclose(
            grad_scaled["meridional_gradient"],
            grad_unit["meridional_gradient"] / radius,
            equal_nan=True,
        )

        assert grad_scaled["zonal_gradient"].attrs["units"].endswith("/m")
        assert grad_unit["zonal_gradient"].attrs["units"].endswith("/rad")

    def test_gradient_invariant_to_coordinate_scale(self, gridpath):
        """The gradient must not depend on the units of face_x/face_y/face_z.

        This grid is the one test mesh whose Cartesian face coordinates are
        stored in meters (norm 6.37e6) rather than as unit vectors, so it is
        what distinguishes a dual-cell area that normalizes its inputs from one
        that does not. Skipping the normalization inflates the area by the
        radius squared (~4e13) and collapses the gradient to ~0 instead of
        raising anything.

        d/dlat of sin(lat) is cos(lat), so the meridional component divided by
        cos(lat) should be 1.
        """
        uxgrid = ux.open_grid(gridpath("mpas", "dyamond-30km", "gradient_grid_subset.nc"))
        lat = np.deg2rad(uxgrid.face_lat.values)
        phi = ux.UxDataArray(np.sin(lat), dims=["n_face"], uxgrid=uxgrid, name="phi")

        grad = phi.gradient(scale_by_radius=False)
        mg = grad["meridional_gradient"].values

        finite = np.isfinite(mg)
        assert finite.any()

        ratio = mg[finite] / np.cos(lat[finite])
        assert np.abs(np.median(ratio) - 1.0) < 0.01


class TestGradientDualCellArea:
    """The dual cell is frequently non-convex, so its area has to be measured
    with a signed fan sum."""

    @pytest.mark.parametrize("zoom,tol", [(4, 0.02), (5, 0.01), (6, 0.006)])
    def test_gradient_worst_case_error_converges(self, zoom, tol):
        """Bound the worst face, not just the median.

        A HealPix dual cell alternates near edge-neighbor centroids with far
        corner-neighbor centroids, so a fan from vertex 0 sweeps some triangles
        backwards. Summing their spherical excess unsigned double-counts those
        and leaves a ~19% error on the worst face that does not shrink with
        resolution; only the median looks healthy. Guard the tail so that a
        regression to an unsigned sum fails here.
        """
        uxgrid = ux.Grid.from_healpix(zoom)
        lat = np.deg2rad(uxgrid.face_lat.values)
        phi = ux.UxDataArray(np.sin(lat), dims=["n_face"], uxgrid=uxgrid, name="phi")

        mg = phi.gradient(scale_by_radius=False)["meridional_gradient"].values

        # d/dlat of sin(lat) is cos(lat); stay off the poles where the
        # projection is ill-conditioned.
        ok = np.isfinite(mg) & (np.abs(lat) < np.deg2rad(60))
        assert ok.any()

        error = np.abs(mg[ok] / np.cos(lat[ok]) - 1.0)
        assert error.max() < tol


class TestDivergenceQuadHex:

    def test_divergence_output_format(self, gridpath, datasetpath):
        """Tests the output format of divergence functionality"""
        uxds = ux.open_dataset(gridpath("ugrid", "quad-hexagon", "grid.nc"), datasetpath("ugrid", "quad-hexagon", "data.nc"))

        # Create two components for vector field (using same data for simplicity in test)
        # (Flipped sign of second array's data as requested by reviewers in PR 1823. But,
        # to be clear, the array's values should not affect this test's results in any way.)
        u_component = uxds['t2m']
        v_component = -uxds['t2m'].rename("vname")
        # (used .rename() to check below the result name/attrs when input names differ)

        div_da = u_component.divergence(v_component)

        assert isinstance(div_da, ux.UxDataArray)
        assert div_da.name == "divergence"
        assert div_da.attrs["derivative"] == "divergence"
        assert div_da.attrs["long_name"] == "Divergence of (t2m, vname)"
        assert div_da.attrs["description"].startswith("Divergence of vector field")
        assert u_component.sizes == div_da.sizes

        # units attr checks:
        assert u_component.attrs["units"] == "K"
        assert div_da.attrs["units"] == "K/m"
        div_da_no_scaling = u_component.divergence(v_component, scale_by_radius=False)
        assert div_da_no_scaling.attrs["units"] == "K/rad"
        u_no_units = u_component.copy()
        u_no_units.attrs.pop("units")
        div_da_no_units_yes_scaling = u_no_units.divergence(v_component)
        assert div_da_no_units_yes_scaling.attrs["units"] == "1/m"
        div_da_no_units_no_scaling = u_no_units.divergence(v_component, scale_by_radius=False)
        assert div_da_no_units_no_scaling.attrs["units"] == "1/rad"
        u_ratio_units = u_component.assign_attrs({"units": "K/s"})
        div_da_ratio_units = u_ratio_units.divergence(v_component)
        assert div_da_ratio_units.attrs["units"] == "(K/s)/m"
        # blank units input should become 1/m or 1/rad, not "/m" or "/rad"
        for blank in ["", " ", "  \t ", "\n"]:
            u_blank_units = u_component.assign_attrs({"units": blank})
            div_da_blank_units = u_blank_units.divergence(v_component)
            assert div_da_blank_units.attrs["units"] == "1/m"
            div_da_blank_units_no_scaling = u_blank_units.divergence(v_component, scale_by_radius=False)
            assert div_da_blank_units_no_scaling.attrs["units"] == "1/rad"
        # units of None, False, or 0 should become None/m, False/m, or 0/m, not 1/m.
        # (similarly for rad, but just spot-checking m for brevity.)
        for zero in [None, False, 0]:
            u_zero_units = u_component.assign_attrs({"units": zero})
            div_da_zero_units = u_zero_units.divergence(v_component)
            assert div_da_zero_units.attrs["units"] == f"{zero}/m"

        # other attrs checks - spot check for handling None names:
        # use "unnamed_array" in long_name; keep name as "divergence"
        u_noname = u_component.rename(None)
        v_noname = v_component.rename(None)
        div_da_noname = u_noname.divergence(v_noname)
        assert div_da_noname.name == "divergence"
        assert div_da_noname.attrs["long_name"] == "Divergence of (unnamed_array, unnamed_array)"

        # other attrs checks - spot check that value-describing attrs get removed
        # (gradient output format test has more comprehensive checks):
        u_with_more_attrs = u_component.copy()
        u_with_more_attrs.attrs["valid_max"] = 0.0
        u_with_more_attrs.attrs["some_other_attr"] = 100.0
        v_with_more_attrs = v_component.copy()
        v_with_more_attrs.attrs["add_offset"] = 7.0
        div_with_more_attrs = u_with_more_attrs.divergence(v_with_more_attrs)
        assert "valid_max" not in div_with_more_attrs.attrs
        assert "add_offset" not in div_with_more_attrs.attrs
        assert "some_other_attr" in div_with_more_attrs.attrs


    def test_divergence_input_validation(self, gridpath, datasetpath):
        """Tests input validation for divergence method"""
        uxds = ux.open_dataset(gridpath("ugrid", "quad-hexagon", "grid.nc"), datasetpath("ugrid", "quad-hexagon", "data.nc"))

        u_component = uxds['t2m']

        # Test with non-UxDataArray
        with pytest.raises(TypeError, match=r"u.divergence\(v\) expected UxDataArray v; got type\(v\)="):
            u_component.divergence(np.array([1, 2, 3]))

        # Test with different grids (create a simple test case)
        # This would require creating another grid, so we'll skip for now

        # Test with different dimensions
        # This would require creating data with different dims, so we'll skip for now


class TestDivergenceMPASOcean:

    def test_divergence_basic(self, gridpath, datasetpath):
        """Basic test of divergence computation"""
        uxds = ux.open_dataset(gridpath("mpas", "QU", "480", "grid.nc"), datasetpath("mpas", "QU", "480", "data.nc"))

        # Use the same field for both components (not physically meaningful but tests the method)
        u_component = uxds['bottomDepth']
        v_component = uxds['bottomDepth']

        div_field = u_component.divergence(v_component)

        # Check that we get finite values where expected
        assert not np.isnan(div_field.values).all()
        assert np.isfinite(div_field.values).any()


class TestScalarDotGradientQuadHex:

    def test_scalardotgradient_output_format(self):
        """test the output format of scalardotgradient functionality"""
        uxds = ux.tutorial.open_dataset("quad-hexagon")

        # Create two components for vector field, and one scalar field
        # (using similar data for all cases for simplicity in test).
        u = uxds['t2m']
        v = -uxds['t2m'].rename("vname")
        q = 7 * uxds['t2m'].rename("qname")

        result = u.scalardotgradient(v, q)
        assert isinstance(result, ux.UxDataArray)
        assert result.name == "scalardotgradient"
        assert result.attrs["derivative"] == "scalardotgradient"
        assert result.attrs["long_name"] == "Scalar dot gradient: (t2m, vname) dot grad(qname)"
        assert result.attrs["description"].startswith("Dot product of vector field (u, v) with")
        assert u.sizes == result.sizes

        # result should not have units attr currently;
        # replace this with assertions about expected units, if implemented.
        assert "units" not in result.attrs

        # other attrs checks - spot check for handling None names:
        # use "unnamed_array" in long_name; keep name as "scalardotgradient"
        u_noname = u.rename(None)
        v_noname = v.rename(None)
        q_noname = q.rename(None)
        result_noname = u_noname.scalardotgradient(v_noname, q_noname)
        assert result_noname.name == "scalardotgradient"
        assert result_noname.attrs["long_name"] == "Scalar dot gradient: (unnamed_array, unnamed_array) dot grad(unnamed_array)"

        # other attrs checks - spot check that value-describing attrs get removed
        # (gradient output format test has more comprehensive checks):
        u_with_more_attrs = u.copy()
        u_with_more_attrs.attrs["valid_range"] = (0.0, 10.0)
        u_with_more_attrs.attrs["some_other_attr"] = 100.0
        v_with_more_attrs = v.copy()
        v_with_more_attrs.attrs["cell_methods"] = "unknown"
        v_with_more_attrs.attrs["another_attr"] = 200.0
        q_with_more_attrs = q.copy()
        q_with_more_attrs.attrs["flag_values"] = [0, 1]
        q_with_more_attrs.attrs["yet_another_attr"] = 300.0
        result_with_more_attrs = u_with_more_attrs.scalardotgradient(v_with_more_attrs, q_with_more_attrs)
        assert "valid_range" not in result_with_more_attrs.attrs
        assert "some_other_attr" in result_with_more_attrs.attrs
        assert "cell_methods" not in result_with_more_attrs.attrs
        assert "another_attr" in result_with_more_attrs.attrs
        assert "flag_values" not in result_with_more_attrs.attrs
        assert "yet_another_attr" in result_with_more_attrs.attrs


class TestScalarDotGradientMPASOcean:

    def test_scalardotgradient_uses_known_gradient_components(
        self, gridpath, datasetpath, monkeypatch
    ):
        """Test scalar dot gradient against independently supplied gradients."""
        uxds = ux.open_dataset(
            gridpath("mpas", "QU", "480", "grid.nc"),
            datasetpath("mpas", "QU", "480", "data.nc"),
        )

        n_face = uxds.uxgrid.n_face
        dims = ["n_face"]
        scalar = ux.UxDataArray(
            np.zeros(n_face), dims=dims, uxgrid=uxds.uxgrid, name="scalar"
        )
        u_component = ux.UxDataArray(
            np.full(n_face, 2.0), dims=dims, uxgrid=uxds.uxgrid, name="u"
        )
        v_component = ux.UxDataArray(
            np.full(n_face, -0.5), dims=dims, uxgrid=uxds.uxgrid, name="v"
        )

        def mock_compute_gradient(data, scale_by_radius=True, **kw_apply_ufunc):
            zonal_gradient = ux.UxDataArray(
                np.full(n_face, 3.0), dims=dims, uxgrid=data.uxgrid
            )
            meridional_gradient = ux.UxDataArray(
                np.full(n_face, -4.0), dims=dims, uxgrid=data.uxgrid
            )
            return zonal_gradient, meridional_gradient

        monkeypatch.setattr(ux.core.dataarray, "_compute_gradient", mock_compute_gradient)

        result = u_component.scalardotgradient(v_component, scalar)

        expected = np.full(n_face, 8.0)
        nt.assert_allclose(result.values, expected, rtol=0.0, atol=0.0)

        assert isinstance(result, ux.UxDataArray)
        assert result.name == "scalardotgradient"
        assert result.attrs["long_name"] == "Scalar dot gradient: (u, v) dot grad(scalar)"
        assert result.sizes == u_component.sizes

    def test_scalardotgradient_rejects_misaligned_indexes(self, gridpath, datasetpath):
        """Test scalar dot gradient fails instead of silently realigning faces."""
        uxds = ux.open_dataset(
            gridpath("mpas", "QU", "480", "grid.nc"),
            datasetpath("mpas", "QU", "480", "data.nc"),
        )

        scalar = uxds["bottomDepth"]
        u_component = ux.UxDataArray(
            np.ones(scalar.size),
            dims=["n_face"],
            coords={"n_face": np.arange(scalar.size)},
            uxgrid=uxds.uxgrid,
        )
        v_component = ux.UxDataArray(
            np.ones(scalar.size),
            dims=["n_face"],
            coords={"n_face": np.arange(scalar.size) + 1},
            uxgrid=uxds.uxgrid,
        )

        with pytest.raises(ValueError):
            u_component.scalardotgradient(v_component, scalar)


class TestDivergenceDyamondSubset:

    def test_divergence_constant_field(self, gridpath, datasetpath):
        """Divergence of a constant vector field reduces to the metric term.

        On a plane this would be zero, but on the sphere the divergence
        carries -v*tan(lat)/a, so a constant v = 1 leaves exactly
        -tan(lat)/a behind.
        """
        uxds = ux.open_dataset(
            gridpath("mpas", "dyamond-30km", "gradient_grid_subset.nc"),
            datasetpath("mpas", "dyamond-30km", "gradient_data_subset.nc")
        )

        # Create constant fields
        constant_u = uxds['face_lat'] * 0 + 1.0  # Constant field = 1
        constant_v = uxds['face_lat'] * 0 + 1.0  # Constant field = 1

        div_field = constant_u.divergence(constant_v)

        # Boundary faces may have NaN values (which is expected)
        finite = np.isfinite(div_field.values)
        assert finite.any(), "No finite divergence values found"

        radius = uxds.uxgrid._ds.attrs["sphere_radius"]
        expected = -np.tan(np.deg2rad(uxds.uxgrid.face_lat.values)) / radius

        nt.assert_allclose(
            div_field.values[finite], expected[finite], rtol=1e-10, atol=1e-15
        )

    def test_divergence_linear_field(self, gridpath, datasetpath):
        """Test divergence of linear vector field"""
        uxds = ux.open_dataset(
            gridpath("mpas", "dyamond-30km", "gradient_grid_subset.nc"),
            datasetpath("mpas", "dyamond-30km", "gradient_data_subset.nc")
        )

        # Create linear fields: u = x, v = y (in spherical coordinates: u = lon, v = lat)
        u_component = uxds['face_lon']  # Linear in longitude
        v_component = uxds['face_lat']  # Linear in latitude

        div_field = u_component.divergence(v_component)

        # Check that we have some finite values (interior faces)
        finite_mask = np.isfinite(div_field.values)
        finite_values = div_field.values[finite_mask]

        assert len(finite_values) > 0, "No finite divergence values found"

        # For linear fields, divergence should be finite where computable
        # Boundary faces may have NaN values (which is expected)
        assert not np.isnan(finite_values).any(), "Found NaN in finite values"

    def test_divergence_radial_field(self, gridpath, datasetpath):
        """Test divergence of radial vector field (should be positive)"""
        uxds = ux.open_dataset(
            gridpath("mpas", "dyamond-30km", "gradient_grid_subset.nc"),
            datasetpath("mpas", "dyamond-30km", "gradient_data_subset.nc")
        )

        # Create a radial field pointing outward from center
        # Use the inverse gaussian as a proxy for radial distance
        radial_distance = uxds['inverse_gaussian']

        # Create components proportional to position (simplified radial field)
        u_component = radial_distance * uxds['face_lon']
        v_component = radial_distance * uxds['face_lat']

        div_field = u_component.divergence(v_component)

        # Check that we have some finite values (interior faces)
        finite_mask = np.isfinite(div_field.values)
        finite_values = div_field.values[finite_mask]

        assert len(finite_values) > 0, "No finite divergence values found"

        # Boundary faces may have NaN values (which is expected)
        assert not np.isnan(finite_values).any(), "Found NaN in finite values"

        # Most finite values should be positive for an expanding field
        positive_values = finite_values > 0
        assert positive_values.sum() > len(finite_values) * 0.3  # At least 30% positive

    def test_divergence_curl_identity(self, gridpath, datasetpath):
        """Test that divergence of curl is zero (vector calculus identity)"""
        uxds = ux.open_dataset(
            gridpath("mpas", "dyamond-30km", "gradient_grid_subset.nc"),
            datasetpath("mpas", "dyamond-30km", "gradient_data_subset.nc")
        )

        # Create a scalar potential field
        potential = uxds['gaussian']

        # Compute gradient to get a conservative vector field
        grad = potential.gradient()
        u_component = grad['zonal_gradient']
        v_component = grad['meridional_gradient']

        # Compute divergence of this gradient (should be the Laplacian)
        div_grad = u_component.divergence(v_component)

        # Check that we have some finite values (interior faces)
        finite_mask = np.isfinite(div_grad.values)
        finite_values = div_grad.values[finite_mask]

        assert len(finite_values) > 0, "No finite divergence values found"

        # This tests the Laplacian computation via div(grad)
        # Boundary faces may have NaN values (which is expected)
        assert not np.isnan(finite_values).any(), "Found NaN in finite values"

        # The Laplacian of a Gaussian should have both positive and negative values
        assert (finite_values > 0).any(), "No positive Laplacian values found"
        assert (finite_values < 0).any(), "No negative Laplacian values found"

        # Create a scalar potential field
        potential = uxds['gaussian']

        # Compute gradient to get a conservative vector field
        grad = potential.gradient()
        u_component = grad['zonal_gradient']
        v_component = grad['meridional_gradient']

        # Compute divergence of this gradient (should be the Laplacian)
        div_grad = u_component.divergence(v_component)

        # Check that we have some finite values (interior faces)
        finite_mask = np.isfinite(div_grad.values)
        finite_values = div_grad.values[finite_mask]

        assert len(finite_values) > 0, "No finite divergence values found"

        # This tests the Laplacian computation via div(grad)
        # Boundary faces may have NaN values (which is expected)
        assert not np.isnan(finite_values).any(), "Found NaN in finite values"

        # The Laplacian of a Gaussian should have both positive and negative values
        assert (finite_values > 0).any(), "No positive Laplacian values found"
        assert (finite_values < 0).any(), "No negative Laplacian values found"


class TestCurlQuadHex:

    def test_curl_output_format(self, gridpath, datasetpath):
        """Tests the output format of curl functionality"""
        uxds = ux.open_dataset(gridpath("ugrid", "quad-hexagon", "grid.nc"), datasetpath("ugrid", "quad-hexagon", "data.nc"))

        # Create two components for vector field (using same data for simplicity in test)
        # (Flipped sign of second array's data as requested by reviewers in PR 1823. But,
        # to be clear, the array's values should not affect this test's results in any way.)
        u_component = uxds['t2m']
        v_component = -uxds['t2m'].rename("vname")
        # (used .rename() to check below the result name/attrs when input names differ)

        curl_da = u_component.curl(v_component)

        assert isinstance(curl_da, ux.UxDataArray)
        assert curl_da.name == "curl"
        assert curl_da.attrs["derivative"] == "curl"
        assert curl_da.attrs["long_name"] == "Curl of (t2m, vname)"
        assert curl_da.attrs["description"].startswith("Curl of vector field")
        assert u_component.sizes == curl_da.sizes

        # units attr checks
        assert u_component.attrs["units"] == "K"
        assert curl_da.attrs["units"] == "K/m"
        curl_da_no_scaling = u_component.curl(v_component, scale_by_radius=False)
        assert curl_da_no_scaling.attrs["units"] == "K/rad"
        u_no_units = u_component.copy()
        u_no_units.attrs.pop("units")
        curl_da_no_units_yes_scaling = u_no_units.curl(v_component)
        assert curl_da_no_units_yes_scaling.attrs["units"] == "1/m"
        curl_da_no_units_no_scaling = u_no_units.curl(v_component, scale_by_radius=False)
        assert curl_da_no_units_no_scaling.attrs["units"] == "1/rad"
        u_ratio_units = u_component.assign_attrs({"units": "K/s"})
        curl_da_ratio_units = u_ratio_units.curl(v_component)
        assert curl_da_ratio_units.attrs["units"] == "(K/s)/m"
        # blank units input should become 1/m or 1/rad, not "/m" or "/rad"
        for blank in ["", " ", "  \t ", "\n"]:
            u_blank_units = u_component.assign_attrs({"units": blank})
            curl_da_blank_units = u_blank_units.curl(v_component)
            assert curl_da_blank_units.attrs["units"] == "1/m"
            curl_da_blank_units_no_scaling = u_blank_units.curl(v_component, scale_by_radius=False)
            assert curl_da_blank_units_no_scaling.attrs["units"] == "1/rad"
        # units of None, False, or 0 should become None/m, False/m, or 0/m, not 1/m.
        # (similarly for rad, but just spot-checking m for brevity.)
        for zero in [None, False, 0]:
            u_zero_units = u_component.assign_attrs({"units": zero})
            curl_da_zero_units = u_zero_units.curl(v_component)
            assert curl_da_zero_units.attrs["units"] == f"{zero}/m"

        # other attrs checks - spot check for handling None names:
        # use "unnamed_array" in long_name; keep name as "curl"
        u_noname = u_component.rename(None)
        v_noname = v_component.rename(None)
        curl_da_noname = u_noname.curl(v_noname)
        assert curl_da_noname.name == "curl"
        assert curl_da_noname.attrs["long_name"] == "Curl of (unnamed_array, unnamed_array)"

        # other attrs checks - spot check that value-describing attrs get removed
        # (gradient output format test has more comprehensive checks):
        u_with_more_attrs = u_component.copy()
        u_with_more_attrs.attrs["valid_min"] = 0.0
        u_with_more_attrs.attrs["random attr"] = 100.0
        v_with_more_attrs = v_component.copy()
        v_with_more_attrs.attrs["standard_name"] = "standard name for v component"
        curl_with_more_attrs = u_with_more_attrs.curl(u_with_more_attrs)
        assert "valid_min" not in curl_with_more_attrs.attrs
        assert "standard_name" not in curl_with_more_attrs.attrs
        assert "random attr" in curl_with_more_attrs.attrs


    def test_curl_input_validation(self, gridpath, datasetpath):
        """Tests input validation for curl method"""
        uxds = ux.open_dataset(gridpath("ugrid", "quad-hexagon", "grid.nc"), datasetpath("ugrid", "quad-hexagon", "data.nc"))

        u_component = uxds['t2m']

        # Test with non-UxDataArray
        with pytest.raises(TypeError, match=r"u.curl\(v\) expected UxDataArray v; got type\(v\)="):
            u_component.curl(np.array([1, 2, 3]))

        # Test with different grids (create a simple test case)
        # This would require creating another grid, so we'll skip for now

        # Test with different dimensions
        # This would require creating data with different dims, so we'll skip for now


class TestCurlMPASOcean:

    def test_curl_basic(self, gridpath, datasetpath):
        """Basic test of curl computation"""
        uxds = ux.open_dataset(gridpath("mpas", "QU", "480", "grid.nc"), datasetpath("mpas", "QU", "480", "data.nc"))

        # Use the same field for both components (not physically meaningful but tests the method)
        u_component = uxds['bottomDepth']
        v_component = uxds['bottomDepth']

        curl_field = u_component.curl(v_component)

        # Check that we get finite values where expected
        assert not np.isnan(curl_field.values).all()
        assert np.isfinite(curl_field.values).any()


class TestCurlDyamondSubset:

    def test_curl_constant_field(self, gridpath, datasetpath):
        """Curl of a constant vector field reduces to the metric term.

        On a plane this would be zero, but on the sphere the curl carries
        u*tan(lat)/a, so a constant u = 1 leaves exactly tan(lat)/a behind.
        """
        uxds = ux.open_dataset(
            gridpath("mpas", "dyamond-30km", "gradient_grid_subset.nc"),
            datasetpath("mpas", "dyamond-30km", "gradient_data_subset.nc")
        )

        # Create constant fields
        constant_u = uxds['face_lat'] * 0 + 1.0  # Constant field = 1
        constant_v = uxds['face_lat'] * 0 + 1.0  # Constant field = 1

        curl_field = constant_u.curl(constant_v)

        # Boundary faces may have NaN values (which is expected)
        finite = np.isfinite(curl_field.values)
        assert finite.any(), "No finite curl values found"

        radius = uxds.uxgrid._ds.attrs["sphere_radius"]
        expected = np.tan(np.deg2rad(uxds.uxgrid.face_lat.values)) / radius

        nt.assert_allclose(
            curl_field.values[finite], expected[finite], rtol=1e-10, atol=1e-15
        )

    def test_curl_linear_field(self, gridpath, datasetpath):
        """Test curl of linear vector field"""
        uxds = ux.open_dataset(
            gridpath("mpas", "dyamond-30km", "gradient_grid_subset.nc"),
            datasetpath("mpas", "dyamond-30km", "gradient_data_subset.nc")
        )

        # Create linear fields: u = x, v = y (in spherical coordinates: u = lon, v = lat)
        u_component = uxds['face_lon']  # Linear in longitude
        v_component = uxds['face_lat']  # Linear in latitude

        curl_field = u_component.curl(v_component)

        # Check that we have some finite values (interior faces)
        finite_mask = np.isfinite(curl_field.values)
        finite_values = curl_field.values[finite_mask]

        assert len(finite_values) > 0, "No finite curl values found"

        # For linear fields, curl should be finite where computable
        # Boundary faces may have NaN values (which is expected)
        assert not np.isnan(finite_values).any(), "Found NaN in finite values"

    def test_curl_rotational_field(self, gridpath, datasetpath):
        """Test curl of rotational vector field (should be non-zero)"""
        uxds = ux.open_dataset(
            gridpath("mpas", "dyamond-30km", "gradient_grid_subset.nc"),
            datasetpath("mpas", "dyamond-30km", "gradient_data_subset.nc")
        )

        # Create a rotational field: u = -y, v = x (simplified)
        # Using lat/lon as proxies for x/y coordinates
        u_component = -uxds['face_lat']  # u = -y
        v_component = uxds['face_lon']   # v = x

        curl_field = u_component.curl(v_component)

        # Check that we have some finite values (interior faces)
        finite_mask = np.isfinite(curl_field.values)
        finite_values = curl_field.values[finite_mask]

        assert len(finite_values) > 0, "No finite curl values found"

        # Boundary faces may have NaN values (which is expected)
        assert not np.isnan(finite_values).any(), "Found NaN in finite values"

        # For a rotational field, curl should be non-zero. With default radius
        # scaling the magnitude is ~1e-7, comfortably above this lower bound.
        assert np.abs(finite_values).max() > 1e-10, "Curl values too small for rotational field"

    def test_curl_conservative_field(self, gridpath, datasetpath):
        """Test curl of conservative vector field (gradient of scalar) should be zero"""
        uxds = ux.open_dataset(
            gridpath("mpas", "dyamond-30km", "gradient_grid_subset.nc"),
            datasetpath("mpas", "dyamond-30km", "gradient_data_subset.nc")
        )

        # Create a conservative vector field from gradient of a scalar potential
        potential = uxds['gaussian']
        grad = potential.gradient()
        u_component = grad['zonal_gradient']
        v_component = grad['meridional_gradient']

        curl_field = u_component.curl(v_component)

        # Check that we have some finite values (interior faces)
        finite_mask = np.isfinite(curl_field.values)
        finite_values = curl_field.values[finite_mask]

        assert len(finite_values) > 0, "No finite curl values found"

        # Curl of gradient should be close to zero (vector calculus identity).
        # With the default scale_by_radius=True the curl stencil applies a
        # 1/radius^2 factor, so for this phi ~ O(1) field the residual is ~1e-13.
        # Use a tight bound so a real regression is actually caught.
        max_curl = np.abs(finite_values).max()
        assert max_curl < 1e-9, f"Curl of gradient too large: {max_curl}"

    def test_curl_identity_properties(self, gridpath, datasetpath):
        """Test vector calculus identities involving curl"""
        uxds = ux.open_dataset(
            gridpath("mpas", "dyamond-30km", "gradient_grid_subset.nc"),
            datasetpath("mpas", "dyamond-30km", "gradient_data_subset.nc")
        )

        # Test 1: curl(grad(f)) = 0 for any scalar field f
        scalar_field = uxds['gaussian']
        grad = scalar_field.gradient()
        u_grad = grad['zonal_gradient']
        v_grad = grad['meridional_gradient']

        curl_grad = u_grad.curl(v_grad)
        finite_mask = np.isfinite(curl_grad.values)
        finite_values = curl_grad.values[finite_mask]

        assert len(finite_values) > 0, "No finite curl values found"
        # With default radius scaling the residual is ~1e-13 (1/radius^2 factor).
        max_curl_grad = np.abs(finite_values).max()
        assert max_curl_grad < 1e-9, (
            f"curl(grad(f)) should be zero, got max: {max_curl_grad}"
        )

        # Test 2: curl is antisymmetric: curl(u,v) = -curl(v,u)
        u_component = uxds['face_lon']
        v_component = uxds['face_lat']

        curl_uv = u_component.curl(v_component)
        curl_vu = v_component.curl(u_component)

        # Compare finite values
        finite_mask_uv = np.isfinite(curl_uv.values)
        finite_mask_vu = np.isfinite(curl_vu.values)
        common_mask = finite_mask_uv & finite_mask_vu

        if common_mask.any():
            curl_uv_finite = curl_uv.values[common_mask]
            curl_vu_finite = curl_vu.values[common_mask]

            # curl(u,v) should equal -curl(v,u)
            # Note: Due to discrete computation, perfect antisymmetry may not hold
            antisymmetry_error = np.abs(curl_uv_finite + curl_vu_finite).max()
            # With default radius scaling the curl magnitudes are ~1e-10, so the
            # antisymmetry residual is ~1e-5; keep a tolerance that reflects this
            # scale rather than the old unit-sphere (~hundreds) bound.
            assert antisymmetry_error < 1e-3, (
                f"Curl antisymmetry violated, max error: {antisymmetry_error}"
            )

    def test_curl_scales_by_radius(self, gridpath, datasetpath):
        uxds = ux.open_dataset(
            gridpath("mpas", "dyamond-30km", "gradient_grid_subset.nc"),
            datasetpath("mpas", "dyamond-30km", "gradient_data_subset.nc"),
        )
        radius = uxds.uxgrid.sphere_radius
        u_component = uxds["face_lon"]
        v_component = uxds["face_lat"]

        curl_scaled = u_component.curl(v_component)
        curl_unit = u_component.curl(v_component, scale_by_radius=False)

        nt.assert_allclose(curl_scaled, curl_unit / radius, equal_nan=True)

        assert curl_scaled.attrs["units"]
        assert curl_unit.attrs["units"].endswith("/rad")

    def test_divergence_scales_by_radius(self, gridpath, datasetpath):
        uxds = ux.open_dataset(
            gridpath("mpas", "dyamond-30km", "gradient_grid_subset.nc"),
            datasetpath("mpas", "dyamond-30km", "gradient_data_subset.nc"),
        )
        radius = uxds.uxgrid.sphere_radius
        u_component = uxds["face_lon"]
        v_component = uxds["face_lat"]

        div_scaled = u_component.divergence(v_component)
        div_unit = u_component.divergence(v_component, scale_by_radius=False)

        # Default output is the unit-sphere result divided by sphere_radius.
        nt.assert_allclose(div_scaled, div_unit / radius, equal_nan=True)

        # Units should reflect the scaling (per meter vs per radian).
        assert div_scaled.attrs["units"].endswith("/m")
        assert div_unit.attrs["units"].endswith("/rad")

    def test_curl_units_and_attributes(self, gridpath, datasetpath):
        """Test that curl preserves appropriate units and attributes"""
        uxds = ux.open_dataset(
            gridpath("mpas", "dyamond-30km", "gradient_grid_subset.nc"),
            datasetpath("mpas", "dyamond-30km", "gradient_data_subset.nc")
        )

        u_component = uxds['face_lon']
        v_component = uxds['face_lat']

        curl_field = u_component.curl(v_component)

        # Check attributes
        assert "long_name" in curl_field.attrs
        assert "description" in curl_field.attrs
        assert curl_field.attrs["description"] == (
            "Curl of vector field computed as ∂v/∂x - ∂u/∂y + u·tan(φ)/a, "
            "with u, x zonal; v, y meridional; φ=latitude; a=sphere radius."
        )

        # Check name
        assert curl_field.name == "curl"

        # Check that grid is preserved
        assert curl_field.uxgrid == u_component.uxgrid


class TestLaplacianQuadHex:

    def test_laplacian_output_format(self):
        """Tests the output format of laplacian functionality"""
        uxds = ux.tutorial.open_dataset("quad-hexagon")
        q = uxds['t2m']
        laplacian_da = q.laplacian()

        assert isinstance(laplacian_da, ux.UxDataArray)
        assert laplacian_da.name == "laplacian"
        assert laplacian_da.attrs["derivative"] == "laplacian"
        assert laplacian_da.attrs["long_name"] == "Laplacian of t2m"
        assert laplacian_da.attrs["description"].startswith("Laplacian of scalar field")
        assert q.sizes == laplacian_da.sizes

        # units attr checks
        assert q.attrs["units"] == "K"
        assert laplacian_da.attrs["units"] == "K/m^2"
        laplacian_da_no_scaling = q.laplacian(scale_by_radius=False)
        assert laplacian_da_no_scaling.attrs["units"] == "K/rad^2"
        q_no_units = q.copy()
        q_no_units.attrs.pop("units")
        laplacian_da_no_units_yes_scaling = q_no_units.laplacian()
        assert laplacian_da_no_units_yes_scaling.attrs["units"] == "1/m^2"
        laplacian_da_no_units_no_scaling = q_no_units.laplacian(scale_by_radius=False)
        assert laplacian_da_no_units_no_scaling.attrs["units"] == "1/rad^2"
        q_ratio_units = q.assign_attrs({"units": "K/s"})
        laplacian_da_ratio_units = q_ratio_units.laplacian()
        assert laplacian_da_ratio_units.attrs["units"] == "(K/s)/m^2"
        # blank units input should become 1/m^2 or 1/rad^2, not "/m^2" or "/rad^2"
        for blank in ["", " ", "  \t ", "\n"]:
            q_blank_units = q.assign_attrs({"units": blank})
            laplacian_da_blank_units = q_blank_units.laplacian()
            assert laplacian_da_blank_units.attrs["units"] == "1/m^2"
            laplacian_da_blank_units_no_scaling = q_blank_units.laplacian(scale_by_radius=False)
            assert laplacian_da_blank_units_no_scaling.attrs["units"] == "1/rad^2"
        # units of None, False, or 0 should become None/m^2, False/m^2, or 0/m^2, not 1/m^2.
        # (similarly for rad^2, but just spot-checking m^2 for brevity.)
        for zero in [None, False, 0]:
            q_zero_units = q.assign_attrs({"units": zero})
            laplacian_da_zero_units = q_zero_units.laplacian()
            assert laplacian_da_zero_units.attrs["units"] == f"{zero}/m^2"

        # other attrs checks - spot check for handling None names:
        # use "unnamed_array" in long_name; keep name as "laplacian"
        q_noname = q.rename(None)
        laplacian_da_noname = q_noname.laplacian()
        assert laplacian_da_noname.name == "laplacian"
        assert laplacian_da_noname.attrs["long_name"] == "Laplacian of unnamed_array"

        # other attrs checks - spot check that value-describing attrs get removed
        # (gradient output format test has more comprehensive checks):
        q_with_more_attrs = q.copy()
        q_with_more_attrs.attrs["actual_range"] = (0.0, 100.0)
        q_with_more_attrs.attrs["some other attr"] = "test"
        laplacian_with_more_attrs = q_with_more_attrs.laplacian()
        assert "actual_range" not in laplacian_with_more_attrs.attrs
        assert "some other attr" in laplacian_with_more_attrs.attrs


class TestLaplacianDyamondSubset:

    def test_laplacian_constant_field(self, gridpath, datasetpath):
        """Laplacian of a constant scalar field reduces to 0.
        The metric term from div in div(grad(q)) sees v = ∂q/∂y = 0, so
        the result is identically 0 (or NaN if missing boundaries) everywhere.
        """
        uxds = ux.open_dataset(
            gridpath("mpas", "dyamond-30km", "gradient_grid_subset.nc"),
            datasetpath("mpas", "dyamond-30km", "gradient_data_subset.nc")
        )
        # some constant fields:
        q0 = uxds['face_lat'] * 0
        q1 = q0 + 1.0
        q3 = q0 - 3.0

        lap0 = q0.laplacian()
        lap1 = q1.laplacian()
        lap3 = q3.laplacian()
        boundaries = lap0.isnull()
        assert np.all(boundaries == lap1.isnull())
        assert np.all(boundaries == lap3.isnull())

        assert np.all(lap0[~boundaries] == 0)
        assert np.all(lap1[~boundaries] == 0)
        assert np.all(lap3[~boundaries] == 0)

        # changing scale_by_radius (nontrivial because the radius is not 1.
        assert uxds.uxgrid.sphere_radius > 1.0
        lap0r = q0.laplacian(scale_by_radius=False)
        lap1r = q1.laplacian(scale_by_radius=False)
        lap3r = q3.laplacian(scale_by_radius=False)
        assert np.all(lap0r[~boundaries] == 0)
        assert np.all(lap1r[~boundaries] == 0)
        assert np.all(lap3r[~boundaries] == 0)


class TestLaplacianSphericalHarmonics:
    """Numerical correctness checks for the Laplacian, using spherical harmonics:
        laplacian(q) == -l(l+1)/r^2 * q
    where q is any linear combination of any spherical harmonics of degree l.

    Linear combinations of harmonics of degree 1 include: x, y, z
    Linear combinations of harmonics of degree 2 include: xy, xz, yz, x^2-y^2, 3z^2-r^2
    """
    def grid_and_xyz(self, zoom):
        """returns (healpix grid, x, y, z) for this zoom.
        x, y, z are from the grid, converted to UxDataArrays.
        """
        grid = ux.Grid.from_healpix(zoom=zoom)
        grid.sphere_radius = 1.0  # avoid any warnings later about undefined sphere_radius.
        zero = ux.UxDataArray(xr.DataArray(np.zeros(grid.n_face), dims="n_face"), uxgrid=grid)
        x = grid.face_x + zero
        y = grid.face_y + zero
        z = grid.face_z + zero
        return grid, x, y, z

    def error_stats(self, q, l=1, *, max_lat=70):
        """returns (mean, max) of |lap(q) - expected| / max(q),
        with expected = -l(l+1)/r^2 * q, and the difference is only computed where |lat| < max_lat.
        Restricting to mid-latitudes large tan(lat) near poles.

        mean gives a decent measurement of overall error, while max tells worst-case error.
        """
        max_q = q.max().item()
        ylm_factor = -l * (l+1) / q.uxgrid.sphere_radius**2
        diff = q.laplacian() - ylm_factor * q
        far_from_poles = np.abs(q.uxgrid.face_lat) < max_lat
        diff_far_from_poles = diff[far_from_poles]
        err_check = np.abs(diff_far_from_poles)
        return err_check.mean().item() / max_q, err_check.max().item() / max_q

    def test_laplacian_harmonics_l1_zoom4(self):
        """checks absolute errors some spherical harmonics on healpix grid at zoom=4.
        The error bounds here were derived empirically; they are not tiny because uxarray's
        Laplacian uses a low-order stencil (see test_laplacian_harmonics_l1_convergence).
        """
        MEAN_TOL = 0.02
        MAX_TOL = 0.15
        grid, x, y, z = self.grid_and_xyz(zoom=4)
        # various combinations of spherical harmonics
        fields = [x, y, z, 7*x, y+z, 3*y-10*z, -x-y-z, 2*x-3*y+4*z]
        for i, q in enumerate(fields):
            mean_err, max_err = self.error_stats(q, l=1)
            assert mean_err < MEAN_TOL, f"failure on field i={i}"
            assert max_err < MAX_TOL, f"failure on field i={i}"

    def test_laplacian_harmonics_l2_zoom4(self):
        """checks absolute errors some spherical harmonics on healpix grid at zoom=4.
        The error bounds here were derived empirically; they are not tiny because uxarray's
        Laplacian uses a low-order stencil (see test_laplacian_harmonics_l2_convergence).
        """
        MEAN_TOL = 0.07
        MAX_TOL = 0.50
        grid, x, y, z = self.grid_and_xyz(zoom=4)
        # various combinations of spherical harmonics of degree 2
        fields = [x*y, x*z, y*z, x**2-y**2, 3*z**2-1, 7*x*y, -3*x*z+5*y*z+7*(x**2-y**2)]
        for i, q in enumerate(fields):
            mean_err, max_err = self.error_stats(q, l=2)
            assert mean_err < MEAN_TOL, f"failure on field i={i}"
            assert max_err < MAX_TOL, f"failure on field i={i}"

    def test_laplacian_harmonics_l1_convergence(self):
        """checks that the Laplacian mean errors shrink as the grid is refined,
        for spherical harmonics of degree 1. (Max errors not tested because the low-order stencil
        happens to not always cause max errors to decrease as zoom increases. Checking by-eye
        reveals these max errors occurs near some of few special vertices where only 3 faces meet.)
        """
        zooms = [4, 5, 6, 7]
        # expect at least this much improvement in mean error when zoom increases by 1.
        MEAN_CONV_TOL = 3.0
        zoom_to_errors = {}  # {zoom: list of errors for each field}
        for zoom in zooms:
            errors = []
            grid, x, y, z = self.grid_and_xyz(zoom=zoom)
            fields = [x, y, z, 7*x, y+z]
            for q in fields:
                mean_err, max_err = self.error_stats(q, l=1)
                errors.append(mean_err)
            zoom_to_errors[zoom] = errors
        for j in range(len(fields)):
            for i in range(len(zooms)-1):
                zoom1, zoom2 = zooms[i], zooms[i+1]
                err1 = zoom_to_errors[zoom1][j]
                err2 = zoom_to_errors[zoom2][j]
                assert err1 / err2 >= MEAN_CONV_TOL, (
                    f"mean error did not shrink enough from zoom {zoom1} to {zoom2} "
                    f"for field {j}: {err1} -> {err2}"
                )

    def test_laplacian_harmonics_l2_convergence(self):
        """checks that the Laplacian mean errors shrink as the grid is refined,
        for spherical harmonics of degree 2. (Max errors not tested because the low-order stencil
        happens to not always cause max errors to decrease as zoom increases. Checking by-eye
        reveals these max errors occurs near some of few special vertices where only 3 faces meet.)
        """
        zooms = [4, 5, 6, 7]
        # expect at least this much improvement in mean error when zoom increases by 1.
        MEAN_CONV_TOL = 2.0
        zoom_to_errors = {}  # {zoom: list of errors for each field}
        for zoom in zooms:
            errors = []
            grid, x, y, z = self.grid_and_xyz(zoom=zoom)
            fields = [x*y, x*z, y*z, x**2-y**2, 3*z**2-1]
            for q in fields:
                mean_err, max_err = self.error_stats(q, l=2)
                errors.append(mean_err)
            zoom_to_errors[zoom] = errors
        for j in range(len(fields)):
            for i in range(len(zooms)-1):
                zoom1, zoom2 = zooms[i], zooms[i+1]
                err1 = zoom_to_errors[zoom1][j]
                err2 = zoom_to_errors[zoom2][j]
                assert err1 / err2 >= MEAN_CONV_TOL, (
                    f"mean error did not shrink enough from zoom {zoom1} to {zoom2} "
                    f"for field {j}: {err1} -> {err2}"
                )


class TestSphericalManufacturedSolutions:
    """Amplitude checks against closed-form answers on the unit sphere.

    The existing suite leans on null tests (constant fields, curl of a
    gradient) and on sign/ordering comparisons. Those stay satisfied when an
    operator is off by a constant factor, which is how the dual/primal area
    mismatch and the missing metric terms survived. Each test below has a
    non-zero exact answer, so a scale error fails immediately.
    """

    # Away from the poles, where tan(lat) blows up and the finite-volume
    # stencil degrades.
    MIDLAT = np.deg2rad(60)

    @staticmethod
    def _grids():
        yield "healpix_z5_quad", ux.Grid.from_healpix(zoom=5)

    def test_gradient_amplitude(self):
        """grad of sin(lat) has meridional component cos(lat), zonal zero."""
        for label, uxgrid in self._grids():
            lat = np.deg2rad(uxgrid.face_lat.values)
            interior = np.abs(lat) < self.MIDLAT

            phi = ux.UxDataArray(
                np.sin(lat), dims=["n_face"], uxgrid=uxgrid, name="phi"
            )
            grad = phi.gradient(scale_by_radius=False)

            with np.errstate(divide="ignore", invalid="ignore"):
                ratio = grad["meridional_gradient"].values / np.cos(lat)
            sel = interior & np.isfinite(ratio)
            assert np.abs(np.median(ratio[sel]) - 1.0) < 0.01, label

    def test_curl_solid_body_rotation(self):
        """u = cos(lat), v = 0 has relative vorticity 2*sin(lat)."""
        for label, uxgrid in self._grids():
            lat = np.deg2rad(uxgrid.face_lat.values)
            interior = np.abs(lat) < self.MIDLAT

            u = ux.UxDataArray(
                np.cos(lat), dims=["n_face"], uxgrid=uxgrid, name="u"
            )
            v = ux.UxDataArray(
                np.zeros_like(lat), dims=["n_face"], uxgrid=uxgrid, name="v"
            )

            with np.errstate(divide="ignore", invalid="ignore"):
                ratio = u.curl(v, scale_by_radius=False).values / (
                    2 * np.sin(lat)
                )
            sel = interior & np.isfinite(ratio)
            assert np.abs(np.median(ratio[sel]) - 1.0) < 0.01, label

    def test_divergence_amplitude(self):
        """u = 0, v = cos(lat) has divergence -2*sin(lat)."""
        for label, uxgrid in self._grids():
            lat = np.deg2rad(uxgrid.face_lat.values)
            interior = np.abs(lat) < self.MIDLAT

            u = ux.UxDataArray(
                np.zeros_like(lat), dims=["n_face"], uxgrid=uxgrid, name="u"
            )
            v = ux.UxDataArray(
                np.cos(lat), dims=["n_face"], uxgrid=uxgrid, name="v"
            )

            with np.errstate(divide="ignore", invalid="ignore"):
                ratio = u.divergence(v, scale_by_radius=False).values / (
                    -2 * np.sin(lat)
                )
            sel = interior & np.isfinite(ratio)
            assert np.abs(np.median(ratio[sel]) - 1.0) < 0.01, label

    def test_gradient_converges_under_refinement(self):
        """The error shrinks with resolution instead of sitting at a factor.

        This is the check that separates a normalization bug from truncation
        error: before the fix the ratio converged to 4.0 on quads.
        """
        errors = []
        for zoom in (4, 5, 6):
            uxgrid = ux.Grid.from_healpix(zoom=zoom)
            lat = np.deg2rad(uxgrid.face_lat.values)
            interior = np.abs(lat) < self.MIDLAT

            phi = ux.UxDataArray(
                np.sin(lat), dims=["n_face"], uxgrid=uxgrid, name="phi"
            )
            grad = phi.gradient(scale_by_radius=False)

            with np.errstate(divide="ignore", invalid="ignore"):
                ratio = grad["meridional_gradient"].values / np.cos(lat)
            sel = interior & np.isfinite(ratio)
            errors.append(abs(np.median(ratio[sel]) - 1.0))

        assert errors[1] < errors[0]
        assert errors[2] < errors[1]

    def test_hexagonal_matches_quadrilateral(self, gridpath):
        """The answer must not depend on cell topology.

        The dual/primal ratio was ~4 on quads and ~3 on hexagons, so an
        inflated gradient showed up as a topology-dependent answer.
        """
        results = {}
        for label, uxgrid in (
            ("quad", ux.Grid.from_healpix(zoom=5)),
            ("hex", ux.open_grid(gridpath("mpas", "QU", "480", "grid.nc"))),
        ):
            lat = np.deg2rad(uxgrid.face_lat.values)
            interior = np.abs(lat) < self.MIDLAT

            phi = ux.UxDataArray(
                np.sin(lat), dims=["n_face"], uxgrid=uxgrid, name="phi"
            )
            grad = phi.gradient(scale_by_radius=False)

            with np.errstate(divide="ignore", invalid="ignore"):
                ratio = grad["meridional_gradient"].values / np.cos(lat)
            sel = interior & np.isfinite(ratio)
            results[label] = np.median(ratio[sel])

        assert abs(results["quad"] - results["hex"]) < 0.02


class TestMoreThan1D:
    """Ensure calculus operators loop across non-grid dimensions as expected,
    treating the grid dimension as the only core dimension.
    """
    def test_gradient_more_than_1d(self):
        ds0 = ux.tutorial.open_dataset('outCSne30-vortex')
        arr0 = ds0['psi']
        arr0.uxgrid._ds.attrs['sphere_radius'] = 1.0
        # ^ set 'sphere_radius' to avoid the warning which is irrelevant here:
        # "scale_by_radius=True but the grid has no 'sphere_radius' attribute"
        times = xr.DataArray([1,3,5,7], coords={'time': [10,30,50,70]})
        levels = xr.DataArray([2,4], coords={'level': [2,4]})
        arr = arr0 * times + levels
        assert arr.sizes == {'time': 4, 'level': 2, 'n_face': arr0.sizes['n_face']}
        result = arr.gradient()
        assert result.sizes == arr.sizes
        # ensure full result matches 1D results at each slice
        for it in range(arr.sizes['time']):
            for il in range(arr.sizes['level']):
                arr_it_il_gradient = arr.isel(time=it, level=il).gradient()
                assert result.isel(time=it, level=il).equals(arr_it_il_gradient)
        # (derivative of (arr0 * times + levels)) / (derivative of arr0) == times + 0 * levels:
        arr0_gradient = arr0.gradient()
        ratio = result / arr0_gradient
        assert np.allclose(ratio.min('n_face')['zonal_gradient'], times + 0 * levels, atol=0, rtol=1e-9)
        assert np.allclose(ratio.max('n_face')['zonal_gradient'], times + 0 * levels, atol=0, rtol=1e-9)
        assert np.allclose(ratio.min('n_face')['meridional_gradient'], times + 0 * levels, atol=0, rtol=1e-9)
        assert np.allclose(ratio.max('n_face')['meridional_gradient'], times + 0 * levels, atol=0, rtol=1e-9)
        # ensure chunked input stays chunked and produces correct results
        arrc = arr.chunk({'time': 2, 'level': -1})
        resultc = arrc.gradient()
        assert resultc['zonal_gradient'].chunks == arrc.chunks
        assert resultc['meridional_gradient'].chunks == arrc.chunks
        assert resultc.compute().equals(result)
        # ensure complex values are allowed :)
        arrj = arr * 1j
        resultj = arrj.gradient()
        assert np.allclose(resultj['zonal_gradient'].imag, result['zonal_gradient'], atol=0, rtol=1e-9)
        assert np.allclose(resultj['meridional_gradient'].imag, result['meridional_gradient'], atol=0, rtol=1e-9)

    def test_curl_more_than_1d(self):
        ds0 = ux.tutorial.open_dataset('outCSne30-vortex')
        arr0 = ds0['psi']
        arr0.uxgrid._ds.attrs['sphere_radius'] = 1.0
        # ^ set 'sphere_radius' to avoid the warning which is irrelevant here:
        # "scale_by_radius=True but the grid has no 'sphere_radius' attribute"
        times = xr.DataArray([1,3,5,7], coords={'time': [10,30,50,70]})
        levels = xr.DataArray([2,4], coords={'level': [2,4]})
        arr = arr0 * times + levels
        assert arr.sizes == {'time': 4, 'level': 2, 'n_face': arr0.sizes['n_face']}
        resultA = arr.curl(arr0)
        resultB = arr0.curl(arr)
        resultC = arr.curl(arr)
        assert resultA.sizes == arr.sizes
        assert resultB.sizes == arr.sizes
        assert resultC.sizes == arr.sizes
        # ensure full result matches 1D results at each slice
        for it in range(arr.sizes['time']):
            for il in range(arr.sizes['level']):
                arr_it_il = arr.isel(time=it, level=il)
                arr_it_il_curlA = arr_it_il.curl(arr0)
                arr_it_il_curlB = arr0.curl(arr_it_il)
                arr_it_il_curlC = arr_it_il.curl(arr_it_il)
                assert resultA.isel(time=it, level=il).equals(arr_it_il_curlA)
                assert resultB.isel(time=it, level=il).equals(arr_it_il_curlB)
                assert resultC.isel(time=it, level=il).equals(arr_it_il_curlC)
        # ensure scalar coords do not cause complaints:
        arr.curl(arr.isel(time=2, level=1))
        arr.isel(time=1, level=0).curl(arr)
        arr.curl(arr0.assign_coords(time=9))
        arr0.assign_coords(level="nonexistent_level").curl(arr)
        # ensure chunked input stays chunked and produces correct results
        # (just doing a sanity check in the arr.curl(arr0) case)
        arrc = arr.chunk({'time': 2, 'level': -1})
        resultc = arrc.curl(arr0)
        assert resultc.chunks == arrc.chunks
        assert resultc.compute().equals(resultA)
        # ensure complex values are allowed :)
        arrj = arr * 1j
        arr0j = arr0 * 1j
        resultj = arrj.curl(arr0j)
        assert np.allclose(resultj.imag, resultA, atol=0, rtol=1e-9)

    def test_divergence_more_than_1d(self):
        ds0 = ux.tutorial.open_dataset('outCSne30-vortex')
        arr0 = ds0['psi']
        arr0.uxgrid._ds.attrs['sphere_radius'] = 1.0
        # ^ set 'sphere_radius' to avoid the warning which is irrelevant here:
        # "scale_by_radius=True but the grid has no 'sphere_radius' attribute"
        times = xr.DataArray([1,3,5,7], coords={'time': [10,30,50,70]})
        levels = xr.DataArray([2,4], coords={'level': [2,4]})
        arr = arr0 * times + levels
        assert arr.sizes == {'time': 4, 'level': 2, 'n_face': arr0.sizes['n_face']}
        resultA = arr.divergence(arr0)
        resultB = arr0.divergence(arr)
        resultC = arr.divergence(arr)
        assert resultA.sizes == arr.sizes
        assert resultB.sizes == arr.sizes
        assert resultC.sizes == arr.sizes
        # ensure full result matches 1D results at each slice
        for it in range(arr.sizes['time']):
            for il in range(arr.sizes['level']):
                arr_it_il = arr.isel(time=it, level=il)
                arr_it_il_divA = arr_it_il.divergence(arr0)
                arr_it_il_divB = arr0.divergence(arr_it_il)
                arr_it_il_divC = arr_it_il.divergence(arr_it_il)
                assert resultA.isel(time=it, level=il).equals(arr_it_il_divA)
                assert resultB.isel(time=it, level=il).equals(arr_it_il_divB)
                assert resultC.isel(time=it, level=il).equals(arr_it_il_divC)
        # ensure scalar coords do not cause complaints:
        arr.divergence(arr.isel(time=2, level=1))
        arr.isel(time=1, level=0).divergence(arr)
        arr.divergence(arr0.assign_coords(time=9))
        arr0.assign_coords(level="nonexistent_level").divergence(arr)
        # ensure chunked input stays chunked and produces correct results
        # (just doing a sanity check in the arr.divergence(arr0) case)
        arrc = arr.chunk({'time': 2, 'level': -1})
        resultc = arrc.divergence(arr0)
        assert resultc.chunks == arrc.chunks
        assert resultc.compute().equals(resultA)
        # ensure complex values are allowed :)
        arrj = arr * 1j
        arr0j = arr0 * 1j
        resultj = arrj.divergence(arr0j)
        assert np.allclose(resultj.imag, resultA, atol=0, rtol=1e-9)

    def test_laplacian_more_than_1d(self):
        ds0 = ux.tutorial.open_dataset('outCSne30-vortex')
        arr0 = ds0['psi']
        arr0.uxgrid._ds.attrs['sphere_radius'] = 1.0
        # ^ set 'sphere_radius' to avoid the warning which is irrelevant here:
        # "scale_by_radius=True but the grid has no 'sphere_radius' attribute"
        times = xr.DataArray([1,3,5,7], coords={'time': [10,30,50,70]})
        levels = xr.DataArray([2,4], coords={'level': [2,4]})
        arr = arr0 * times + levels
        assert arr.sizes == {'time': 4, 'level': 2, 'n_face': arr0.sizes['n_face']}
        result = arr.laplacian()
        assert result.sizes == arr.sizes
        # ensure full result matches 1D results at each slice
        for it in range(arr.sizes['time']):
            for il in range(arr.sizes['level']):
                arr_it_il_laplacian = arr.isel(time=it, level=il).laplacian()
                assert result.isel(time=it, level=il).equals(arr_it_il_laplacian)
        # ensure chunked input stays chunked and produces correct results
        arrc = arr.chunk({'time': 2, 'level': -1})
        resultc = arrc.laplacian()
        assert resultc.chunks == arrc.chunks
        assert resultc.compute().equals(result)
        # ensure complex values are allowed :)
        arrj = arr * 1j
        resultj = arrj.laplacian()
        assert np.allclose(resultj.imag, result, atol=0, rtol=1e-9)

    def test_scalar_dot_gradient_more_than_1d(self):
        ds0 = ux.tutorial.open_dataset('outCSne30-vortex')
        arr0 = ds0['psi']
        arr0.uxgrid._ds.attrs['sphere_radius'] = 1.0
        # ^ set 'sphere_radius' to avoid the warning which is irrelevant here:
        # "scale_by_radius=True but the grid has no 'sphere_radius' attribute"
        times = xr.DataArray([1,3,5,7], coords={'time': [10,30,50,70]})
        levels = xr.DataArray([2,4], coords={'level': [2,4]})
        arr = arr0 * times + levels
        assert arr.sizes == {'time': 4, 'level': 2, 'n_face': arr0.sizes['n_face']}
        resultA = arr.scalardotgradient(arr0, arr0)
        resultB = arr0.scalardotgradient(arr, arr0)
        resultC = arr0.scalardotgradient(arr0, arr)
        resultD = arr0.scalardotgradient(arr, arr)
        resultE = arr.scalardotgradient(arr0, arr)
        resultF = arr.scalardotgradient(arr, arr0)
        resultG = arr.scalardotgradient(arr, arr)
        assert resultA.sizes == arr.sizes
        assert resultB.sizes == arr.sizes
        assert resultC.sizes == arr.sizes
        assert resultD.sizes == arr.sizes
        assert resultE.sizes == arr.sizes
        assert resultF.sizes == arr.sizes
        assert resultG.sizes == arr.sizes
        # ensure full result matches 1D results at each slice
        for it in range(arr.sizes['time']):
            for il in range(arr.sizes['level']):
                arr_it_il = arr.isel(time=it, level=il)
                arr_it_il_gradA = arr_it_il.scalardotgradient(arr0, arr0)
                arr_it_il_gradB = arr0.scalardotgradient(arr_it_il, arr0)
                arr_it_il_gradC = arr0.scalardotgradient(arr0, arr_it_il)
                arr_it_il_gradD = arr0.scalardotgradient(arr_it_il, arr_it_il)
                arr_it_il_gradE = arr_it_il.scalardotgradient(arr0, arr_it_il)
                arr_it_il_gradF = arr_it_il.scalardotgradient(arr_it_il, arr0)
                arr_it_il_gradG = arr_it_il.scalardotgradient(arr_it_il, arr_it_il)
                assert resultA.isel(time=it, level=il).equals(arr_it_il_gradA)
                assert resultB.isel(time=it, level=il).equals(arr_it_il_gradB)
                assert resultC.isel(time=it, level=il).equals(arr_it_il_gradC)
                assert resultD.isel(time=it, level=il).equals(arr_it_il_gradD)
                assert resultE.isel(time=it, level=il).equals(arr_it_il_gradE)
                assert resultF.isel(time=it, level=il).equals(arr_it_il_gradF)
                assert resultG.isel(time=it, level=il).equals(arr_it_il_gradG)
        # ensure chunked input stays chunked and produces correct results
        # (just doing a sanity check in the arr.scalardotgradient(arr0, arr0) case)
        arrc = arr.chunk({'time': 2, 'level': -1})
        resultc = arrc.scalardotgradient(arr0, arr0)
        assert resultc.chunks == arrc.chunks
        assert resultc.compute().equals(resultA)
        # ensure complex values are allowed :)
        # case 1: (u*1j).scalardotgradient(v*1j, q).imag == (u.scalardotgradient(v, q))
        # case 2: (u).scalardotgradient(v, q*1j).imag == (u.scalardotgradient(v, q))
        arrj = arr * 1j
        arr0j = arr0 * 1j
        resultj1 = arrj.scalardotgradient(arr0j, arr0)
        resultj2 = arr.scalardotgradient(arr0, arr0j)
        assert np.allclose(resultj1.imag, resultA, atol=0, rtol=1e-9)
        assert np.allclose(resultj2.imag, resultA, atol=0, rtol=1e-9)


class TestCalculusUnits:
    """Units labels and radius scaling (#1856)."""

    @pytest.fixture
    def uxds(self, gridpath, datasetpath):
        return ux.open_dataset(
            gridpath("mpas", "dyamond-30km", "gradient_grid_subset.nc"),
            datasetpath("mpas", "dyamond-30km", "gradient_data_subset.nc"),
        )

    def test_units_whitespace_is_stripped(self, uxds):
        q = uxds["gaussian"].assign_attrs(units="  K s-1 ")
        assert q.uxgrid.sphere_radius != 1.0
        assert q.gradient()["zonal_gradient"].attrs["units"] == "K s-1/m"
        assert q.gradient(scale_by_radius=False)["zonal_gradient"].attrs["units"] == "K s-1/rad"

        q = uxds["gaussian"].assign_attrs(units="  m/s \n")
        assert q.gradient()["meridional_gradient"].attrs["units"] == "(m/s)/m"

    def test_radius_one_gives_per_radian_units(self, uxds):
        uxds.uxgrid.sphere_radius = 1.0
        u = uxds["gaussian"].assign_attrs(units="K")
        v = uxds["inverse_gaussian"].assign_attrs(units="K")

        grad = u.gradient()["zonal_gradient"]
        grad_unscaled = u.gradient(scale_by_radius=False)["zonal_gradient"]
        assert grad.attrs["units"] == "K/rad"
        nt.assert_allclose(grad, grad_unscaled, equal_nan=True)

        assert u.curl(v).attrs["units"] == "K/rad"
        assert u.divergence(v).attrs["units"] == "K/rad"
        assert u.laplacian().attrs["units"] == "K/rad^2"

    def test_missing_radius_warns_and_gives_per_radian_units(self, uxds):
        uxds.uxgrid._ds.attrs.pop("sphere_radius", None)
        q = uxds["gaussian"].assign_attrs(units="K")
        with pytest.warns(UserWarning, match="left on the unit sphere"):
            grad = q.gradient()["zonal_gradient"]
        assert grad.attrs["units"] == "K/rad"
