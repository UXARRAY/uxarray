import os
import numpy as np
import pytest
import uxarray as ux
import xarray as xr
from uxarray.constants import INT_DTYPE, INT_FILL_VALUE


def test_read_exodus(gridpath):
    """Read an exodus file and writes a exodus file."""
    uxgrid = ux.open_grid(gridpath("exodus", "outCSne8", "outCSne8.g"))
    # Add assertions or checks as needed
    assert uxgrid is not None  # Example assertion

def test_init_verts():
    """Create a uxarray grid from vertices and saves a 1 face exodus file."""
    verts = [[[0, 0], [2, 0], [0, 2], [2, 2]]]
    uxgrid = ux.open_grid(verts)
    # Add assertions or checks as needed
    assert uxgrid is not None  # Example assertion

def test_encode_exodus(gridpath):
    """Read a UGRID dataset and encode that as an Exodus format."""
    uxgrid = ux.open_grid(gridpath("exodus", "outCSne8", "outCSne8.g"))
    exo_ds = uxgrid.to_xarray("Exodus")

    # A uniform quad mesh belongs in exactly one block, typed for a quad
    blocks = [v for v in exo_ds.data_vars if v.startswith("connect")]
    assert blocks == ["connect1"]
    assert exo_ds["connect1"].attrs["elem_type"] == "SHELL4"
    assert exo_ds["connect1"].shape == (uxgrid.n_face, 4)

@pytest.mark.parametrize(
    "fill_value", [None, INT_FILL_VALUE, -1], ids=["none", "INT_FILL_VALUE", "-1"]
)
def test_encode_exodus_mixed_blocks(fill_value):
    """Faces of different sizes go into separate, correctly typed blocks.

    Exodus element blocks are homogeneous, so a mixed mesh is split by face size.
    """
    # With no fill_value given, the padding must already be INT_FILL_VALUE
    pad = INT_FILL_VALUE if fill_value is None else fill_value
    uxgrid = ux.Grid.from_topology(
        node_lon=np.array([0.0, 10.0, 10.0, 0.0, 20.0]),
        node_lat=np.array([0.0, 0.0, 10.0, 10.0, -10.0]),
        face_node_connectivity=np.array([
            [0, 1, 2, 3],
            [0, 4, 1, pad],
            [1, 4, 2, pad],
        ]),
        fill_value=fill_value,
    )

    exo_ds = uxgrid.to_xarray("Exodus")

    blocks = sorted(v for v in exo_ds.data_vars if v.startswith("connect"))
    assert blocks == ["connect1", "connect2"]

    by_type = {exo_ds[b].attrs["elem_type"]: exo_ds[b] for b in blocks}
    assert set(by_type) == {"TRI", "SHELL4"}
    assert by_type["TRI"].shape == (2, 3)
    assert by_type["SHELL4"].shape == (1, 4)

    # Exodus connectivity is 1-based
    for name in blocks:
        values = exo_ds[name].values
        assert values.min() >= 1, f"{name} holds an index below 1"
        assert values.max() <= uxgrid.n_node, f"{name} indexes a node that does not exist"

    # Blocks are written grouped by type, so the original face order has to be
    # recorded or face-centered data silently misaligns on the way back in.
    assert "elem_num_map" in exo_ds
    assert sorted(exo_ds["elem_num_map"].values.tolist()) == [1, 2, 3]

def test_encode_exodus_mixed_round_trip_preserves_face_order(tmp_path):
    """A regrouped mixed mesh reloads in the order it was handed to the writer.

    Exodus blocks are homogeneous, so writing a mixed mesh permutes the faces.
    Nothing raises when that permutation is not undone -- the mesh is intact, just
    reordered -- and any face-centered data then describes the wrong faces.
    """
    face_node_connectivity = np.array([
        [0, 1, 2, 3],
        [0, 4, 1, INT_FILL_VALUE],
        [1, 4, 2, INT_FILL_VALUE],
    ])
    uxgrid = ux.Grid.from_topology(
        node_lon=np.array([0.0, 10.0, 10.0, 0.0, 20.0]),
        node_lat=np.array([0.0, 0.0, 10.0, 10.0, -10.0]),
        face_node_connectivity=face_node_connectivity,
        fill_value=INT_FILL_VALUE,
    )

    # The quad sorts last, so an unrecorded regrouping is visible in row 0
    path = tmp_path / "mixed_order.exo"
    uxgrid.to_xarray("Exodus").to_netcdf(path)

    np.testing.assert_array_equal(
        ux.open_grid(path).face_node_connectivity.values, face_node_connectivity
    )

def test_read_exodus_ignores_third_party_elem_num_map(gridpath, tmp_path):
    """Element IDs from another writer must not reorder the mesh.

    ``_encode_exodus`` records the original face order in ``elem_num_map`` to undo
    its own block grouping. Exodus defines that variable as a user-facing ID, which
    a third-party file is free to renumber, so the reader only honors it on files
    it wrote -- identified via ``qa_records``.
    """
    source = gridpath("exodus", "mixed", "mixed.exo")
    original = ux.open_grid(source)

    # Same mesh, same blocks, same connectivity -- only the element IDs change
    with xr.open_dataset(source) as ds:
        renumbered = ds.load()
    n_elem = renumbered["elem_num_map"].sizes["num_elem"]
    renumbered["elem_num_map"][:] = np.arange(n_elem, 0, -1)

    assert b"uxarray" not in np.asarray(
        renumbered["qa_records"].values, dtype="S"
    ).ravel(), "fixture is no longer a third-party file"

    path = tmp_path / "mixed_renumbered.exo"
    renumbered.to_netcdf(path)

    np.testing.assert_array_equal(
        ux.open_grid(path).face_node_connectivity.values,
        original.face_node_connectivity.values,
    )

def test_mixed_exodus(gridpath):
    """Read/write an exodus file with two types of faces (triangle and quadrilaterals) and writes a ugrid file."""
    uxgrid = ux.open_grid(gridpath("exodus", "mixed", "mixed.exo"))

    ugrid_obj = uxgrid.to_xarray("UGRID")
    exo_obj = uxgrid.to_xarray("Exodus")

    ugrid_obj.to_netcdf("test_ugrid.nc")
    exo_obj.to_netcdf("test_exo.exo")

    ugrid_load_saved = ux.open_grid("test_ugrid.nc")
    exodus_load_saved = ux.open_grid("test_exo.exo")

    # Face node connectivity comparison
    assert np.array_equal(ugrid_load_saved.face_node_connectivity.values, uxgrid.face_node_connectivity.values)

    assert np.array_equal(uxgrid.face_node_connectivity.values, exodus_load_saved.face_node_connectivity.values)

    # Node coordinates comparison
    assert np.array_equal(ugrid_load_saved.node_lon.values, uxgrid.node_lon.values)
    assert np.array_equal(uxgrid.node_lon.values, exodus_load_saved.node_lon.values)
    assert np.array_equal(ugrid_load_saved.node_lat.values, uxgrid.node_lat.values)

    # Cleanup
    ugrid_load_saved._ds.close()
    exodus_load_saved._ds.close()
    del ugrid_load_saved, exodus_load_saved
    os.remove("test_ugrid.nc")
    os.remove("test_exo.exo")
