import numpy as np
import numpy.testing as nt
import pandas as pd
import pytest

import uxarray as ux
from uxarray.constants import ERROR_TOLERANCE, INT_FILL_VALUE
from uxarray.grid.coordinates import _lonlat_rad_to_xyz
from uxarray.grid.integrate import (
    _get_zonal_face_interval,
    _lon_rad_from_xyz,
    _process_overlapped_intervals,
)


def test_get_zonal_face_interval():
    """Test the _get_zonal_face_interval function for correct interval computation."""
    vertices_lonlat = [[1.6 * np.pi, 0.25 * np.pi],
                       [1.6 * np.pi, -0.25 * np.pi],
                       [0.4 * np.pi, -0.25 * np.pi],
                       [0.4 * np.pi, 0.25 * np.pi]]
    vertices = [_lonlat_rad_to_xyz(*v) for v in vertices_lonlat]

    face_edge_nodes = np.array([[vertices[0], vertices[1]],
                                [vertices[1], vertices[2]],
                                [vertices[2], vertices[3]],
                                [vertices[3], vertices[0]]])

    constZ = np.sin(0.20)
    interval_df = _get_zonal_face_interval(face_edge_nodes, constZ,
                                           np.array([[-0.25 * np.pi, 0.25 * np.pi], [1.6 * np.pi,
                                                                                     0.4 * np.pi]]))
    expected_interval_df = pd.DataFrame({
        'start': [1.6 * np.pi, 0.0],
        'end': [2.0 * np.pi, 0.4 * np.pi]
    })
    expected_interval_df_sorted = expected_interval_df.sort_values(by='start').reset_index(drop=True)

    actual_values_sorted = interval_df
    expected_values_sorted = expected_interval_df_sorted[['start', 'end']].to_numpy()

    nt.assert_array_almost_equal(actual_values_sorted, expected_values_sorted, decimal=13)


def test_get_zonal_face_interval_empty_interval():
    """Test the _get_zonal_face_interval function for cases where the interval is empty."""
    face_edges_cart = np.array([
        [[-5.4411371445381629e-01, -4.3910468172333759e-02, -8.3786164521844386e-01],
         [-5.4463903501502697e-01, -6.6699045092185599e-17, -8.3867056794542405e-01]],

        [[-5.4463903501502697e-01, -6.6699045092185599e-17, -8.3867056794542405e-01],
         [-4.9999999999999994e-01, -6.1232339957367648e-17, -8.6602540378443871e-01]],

        [[-4.9999999999999994e-01, -6.1232339957367648e-17, -8.6602540378443871e-01],
         [-4.9948581138450826e-01, -4.5339793804534498e-02, -8.6513480297773349e-01]],

        [[-4.9948581138450826e-01, -4.5339793804534498e-02, -8.6513480297773349e-01],
         [-5.4411371445381629e-01, -4.3910468172333759e-02, -8.3786164521844386e-01]]
    ])

    latitude_cart = -0.8660254037844386
    face_latlon_bounds = np.array([
        [-1.04719755, -0.99335412],
        [3.14159265, 3.2321175]
    ])

    res = _get_zonal_face_interval(face_edges_cart, latitude_cart, face_latlon_bounds)
    nt.assert_array_equal(res, [[0.0, 0.0]])


def test_get_zonal_face_interval_encompass_pole():
    """Test the _get_zonal_face_interval function for cases where the face encompasses the pole inside."""
    face_edges_cart = np.array([
        [[0.03982285692494229, 0.00351700770436231, 0.9992005658140627],
         [0.00896106681877875, 0.03896060263227105, 0.9992005658144913]],

        [[0.00896106681877875, 0.03896060263227105, 0.9992005658144913],
         [-0.03428461218295055, 0.02056197086916728, 0.9992005658132106]],

        [[-0.03428461218295055, 0.02056197086916728, 0.9992005658132106],
         [-0.03015012448894485, -0.02625260499902213, 0.9992005658145248]],

        [[-0.03015012448894485, -0.02625260499902213, 0.9992005658145248],
         [0.01565081128889155, -0.03678697293262131, 0.9992005658167203]],

        [[0.01565081128889155, -0.03678697293262131, 0.9992005658167203],
         [0.03982285692494229, 0.00351700770436231, 0.9992005658140627]]
    ])

    latitude_cart = 0.9993908270190958

    face_latlon_bounds = np.array([
        [np.arcsin(0.9992005658145248), 0.5 * np.pi],
        [0, 2 * np.pi]
    ])
    expected_starts = [0.000000, 1.101091, 2.357728, 3.614365, 4.871002, 6.127640]
    expected_ends = [0.331721, 1.588358, 2.844995, 4.101632, 5.358270, 6.283185]

    res = _get_zonal_face_interval(face_edges_cart, latitude_cart, face_latlon_bounds)

    nt.assert_allclose(res, np.column_stack([expected_starts, expected_ends]), rtol=1e-5, atol=1e-8)


def test_get_zonal_face_interval_FILL_VALUE():
    """Test the _get_zonal_face_interval function for cases where there are dummy nodes."""
    dummy_node = [INT_FILL_VALUE, INT_FILL_VALUE, INT_FILL_VALUE]
    vertices_lonlat = [[1.6 * np.pi, 0.25 * np.pi],
                       [1.6 * np.pi, -0.25 * np.pi],
                       [0.4 * np.pi, -0.25 * np.pi],
                       [0.4 * np.pi, 0.25 * np.pi]]
    vertices = [_lonlat_rad_to_xyz(*v) for v in vertices_lonlat]

    face_edge_nodes = np.array([[vertices[0], vertices[1]],
                                [vertices[1], vertices[2]],
                                [vertices[2], vertices[3]],
                                [vertices[3], vertices[0]],
                                [dummy_node, dummy_node]])

    constZ = np.sin(0.20)
    interval_df = _get_zonal_face_interval(face_edge_nodes, constZ,
                                           np.array([[-0.25 * np.pi, 0.25 * np.pi], [1.6 * np.pi,
                                                                                     0.4 * np.pi]]))
    expected_interval_df = pd.DataFrame({
        'start': [1.6 * np.pi, 0.0],
        'end': [2.0 * np.pi, 0.4 * np.pi]
    })
    expected_interval_df_sorted = expected_interval_df.sort_values(by='start').reset_index(drop=True)

    actual_values_sorted = interval_df
    expected_values_sorted = expected_interval_df_sorted[['start', 'end']].to_numpy()

    nt.assert_array_almost_equal(actual_values_sorted, expected_values_sorted, decimal=13)


def test_get_zonal_face_interval_GCA_constLat():
    vertices_lonlat = [[-0.4 * np.pi, 0.25 * np.pi],
                       [-0.4 * np.pi, -0.25 * np.pi],
                       [0.4 * np.pi, -0.25 * np.pi],
                       [0.4 * np.pi, 0.25 * np.pi]]

    vertices = [_lonlat_rad_to_xyz(*v) for v in vertices_lonlat]

    face_edge_nodes = np.array([[vertices[0], vertices[1]],
                                [vertices[1], vertices[2]],
                                [vertices[2], vertices[3]],
                                [vertices[3], vertices[0]]])

    constZ = np.sin(0.20 * np.pi)
    interval_df = _get_zonal_face_interval(face_edge_nodes, constZ,
                                           np.array([[-0.25 * np.pi, 0.25 * np.pi], [1.6 * np.pi,
                                                                                     0.4 * np.pi]]),
                                           is_GCA_list=np.array([True, False, True, False]))
    expected_interval_df = pd.DataFrame({
        'start': [1.6 * np.pi, 0.0],
        'end': [2.0 * np.pi, 0.4 * np.pi]
    })
    expected_interval_df_sorted = expected_interval_df.sort_values(by='start').reset_index(drop=True)

    actual_values_sorted = interval_df
    expected_values_sorted = expected_interval_df_sorted[['start', 'end']].to_numpy()

    nt.assert_array_almost_equal(actual_values_sorted, expected_values_sorted, decimal=13)


def test_get_zonal_face_interval_equator():
    """Test that the face interval is correctly computed when the latitude
            is at the equator."""
    vertices_lonlat = [[-0.4 * np.pi, 0.25 * np.pi], [-0.4 * np.pi, 0.0],
                       [0.4 * np.pi, 0.0], [0.4 * np.pi, 0.25 * np.pi]]
    vertices = [_lonlat_rad_to_xyz(*v) for v in vertices_lonlat]

    face_edge_nodes = np.array([[vertices[0], vertices[1]],
                                [vertices[1], vertices[2]],
                                [vertices[2], vertices[3]],
                                [vertices[3], vertices[0]]])

    constZ = 0.0
    interval_df = _get_zonal_face_interval(face_edge_nodes, constZ,
                                           np.array([[0.0, 0.25 * np.pi], [1.6 * np.pi,
                                                                           0.4 * np.pi]]))
    expected_interval_df = pd.DataFrame({
        'start': [1.6 * np.pi, 0.0],
        'end': [2.0 * np.pi, 0.4 * np.pi]
    })
    expected_interval_df_sorted = expected_interval_df.sort_values(by='start').reset_index(drop=True)

    actual_values_sorted = interval_df
    expected_values_sorted = expected_interval_df_sorted[['start', 'end']].to_numpy()

    nt.assert_array_almost_equal(actual_values_sorted, expected_values_sorted, decimal=13)


def test_process_overlapped_intervals_overlap_and_gap():
    intervals_data = [
        {
            'start': 0.0,
            'end': 100.0,
            'face_index': 0
        },
        {
            'start': 50.0,
            'end': 150.0,
            'face_index': 1
        },
        {
            'start': 140.0,
            'end': 150.0,
            'face_index': 2
        },
        {
            'start': 150.0,
            'end': 250.0,
            'face_index': 3
        },
        {
            'start': 260.0,
            'end': 350.0,
            'face_index': 4
        },
    ]

    starts = np.array([x['start'] for x in intervals_data], dtype=np.float64)
    ends = np.array([x['end'] for x in intervals_data], dtype=np.float64)
    face_indices = np.array([x['face_index'] for x in intervals_data], dtype=np.int64)

    # Expected results
    expected_overlap_contributions = {
        0: 75.0,
        1: 70.0,
        2: 5.0,
        3: 100.0,
        4: 90.0
    }

    # Process intervals
    # Two spare face slots, which must get no contribution
    overlap_contributions, total_length = _process_overlapped_intervals(
        starts, ends, face_indices, len(expected_overlap_contributions) + 2
    )

    # Assertions
    assert abs(total_length - 340.0) < 1e-10  # Using small epsilon for float comparison

    # Check each contribution matches expected value
    for face_idx, expected_value in expected_overlap_contributions.items():
        assert abs(overlap_contributions[face_idx] - expected_value) < 1e-10, \
            f"Mismatch for face_index {face_idx}: expected {expected_value}, got {overlap_contributions[face_idx]}"

    # Check that exactly the expected faces contribute
    assert set(np.flatnonzero(overlap_contributions)) == set(expected_overlap_contributions), \
        "Mismatch in face indices"

    # Check total contributions sum matches total length
    assert abs(overlap_contributions.sum() - total_length) < 1e-10, \
        "Sum of contributions doesn't match total length"


def test_process_overlapped_intervals_antimeridian():
    intervals_data = [
        {
            'start': 350.0,
            'end': 360.0,
            'face_index': 0
        },
        {
            'start': 0.0,
            'end': 100.0,
            'face_index': 0
        },
        {
            'start': 100.0,
            'end': 150.0,
            'face_index': 1
        },
        {
            'start': 100.0,
            'end': 300.0,
            'face_index': 2
        },
        {
            'start': 310.0,
            'end': 360.0,
            'face_index': 3
        },
    ]

    starts = np.array([x['start'] for x in intervals_data], dtype=np.float64)
    ends = np.array([x['end'] for x in intervals_data], dtype=np.float64)
    face_indices = np.array([x['face_index'] for x in intervals_data], dtype=np.int64)

    # Expected results for antimeridian case
    expected_overlap_contributions = {
        0: 105.0,
        1: 25.0,
        2: 175.0,
        3: 45.0
    }

    # Process intervals
    # Two spare face slots, which must get no contribution
    overlap_contributions, total_length = _process_overlapped_intervals(
        starts, ends, face_indices, len(expected_overlap_contributions) + 2
    )

    # Assert total length
    assert abs(total_length - 350.0) < 1e-10, \
        f"Expected total length 350.0, got {total_length}"

    # Check each contribution matches expected value
    for face_idx, expected_value in expected_overlap_contributions.items():
        assert abs(overlap_contributions[face_idx] - expected_value) < 1e-10, \
            f"Mismatch for face_index {face_idx}: expected {expected_value}, got {overlap_contributions[face_idx]}"

    # Verify that exactly the expected faces contribute
    assert set(np.flatnonzero(overlap_contributions)) == set(expected_overlap_contributions), \
        "Mismatch in face indices"


@pytest.mark.parametrize("face_indices", [[0, 2], [-1, 0]])
def test_process_overlapped_intervals_face_index_out_of_range(face_indices):
    starts = np.array([0.0, 1.0])
    ends = np.array([1.0, 2.0])
    with pytest.raises(ValueError, match="face_indices must lie in"):
        _process_overlapped_intervals(starts, ends, np.array(face_indices), 2)


def test_process_overlapped_intervals_length_mismatch():
    with pytest.raises(ValueError, match="same length"):
        _process_overlapped_intervals(
            np.array([0.0, 1.0]), np.array([1.0]), np.array([0, 1]), 2
        )


def test_lon_rad_from_xyz_negative_zero():
    # atan2 keeps the sign of -0.0; the longitude should be +0.0 like `_xyz_to_lonlat_rad`
    lon = _lon_rad_from_xyz(1.0, -0.0, 0.0)
    assert lon == 0.0 and not np.signbit(lon)


def test_get_zonal_face_interval_pole():
    # The face is touching the pole
    face_edges_cart = np.array([
        [[-5.22644277e-02, -5.22644277e-02, -9.97264689e-01],
         [-5.23359562e-02, -6.40930613e-18, -9.98629535e-01]],
        [[-5.23359562e-02, -6.40930613e-18, -9.98629535e-01],
         [6.12323400e-17, 0.00000000e+00, -1.00000000e+00]],
        [[6.12323400e-17, 0.00000000e+00, -1.00000000e+00],
         [3.20465306e-18, -5.23359562e-02, -9.98629535e-01]],
        [[3.20465306e-18, -5.23359562e-02, -9.98629535e-01],
         [-5.22644277e-02, -5.22644277e-02, -9.97264689e-01]]
    ])

    # Corrected face_bounds
    face_bounds = np.array([
        [-1.57079633, -1.4968158],
        [3.14159265, 0.]
    ])
    constLat_cart = -0.9986295347545738

    intervals = _get_zonal_face_interval(face_edges_cart, constLat_cart, face_bounds)
    total_nans = np.isnan(intervals).sum()

    assert total_nans == 0, f"Found {total_nans} NaN values in the intervals"
