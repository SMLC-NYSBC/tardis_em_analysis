#######################################################################
#  TARDIS - Transformer And Rapid Dimensionless Instance Segmentation #
#                                                                     #
#  New York Structural Biology Center                                 #
#  Simons Machine Learning Center                                     #
#                                                                     #
#  Robert Kiewisz, Tristan Bepler                                     #
#  MIT License 2021 - 2025                                            #
#######################################################################

import numpy as np
from tardis_em_analysis.filament_utils import (
    resample_filament,
    sort_segments,
    sort_segment,
    reorder_segments_id,
    smooth_spline,
    sort_by_length,
    cut_at_degree,
)


def test_resample_filament():
    """Test resampling of filaments to match a given spacing size."""
    points = np.array(
        [
            [1, 0, 0, 0],
            [1, 1, 0, 0],
            [1, 2, 0, 0],
        ]
    )
    spacing_size = 0.5

    result = resample_filament(points, spacing_size)

    # Verify the output length with expected spacing
    assert result.shape[0] > points.shape[0]
    # Verify that IDs are preserved
    assert np.all(result[:, 0] == 1)
    # Verify that spacing is correct
    distances = np.sqrt(np.sum(np.diff(result[:, 1:4], axis=0) ** 2, axis=1))
    assert np.allclose(distances, spacing_size, atol=0.1)


def test_sort_segments():
    """Test sorting of multiple groups of segments."""
    coords = np.array(
        [
            [2, 4, 4, 4],
            [2, 3, 3, 3],
            [1, 2, 2, 2],
            [1, 1, 1, 1],
        ]
    )
    result = sort_segments(coords)

    # Verify that sorting resipects grouping and order within groups
    assert result[0, 0] == 1
    assert result[1, 0] == 1
    assert np.all(result[:2, :] == np.array([[1, 2, 2, 2], [1, 1, 1, 1]]))
    assert np.all(result[2:, :] == np.array([[2, 4, 4, 4], [2, 3, 3, 3]]))


def test_sort_segment():
    # Points already in line order stay in order
    coord = np.array([[1, 2, 3], [4, 5, 6], [7, 8, 9], [10, 11, 12], [13, 14, 15]])
    expected_output = np.array(
        [[1, 2, 3], [4, 5, 6], [7, 8, 9], [10, 11, 12], [13, 14, 15]]
    )
    assert np.array_equal(sort_segment(coord), expected_output)
    assert sort_segment(coord).shape == coord.shape

    # Unsorted points are put in line order
    unsorted_points = np.array([[1, 2, 3], [4, 5, 6], [2, 3, 4], [3, 4, 5]])
    expected_output = np.array([[1, 2, 3], [2, 3, 4], [3, 4, 5], [4, 5, 6]])
    np.testing.assert_array_equal(sort_segment(unsorted_points), expected_output)

    # Empty input
    coord = np.array([])
    assert sort_segment(coord).shape == (0,)


def test_reorder_segments_id():
    """Test reordering of segments by IDs."""
    coords = np.array(
        [
            [1, 0, 0, 0],
            [2, 1, 1, 1],
            [4, 2, 2, 2],
            [6, 2, 2, 2],
        ]
    )
    result = reorder_segments_id(coords)

    # Verify that IDs are contiguous and ordered
    assert np.array_equal(np.unique(result[:, 0]), [0, 1, 2, 3])


def test_reorder_segments_id_with_range():
    """Test reordering of segment IDs into a given range."""
    coords = np.array(
        [
            [0, 0, 0, 0],
            [1, 1, 1, 1],
            [5, 2, 2, 2],
            [5, 3, 3, 3],
        ]
    )
    result = reorder_segments_id(coords, order_range=(3, 6))

    # Verify that IDs start at the range start and points keep their segment
    assert np.array_equal(result[:, 0], [3, 4, 5, 5])


def test_smooth_spline():
    """Test smoothing of filament segments using splines."""
    points = np.array(
        [
            [1, 0, 0, 0],
            [1, 1, 1, 1],
            [1, 2, 2, 2],
            [1, 3, 3, 3],
            [1, 4, 6, 5],
        ]
    )
    result = smooth_spline(points, s=0.5)

    # Assert that IDs are preserved
    assert np.all(result[:, 0] == 1)
    # Assert that the output is smoothed (check if it's not initial input)
    assert not np.allclose(result[:, 1:], points[:, 1:])


def test_sort_by_length():
    """Test sorting of segments by total length."""
    coords = np.array(
        [
            [0, 0, 0, 0],
            [0, 10, 10, 10],
            [1, 0, 0, 0],
            [1, 5, 5, 5],
            [2, 0, 0, 0],
            [2, 25, 25, 25],
        ]
    )
    expected = np.array(
        [
            [0, 0, 0, 0],
            [0, 5, 5, 5],
            [1, 0, 0, 0],
            [1, 10, 10, 10],
            [2, 0, 0, 0],
            [2, 25, 25, 25],
        ]
    )
    result = sort_by_length(coords)
    assert np.all(expected == result)

    """Test sorting of segments by total length."""
    coords = np.array(
        [
            [1, 0, 0, 0],
            [1, 10, 10, 10],
            [2, 0, 0, 0],
            [2, 5, 5, 5],
            [4, 0, 0, 0],
            [4, 25, 25, 25],
        ]
    )
    expected = np.array(
        [
            [0, 0, 0, 0],
            [0, 5, 5, 5],
            [1, 0, 0, 0],
            [1, 10, 10, 10],
            [2, 0, 0, 0],
            [2, 25, 25, 25],
        ]
    )
    result = sort_by_length(coords)
    assert np.all(expected == result)


def test_cut_at_degree():
    """Test cutting segments at angles of 150 degrees or less."""
    # Segment 1 bends sharply; its single-point tail after the cut is dropped
    segments = np.array(
        [
            [1, 0, 0, 0],
            [1, 1, 1, 1],
            [1, 2, 0, 2],
            [2, 0, 0, 0],
            [2, 1, 0, 1],
            [2, 2, 0, 2],
        ]
    )
    loop, result = cut_at_degree(segments)
    assert loop is True
    assert result.shape[1] == 4
    assert len(np.unique(result[:, 0])) == len(np.unique(segments[:, 0]))

    # A 90 degree corner splits one segment into two
    segments = np.array(
        [
            [0, 0, 0, 0],
            [0, 1, 0, 0],
            [0, 1, 1, 0],
            [0, 2, 1, 0],
        ]
    )
    was_cut, cut_segments = cut_at_degree(segments)
    assert was_cut
    assert cut_segments.shape == (4, 4)
    assert np.all(cut_segments[0, :] == [0, 0, 0, 0])
    assert np.all(cut_segments[1, :] == [0, 1, 0, 0])
    assert np.all(cut_segments[2, :] == [1, 1, 1, 0])
    assert np.all(cut_segments[3, :] == [1, 2, 1, 0])

    # A straight segment is not cut
    segments = np.array(
        [
            [0, 0, 0, 0],
            [0, 1, 0, 0],
            [0, 2, 0, 0],
            [0, 3, 0, 0],
        ]
    )
    was_cut, cut_segments = cut_at_degree(segments)
    assert not was_cut
    assert cut_segments.shape == segments.shape
    assert np.all(cut_segments == segments)
