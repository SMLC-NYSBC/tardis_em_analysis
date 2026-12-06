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
from tardis_em_analysis.spatial_graph_utils import (
    FilterSpatialGraph,
    compare_splines_probability,
)


def test_compare_splines_probability():
    # Test with matching splines
    spline_tardis = np.array([[0, 0, 0], [1, 1, 1], [2, 2, 2]])
    spline_amira = np.array([[1, 1, 1], [2, 2, 2], [3, 3, 3]])
    threshold = 1
    assert (
        round(compare_splines_probability(spline_tardis, spline_amira, threshold), 2)
        == 0.67
    )

    # Test with non-matching splines
    spline_tardis = np.array([[0, 0], [1, 1], [2, 2]])
    spline_amira = np.array([[4, 4], [5, 5], [6, 6]])
    threshold = 1
    assert compare_splines_probability(spline_tardis, spline_amira, threshold) == 0.0

    # Test with matching splines and threshold set too high
    spline_tardis = np.array([[0, 0], [1, 1], [2, 2]])
    spline_amira = np.array([[1, 1], [2, 2], [3, 3]])
    threshold = 10
    assert compare_splines_probability(spline_tardis, spline_amira, threshold) == 1.0

    # Test with matching splines and threshold set too low
    spline_tardis = np.array(
        [[0, 0, 0], [1, 1, 1], [2, 2, 2], [4, 4, 4], [5, 5, 5], [6, 6, 6]]
    )
    spline_amira = np.array([[1, 1, 1], [2, 2, 2], [3, 3, 3]])
    threshold = 1
    assert (
        round(compare_splines_probability(spline_tardis, spline_amira, threshold), 2)
        == 0.33
    )

    # Test with matching splines and threshold set too low
    spline_tardis = np.array([[1, 1, 1], [2, 2, 2], [4, 4, 4]])
    spline_amira = np.array(
        [[0, 0, 0], [1, 1, 1], [2, 2, 2], [4, 4, 4], [5, 5, 5], [6, 6, 6]]
    )
    threshold = 1
    assert (
        round(compare_splines_probability(spline_tardis, spline_amira, threshold), 2)
        == 1.0
    )

    # Test with empty spline
    spline_tardis = np.array([[0, 0], [1, 1], [2, 2]])
    spline_amira = np.array([])
    threshold = 1
    assert compare_splines_probability(spline_tardis, spline_amira, threshold) == 0.0


def test_filter_spatial_graph():
    filter_ = FilterSpatialGraph(connect_seg_if_closer_then=0, filter_short_segments=0)
    coord = np.array(
        [
            [0, 1, 2, 1],
            [0, 2, 5, 3],
            [0, 4, 6, 6],
            [0, 8, 9, 6],
            [1, 12, 10, 8],
            [1, 15, 12, 9],
            [1, 18, 16, 12],
            [1, 22, 25, 15],
            [10, 102, 100, 80],
            [10, 150, 102, 90],
            [10, 180, 106, 102],
            [10, 220, 205, 105],
        ]
    )
    filtered_coord = filter_(coord)
    ids = np.unique(filtered_coord[:, 0])

    assert filtered_coord.shape[1] == 4
    # IDs are renumbered from 0
    assert np.array_equal(ids, np.arange(len(ids)))

    # Filament 10 turns by about 118 degrees at (180, 106, 102) and is cut there;
    # filaments 0 and 1 stay whole
    assert len(ids) == 4

    # Filaments are resampled to points at most 5 pixels apart
    for i in ids:
        segment = filtered_coord[filtered_coord[:, 0] == i, 1:]
        step = np.linalg.norm(np.diff(segment, axis=0), axis=1)
        assert np.all(step <= 5 + 1e-6)

    # Resampling keeps the end points of the input
    assert np.allclose(filtered_coord[0, 1:], [1, 2, 1])
    assert np.allclose(filtered_coord[-1, 1:], [220, 205, 105])
