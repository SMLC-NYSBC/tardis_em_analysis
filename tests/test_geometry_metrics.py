#######################################################################
#  TARDIS - Transformer And Rapid Dimensionless Instance Segmentation #
#                                                                     #
#  New York Structural Biology Center                                 #
#  Simons Machine Learning Center                                     #
#                                                                     #
#  Robert Kiewisz, Tristan Bepler                                     #
#  MIT License 2021 - 2025                                            #
#######################################################################

from math import sqrt

import numpy as np
import pytest
from tardis_em_analysis.geometry_metrics import (
    curvature,
    curvature_list,
    tortuosity,
    tortuosity_list,
    total_length,
    length_list,
    angle_between_vectors,
)


def test_curvature():
    """Test curvature calculation."""
    points = np.array(
        [
            [0, 0, 0],
            [1, 1, 0],
            [2, 1, 1],
            [3, 0, 1],
        ]
    )
    result = curvature(points)
    assert result.ndim == 1  # Curvature should return array
    assert len(result) == len(points)  # Length matches points


def test_curvature_tortuosity():
    """Test curvature and tortuosity calculation."""
    points = np.array(
        [
            [0, 0, 0],
            [1, 1, 0],
            [2, 1, 1],
            [3, 0, 1],
        ]
    )
    curvature_value, tortuosity_value = curvature(points, tortuosity_b=True)
    assert tortuosity_value >= 1  # Tortuosity must be >= 1
    assert len(curvature_value) == len(points)  # Curvature for each point


def test_curvature_list():
    """Test curvature list for multiple splines."""
    splines = np.array(
        [
            [1, 0, 0, 0],
            [1, 1, 1, 0],
            [2, 0, 0, 0],
            [2, 1, 1, 1],
        ]
    )
    result = curvature_list(splines)
    assert len(result) == 2  # Two splines
    assert all(type(value) == float for value in result)


def test_tortuosity():
    # Tortuosity >= 1 for any non-trivial path
    points = np.array([[0, 0, 0], [1, 0, 0], [2, 1, 1]])
    assert tortuosity(points) >= 1

    # Known value for a bent path
    coord = np.array([[1, 2, 1], [2, 5, 3], [4, 6, 6], [8, 9, 6]])
    assert round(tortuosity(coord), 3) == round(sqrt(1.268), 3)

    # Straight lines have tortuosity 1
    straight_line = np.array([[0, 0, 0], [1, 0, 0], [2, 0, 0]])
    assert tortuosity(straight_line) == pytest.approx(1.0, abs=1e-6)
    assert tortuosity(np.array([[1, 1, 1], [2, 2, 2], [3, 3, 3]])) == 1

    # A curved path has tortuosity above 1
    curved_path = np.array([[0, 0, 0], [1, 1, 0], [2, 0, 0]])
    assert tortuosity(curved_path) > 1.0

    # One point or no points give 1
    assert tortuosity(np.array([[0, 0, 0]])) == 1.0
    assert tortuosity(np.array([])) == 1.0


def test_tortuosity_list():
    """Test tortuosity list for multiple splines."""
    splines = np.array(
        [
            [1, 0, 0, 0],
            [1, 1, 0, 0],
            [2, 0, 1, 0],
            [2, 1, 1, 0],
        ]
    )
    result = tortuosity_list(splines)
    assert len(result) == 2  # Should handle two splines
    assert all(t >= 1 for t in result)  # All tortuosities >= 1


def test_total_length():
    # Known lengths
    points = np.array([[0, 0, 0], [1, 1, 0], [2, 2, 0]])
    assert np.isclose(total_length(points), np.sqrt(2) + np.sqrt(2))

    coord = np.array([[1, 2, 3], [4, 5, 6], [7, 8, 9], [10, 11, 12]])
    assert total_length(coord) == 3 * sqrt(27)

    coord = np.array([[1, 1, 1], [2, 2, 2], [3, 3, 3]])
    assert total_length(coord) == 2 * sqrt(3)

    straight_line = np.array([[0, 0, 0], [1, 0, 0], [2, 0, 0]])
    assert total_length(straight_line) == pytest.approx(2.0, abs=1e-6)

    # A curved path is longer than the distance between its end points
    curved_path = np.array([[0, 0, 0], [1, 1, 0], [2, 0, 0]])
    assert total_length(curved_path) > 2.0

    # One point has length 0
    assert total_length(np.array([[0, 0, 0]])) == 0.0


def test_length_list():
    """Test length calculation of multiple splines."""
    splines = np.array(
        [
            [1, 0, 0, 0],
            [1, 1, 1, 0],
            [2, 0, 0, 0],
            [2, 1, 1, 1],
        ]
    )
    result = length_list(splines)
    assert len(result) == 2  # Two splines
    assert result[0] > 0 and result[1] > 0


def test_angle_between_vectors():
    # Perpendicular vectors
    assert angle_between_vectors(np.array([1, 0, 0]), np.array([0, 1, 0])) == 90.0

    # Parallel vectors
    assert angle_between_vectors(np.array([1, 0, 0]), np.array([2, 0, 0])) == 0.0

    # Anti-parallel vectors
    assert angle_between_vectors(np.array([1, 0, 0]), np.array([-1, 0, 0])) == 180.0

    # Vectors at 45 degrees
    v1 = np.array([1, 0, 0])
    v2 = np.array([1, 1, 0])
    assert angle_between_vectors(v1, v2) == pytest.approx(45.0, abs=1e-6)

    # Negative values
    v1 = np.array([-1, 0, 0])
    v2 = np.array([0, -1, 0])
    assert angle_between_vectors(v1, v2) == 90.0
