#######################################################################
#  TARDIS - Transformer And Rapid Dimensionless Instance Segmentation #
#                                                                     #
#  New York Structural Biology Center                                 #
#  Simons Machine Learning Center                                     #
#                                                                     #
#  Robert Kiewisz, Tristan Bepler                                     #
#  MIT License 2021 - 2025                                            #
#######################################################################

import os

import numpy as np
import pandas as pd
import pytest

from tardis_em_analysis.analysis import (
    analyse_filaments,
    save_analysis,
)

ANALYSIS_ONE_FILE = (
    [[1.0]],  # lengths
    [[0.1]],  # curvatures
    [[1.1]],  # tortuosities
    [[0.5]],  # avg_intensities
    [[0.05]],  # avg_length_intensities
    [[10]],  # sum_intensities
    [[5]],  # sum_length_intensities
    [[[0.9, 0.1]]],  # correlations: file -> filament -> channel
)

BASE_COLUMNS = ["File_Name", "No. of Filament", "Pixel_Size [nm]"]


# Test cases for `analyse_filaments`
def test_analyse_filaments_no_image():
    # Test with data only (no image)
    data = [np.array([[0, 1], [2, 3]])]
    result = analyse_filaments(data)

    assert len(result) == 7
    assert result[0] is not None  # length
    assert result[1] is not None  # curvature
    assert result[2] is not None  # tortuosity
    assert result[3] == []  # avg_intensity
    assert result[4] == []  # avg_length_intensity
    assert result[5] == []  # sum_intensity
    assert result[6] == []  # sum_length_intensity


def test_analyse_filaments_invalid_data():
    # Test with invalid input data type
    data = "invalid"
    with pytest.raises(TypeError):
        analyse_filaments(data)


# Test cases for `save_analysis`
def test_save_analysis_return_array():
    names = ["file1", "file2"]
    analysis = (
        [[1.0, 2.0], [3.0, 4.0]],  # lengths
        [[0.1, 0.2], [0.3, 0.4]],  # curvatures
        [[1.1, 1.2], [1.3, 1.4]],  # tortuosities
        [[0.5, 0.6], [0.7, 0.8]],  # avg_intensities
        [[0.05, 0.06], [0.07, 0.08]],  # avg_length_intensities
        [[10, 20], [30, 40]],  # sum_intensities
        [[5, 5], [10, 10]],  # sum_length_intensities
        [[[0.9, 0.1], [0.8, 0.2]], [[0.7, 0.3], [0.6, 0.4]]],  # correlations
    )
    px_ = [1, 1]  # pixel size

    result = save_analysis(names, analysis, anal_list=[], px=px_)
    assert isinstance(result, np.ndarray)
    assert result.shape == (4, 12)  # 10 metric columns + 2 correlation channels


def test_save_analysis_to_file(tmp_path):
    save_analysis(["file1"], ANALYSIS_ONE_FILE, anal_list=[], save=str(tmp_path))

    # Check that file exists
    files = os.listdir(str(tmp_path))
    assert files == ["file1.csv"]

    df = pd.read_csv(tmp_path / "file1.csv")
    assert df.shape == (1, 12)
    assert list(df.columns[:3]) == BASE_COLUMNS
    assert list(df.columns[-2:]) == [
        "Correlation [Pearson] CH_0",
        "Correlation [Pearson] CH_1",
    ]


@pytest.mark.parametrize(
    "anal_list, columns",
    [
        (["length", "curvature"], ["Length [nm]", "Curvature [0-inf]"]),
        (
            ["length", "correlation"],
            [
                "Length [nm]",
                "Correlation [Pearson] CH_0",
                "Correlation [Pearson] CH_1",
            ],
        ),
    ],
)
def test_save_analysis_selected_columns(tmp_path, anal_list, columns):
    save_analysis(["file1"], ANALYSIS_ONE_FILE, anal_list=anal_list, save=str(tmp_path))

    df = pd.read_csv(tmp_path / "file1.csv")
    assert list(df.columns) == BASE_COLUMNS + columns
    assert df["Length [nm]"].tolist() == [1.0]
