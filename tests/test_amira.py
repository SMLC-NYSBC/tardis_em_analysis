#######################################################################
#  TARDIS - Transformer And Rapid Dimensionless Instance Segmentation #
#                                                                     #
#  New York Structural Biology Center                                 #
#  Simons Machine Learning Center                                     #
#                                                                     #
#  Robert Kiewisz, Tristan Bepler                                     #
#  MIT License 2021 - 2025                                            #
#######################################################################

from os.path import dirname, join

import numpy as np

from tardis_em.utils.export_data import to_am
from tardis_em_analysis.amira import ImportDataFromAmira, load_am

DATA = join(dirname(__file__), "test_data")


def test_am():
    am, px, ps, trans = load_am(am_file=join(DATA, "am2D.am"))

    assert am.shape == (64, 32)
    assert am.dtype == np.uint8
    assert px == 23.2
    assert np.all(trans == np.array((0, 0, 4640)))

    am, px, ps, trans = load_am(am_file=join(DATA, "am3D.am"))

    assert am.shape == (8, 256, 256)
    assert am.dtype == np.uint8
    assert px == 92.8


def test_am_reads_data_section():
    # Amira writes a newline after the data, so the data are the bytes before it
    for name, shape in (("am2D.am", (64, 32)), ("am3D.am", (8, 256, 256))):
        am_file = join(DATA, name)
        with open(am_file, "rb") as f:
            raw = f.read()
        assert raw.endswith(b"\n")

        size = int(np.prod(shape))
        expected = np.frombuffer(raw[-size - 1 : -1], dtype=np.uint8).reshape(shape)
        am, _, _, _ = load_am(am_file=am_file)

        assert np.array_equal(am, expected)


def test_am_round_trip(tmp_path):
    volume = np.random.default_rng(0).integers(0, 256, (3, 5, 7), dtype=np.uint8)
    am_file = str(tmp_path / "volume.am")

    to_am(volume, pixel_size=1.0, file_dir=am_file)
    am, px, _, _ = load_am(am_file=am_file)

    assert np.array_equal(am, volume)
    assert px == 1.0


def test_am_sg():
    am = ImportDataFromAmira(
        src_am=join(DATA, "am3D.CorrelationLines.am"),
        src_img=join(DATA, "am3D.am"),
    )
    segments = am.get_segmented_points()
    assert segments.shape == (10, 4)

    point = am.get_points()
    assert point.shape == (10, 3)

    image, px = am.get_image()
    assert image.shape == (8, 256, 256)
    assert image.dtype == np.uint8

    px = am.get_pixel_size()
    assert px == 92.8
