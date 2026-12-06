# Changelog

All notable changes to tardis_em_analysis, newest first. Click a version to open it. Versions follow
[Semantic Versioning](https://semver.org/).

📊 measured result · ✨ new · 🔧 changed · 🐛 fixed · 🗑️ removed · ⏳ deprecated · ⚠️ known issue · 📝 docs

<!-- Unreleased changes go in a block like the ones below, with the summary <b>Unreleased</b>,
     above the newest release. At release, rename it to <b>X.Y.Z (YYYY-MM-DD)</b>. -->

<details open>
    <summary><b>0.3.26 (2026-12-06)</b></summary>

* **📦 General:**
  * *🔧 Changed*:
    * Python 3.14 or newer is required (was 3.10 or newer, without 3.12).
    * The tests of `tardis_em_analysis` code moved here from `tardis_em`, with Amira reader tests
      and their data. `tardis_em` is now a development requirement, because the tests import it.
  * *📝 Docs*:
    * The README installs the package as `tardis-em-analysis` (it said `tardis-analysis`), in a
      Python 3.14 environment.
* **💾 Amira I/O:**
  * *✨ New*:
    * `tardis_em_analysis.amira` with `ImportDataFromAmira`, `load_am` and `load_am_surf`, moved
      from `tardis_em.utils.load_data`. `tardis_em` 0.3.37 imports them from here. They include two
      fixes: 8-bit images (`byte` and `sbyte`) were read one voxel off along x, and 2D images loaded
      as 3D. Both were broken since `tardis_em` 0.3.20.
* **📈 Filament analysis:**
  * *🐛 Bugfixes*:
    * `save_analysis` failed with `TypeError` when the analysis list included `correlation`.

</details>

<details>
    <summary><b>0.3.25 (2026-04-02)</b></summary>

* **🧵 Stitcher:**
  * *🐛 Bugfixes*:
    * `compute_padding` no longer returns negative padding.

</details>

<details>
    <summary><b>0.3.24 (2026-03-30)</b></summary>

* **📦 General:**
  * *🔧 Changed*:
    * `imreg` added to the requirements.
* **🧵 Stitcher:**
  * *✨ New*:
    * `stitch_tomogram_stack` aligns and stitches a folder of serial-section tomograms (`.am` images
      with their `*_spatialGraph.am` files) into one volume and one merged spatial graph, and writes
      a log of every step.
    * AKAZE feature matching in `VolumeRidgeRegistration` (`method="akaze"`), the default for
      `stitch_tomogram_stack`.
    * `method="mt"` aligns each pair of sections by matching microtubule end points from the spatial
      graphs (`compute_mt_transform` in `stitch_volume.mt_aligner`).
* **📈 Filament analysis:**
  * *🔧 Changed*:
    * `intensity` and `intensity_list` take `thickness` as a (foreground, background) pair, work on
      2D and 3D images, and return the mean and the sum. The background is now the mean of a 5-pixel
      band around the filament, without outliers (values beyond 1.5 times the interquartile range).
      Before, it was the darker of two lines shifted above and below the filament.
    * `calculate_spline_correlations` reads the background from lines 10 pixels further from the
      filament.
  * *🐛 Bugfixes*:
    * `intensity` and `intensity_list` failed with their default `thickness` of 1. The default is
      now `(1, 1)`.

</details>

<details>
    <summary><b>0.3.22 (2025-10-14)</b></summary>

* **📈 Filament analysis:**
  * *🐛 Bugfixes*:
    * `analyse_filaments_list` rejected every valid input: its check that the file lists match was
      inverted.

</details>

<details>
    <summary><b>0.3.20 (2025-10-01)</b></summary>

First release. The analysis code moved here from `tardis_em`, so that `tardis_em` and
`napari-tardis-em` can share it.

* **📦 General:**
  * *✨ New*:
    * Modules moved from `tardis_em.analysis`: `analysis`, `filament_structure`, `filament_utils`,
      `geometry_metrics`, `spatial_graph_utils` and `mt_classification`.
    * `stitch_volume` moved from `tardis_em.stitch_volume`.

</details>
