#######################################################################
#  TARDIS - Transformer And Rapid Dimensionless Instance Segmentation #
#                                                                     #
#  New York Structural Biology Center                                 #
#  Simons Machine Learning Center                                     #
#                                                                     #
#  Robert Kiewisz, Tristan Bepler                                     #
#  MIT License 2021 - 2025                                            #
#######################################################################

import re
from os.path import isfile
from typing import Optional, Tuple, Union

import numpy as np

from tardis_em.utils.errors import TardisError


class ImportDataFromAmira:
    """
    Class for importing and handling data from Amira files.

    Provides functionality to extract spatial graphs, segment data, points, and
    vertices from Amira files. This class also handles image and surface data if
    provided, performing validation for Amira-specific file formats. It is designed
    to assist in loading Amira Mesh 3D models and extracting relevant graphical
    and spatial data for further processing.
    """

    def __init__(
        self, src_am: str, src_img: Optional[str] = None, src_surf: Optional[str] = None
    ):
        self.src_img = src_img
        self.src_am = src_am
        self.src_surf = src_surf

        self.image = None
        self.pixel_size = None
        self.physical_size, self.transformation = None, None
        self.surface = None
        self._am_blocks: Optional[dict] = None  # populated only for binary .am

        # Read image and its property if existing
        if self.src_img is not None:
            if not self.src_img[-3:] == ".am":
                TardisError(
                    "130",
                    "tardis_em_analysis/amira.py",
                    f"{self.src_img} Not a .am file...",
                )

            if self.src_img.split("/")[-1:][:-3] != self.src_am.split("/")[-1:][:-20]:
                TardisError(
                    "131",
                    "tardis_em_analysis/amira.py",
                    f"Image file {self.src_img} has wrong extension for {self.src_img}!",
                )

            try:
                # Image file [Z x Y x X]
                (
                    self.image,
                    self.pixel_size,
                    self.physical_size,
                    self.transformation,
                ) = load_am(self.src_img)
            except RuntimeWarning:
                TardisError(
                    "130",
                    "tardis_em_analysis/amira.py",
                    "Directory or input .am image file is not correct..."
                    f"for given dir: {self.src_img}",
                )
        else:
            self.pixel_size = 1

        # Read surface and its property if existing
        if self.src_surf is not None:
            if not self.src_surf[-5:] == ".surf":
                TardisError(
                    "130",
                    "tardis_em_analysis/amira.py",
                    f"{self.src_img} Not an Amira .surf file...",
                )

            try:
                # Surface
                self.surface = load_am_surf(self.src_surf)
            except RuntimeWarning:
                TardisError(
                    "130",
                    "tardis_em_analysis/amira.py",
                    "Directory or input .am image file is not correct..."
                    f"for given dir: {self.src_surf}",
                )

        # Read spatial graph — grow the header window until the data-section
        # marker is found (or we give up at 10 KB; headers are small).
        am = ""
        frame = 500
        while "# Data section follows" not in am:
            am = open(src_am, "r", encoding="iso-8859-1").read(frame)
            frame += 100

            if frame == 10000:
                break

        # Classify by format string in the header.
        is_binary = "AmiraMesh BINARY-LITTLE-ENDIAN" in am
        is_ascii = ("AmiraMesh 3D ASCII" in am) or ("# ASCII Spatial Graph" in am)

        if is_binary:
            header, blocks = _parse_am_binary_spatial_graph(src_am)
            if blocks:
                self.spatial_graph = header
                self._am_blocks = blocks
            else:
                self.spatial_graph = None
        elif is_ascii:
            self.spatial_graph = (
                open(src_am, "r", encoding="iso-8859-1").read().split("\n")
            )
            self.spatial_graph = [x for x in self.spatial_graph if x != ""]
        else:
            self.spatial_graph = None

    def __am_decode(self, am: str) -> str:
        pass

    def __get_segments(self) -> Union[np.ndarray, None]:
        """
        This function processes a spatial graph to extract segments and their respective
        number of points. It begins by locating specific markers in the spatial graph
        to determine the range of relevant segments. Using these markers, it isolates
        the lines in the spatial graph that define each segment and calculates the
        number of points corresponding to each segment. The result is returned as a
        NumPy array, where each entry represents the number of points in a segment.
        If no spatial graph is available, it returns None.

        :param self: The current instance of the class containing the spatial graph data.
        :type self: object

        :return: A NumPy array representing the number of points in each segment, or
            None if no spatial graph is provided.
        :rtype: Union[np.ndarray, None]
        """
        if self.spatial_graph is None:
            return None

        if self._am_blocks is not None:
            for line in self.spatial_graph:
                if line.startswith("EDGE { int NumEdgePoints }"):
                    n = _extract_at_n(line)
                    if n is not None and n in self._am_blocks:
                        return self._am_blocks[n].astype(int)
                    break
            return None

        # Find line starting with EDGE { int NumEdgePoints }
        segments = str(
            [
                word
                for word in self.spatial_graph
                if word.startswith("EDGE { int NumEdgePoints }")
            ]
        )

        segment_start = "".join((ch if ch in "0123456789" else " ") for ch in segments)
        segment_start = [int(i) for i in segment_start.split()]

        # Find in the line directory that starts with @...
        try:
            segment_start = (
                int(self.spatial_graph.index("@" + str(segment_start[0]))) + 1
            )
        except ValueError:
            segment_start = (
                int(self.spatial_graph.index("@" + str(segment_start[0]) + " ")) + 1
            )

        # Find line define EDGE ... <- number indicate number of segments
        segments = str(
            [word for word in self.spatial_graph if word.startswith("define EDGE")]
        )

        segment_finish = "".join((ch if ch in "0123456789" else " ") for ch in segments)
        segment_finish = [int(i) for i in segment_finish.split()]
        segment_no = int(segment_finish[0])
        segment_finish = segment_start + int(segment_finish[0])

        # Select all lines between @... (+1) and number of segments
        segments = self.spatial_graph[segment_start:segment_finish]
        segments = [i.split(" ")[0] for i in segments]

        # return an array of number of points belonged to each segment
        segment_list = np.zeros((segment_no, 1), dtype="int")
        segment_list[0:segment_no, 0] = [int(i) for i in segments]

        return segment_list

    def __find_points(self) -> Union[np.ndarray, None]:
        """
        Extracts and returns coordinates of points defined in the spatial graph.

        This method processes a `spatial_graph` object (list of strings) to
        identify and extract 3D coordinate points defined within it. The points
        are extracted from specific lines and parsed into a numerical array for
        further usage. If no spatial graph is set, the function returns `None`.

        :return: A 2D NumPy array where each row represents the 3D coordinates
            (x, y, z) of a point in the spatial graph. If `spatial_graph` is
            not provided or points cannot be found, returns `None`.
        :rtype: Union[np.ndarray, None]

        :raises ValueError: When the index for extracting points fails due to
            invalid input format in the `spatial_graph`.
        """
        if self.spatial_graph is None:
            return None

        if self._am_blocks is not None:
            for line in self.spatial_graph:
                if line.startswith("POINT { float[3] EdgePointCoordinates }"):
                    n = _extract_at_n(line)
                    if n is not None and n in self._am_blocks:
                        return self._am_blocks[n].astype(float)
                    break
            return None

        # Find line starting with POINT { float[3] EdgePointCoordinates }
        points = str(
            [
                word
                for word in self.spatial_graph
                if word.startswith("POINT { float[3] EdgePointCoordinates }")
            ]
        )

        # Find in the line directory that starts with @...
        points_start = "".join((ch if ch in "0123456789" else " ") for ch in points)
        points_start = [int(i) for i in points_start.split()]
        # Find line that start with the directory @... and select last one
        try:
            points_start = int(self.spatial_graph.index("@" + str(points_start[1]))) + 1
        except ValueError:
            points_start = (
                int(self.spatial_graph.index("@" + str(points_start[1]) + " ")) + 1
            )

        # Find line define POINT ... <- number indicate number of points
        points = str(
            [word for word in self.spatial_graph if word.startswith("define POINT")]
        )

        points_finish = "".join((ch if ch in "0123456789" else " ") for ch in points)
        points_finish = [int(i) for i in points_finish.split()][0]
        points_no = points_finish
        points_finish = points_start + points_finish

        # Select all lines between @... (-1) and number of points
        points = self.spatial_graph[points_start:points_finish]

        # return an array of all points coordinates in pixel
        point_list = np.zeros((points_no, 3), dtype="float")
        for j in range(3):
            coord = [i.split(" ")[j] for i in points]
            point_list[0:points_no, j] = [float(i) for i in coord]

        return point_list

    def __find_vertex(self) -> Union[np.ndarray, None]:
        """
        Finds and retrieves the vertex coordinates from the `spatial_graph` attribute. The method
        parses a specific textual structure to locate and extract vertex data. It then processes
        this data into a NumPy array containing coordinate points.

        :raises ValueError: If the expected vertex structure is not properly indexed in the
            spatial_graph or there is an inconsistency in parsing the vertex data.

        :return: NumPy array containing vertex coordinates as floats in pixel space, or None
            if no `spatial_graph` is provided.
        :rtype: Union[np.ndarray, None]
        """
        if self.spatial_graph is None:
            return None

        if self._am_blocks is not None:
            for line in self.spatial_graph:
                if line.startswith("VERTEX { float[3] VertexCoordinates }"):
                    n = _extract_at_n(line)
                    if n is not None and n in self._am_blocks:
                        return self._am_blocks[n].astype(float)
                    break
            return None

        # Find line starting with POINT { float[3] EdgePointCoordinates }
        points = str(
            [
                word
                for word in self.spatial_graph
                if word.startswith("VERTEX { float[3] VertexCoordinates }")
            ]
        )

        # Find in the line directory that starts with @...
        points_start = "".join((ch if ch in "0123456789" else " ") for ch in points)
        points_start = [int(i) for i in points_start.split()]

        # Find line that start with the directory @... and select last one
        try:
            points_start = int(self.spatial_graph.index("@" + str(points_start[1]))) + 1
        except ValueError:
            points_start = (
                int(self.spatial_graph.index("@" + str(points_start[1]) + " ")) + 1
            )

        # Find line define POINT ... <- number indicate number of points
        points = str(
            [word for word in self.spatial_graph if word.startswith("define VERTEX")]
        )

        points_finish = "".join((ch if ch in "0123456789" else " ") for ch in points)
        points_finish = [int(i) for i in points_finish.split()][0]
        points_no = points_finish
        points_finish = points_start + points_finish

        # Select all lines between @... (-1) and number of points
        points = self.spatial_graph[points_start:points_finish]

        # return an array of all points coordinates in pixel
        point_list = np.zeros((points_no, 3), dtype="float")
        for j in range(3):
            coord = [i.split(" ")[j] for i in points]
            point_list[0:points_no, j] = [float(i) for i in coord]

        return point_list

    def get_points(self) -> Union[np.ndarray, None]:
        """
        Computes and returns the transformed points' coordinates based on the
        spatial graph and image properties.

        If the `spatial_graph` is None, it returns None. The method calculates
        the transformed coordinates of points, adjusting for spatial shifts and
        applying scaling based on the pixel size or other specified factors.

        :raises IndexError: Raised if the extraction of 'Coordinate' information
            from the `spatial_graph` fails due to lack of expected content or
            format.
        :rtype: Union[numpy.ndarray, None]
        :return: A numpy array of transformed point coordinates or None if the
            `spatial_graph` attribute is unset.
        """
        if self.spatial_graph is None:
            return None

        if self.src_img is None:
            self.transformation = [0, 0, 0]
        points_coord = self.__find_points()

        points_coord[:, 0] = points_coord[:, 0] - self.transformation[0]
        points_coord[:, 1] = points_coord[:, 1] - self.transformation[1]
        points_coord[:, 2] = points_coord[:, 2] - self.transformation[2]

        try:
            coordinate = str(
                [
                    word
                    for word in self.spatial_graph
                    if word.startswith("        Coordinates")
                ]
            ).split(" ")[9][1:-3]

            if coordinate == "nm":
                return points_coord / (self.pixel_size / 10)
        except IndexError:
            pass

        return points_coord / self.pixel_size

    def get_vertex(self) -> Union[np.ndarray, None]:
        """
        Computes and returns the coordinates of a vertex in the spatial graph with optional
        coordinate transformations applied. This function handles specific conditions related
        to the presence of `spatial_graph` and `src_img` attributes and applies transformations and
        scaling to the identified vertex coordinates.

        :return:
            `numpy.ndarray` containing the transformed and scaled vertex coordinates,
            or `None` in case the `spatial_graph` attribute is None.

            If the coordinate unit retrieved from the spatial graph is 'nm', then the
            vertex coordinates are scaled differently based on the `pixel_size` value.
        """
        if self.spatial_graph is None:
            return None

        if self.src_img is None:
            self.transformation = [0, 0, 0]
        points_coord = self.__find_vertex()

        points_coord[:, 0] = points_coord[:, 0] - self.transformation[0]
        points_coord[:, 1] = points_coord[:, 1] - self.transformation[1]
        points_coord[:, 2] = points_coord[:, 2] - self.transformation[2]

        try:
            coordinate = str(
                [
                    word
                    for word in self.spatial_graph
                    if word.startswith("        Coordinates")
                ]
            ).split(" ")[9][1:-3]

            if coordinate == "nm":
                return points_coord / (self.pixel_size / 10)
        except IndexError:
            pass

        return points_coord / self.pixel_size

    def get_segmented_points(self) -> Union[np.ndarray, None]:
        """
        Generates segmented points based on the spatial graph and the computed
        segments. The segmentation assigns an index to each point in the graph,
        indicating which segment it belongs to.

        :return: A numpy array of shape (N, 4) where each row represents a
            point with its corresponding segment index as the first element.
            The columns correspond to:
            [segment_index, x_coordinate, y_coordinate, z_coordinate].
            Returns None if the spatial_graph is None.
        :rtype: Union[numpy.ndarray, None]
        """
        if self.spatial_graph is None:
            return None

        points = self.get_points()
        segments = self.__get_segments()

        segmentation = np.zeros((points.shape[0],))
        id_ = int(0)
        idx = int(0)

        for i in segments:
            i = int(i) if not isinstance(i, np.ndarray) else int(i.item())
            segmentation[id_ : (id_ + int(i))] = idx

            idx += 1
            id_ += int(i)

        return np.stack((segmentation, points[:, 0], points[:, 1], points[:, 2])).T

    def get_labels(self) -> Union[dict, None]:
        """
        Determines and returns a dictionary representing labels and their corresponding
        segment points from the spatial graph, if available. The method first identifies
        label lines and segment definitions within the `spatial_graph`. It calculates
        ranges for each label and extracts associated data points. If no `spatial_graph`
        exists, it will return None.

        :raises ValueError: If a label identifier is not found in the `spatial_graph`.

        :return: A dictionary mapping label names to points belonging to each segment
            or None if `spatial_graph` is not defined.
        :rtype: dict or None
        """
        if self.spatial_graph is None:
            return None

        # Find line starting with EDGE { int NumEdgePoints } associated with all labels
        labels = [
            word
            for word in self.spatial_graph
            if word.startswith("EDGE { int ")
            and not word.startswith("EDGE { int NumEdgePoints }")
        ]

        # Find line define EDGE ... <- number indicate number of segments
        segment_no = str(
            [word for word in self.spatial_graph if word.startswith("define EDGE")]
        )

        labels_dict = {}
        for i in labels:
            if self._am_blocks is not None:
                # Binary: pull the int-per-edge array straight from the parsed
                # block keyed by the line's trailing "@N".
                n = _extract_at_n(i)
                arr = self._am_blocks.get(n) if n is not None else None
                if arr is None:
                    continue
                label_list = np.where(arr.ravel() != 0)[0]
                labels_dict.update(
                    {i[11:-5].replace(" ", "").replace("}", ""): label_list}
                )
                continue

            # Find line starting with EDGE { int label }
            label_start = "".join((ch if ch in "0123456789" else " ") for ch in i)
            label_start = [int(i) for i in label_start.split()][-1:]

            # Find in the line directory that starts with @...
            try:
                label_start = (
                    int(self.spatial_graph.index("@" + str(label_start[0]))) + 1
                )
            except ValueError:
                label_start = (
                    int(self.spatial_graph.index("@" + str(label_start[0]) + " ")) + 1
                )

            label_finish = "".join(
                (ch if ch in "0123456789" else " ") for ch in segment_no
            )
            label_finish = [int(i) for i in label_finish.split()]

            label_no = int(label_finish[0])
            label_finish = label_start + int(label_finish[0])

            # Select all lines between @... (+1) and number of segments
            label = self.spatial_graph[label_start:label_finish]
            label = [i.split(" ")[0] for i in label]

            # return an array of number of points belonged to each segment
            label_list = np.zeros((label_no, 1), dtype="int")
            label_list[0:label_no, 0] = [int(i) for i in label]
            label_list = np.where(label_list != 0)[0]

            labels_dict.update({i[11:-5].replace(" ", "").replace("}", ""): label_list})

        return labels_dict

    def get_image(self):
        """
        Retrieves the image and its corresponding pixel size.

        :return: A tuple where the first element is the image and the second
            element is the pixel size.
        :rtype: tuple
        """
        return self.image, self.pixel_size

    def get_pixel_size(self) -> float:
        """
        Retrieves the size of a single pixel.

        :return: The size of the pixel.
        :rtype: float
        """
        return self.pixel_size

    def get_surface(self) -> Union[Tuple, None]:
        """
        Provides functionality to return the surface attribute of an object.

        :return: Either the surface object or None if unavailable
        :rtype: Union[Tuple, None]
        """
        return self.surface


def _extract_at_n(line: str) -> Optional[int]:
    """
    Code by Robert Kiewisz

    Return the ``N`` integer from a header line ending in ``@N``, else None.
    """
    m = re.search(r"@(\d+)\s*$", line)
    return int(m.group(1)) if m else None


def _parse_am_binary_spatial_graph(am_file: str):
    """
    Code by Robert Kiewisz

    Parse an ``AmiraMesh BINARY-LITTLE-ENDIAN`` spatial-graph file.

    The text header (everything before ``# Data section follows``) is decoded
    and returned as a list of non-empty lines. The binary body that follows
    is split into per-``@N`` ndarrays whose count/columns/dtype are inferred
    from the matching ``VERTEX|EDGE|POINT { type[k]? name } @N`` declaration
    in the header.

    Sizes per block are computed from ``define VERTEX/EDGE/POINT N`` and the
    field width (``float[3]`` → 3 cols of float32, ``int`` → 1 col of int32,
    etc.), so we don't search for ``@M`` markers inside the binary (raw bytes
    can spuriously contain that pattern).

    Returns ``(header_lines, am_blocks)``. ``am_blocks`` may be empty if the
    file is missing the data section or no field declarations parse cleanly.
    """
    with open(am_file, "rb") as f:
        raw = f.read()

    marker = b"# Data section follows\n"
    pos = raw.find(marker)
    if pos < 0:
        return [], {}

    header = raw[:pos].decode("iso-8859-1").split("\n")
    header = [line for line in header if line != ""]

    counts = {"VERTEX": 0, "EDGE": 0, "POINT": 0}
    for line in header:
        m = re.match(r"\s*define\s+(VERTEX|EDGE|POINT)\s+(\d+)", line)
        if m:
            counts[m.group(1)] = int(m.group(2))

    spec_re = re.compile(
        r"^\s*(VERTEX|EDGE|POINT)\s*\{\s*"
        r"(float|int)(?:\[(\d+)\])?\s+\w+\s*\}\s*@(\d+)\s*$"
    )
    # specs[N] = (rows, ncols, np.dtype)
    specs = {}
    for line in header:
        m = spec_re.match(line)
        if not m:
            continue
        section, base, cols, n = m.group(1), m.group(2), m.group(3), int(m.group(4))
        ncols = int(cols) if cols else 1
        dtype = np.dtype("<f4") if base == "float" else np.dtype("<i4")
        specs[n] = (counts[section], ncols, dtype)

    # Walk the binary tail block-by-block. Sizes drive the cursor — we only
    # use the textual "@N\n" markers to identify (and order-check) blocks.
    body = raw[pos + len(marker) :]
    am_blocks: dict = {}
    p = 0
    n_blocks = len(body)
    while p < n_blocks:
        if body[p : p + 1] == b"\n":
            p += 1
        if p >= n_blocks or body[p : p + 1] != b"@":
            break
        nl = body.find(b"\n", p)
        if nl < 0:
            break
        try:
            n = int(body[p + 1 : nl])
        except ValueError:
            break
        p = nl + 1
        spec = specs.get(n)
        if spec is None:
            break
        rows, ncols, dtype = spec
        nbytes = rows * ncols * dtype.itemsize
        if p + nbytes > n_blocks:
            break
        arr = np.frombuffer(body[p : p + nbytes], dtype=dtype).reshape(rows, ncols)
        am_blocks[n] = arr
        p += nbytes

    return header, am_blocks


_AM_DATA_MARKER = re.compile(rb"\n@1[ \t]*\r?\n")


def _find_am_data_offset(am_file: str) -> int:
    """
    Code by Robert Kiewisz

    Byte offset to the start of an Amira Lattice data section.

    Streams the file in 1 MiB chunks looking for the ``@1`` line that
    separates the header from the data, so we don't read a multi-GB
    volume just to skip the header. The line may end with spaces, as in
    files written by ``to_am``. Returns -1 if the marker is absent.
    """
    keep = 64  # tail kept between chunks, so a marker split by a chunk is found
    pos = 0  # absolute byte offset of start of `buf` in the file
    buf = b""
    with open(am_file, "rb") as f:
        while True:
            chunk = f.read(1 << 20)
            if not chunk:
                return -1
            buf += chunk
            match = _AM_DATA_MARKER.search(buf)
            if match:
                return pos + match.end()
            if len(buf) > keep:
                pos += len(buf) - keep
                buf = buf[-keep:]


def load_am(am_file: str):
    """
    Loads data from an AmiraMesh (.am) 3D image file and extracts image,
    pixel size, physical dimensions, and transformation details.

    :param am_file: File path of the .am file to be loaded.
    :type am_file: str
    :return: A tuple containing:
        - Numpy array of the image.
        - Pixel size in angstrom units.
        - Physical size of the image.
        - Transformation (offsets) in the bounding box.
    :rtype: tuple[np.ndarray, float, float, np.ndarray]

    :raises TardisError: If the file does not exist, is of unsupported format,
        or contains missing or invalid metadata.
    """
    if not isfile(am_file):
        TardisError(
            "130",
            "tardis_em_analysis/amira.py",
            f"Indicated .am {am_file} file does not exist...",
        )

    am = open(am_file, "r", encoding="iso-8859-1").read(8000)

    asci = False
    if "AmiraMesh 3D ASCII" in am:
        if "define Lattice" not in am:
            TardisError(
                "130",
                "tardis_em_analysis/amira.py",
                f".am {am_file} file is coordinate file not image!",
            )
        asci = True

    size = [word for word in am.split("\n") if word.startswith("define Lattice ")][0][
        15:
    ].split(" ")

    nx, ny, nz = int(size[0]), int(size[1]), int(size[2])

    # Fix for ET that were trimmed
    #  ET boundary box has wrong size
    bb = str(
        [word for word in am.split("\n") if word.startswith("    BoundingBox")]
    ).split(" ")

    if len(bb) == 0:
        physical_size = np.array((float(bb[6]), float(bb[8]), float(bb[10][:-3])))
        transformation = np.array((0.0, 0.0, 0.0))
    else:
        am = open(am_file, "r", encoding="iso-8859-1").read(20000)
        bb = str(
            [word for word in am.split("\n") if word.startswith("    BoundingBox")]
        ).split(" ")

        physical_size = np.array((float(bb[6]), float(bb[8]), float(bb[10][:-3])))
        transformation = np.array((float(bb[5]), float(bb[7]), float(bb[9])))

    try:
        coordinate = str(
            [word for word in am.split("\n") if word.startswith("        Coordinates")]
        ).split(" ")[9][1:-3]
    except IndexError:
        coordinate = None

    if coordinate == "m":  # Bring meter to angstrom
        pixel_size = ((physical_size[0] - transformation[0]) / (nx - 1)) * 10000000000
    elif coordinate == "nm":  # Bring nm to angstrom
        pixel_size = ((physical_size[0] - transformation[0]) / (nx - 1)) * 10
    else:
        pixel_size = (physical_size[0] - transformation[0]) / (nx - 1)

    pixel_size = np.round(pixel_size, 3)

    if "Lattice { byte Data }" in am:
        dtype_ = np.uint8
    elif "Lattice { float Data }" in am:
        dtype_ = np.float32
    elif "Lattice { sbyte Data }" in am:
        dtype_ = np.int8
    else:
        TardisError(
            "130",
            "tardis_em_analysis/amira.py",
            f".am {am_file} not supported .am format!",
        )
        return None

    # The data follow the "@1" line. Stream through the file to find it (the
    # header is small but the body can be multi-GB), then read exactly
    # nx * ny * nz values: Amira ends the file with a newline after the data.
    data_offset = _find_am_data_offset(am_file)
    if data_offset < 0:
        TardisError(
            "130",
            "tardis_em_analysis/amira.py",
            f".am {am_file} data section (@1) not found.",
        )
        return None

    count = nx * ny * nz
    if asci:
        # ASCII Lattice: one whitespace-separated number per voxel; let numpy
        # parse the numeric body in C.
        with open(am_file, "rb") as f:
            f.seek(data_offset)
            img = np.fromfile(f, dtype=dtype_, sep=" ", count=count)
    else:
        img = np.fromfile(am_file, dtype=dtype_, count=count, offset=data_offset)

    if dtype_ is np.int8:
        img = img.astype(np.uint8)
        img += 128

    if len(img) == count:
        shape = (ny, nx) if nz == 1 else (nz, ny, nx)
        img = img.reshape(shape)

        return img, pixel_size, physical_size, transformation
    else:
        return None


def load_am_surf(surf_file: str, simplify_f=None) -> Tuple:
    """
    Parses an Amira surface file and extracts material names, grid properties, vertex data,
    and triangle data. It also optionally simplifies the geometry using Open3D.

    This function reads the content of an Amira surface file, retrieves Material names,
    GridBox, GridSize, Vertices, and Triangle data. It organizes these data into structured
    formats and optionally simplifies vertex and triangle meshes if the `simplify_` argument
    is supplied. It is designed to assist in reading and processing surface geometry data
    from Amira format.

    :param surf_file: Path to the Amira surface file.
    :type surf_file: str
    :param simplify_f: Level of simplification to apply to the mesh geometry. If None, no
                      simplification is performed.
    :type simplify_f: Optional[int]

    :return: A 4-tuple containing:
             - A list of material names extracted from the file.
             - A list comprising GridBox and GridSize arrays.
             - A list of vertex arrays for each material's geometry.
             - A list of triangle arrays for each material's geometry.
    :rtype: Tuple[List[str], List[np.ndarray], List[np.ndarray], List[np.ndarray]]
    """
    surf_file = open(surf_file, "r", encoding="iso-8859-1").read()
    assert surf_file.startswith("# HyperSurface"), "Not Amira surface file!"

    # Regular expression to find material names
    material_names = re.findall(
        r"\b(\w+)\s*{",
        re.search(r"Materials\s*{([\s\S]*?)\n\s*Units", surf_file, re.DOTALL).group(1),
    )
    material_names = [i for i in material_names if i not in ["Exterior", "Inside"]]

    # Regular expression to extract GridBox values (numbers after 'GridBox')
    gridbox_search = re.search(r"GridBox\s+([-\d\.eE\s]+)", surf_file)
    gridbox = np.array(gridbox_search.group(1).strip().split(), dtype=float)

    # Regular expression to extract GridSize values (numbers after 'GridSize')
    gridsize_search = re.search(r"GridSize\s+([\d\s]+)", surf_file)
    gridsize = np.array(gridsize_search.group(1).strip().split(), dtype=float)

    vertices_search = (
        re.search(
            r"Vertices\s+\d+\n((?:\s*[-\d\.]+\s+[-\d\.]+\s+[-\d\.]+\n)+)",
            surf_file,
            re.DOTALL,
        )
        .group(1)
        .strip()
    )
    vertices = np.array(
        re.findall(r"([-\d\.]+)\s+([-\d\.]+)\s+([-\d\.]+)", vertices_search),
        dtype=float,
    )

    triangles_list = []
    for i in material_names:
        pattern = rf"""\{{\s*InnerRegion\s+{re.escape(i)}.*?Triangles\s+\d+\n((?:\s*\d+\s+\d+\s+\d+\n)+)\}}"""

        triangles_search = re.search(pattern, surf_file, re.DOTALL).group(1).strip()
        triangles_list.append(
            np.array(re.findall(r"(\d+)\s+(\d+)\s+(\d+)", triangles_search), dtype=int)
        )

    vertices_list = []
    for i in range(len(triangles_list)):
        vertices_list.append(
            vertices[np.sort(np.unique(triangles_list[i].flatten())) - 1]
        )

        t_shape = triangles_list[i].shape

        _, triangles_list[i] = np.unique(triangles_list[i], return_inverse=True)
        triangles_list[i] = triangles_list[i].reshape(t_shape)

    if simplify_f is not None:
        try:
            import open3d as o3d

            for id_, (v, t) in enumerate(zip(vertices_list, triangles_list)):
                mesh = o3d.geometry.TriangleMesh()

                mesh.vertices = o3d.utility.Vector3dVector(v)
                mesh.triangles = o3d.utility.Vector3iVector(t)

                voxel_size = (
                    max(mesh.get_max_bound() - mesh.get_min_bound()) / simplify_f
                )
                mesh = mesh.simplify_vertex_clustering(
                    voxel_size=voxel_size,
                    contraction=o3d.geometry.SimplificationContraction.Average,
                )
                vertices_list[id_] = np.array(mesh.vertices)
                triangles_list[id_] = np.array(mesh.triangles)

        except ModuleNotFoundError:
            pass
    return material_names, [gridbox, gridsize], vertices_list, triangles_list
