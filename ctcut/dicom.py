"""Scan, preview and export patient-space CT stacks."""

from collections import defaultdict
from collections.abc import Callable
from copy import deepcopy
from dataclasses import dataclass
from filecmp import cmp
from functools import lru_cache
from math import isfinite
from os import walk
from pathlib import Path
from struct import error as StructError
from tempfile import TemporaryDirectory
from uuid import uuid4
from zlib import error as ZlibError

import numpy as np
from pydicom import dcmread, dcmwrite
from pydicom.dataset import Dataset
from pydicom.errors import InvalidDicomError
from pydicom.pixels import apply_modality_lut, apply_windowing, get_decoder, pixel_array
from pydicom.uid import (
    CTImageStorage,
    DeflatedExplicitVRLittleEndian,
    ExplicitVRBigEndian,
    ExplicitVRLittleEndian,
    ImplicitVRLittleEndian,
    HTJ2K,
    HTJ2KLossless,
    HTJ2KLosslessRPCL,
    JPEG2000,
    JPEG2000Lossless,
    JPEGBaseline8Bit,
    JPEGExtended12Bit,
    JPEGLSLossless,
    JPEGLSNearLossless,
    JPEGLossless,
    JPEGLosslessSV1,
    MediaStorageDirectoryStorage,
    RLELossless,
    UID,
    generate_uid,
)
from pydicom.valuerep import format_number_as_ds

from ctcut import DicomError
from ctcut.enhanced import ENHANCED_CLASSES, EnhancedFrames
from ctcut.thickness import POSITION_TOLERANCE, Slab, StackGeometry, ThicknessPlan, ThicknessRange


TARGET_SIZE = 512
NATIVE_SYNTAXES = (ExplicitVRLittleEndian, ImplicitVRLittleEndian, ExplicitVRBigEndian)
GDCM_SYNTAXES = {
    JPEGLossless: "JPEG Lossless",
    JPEGLosslessSV1: "JPEG Lossless SV1",
    JPEGLSLossless: "JPEG-LS Lossless",
    JPEGLSNearLossless: "JPEG-LS Near Lossless",
    JPEG2000Lossless: "JPEG 2000 Lossless",
    JPEG2000: "JPEG 2000",
}
PYLIBJPEG_SYNTAXES = {
    JPEGBaseline8Bit: "JPEG Baseline",
    JPEGExtended12Bit: "JPEG Extended",
    HTJ2KLossless: "HTJ2K Lossless",
    HTJ2KLosslessRPCL: "HTJ2K Lossless RPCL",
    HTJ2K: "HTJ2K",
}
HEADER_TAGS = [
    "StudyInstanceUID", "StudyDate", "StudyTime", "SeriesInstanceUID",
    "SeriesNumber", "SeriesDescription", "SOPClassUID", "SOPInstanceUID",
    "Modality", "NumberOfFrames", "Rows", "Columns", "FrameOfReferenceUID",
    "ImageType", "ImagePositionPatient", "ImageOrientationPatient", "PixelSpacing",
    "SamplesPerPixel", "PhotometricInterpretation", "BitsAllocated", "BitsStored",
    "HighBit", "PixelRepresentation", "TemporalPositionIdentifier", "PixelPresentation",
    "ModalityLUTSequence", "RealWorldValueMappingSequence",
    "SliceThickness", "RescaleSlope", "RescaleIntercept", "RescaleType",
    "MultienergyCTAcquisition", "VolumetricProperties",
]


class Cancelled(Exception):
    """The user cancelled the background operation."""


@dataclass(frozen=True)
class Slice:
    path: Path
    uid: str
    syntax: UID
    enhanced: EnhancedFrames | None = None
    frame_index: int = 0


@dataclass(frozen=True)
class Series:
    study_uid: str
    study_date: str
    study_time: str
    uid: str
    number: str
    description: str
    dimensions: tuple[int, int] | None
    slices: tuple[Slice, ...]
    issue: str = ""
    supplemental_color: bool = False
    value_mapping: bool = False
    geometry: StackGeometry | None = None
    thickness_issue: str = ""

    @property
    def encodings(self) -> tuple[UID, ...]:
        return tuple(dict.fromkeys(item.syntax for item in self.slices))

    @property
    def resize_issue(self) -> str:
        if self.dimensions is None:
            return "缺少一致的图像尺寸。"
        rows, columns = self.dimensions
        if rows != columns:
            return "长方形序列支持原尺寸裁剪，降采样仅用于方形序列。"
        if rows < TARGET_SIZE:
            return "源图像小于 512×512，请按原分辨率导出。"
        if rows > TARGET_SIZE and (self.supplemental_color or self.value_mapping):
            return "序列含有补充色表或额外的像素值映射，仅可原分辨率导出。"
        return ""

    def thickness_range(self, first: int, last: int) -> ThicknessRange:
        if self.issue or self.thickness_issue:
            raise DicomError(self.issue or self.thickness_issue)
        if self.geometry is None:
            raise DicomError("缺少厚层重建需要的空间信息。")
        return ThicknessRange.from_stack(self.geometry, first, last)


@dataclass(frozen=True)
class ScanResult:
    series: tuple[Series, ...]
    unreadable: int


def encoding_name(syntax: UID) -> str:
    if syntax in NATIVE_SYNTAXES:
        return "未压缩"
    if syntax == RLELossless:
        return "RLE Lossless"
    if syntax == DeflatedExplicitVRLittleEndian:
        return "Deflate"
    return GDCM_SYNTAXES.get(syntax) or PYLIBJPEG_SYNTAXES.get(syntax) or str(syntax) or "编码未知"


def _pixel_decoders(syntax: UID) -> tuple[str, ...]:
    if syntax in NATIVE_SYNTAXES or syntax == DeflatedExplicitVRLittleEndian:
        return ("",)
    if not syntax:
        raise DicomError("缺少 DICOM 传输语法 UID，无法确定像素编码。")
    if syntax == RLELossless:
        preferred = ("pydicom",)
    elif syntax in PYLIBJPEG_SYNTAXES:
        preferred = ("pylibjpeg",)
    elif syntax in GDCM_SYNTAXES:
        preferred = ("gdcm", "pylibjpeg")
    else:
        raise DicomError(f"暂不支持 DICOM 编码 {syntax}。")
    installed = get_decoder(syntax).available_plugins
    plugins = tuple(name for name in preferred if name in installed)
    if not plugins:
        raise DicomError(f"{encoding_name(syntax)} 解码器无法加载，请使用完整的 CT-cut 安装包。")
    return plugins


def check_bundled_decoders() -> None:
    for syntax in (*GDCM_SYNTAXES, *PYLIBJPEG_SYNTAXES, RLELossless):
        plugins = _pixel_decoders(syntax)
        if syntax in GDCM_SYNTAXES and "gdcm" not in plugins:
            raise DicomError("安装包缺少 GDCM 解码器。")
    from pylibjpeg.utils import get_pixel_data_decoders

    registered = get_pixel_data_decoders(version=2)
    if any(not registered.get(uid) for uid in (*PYLIBJPEG_SYNTAXES, *GDCM_SYNTAXES)):
        raise DicomError("安装包缺少 JPEG 或 HTJ2K 解码插件。")


def _slice_header(path: Path, dataset: Dataset) -> Slice:
    return Slice(path, _text(dataset, "SOPInstanceUID"),
                 dataset.file_meta.get("TransferSyntaxUID") or UID(""))


def _vector(dataset: Dataset, field: str, length: int) -> np.ndarray:
    try:
        values = np.asarray(dataset.get(field), dtype=np.float64)
        if values.shape == (length,) and np.isfinite(values).all():
            return values
    except (ValueError, TypeError):
        pass
    raise DicomError("缺少或无法读取空间信息 " + field)


def _text(dataset: Dataset, key: str) -> str:
    return str(dataset.get(key) or "")


def _identify_native_syntax(dataset: Dataset, length: int) -> None:
    """Recover a missing transfer syntax only for exact, defined-length native CT pixels."""
    rows, columns = dataset.get("Rows"), dataset.get("Columns")
    bits, samples = dataset.get("BitsAllocated"), dataset.get("SamplesPerPixel")
    if not rows or not columns or bits not in (8, 16) or samples != 1:
        return
    expected = rows * columns * int(dataset.get("NumberOfFrames", 1)) * (bits // 8)
    if length != expected + expected % 2 or length == 0xFFFFFFFF:
        return
    implicit, little = dataset.original_encoding
    if little is True:
        dataset.file_meta.TransferSyntaxUID = ImplicitVRLittleEndian if implicit else ExplicitVRLittleEndian
    elif little is False and implicit is False:
        dataset.file_meta.TransferSyntaxUID = ExplicitVRBigEndian


def _scan_header(path: Path) -> Dataset | None:
    with path.open("rb") as handle:
        prefix = handle.read(132)
        # Raw image datasets commonly begin with group 0008. Check identity and pixel layout below.
        if prefix[128:] != b"DICM" and prefix[:2] not in (b"\x02\x00", b"\x08\x00", b"\x00\x08"):
            return None
        handle.seek(0)
        header = dcmread(handle, force=True, stop_before_pixels=True, specific_tags=HEADER_TAGS)
        sop = header.get("SOPClassUID")
        if sop in ENHANCED_CLASSES:
            handle.seek(0)
            header = dcmread(handle, force=True, stop_before_pixels=True)
        if sop in (CTImageStorage, *ENHANCED_CLASSES) and not header.file_meta.get("TransferSyntaxUID"):
            implicit, little = header.original_encoding
            order = "little" if little else "big"
            element = handle.read(8 if implicit else 12)
            if (element[:4] == (b"\xe0\x7f\x10\x00" if little else b"\x7f\xe0\x00\x10")
                    and len(element) == (8 if implicit else 12)
                    and (implicit or element[4:6] in (b"OB", b"OW", b"UN"))):
                _identify_native_syntax(header, int.from_bytes(element[-4:], order))
        return header


def scan_folder(
    folder: Path,
    check_cancel: Callable[[], None] = lambda: None,
    progress: Callable[[int], None] = lambda count: None,
) -> ScanResult:
    groups = defaultdict(list)
    unreadable = 0
    if not folder.is_dir():
        raise DicomError("无法打开所选文件夹。")

    def scan_error(error: OSError) -> None:
        nonlocal unreadable
        unreadable += 1

    for parent, dirs, files in walk(folder, onerror=scan_error):
        dirs[:] = sorted(name for name in dirs if not (Path(parent) / name).is_junction())
        for name in sorted(files):
            check_cancel()
            path = Path(parent) / name
            if name.upper() == "DICOMDIR" or path.is_symlink() or not path.is_file():
                continue
            try:
                header = _scan_header(path)
            except (OSError, InvalidDicomError, ValueError, EOFError, NotImplementedError, StructError, ZlibError):
                unreadable += 1
                continue
            if header is None or header.file_meta.get("MediaStorageSOPClassUID") == MediaStorageDirectoryStorage:
                continue
            if header.get("Modality") != "CT" and header.get("SOPClassUID") not in (CTImageStorage, *ENHANCED_CLASSES):
                continue
            study, series = _text(header, "StudyInstanceUID"), _text(header, "SeriesInstanceUID")
            if not study or not series:
                unreadable += 1
                continue
            entries = groups[study, series]
            entries.append((path, header))
            if len(entries) == 1:
                progress(len(groups))

    result = []
    for entries in groups.values():
        check_cancel()
        result.extend(_build_series(entries, check_cancel))
    check_cancel()
    return ScanResult(tuple(sorted(result, key=lambda s: (
        s.study_date, s.study_time, s.study_uid, s.number.zfill(12), s.uid
    ))), unreadable)


def _build_series(
    entries: list[tuple[Path, Dataset]], check_cancel: Callable[[], None],
) -> list[Series]:
    first = entries[0][1]
    issue = ""
    unique = {}
    for path, d in entries:
        check_cancel()
        uid = _text(d, "SOPInstanceUID")
        if not uid:
            issue = "缺少 DICOM 实例 UID。"
            break
        if uid in unique:
            previous, _ = unique[uid]
            try:
                identical = cmp(previous, path, shallow=False)
            except OSError:
                identical = False
            if not identical:
                issue = "重复实例 UID 对应的文件内容不一致。"
                break
        else:
            unique[uid] = (path, d)
    def series_result(planes, error: str, *, ordered=(), geometry=None, suffix: str = "") -> Series:
        sizes = {(d.get("Rows"), d.get("Columns")) for _, d in planes}
        shape = next(iter(sizes)) if len(sizes) == 1 else None
        palette = any(d.get("PixelPresentation") in ("COLOR", "MIXED") for _, d in planes)
        mapped = any("RealWorldValueMappingSequence" in d or "ModalityLUTSequence" in d for _, d in planes)
        thickness_issue = ""
        if not error:
            try:
                for _, plane in planes:
                    check_cancel()
                    _thickness_calibration(plane)
            except DicomError as exc:
                thickness_issue = str(exc)
        return Series(
            _text(first, "StudyInstanceUID"), _text(first, "StudyDate"), _text(first, "StudyTime"),
            _text(first, "SeriesInstanceUID"), _text(first, "SeriesNumber"),
            (_text(first, "SeriesDescription") or ("未命名序列" if suffix else "")) + suffix,
            shape if shape and all(shape) else None, ordered or tuple(item for item, _ in planes),
            error, palette, mapped, geometry, thickness_issue,
        )

    available = [(_slice_header(p, d), d) for p, d in (entries if issue else unique.values())]
    if issue:
        return [series_result(available, issue)]

    volumes = defaultdict(list)
    try:
        if len({d.get("SOPClassUID") for _, d in unique.values()}) != 1:
            raise DicomError("同一序列内混用了不同的 DICOM 对象类型。")
        for item, d in available:
            path = item.path
            if d.get("SOPClassUID") in ENHANCED_CLASSES:
                source = EnhancedFrames.from_header(d, path)
                for index in range(len(source.frames)):
                    check_cancel()
                    frame_slice = Slice(path, item.uid, item.syntax, source, index)
                    volumes[source.scope, source.volume_key(index)].append((frame_slice, source.plane(index)))
            elif d.get("SOPClassUID") == CTImageStorage and int(d.get("NumberOfFrames", 1)) == 1:
                phase = _text(d, "TemporalPositionIdentifier")
                key = (("TemporalPositionIdentifier", phase),) if phase else ()
                volumes[(), key].append((item, d))
            else:
                raise DicomError("此对象不是受支持的常规 CT 或增强型 CT 图像。")
        definitions = defaultdict(set)
        for scope, key in volumes:
            definitions[scope].add(tuple(axis for axis, _ in key))
        if any(len(forms) > 1 for forms in definitions.values()):
            raise DicomError("序列内的时相或帧维度定义不一致，无法区分体积。")
    except DicomError as exc:
        return [series_result(available, str(exc))]
    except (ValueError, TypeError, AttributeError, KeyError, IndexError, OSError):
        return [series_result(available, "无法读取 CT 帧数或功能组信息。")]

    result = []
    for number, ((_, key), planes) in enumerate(volumes.items(), 1):
        items = tuple(item for item, _ in planes)
        error = ""
        geometry = None
        try:
            items, geometry = _order_slices(planes, check_cancel)
            errors = []
            encodings = dict.fromkeys(item.syntax for item in items)
            for syntax in encodings:
                try:
                    _pixel_decoders(syntax)
                except DicomError as exc:
                    errors.append(str(exc))
            if len(errors) == len(encodings):
                error = " ".join(errors)
        except DicomError as exc:
            error = str(exc)
        except (ValueError, TypeError, AttributeError, KeyError):
            error = "无法读取 CT 像素布局或空间信息。"
        suffix = ""
        if len(volumes) > 1:
            labels = {"StackID": "堆栈", "TemporalPositionIndex": "时相", "TemporalPositionIdentifier": "时相"}
            parts = []
            for axis, value in key:
                name = axis[0] if isinstance(axis, tuple) else axis
                parts.append(f"{labels.get(name, name)} {value}")
            if len(definitions) > 1 or not parts:
                parts.insert(0, f"体积 {number}")
            suffix = " · " + " / ".join(parts)
        result.append(series_result(planes, error, ordered=items, geometry=geometry, suffix=suffix))
    return result


def _order_slices(
    entries: list[tuple[Slice, Dataset]],
    check_cancel: Callable[[], None],
) -> tuple[tuple[Slice, ...], StackGeometry]:
    first = entries[0][1]
    if any("LOCALIZER" in (d.get("ImageType") or ()) for _, d in entries):
        raise DicomError("定位像不参与裁剪和导出。")
    shape = (first.get("Rows"), first.get("Columns"))
    if not all(shape) or any((d.get("Rows"), d.get("Columns")) != shape for _, d in entries):
        raise DicomError("序列内切片尺寸缺失或不一致。")
    frame = first.get("FrameOfReferenceUID")
    if not frame or any(d.get("FrameOfReferenceUID") != frame for _, d in entries):
        raise DicomError("缺少或混用了空间参考坐标系。")

    orientation = _vector(first, "ImageOrientationPatient", 6)
    row, column = orientation[:3], orientation[3:]
    if not np.allclose([np.linalg.norm(row), np.linalg.norm(column), row @ column],
                       [1, 1, 0], atol=1e-4, rtol=0):
        raise DicomError("图像方向不是有效的正交坐标。")
    normal = np.cross(row, column)
    spacing = _vector(first, "PixelSpacing", 2)
    if (spacing <= 0).any():
        raise DicomError("像素间距必须大于零。")

    positions = []
    for item, d in entries:
        check_cancel()
        bits = d.get("BitsStored") or 0
        allocated = d.get("BitsAllocated")
        if (d.get("SamplesPerPixel") != 1 or allocated not in (8, 16)
                or not 1 <= bits <= allocated or d.get("HighBit") != bits - 1
                or d.get("PixelRepresentation") not in (0, 1)
                or d.get("PhotometricInterpretation") not in ("MONOCHROME1", "MONOCHROME2")):
            raise DicomError("仅支持 8 位或 16 位单通道灰度 CT。")
        if not np.allclose(_vector(d, "ImageOrientationPatient", 6), orientation, atol=1e-4, rtol=0):
            raise DicomError("序列内切片方向不一致。")
        if not np.allclose(_vector(d, "PixelSpacing", 2), spacing, atol=1e-5, rtol=0):
            raise DicomError("序列内像素间距不一致。")
        position = _vector(d, "ImagePositionPatient", 3)
        positions.append((float(position @ normal), item, tuple(position.tolist()), _source_thickness(d)))
    positions.sort(key=lambda item: item[0])
    if any(b[0] - a[0] < 1e-4 for a, b in zip(positions, positions[1:])):
        raise DicomError("存在空间位置重叠的切片，无法确定唯一层序。")
    geometry = StackGeometry(
        tuple(entry[2] for entry in positions), tuple(orientation.tolist()), tuple(spacing.tolist()),
        tuple(entry[3] for entry in positions), str(frame),
    )
    return tuple(entry[1] for entry in positions), geometry


def _source_thickness(dataset: Dataset) -> float:
    try:
        return float(dataset.get("SliceThickness"))
    except (TypeError, ValueError):
        return float("nan")


def _thickness_calibration(dataset: Dataset) -> tuple[float, float]:
    if ("ModalityLUTSequence" in dataset or "RealWorldValueMappingSequence" in dataset
            or dataset.get("PixelPresentation") in ("COLOR", "MIXED")
            or dataset.get("MultienergyCTAcquisition") == "YES"
            or _text(dataset, "RescaleType").strip().upper() not in ("", "HU")):
        raise DicomError("厚层重建需要线性 HU 标定的灰度 CT。")
    if dataset.get("VolumetricProperties") in ("SAMPLED", "DISTORTED"):
        raise DicomError("厚层重建需要原始体积切片，所选序列含投影或变形图像。")
    try:
        slope = float(dataset.get("RescaleSlope"))
        intercept = float(dataset.get("RescaleIntercept"))
    except (TypeError, ValueError) as exc:
        raise DicomError("厚层重建需要有效的 HU 转换参数。") from exc
    if not isfinite(slope) or slope == 0 or not isfinite(intercept):
        raise DicomError("厚层重建需要有效的 HU 转换参数。")
    return slope, intercept


def _read_source(path: Path) -> Dataset:
    dataset = dcmread(path, force=True)
    if not dataset.file_meta.get("TransferSyntaxUID") and "PixelData" in dataset:
        element = dataset["PixelData"]
        if not element.is_undefined_length:
            _identify_native_syntax(dataset, len(element.value))
    return dataset


def _read_slice(item: Slice, read_deflated: Callable = _read_source) -> tuple[Dataset, np.ndarray]:
    plugins = _pixel_decoders(item.syntax)
    source = item.enhanced
    try:
        if source is not None:
            stat = item.path.stat()
            if (stat.st_size, stat.st_mtime_ns) != source.signature:
                raise DicomError("多帧文件已变更，请重新扫描来源文件夹。")
            dataset = source.plane(item.frame_index, full=True)
        else:
            dataset = _read_source(item.path)
        if dataset.get("SOPInstanceUID") != item.uid or dataset.file_meta.get("TransferSyntaxUID") != item.syntax:
            raise DicomError("切片或编码已变更，请重新扫描来源文件夹。")
        shape = (int(dataset.Rows), int(dataset.Columns))
        if source is None and plugins == ("",):
            length = shape[0] * shape[1] * (int(dataset.BitsAllocated) // 8)
            if len(dataset.PixelData) != length + length % 2:
                raise DicomError("切片的像素数据长度与图像尺寸不符。")
    except (OSError, EOFError, InvalidDicomError, ValueError, TypeError, AttributeError, StructError, ZlibError) as exc:
        raise DicomError("切片无法读取或文件头不完整。") from exc

    origin = dataset
    index = None
    if source is not None:
        # Deflate wraps the whole dataset. All other syntaxes allow indexed file reads.
        try:
            origin = read_deflated(item.path) if item.syntax == DeflatedExplicitVRLittleEndian else item.path
        except (OSError, EOFError, InvalidDicomError, ValueError, StructError, ZlibError) as exc:
            raise DicomError("多帧文件无法读取，请重新扫描来源文件夹。") from exc
        index = item.frame_index
    for plugin in plugins:
        try:
            pixels = pixel_array(origin, index=index, raw=True, decoding_plugin=plugin,
                                 transfer_syntax_uid=item.syntax)
            if pixels.shape != shape or not pixels.size:
                raise DicomError("解码得到的图像尺寸与文件头不符。")
            if plugin:
                signed = dataset.PixelRepresentation == 1
                limit = 1 << (int(dataset.BitsStored) - signed)
                if (pixels.dtype.kind != ("i" if signed else "u")
                        or pixels.min() < (-limit if signed else 0) or pixels.max() >= limit):
                    raise DicomError(f"{encoding_name(item.syntax)} 解码得到的像素值与文件头不符。")
        except DicomError as exc:
            error = exc
        except (OSError, ValueError, TypeError, RuntimeError, AttributeError, EOFError, IndexError,
                KeyError, StructError, ZlibError) as exc:
            error = DicomError(f"{encoding_name(item.syntax)} 像素数据解码失败。")
            error.__cause__ = exc
        else:
            return dataset, pixels
    raise error


def _padding_mask(dataset: Dataset, pixels: np.ndarray) -> np.ndarray | None:
    value = dataset.get("PixelPaddingValue")
    if value is None:
        return None
    low, high = sorted((int(value), int(dataset.get("PixelPaddingRangeLimit", value))))
    return (pixels >= low) & (pixels <= high)


def preview_slice(item: Slice) -> tuple[np.ndarray, np.ndarray]:
    dataset, pixels = _read_slice(item)
    units = np.asarray(apply_modality_lut(pixels, dataset), dtype=np.float64)
    if "WindowCenter" in dataset and "WindowWidth" in dataset:
        windowed = apply_windowing(units, dataset)
        levels = (1 << int(dataset.BitsStored)) - 1
        slope = float(dataset.get("RescaleSlope", 1))
        minimum = -(1 << (int(dataset.BitsStored) - 1)) if dataset.PixelRepresentation else 0
        minimum = minimum * slope + float(dataset.get("RescaleIntercept", 0))
        if levels * slope != 0:
            image = (windowed - minimum) / (levels * slope)
        else:
            image = (units + 400) / 1600
    else:
        image = (units + 400) / 1600
    if dataset.PhotometricInterpretation == "MONOCHROME1":
        image = 1 - image
    padding = _padding_mask(dataset, pixels)
    if padding is not None:
        image[padding] = 0
    spacing = _vector(dataset, "PixelSpacing", 2)
    if (spacing <= 0).any():
        raise DicomError("像素间距必须大于零。")
    display = np.ascontiguousarray(np.clip(image * 255, 0, 255).astype(np.uint8))
    return display, spacing


def _area_axis(values: np.ndarray, target: int, axis: int) -> np.ndarray:
    ordered = np.moveaxis(values, axis, -1)
    length = ordered.shape[-1]
    indices, fractions = np.divmod(np.arange(target + 1) * length, target)
    integral = np.concatenate(
        (np.zeros((*ordered.shape[:-1], 1)), np.cumsum(ordered, axis=-1, dtype=np.float64)),
        axis=-1,
    )
    integral_edges = integral[..., indices] + (
        ordered[..., np.minimum(indices, length - 1)] * (fractions / target)
    )
    return np.moveaxis(np.diff(integral_edges, axis=-1) * (target / length), -1, axis)


def _area_resize(pixels: np.ndarray, size: int) -> np.ndarray:
    return _area_axis(_area_axis(pixels, size, 1), size, 0)


def _resize_slice(dataset: Dataset, pixels: np.ndarray) -> None:
    if "ModalityLUTSequence" in dataset or "RealWorldValueMappingSequence" in dataset:
        raise DicomError("切片含有额外的像素值映射，仅可原分辨率导出。")
    padding = _padding_mask(dataset, pixels)
    weights = None
    if padding is not None and padding.any():
        weights = _area_resize(~padding, TARGET_SIZE)
        resized = np.full(weights.shape, int(dataset.PixelPaddingValue), dtype=np.float64)
        np.divide(_area_resize(np.where(padding, 0, pixels), TARGET_SIZE),
                  weights, out=resized, where=weights > 0)
    else:
        resized = _area_resize(pixels, TARGET_SIZE)
    resized = np.rint(resized)
    if padding is not None:
        collisions = _padding_mask(dataset, resized)
        if weights is not None:
            collisions &= weights > 0
        if collisions.any():
            raise DicomError("降采样后像素与原图填充值冲突，仅可原分辨率导出。")

    original_spacing = _vector(dataset, "PixelSpacing", 2)
    new_spacing = original_spacing * (np.array(pixels.shape) / TARGET_SIZE)
    orientation = _vector(dataset, "ImageOrientationPatient", 6)
    position = _vector(dataset, "ImagePositionPatient", 3)
    shift = (new_spacing - original_spacing) / 2
    position = position + shift[1] * orientation[:3] + shift[0] * orientation[3:]
    dataset.PixelSpacing = [format_number_as_ds(float(v)) for v in new_spacing]
    dataset.ImagePositionPatient = [format_number_as_ds(float(v)) for v in position]
    dataset.Rows = dataset.Columns = TARGET_SIZE

    _set_native_pixels(dataset, resized)
    _discard_stale_pixel_attributes(dataset)


def _discard_stale_pixel_attributes(dataset: Dataset) -> None:
    # These optional attributes may describe the old pixel grid or pixel extrema.
    for keyword in (
        "SmallestImagePixelValue", "LargestImagePixelValue", "SmallestPixelValueInSeries",
        "LargestPixelValueInSeries", "IconImageSequence", "GraphicAnnotationSequence",
        "DisplayedAreaSelectionSequence", "PixelAspectRatio",
    ):
        if keyword in dataset:
            del dataset[keyword]
    for tag in tuple(dataset.keys()):
        if 0x6000 <= tag.group <= 0x60FF or 0x5000 <= tag.group <= 0x50FF:
            del dataset[tag]
    dataset.remove_private_tags()


def _set_native_pixels(dataset: Dataset, pixels: np.ndarray) -> None:
    syntax = dataset.file_meta.TransferSyntaxUID
    if dataset.BitsAllocated == 8:
        # Expand vendor 8-bit images to the conventional CT container without rescaling.
        dataset.BitsAllocated, dataset.BitsStored, dataset.HighBit = 16, 12, 11
    if syntax not in NATIVE_SYNTAXES:
        dataset.file_meta.TransferSyntaxUID = ExplicitVRLittleEndian
        for keyword in ("ExtendedOffsetTable", "ExtendedOffsetTableLengths", "EncapsulatedPixelDataValueTotalLength"):
            if keyword in dataset:
                del dataset[keyword]
    endian = ">" if syntax == ExplicitVRBigEndian else "<"
    dtype = np.dtype(endian + ("i2" if dataset.PixelRepresentation else "u2"))
    dataset.PixelData = pixels.astype(dtype, copy=False).tobytes()
    pixel_data = dataset["PixelData"]
    pixel_data.VR = "OW"
    pixel_data.is_undefined_length = False


def _read_thickness_source(
    series: Series, index: int, read_deflated: Callable[[Path], Dataset],
) -> tuple[Dataset, np.ndarray]:
    dataset, pixels = _read_slice(series.slices[index], read_deflated)
    geometry = series.geometry
    thickness = _source_thickness(dataset)
    if (pixels.shape != series.dimensions
            or dataset.get("FrameOfReferenceUID") != geometry.frame_of_reference_uid
            or not np.allclose(_vector(dataset, "ImagePositionPatient", 3), geometry.positions[index],
                               atol=POSITION_TOLERANCE, rtol=0)
            or not np.allclose(_vector(dataset, "ImageOrientationPatient", 6), geometry.orientation,
                               atol=1e-4, rtol=0)
            or not np.allclose(_vector(dataset, "PixelSpacing", 2), geometry.pixel_spacing,
                               atol=1e-5, rtol=0)
            or not isfinite(thickness) or abs(thickness - geometry.thicknesses[index]) > POSITION_TOLERANCE):
        raise DicomError(f"源第 {index + 1} 层的空间信息已变更，请重新扫描。")
    return dataset, pixels


def _average_slab(
    series: Series, slab: Slab, plan: ThicknessPlan,
    read: Callable[[int], tuple[Dataset, np.ndarray]], check_cancel: Callable[[], None],
) -> tuple[Dataset, np.ndarray]:
    first_index, _ = slab.weights[0]
    reference, _ = read(first_index)
    dataset = deepcopy(reference)
    reference_slope, reference_intercept = _thickness_calibration(reference)
    weighted = np.zeros(series.dimensions, dtype=np.float64)
    weights = np.zeros_like(weighted)
    lossy = None
    for index, width in slab.weights:
        check_cancel()
        source, pixels = read(index)
        slope, intercept = _thickness_calibration(source)
        # Convert to the output slice's stored-value scale before mixing.
        normalized = pixels.astype(np.float64) * (slope / reference_slope)
        normalized += (intercept - reference_intercept) / reference_slope
        padding = _padding_mask(source, pixels)
        if padding is None:
            weights += width
        else:
            normalized[padding] = 0
            weights[~padding] += width
        weighted += width * normalized
        syntax = series.slices[index].syntax
        if lossy is None and (source.get("LossyImageCompression") == "01"
                              or syntax in (JPEGBaseline8Bit, JPEGExtended12Bit)):
            lossy = source, syntax

    valid = weights > 0
    pixels = np.full_like(weighted, int(dataset.get("PixelPaddingValue", 0)))
    np.divide(weighted, weights, out=pixels, where=valid)
    np.rint(pixels, out=pixels)
    signed = int(dataset.PixelRepresentation)
    bits = 12 if dataset.BitsAllocated == 8 else int(dataset.BitsStored)
    limit = 1 << (bits - signed)
    if not np.isfinite(pixels).all() or pixels.min() < (-limit if signed else 0) or pixels.max() >= limit:
        raise DicomError("厚层平均结果超出输出像素范围，请检查源切片的 HU 转换参数。")
    padding = _padding_mask(dataset, pixels)
    if padding is not None and (valid & padding).any():
        raise DicomError("厚层平均结果与原图填充值冲突。")

    dataset.ImagePositionPatient = [format_number_as_ds(v) for v in slab.position]
    dataset.SliceThickness = format_number_as_ds(plan.thickness)
    dataset.RescaleType = "HU"
    dataset.pop("SliceLocation", None)
    dataset.pop("SpacingBetweenSlices", None)
    if plan.spacing is not None:
        dataset.SpacingBetweenSlices = format_number_as_ds(plan.spacing)
    if lossy is not None:
        lossy_source, lossy_syntax = lossy
        dataset.LossyImageCompression = "01"
        for key in ("LossyImageCompressionRatio", "LossyImageCompressionMethod"):
            if key in lossy_source:
                dataset.add(deepcopy(lossy_source[key]))
        if lossy_syntax in (JPEGBaseline8Bit, JPEGExtended12Bit) and "LossyImageCompressionMethod" not in dataset:
            dataset.LossyImageCompressionMethod = "ISO_10918_1"
    _discard_stale_pixel_attributes(dataset)
    return dataset, pixels


def export_series(
    series: Series,
    first: int,
    last: int,
    resize: bool,
    destination: Path,
    check_cancel: Callable[[], None] = lambda: None,
    progress: Callable[[int, int], None] = lambda done, total: None,
    *,
    thickness: float | None = None,
) -> Path:
    """Export an inclusive range of one-based slice numbers, optionally as thicker slabs."""
    if series.issue:
        raise DicomError(series.issue)
    if not 1 <= first <= last <= len(series.slices):
        raise DicomError("起止层号超出范围。")
    if resize and series.resize_issue:
        raise DicomError(series.resize_issue)
    if not destination.is_dir():
        raise DicomError("导出位置已不存在。")

    output = destination / f"CT-cut-{uuid4().hex[:12]}"
    uid = generate_uid()
    dimension_uid = generate_uid() if series.slices[0].enhanced is not None else ""
    read_deflated = lru_cache(maxsize=1)(_read_source)
    if thickness is None:
        total = last - first + 1
        layers = ((item, None) for item in series.slices[first - 1:last])
    else:
        plan = series.thickness_range(first, last).plan(thickness)
        total = plan.count
        layers = ((series.slices[slab.weights[0][0]], slab) for slab in plan.slabs())
        read_thin = lru_cache(maxsize=2)(lambda index: _read_thickness_source(series, index, read_deflated))
    with TemporaryDirectory(prefix=".ct-cut-", dir=destination) as staging:
        work = Path(staging)
        for number, (item, slab) in enumerate(layers, 1):
            check_cancel()
            label = f"输出第 {number} 层" if slab is not None else f"第 {first + number - 1} 层"
            try:
                if slab is None:
                    dataset, pixels = _read_slice(item, read_deflated)
                    sources = (item,)
                else:
                    dataset, pixels = _average_slab(series, slab, plan, read_thin, check_cancel)
                    sources = tuple(series.slices[index] for index, _ in slab.weights)
                if pixels.shape != series.dimensions:
                    raise DicomError("图像尺寸已变更，请重新扫描。")
                resized = resize and pixels.shape != (TARGET_SIZE, TARGET_SIZE)
                decoded = item.syntax not in NATIVE_SYNTAXES
                if resized:
                    _resize_slice(dataset, pixels)
                elif slab is not None or decoded or item.enhanced is not None or dataset.BitsAllocated == 8:
                    _set_native_pixels(dataset, pixels)
                _mark_derived(dataset, uid, number, resized, decoded, sources, thickness)
                if item.enhanced is not None:
                    item.enhanced.finish_output(
                        dataset, item.frame_index, number, dimension_uid, resized, thickened=slab is not None,
                    )
                if item.syntax in (JPEGBaseline8Bit, JPEGExtended12Bit):
                    dataset.LossyImageCompression = "01"
                    if "LossyImageCompressionMethod" not in dataset:
                        dataset.LossyImageCompressionMethod = "ISO_10918_1"
                dcmwrite(work / f"IM{number:06d}.dcm", dataset, enforce_file_format=True)
            except DicomError as exc:
                raise DicomError(f"{label}导出失败。{exc}") from exc
            except (OSError, ValueError, TypeError, OverflowError) as exc:
                raise DicomError(f"{label}导出失败，请检查文件与磁盘空间。") from exc
            progress(number, total)
        check_cancel()
        if output.exists():
            raise DicomError("结果目录已存在，请重试导出。")
        work.rename(output)
    return output


def _mark_derived(
    dataset: Dataset, series_uid: str, number: int, resized: bool, decoded: bool,
    sources: tuple[Slice, ...], thickness: float | None,
) -> None:
    references = []
    for source in sources:
        reference = Dataset()
        reference.ReferencedSOPClassUID = dataset.SOPClassUID
        reference.ReferencedSOPInstanceUID = source.uid
        if source.enhanced is not None:
            reference.ReferencedFrameNumber = source.frame_index + 1
        references.append(reference)
    dataset.SourceImageSequence = references
    dataset.SeriesInstanceUID = series_uid
    dataset.SOPInstanceUID = generate_uid()
    dataset.file_meta.MediaStorageSOPClassUID = dataset.SOPClassUID
    dataset.file_meta.MediaStorageSOPInstanceUID = dataset.SOPInstanceUID
    for keyword in ("ImplementationClassUID", "ImplementationVersionName"):
        if keyword in dataset.file_meta:
            del dataset.file_meta[keyword]
    dataset.InstanceNumber = number
    source_type = dataset.get("ImageType") or ()
    image_type = [source_type] if isinstance(source_type, str) else list(source_type)
    dataset.ImageType = ["DERIVED", "SECONDARY", *(image_type[2:] or ["OTHER"])]
    operation = "512x512" if resized else "Crop"
    if thickness is not None:
        operation = f"Slab {thickness:g}mm"
        derivation = f"{thickness:g} mm slabs from slice-direction overlap-weighted averaging in HU."
        if resized:
            derivation += " In-plane area-average downsampling to 512 x 512."
        mean = Dataset()
        mean.CodeValue, mean.CodingSchemeDesignator, mean.CodeMeaning = "113049", "DCM", "Pixel by pixel mean"
        dataset.DerivationCodeSequence = [mean]
    elif resized:
        derivation = "slice range and in-plane area-average downsampling to 512 x 512."
    elif decoded:
        derivation = "selected slice range with decoded pixel values."
    else:
        derivation = "selected slice range with original pixel data."
    dataset.SeriesDescription = f"CT-cut {operation} {dataset.get('SeriesDescription', '')}".strip()[:64]
    dataset.DerivationDescription = f"CT-cut: {derivation}"
    for keyword in ("DigitalSignaturesSequence", "MACParametersSequence", "DataSetTrailingPadding"):
        if keyword in dataset:
            del dataset[keyword]
