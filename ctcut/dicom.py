"""Scan, preview and export conventional single-frame CT series."""

from collections import defaultdict
from collections.abc import Callable
from dataclasses import dataclass
from filecmp import cmp
from os import walk
from pathlib import Path
from tempfile import TemporaryDirectory
from uuid import uuid4

import numpy as np
from pydicom import dcmread, dcmwrite
from pydicom.dataset import Dataset
from pydicom.errors import InvalidDicomError
from pydicom.pixels import apply_modality_lut, apply_windowing
from pydicom.uid import (
    CTImageStorage,
    ExplicitVRBigEndian,
    ExplicitVRLittleEndian,
    ImplicitVRLittleEndian,
    MediaStorageDirectoryStorage,
    generate_uid,
)
from pydicom.valuerep import format_number_as_ds


TARGET_SIZE = 512
NATIVE_SYNTAXES = (ExplicitVRLittleEndian, ImplicitVRLittleEndian, ExplicitVRBigEndian)
HEADER_TAGS = [
    "StudyInstanceUID", "StudyDate", "StudyTime", "SeriesInstanceUID",
    "SeriesNumber", "SeriesDescription", "SOPClassUID", "SOPInstanceUID",
    "Modality", "NumberOfFrames", "Rows", "Columns", "FrameOfReferenceUID",
    "ImageType", "ImagePositionPatient", "ImageOrientationPatient", "PixelSpacing",
    "SamplesPerPixel", "PhotometricInterpretation", "BitsAllocated", "BitsStored",
    "HighBit", "PixelRepresentation",
]


class DicomError(Exception):
    """An actionable error for the desktop UI."""


class Cancelled(Exception):
    """The user cancelled the background operation."""


@dataclass(frozen=True)
class Slice:
    path: Path
    uid: str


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


@dataclass(frozen=True)
class ScanResult:
    series: tuple[Series, ...]
    unreadable: int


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


def _scan_header(path: Path) -> Dataset | None:
    with path.open("rb") as handle:
        handle.seek(128)
        if handle.read(4) != b"DICM":
            return None
        handle.seek(0)
        return dcmread(handle, stop_before_pixels=True, specific_tags=HEADER_TAGS)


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
            except (OSError, InvalidDicomError, ValueError, EOFError, NotImplementedError):
                unreadable += 1
                continue
            if header is None or header.file_meta.get("MediaStorageSOPClassUID") == MediaStorageDirectoryStorage:
                continue
            if header.get("Modality") != "CT" and header.get("SOPClassUID") != CTImageStorage:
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
        result.append(_build_series(entries, check_cancel))
    check_cancel()
    return ScanResult(tuple(sorted(result, key=lambda s: (
        s.study_date, s.study_time, s.study_uid, s.number.zfill(12), s.uid
    ))), unreadable)


def _build_series(
    entries: list[tuple[Path, Dataset]], check_cancel: Callable[[], None],
) -> Series:
    first = entries[0][1]
    dimensions = {(d.get("Rows"), d.get("Columns")) for _, d in entries}
    shape = next(iter(dimensions)) if len(dimensions) == 1 else None
    if shape and not all(shape):
        shape = None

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
    available = entries if issue else unique.values()
    slices = tuple(Slice(path, _text(d, "SOPInstanceUID")) for path, d in available)
    if not issue:
        try:
            slices = _order_slices(list(unique.values()), shape, check_cancel)
        except DicomError as exc:
            issue = str(exc)

    return Series(
        _text(first, "StudyInstanceUID"), _text(first, "StudyDate"), _text(first, "StudyTime"),
        _text(first, "SeriesInstanceUID"), _text(first, "SeriesNumber"), _text(first, "SeriesDescription"),
        shape, slices, issue,
    )


def _order_slices(
    entries: list[tuple[Path, Dataset]], shape: tuple[int, int] | None,
    check_cancel: Callable[[], None],
) -> tuple[Slice, ...]:
    first = entries[0][1]
    if any(d.get("SOPClassUID") != CTImageStorage or d.get("NumberOfFrames", 1) != 1 for _, d in entries):
        raise DicomError("仅支持常规单帧 CT。")
    if any("LOCALIZER" in d.get("ImageType", []) for _, d in entries):
        raise DicomError("定位像不参与裁剪和导出。")
    if shape is None or shape[0] != shape[1]:
        raise DicomError("仅支持尺寸一致的方形图像。")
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
    for path, d in entries:
        check_cancel()
        if d.file_meta.get("TransferSyntaxUID") not in NATIVE_SYNTAXES:
            raise DicomError("仅支持未压缩的 DICOM 像素数据。")
        bits = d.get("BitsStored") or 0
        if (d.get("SamplesPerPixel") != 1 or d.get("BitsAllocated") != 16
                or not 1 <= bits <= 16 or d.get("HighBit") != bits - 1
                or d.get("PixelRepresentation") not in (0, 1)
                or d.get("PhotometricInterpretation") not in ("MONOCHROME1", "MONOCHROME2")):
            raise DicomError("像素编码不是受支持的 16 位灰度 CT。")
        if not np.allclose(_vector(d, "ImageOrientationPatient", 6), orientation, atol=1e-4, rtol=0):
            raise DicomError("序列内切片方向不一致。")
        if not np.allclose(_vector(d, "PixelSpacing", 2), spacing, atol=1e-5, rtol=0):
            raise DicomError("序列内像素间距不一致。")
        position = _vector(d, "ImagePositionPatient", 3)
        positions.append((float(position @ normal), Slice(path, str(d.SOPInstanceUID))))
    positions.sort(key=lambda item: item[0])
    if any(b[0] - a[0] < 1e-4 for a, b in zip(positions, positions[1:])):
        raise DicomError("存在空间位置重叠的切片，无法确定唯一层序。")
    return tuple(item[1] for item in positions)


def _read_slice(item: Slice) -> tuple[Dataset, np.ndarray]:
    try:
        dataset = dcmread(item.path)
        if dataset.get("SOPInstanceUID") != item.uid:
            raise DicomError("切片已变更，请重新扫描来源文件夹。")
        syntax = dataset.file_meta.get("TransferSyntaxUID")
        if syntax not in NATIVE_SYNTAXES:
            raise DicomError("切片编码已变更，请重新扫描来源文件夹。")
        if len(dataset.PixelData) != int(dataset.Rows) * int(dataset.Columns) * 2:
            raise DicomError("切片的像素数据长度与图像尺寸不符。")
        pixels = dataset.pixel_array
    except DicomError:
        raise
    except (OSError, EOFError, InvalidDicomError, ValueError, RuntimeError, AttributeError) as exc:
        raise DicomError("切片无法读取或像素数据不完整。") from exc
    if pixels.ndim != 2:
        raise DicomError("切片不是单帧灰度图像。")
    return dataset, pixels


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

    endian = ">" if dataset.file_meta.TransferSyntaxUID == ExplicitVRBigEndian else "<"
    dtype = np.dtype(endian + ("i2" if dataset.PixelRepresentation else "u2"))
    dataset.PixelData = resized.astype(dtype).tobytes()
    dataset["PixelData"].VR = "OW"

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


def export_series(
    series: Series,
    first: int,
    last: int,
    resize: bool,
    destination: Path,
    check_cancel: Callable[[], None] = lambda: None,
    progress: Callable[[int, int], None] = lambda done, total: None,
) -> Path:
    """Export an inclusive range of one-based slice numbers."""
    if series.issue:
        raise DicomError(series.issue)
    if not 1 <= first <= last <= len(series.slices):
        raise DicomError("起止层号超出范围。")
    if resize and (series.dimensions is None or series.dimensions[0] < TARGET_SIZE):
        raise DicomError("源图像小于 512×512，请按原分辨率导出。")
    if not destination.is_dir():
        raise DicomError("导出位置已不存在。")

    output = destination / f"CT-cut-{uuid4().hex[:12]}"
    uid = generate_uid()
    total = last - first + 1
    with TemporaryDirectory(prefix=".ct-cut-", dir=destination) as staging:
        work = Path(staging)
        for number, item in enumerate(series.slices[first - 1:last], 1):
            check_cancel()
            try:
                dataset, pixels = _read_slice(item)
                if pixels.shape != series.dimensions:
                    raise DicomError("图像尺寸已变更，请重新扫描。")
                resized = resize and pixels.shape != (TARGET_SIZE, TARGET_SIZE)
                if resized:
                    _resize_slice(dataset, pixels)
                _mark_derived(dataset, uid, number, resized)
                dcmwrite(work / f"IM{number:06d}.dcm", dataset, enforce_file_format=True)
            except DicomError as exc:
                raise DicomError(f"第 {first + number - 1} 层导出失败。{exc}") from exc
            except (OSError, ValueError, TypeError, OverflowError) as exc:
                raise DicomError(f"第 {first + number - 1} 层导出失败，请检查文件与磁盘空间。") from exc
            progress(number, total)
        check_cancel()
        if output.exists():
            raise DicomError("结果目录已存在，请重试导出。")
        work.rename(output)
    return output


def _mark_derived(dataset: Dataset, series_uid: str, number: int, resized: bool) -> None:
    reference = Dataset()
    reference.ReferencedSOPClassUID = dataset.SOPClassUID
    reference.ReferencedSOPInstanceUID = dataset.SOPInstanceUID
    dataset.SourceImageSequence = [reference]
    dataset.SeriesInstanceUID = series_uid
    dataset.SOPInstanceUID = generate_uid()
    dataset.file_meta.MediaStorageSOPClassUID = dataset.SOPClassUID
    dataset.file_meta.MediaStorageSOPInstanceUID = dataset.SOPInstanceUID
    for keyword in ("ImplementationClassUID", "ImplementationVersionName"):
        if keyword in dataset.file_meta:
            del dataset.file_meta[keyword]
    dataset.InstanceNumber = number
    source_type = dataset.get("ImageType", [])
    image_type = [source_type] if isinstance(source_type, str) else list(source_type)
    dataset.ImageType = ["DERIVED", "SECONDARY", *(image_type[2:] or ["OTHER"])]
    dataset.SeriesDescription = f"CT-cut {'512x512' if resized else 'Crop'} {dataset.get('SeriesDescription', '')}".strip()[:64]
    dataset.DerivationDescription = (
        "CT-cut: slice range and in-plane area-average downsampling to 512 x 512."
        if resized else "CT-cut: selected slice range with original pixel data."
    )
    for keyword in ("DigitalSignaturesSequence", "MACParametersSequence", "DataSetTrailingPadding"):
        if keyword in dataset:
            del dataset[keyword]
