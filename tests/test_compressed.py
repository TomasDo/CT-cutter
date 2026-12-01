from base64 import b64decode
from types import SimpleNamespace

import numpy as np
import pytest
from pydicom import dcmread, dcmwrite
from pydicom.encaps import encapsulate
from pydicom.uid import ExplicitVRLittleEndian, JPEGLosslessSV1, RLELossless, UID

from ctcut import dicom
from ctcut.dicom import DicomError, export_series, preview_slice, scan_folder


# Lossless JPEG Process 14 SV1 codestream of the signed 8 × 8 array in the test.
JPEG_LOSSLESS_FRAME = b64decode(
    "/9j/wwALEAAIAAgBAREA/8QAGQABAQEBAQEAAAAAAAAAAAAABwAKBggP/9oACAEBAAEAAPvABVVV2DIyMjIyaiGR"
    "kZGRkZGTZAyMjIyMjIybIGRkZGRkZGTZAyMjIyMjIybIGRk6+q971VX/2QA="
)


def write_encapsulated(path, dataset, syntax, frame):
    dataset.file_meta.TransferSyntaxUID = syntax
    dataset.PixelData = encapsulate([frame])
    dcmwrite(path, dataset, enforce_file_format=True)


def test_jpeg_lossless_scan_preview_and_native_export(tmp_path, make_ct):
    source = tmp_path / "source"
    source.mkdir()
    path = source / "slice"
    pixels = np.clip((100 * np.arange(64, dtype=np.int16) - 3000).reshape(8, 8), -2048, 2047)
    original = make_ct(path, pixels=pixels, LossyImageCompression="01",
                       LossyImageCompressionMethod="ISO_10918_1")
    write_encapsulated(path, original, JPEGLosslessSV1, JPEG_LOSSLESS_FRAME)
    archived = path.read_bytes()
    series, = scan_folder(source).series
    assert series.encodings == (JPEGLosslessSV1,)
    assert series.issue == ""
    image, _ = preview_slice(series.slices[0])
    assert image.shape == pixels.shape and image[0, 0] < image[-1, -1]

    folder = export_series(series, 1, 1, False, tmp_path)
    result = dcmread(next(folder.glob("*.dcm")))
    np.testing.assert_array_equal(result.pixel_array, pixels)
    assert result.file_meta.TransferSyntaxUID == ExplicitVRLittleEndian
    assert not result["PixelData"].is_undefined_length
    assert result.PixelRepresentation == original.PixelRepresentation
    assert result.BitsStored == original.BitsStored
    assert result.LossyImageCompression == "01"
    assert result.LossyImageCompressionMethod == original.LossyImageCompressionMethod
    assert result.ImagePositionPatient == original.ImagePositionPatient
    assert result.SourceImageSequence[0].ReferencedSOPInstanceUID == original.SOPInstanceUID
    assert path.read_bytes() == archived


def test_compressed_resize_updates_geometry(tmp_path, make_ct):
    source = tmp_path / "source"
    source.mkdir()
    path = source / "slice"
    pixels = np.full((768, 768), 12, dtype=np.int16)
    pixels[0, 0] = -6
    original = make_ct(path, pixels=pixels)
    original.compress(RLELossless, generate_instance_uid=False, encapsulate_ext=True)
    dcmwrite(path, original, enforce_file_format=True)

    series, = scan_folder(source).series
    folder = export_series(series, 1, 1, True, tmp_path)
    result = dcmread(next(folder.glob("*.dcm")))
    assert result.file_meta.TransferSyntaxUID == ExplicitVRLittleEndian
    assert not result["PixelData"].is_undefined_length
    assert "ExtendedOffsetTable" not in result and "ExtendedOffsetTableLengths" not in result
    assert result.pixel_array.shape == (512, 512)
    np.testing.assert_array_equal(result.pixel_array[:2, :2], [[4, 12], [12, 12]])
    np.testing.assert_allclose(result.PixelSpacing, [1.2, 0.9])
    np.testing.assert_allclose(result.ImagePositionPatient, [0, 20.15, 30.2])


@pytest.mark.parametrize("syntax, message", [
    (RLELossless, "RLE Lossless 像素数据解码失败"),
    (JPEGLosslessSV1, "JPEG Lossless SV1 像素数据解码失败"),
    (UID("1.2.840.10008.1.2.4.50"), "暂不支持 DICOM 编码"),
])
def test_readable_slice_survives_bad_neighbor(tmp_path, make_ct, syntax, message):
    source = tmp_path / "source"
    target = tmp_path / "target"
    source.mkdir()
    target.mkdir()
    make_ct(source / "one", layer=1)
    broken = make_ct(source / "two", layer=2)
    write_encapsulated(source / "two", broken, syntax, b"invalid!")
    series, = scan_folder(source).series
    assert series.issue == ""
    assert preview_slice(series.slices[0])[0].shape == (768, 768)
    with pytest.raises(DicomError, match=message):
        preview_slice(series.slices[1])
    with pytest.raises(DicomError, match=f"第 2 层导出失败。{message}"):
        export_series(series, 1, 2, False, target)
    assert not list(target.iterdir())
    assert len(list(export_series(series, 1, 1, False, target).glob("*.dcm"))) == 1


def test_missing_decoder_is_reported_at_scan(tmp_path, make_ct, monkeypatch):
    path = tmp_path / "slice"
    original = make_ct(path, pixels=np.zeros((8, 8), dtype=np.int16))
    write_encapsulated(path, original, JPEGLosslessSV1, JPEG_LOSSLESS_FRAME)
    monkeypatch.setattr(dicom, "get_decoder", lambda syntax: SimpleNamespace(available_plugins=()))
    series, = scan_folder(tmp_path).series
    assert "JPEG Lossless SV1 解码器无法加载" in series.issue
