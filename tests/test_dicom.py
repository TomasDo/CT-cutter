from pathlib import Path
from shutil import copyfile

import numpy as np
import pytest
from pydicom import dcmread
from pydicom.uid import EnhancedCTImageStorage, ExplicitVRBigEndian, generate_uid

from ctcut import dicom
from ctcut.dicom import Cancelled, DicomError, export_series, preview_slice, scan_folder


def test_scan_groups_and_sorts_in_patient_coordinates(tmp_path, make_ct):
    nested = tmp_path / "nested"
    nested.mkdir()
    end = make_ct(nested / "A", 15)
    start = make_ct(tmp_path / "Z", 1)
    copyfile(tmp_path / "Z", tmp_path / "Z-copy")
    (tmp_path / "ignore.txt").write_text("non-DICOM")
    make_ct(tmp_path / "rect", pixels=np.zeros((512, 768)), SeriesInstanceUID=generate_uid())
    make_ct(tmp_path / "enhanced", SOPClassUID=EnhancedCTImageStorage,
            NumberOfFrames=2, SeriesInstanceUID=generate_uid())

    result = scan_folder(tmp_path)
    assert len(result.series) == 3
    supported, = (series for series in result.series if series.uid == start.SeriesInstanceUID)
    assert [item.uid for item in supported.slices] == [start.SOPInstanceUID, end.SOPInstanceUID]
    assert {series.issue for series in result.series if series.issue} == {
        "增强型 CT 的帧数与逐帧功能组不一致。",
    }
    image, spacing = preview_slice(supported.slices[0])
    assert image.shape == (768, 768)
    assert image.dtype == np.uint8
    np.testing.assert_allclose(spacing, [0.8, 0.6])


@pytest.mark.parametrize("layers, resize, first, last", [(24, False, 10, 20), (2, True, 1, 1)])
def test_export_inclusive_range(tmp_path, make_ct, layers, resize, first, last):
    source, target = tmp_path / "原始 CT", tmp_path / "输出"
    source.mkdir()
    target.mkdir()
    rows, cols = np.indices((768, 768))
    base = (3 * (rows % 3) + 3 * (cols % 3) - 10).astype(np.int16)
    inputs = [make_ct(source / f"layer-{layers - i}.dcm", i, pixels=base + i)
              for i in range(layers)]
    originals = {file.name: file.read_bytes() for file in source.iterdir()}
    series, = scan_folder(source).series
    done = []
    folder = export_series(series, first, last, resize, target,
                           progress=lambda current, total: done.append((current, total)))
    files = sorted(folder.glob("*.dcm"))
    count = last - first + 1
    assert len(files) == count
    assert done == [(n, count) for n in range(1, count + 1)]
    assert {file.name: file.read_bytes() for file in source.iterdir()} == originals
    exported_series = set()
    exported_instances = set()
    for number, (output, original) in enumerate(zip(files, inputs[first - 1:last]), 1):
        result = dcmread(output)
        assert result.StudyInstanceUID == original.StudyInstanceUID
        assert result.FrameOfReferenceUID == original.FrameOfReferenceUID
        assert result.PatientID == original.PatientID
        assert result.SeriesInstanceUID != original.SeriesInstanceUID
        assert result.SOPInstanceUID != original.SOPInstanceUID
        assert result.SOPInstanceUID == result.file_meta.MediaStorageSOPInstanceUID
        assert result.SourceImageSequence[0].ReferencedSOPInstanceUID == original.SOPInstanceUID
        assert result.InstanceNumber == number
        assert result.RescaleIntercept == original.RescaleIntercept
        exported_series.add(result.SeriesInstanceUID)
        exported_instances.add(result.SOPInstanceUID)
        if resize:
            assert (result.Rows, result.Columns) == (512, 512)
            np.testing.assert_array_equal(result.pixel_array[:4, :4], [
                [-8, -4, -8, -4], [-4, 0, -4, 0], [-8, -4, -8, -4], [-4, 0, -4, 0],
            ])
            np.testing.assert_allclose(
                np.asarray(result.PixelSpacing) * 512, np.asarray(original.PixelSpacing) * 768,
            )
            np.testing.assert_allclose(result.ImagePositionPatient, [0, 20.15, 30.2])
        else:
            assert result.PixelData == original.PixelData
            assert result.ImagePositionPatient == original.ImagePositionPatient
            assert result.PixelSpacing == original.PixelSpacing
    assert len(exported_series) == 1
    assert len(exported_instances) == count


def test_resize_512_preserves_pixels_and_geometry(tmp_path, make_ct):
    source = tmp_path / "source"
    source.mkdir()
    original = make_ct(source / "slice", pixels=np.full((512, 512), -17, dtype=np.int16))
    series, = scan_folder(source).series
    folder = export_series(series, 1, 1, True, tmp_path)
    result = dcmread(next(folder.glob("*.dcm")))
    assert result.PixelData == original.PixelData
    assert result.PixelSpacing == original.PixelSpacing
    assert result.ImagePositionPatient == original.ImagePositionPatient


def test_resize_respects_padding_and_byte_order(tmp_path, make_ct):
    source = tmp_path / "source"
    source.mkdir()
    pixels = np.full((1024, 1024), -2048, dtype=np.int16)
    pixels[0, 0] = -150
    original = make_ct(source / "slice", pixels=pixels, PixelPaddingValue=-2048)
    original.file_meta.TransferSyntaxUID = ExplicitVRBigEndian
    original.PixelData = pixels.astype(">i2").tobytes()
    dicom.dcmwrite(source / "slice", original, enforce_file_format=True)
    series, = scan_folder(source).series
    folder = export_series(series, 1, 1, True, tmp_path)
    result = dcmread(next(folder.glob("*.dcm")))
    assert result.file_meta.TransferSyntaxUID == ExplicitVRBigEndian
    np.testing.assert_array_equal(result.pixel_array[:2, :2], [[-150, -2048], [-2048, -2048]])


@pytest.mark.parametrize("mode", ["cancel", "write_error", "damaged_source"])
def test_failed_export_leaves_no_output(tmp_path, make_ct, monkeypatch, mode):
    source = tmp_path / "source"
    source.mkdir()
    target = tmp_path / "target"
    target.mkdir()
    make_ct(source / "first", layer=1)
    make_ct(source / "second", layer=2)
    series, = scan_folder(source).series
    if mode == "damaged_source":
        second = source / "second"
        second.write_bytes(second.read_bytes()[:-2])
    originals = {file.name: file.read_bytes() for file in source.iterdir()}
    completed = []
    real_write = dicom.dcmwrite

    def stop():
        if mode == "cancel" and completed:
            raise Cancelled()

    def write(file: Path, *args, **kwargs):
        if completed:
            raise OSError("simulated full disk")
        return real_write(file, *args, **kwargs)

    if mode == "write_error":
        monkeypatch.setattr(dicom, "dcmwrite", write)
    with pytest.raises(Cancelled if mode == "cancel" else DicomError):
        export_series(series, 1, 2, True, target, stop, lambda n, total: completed.append(n))
    assert completed == [1]
    assert list(target.iterdir()) == []
    assert {file.name: file.read_bytes() for file in source.iterdir()} == originals


def test_rectangle_preview_and_native_crop_only(tmp_path, make_ct):
    source = tmp_path / "source"
    source.mkdir()
    originals = [make_ct(source / str(i), i, np.full((566, 844), i)) for i in (3, 1, 2)]
    series, = scan_folder(source).series
    assert not series.issue
    assert preview_slice(series.slices[0])[0].shape == (566, 844)
    with pytest.raises(DicomError, match="长方形"):
        export_series(series, 1, 3, True, tmp_path)
    folder = export_series(series, 2, 2, False, tmp_path)
    result = dcmread(next(folder.glob("*.dcm")))
    assert (result.Rows, result.Columns) == (566, 844)
    assert result.PixelData == originals[2].PixelData
    assert result.ImagePositionPatient == originals[2].ImagePositionPatient
    assert result.PixelSpacing == originals[2].PixelSpacing


def test_no_preamble_with_file_meta_and_deflate(tmp_path, make_ct):
    from pydicom.uid import DeflatedExplicitVRLittleEndian, ExplicitVRLittleEndian

    path = tmp_path / "slice"
    original = make_ct(path, pixels=np.full((15, 17), -17))
    original.file_meta.TransferSyntaxUID = DeflatedExplicitVRLittleEndian
    dicom.dcmwrite(path, original, enforce_file_format=True)
    path.write_bytes(path.read_bytes()[132:])
    series, = scan_folder(tmp_path).series
    assert not series.issue
    assert preview_slice(series.slices[0])[0].shape == (15, 17)
    folder = export_series(series, 1, 1, False, tmp_path)
    result = dcmread(next(folder.glob("*.dcm")))
    assert result.file_meta.TransferSyntaxUID == ExplicitVRLittleEndian
    np.testing.assert_array_equal(result.pixel_array, -17)


def test_classic_temporal_positions_are_separate_volumes(tmp_path, make_ct):
    for time in (1, 2):
        for layer in (1, 2):
            make_ct(tmp_path / f"{time}-{layer}", layer, np.full((7, 8), time),
                    TemporalPositionIdentifier=time)
    volumes = scan_folder(tmp_path).series
    assert len(volumes) == 2
    for time, volume in enumerate(volumes, 1):
        assert not volume.issue and len(volume.slices) == 2
        assert f"时相 {time}" in volume.description
        assert all(dcmread(item.path).TemporalPositionIdentifier == time for item in volume.slices)


@pytest.mark.parametrize("implicit, little", [(True, True), (False, True), (False, False)])
def test_raw_dataset_without_file_meta_preserves_native_values(tmp_path, make_ct, implicit, little):
    from pydicom.filebase import DicomBytesIO
    from pydicom.filewriter import write_dataset

    path = tmp_path / "image"
    pixels = np.arange(-15, 20).reshape(5, 7)
    original = make_ct(path, pixels=pixels)
    original.PixelData = pixels.astype("<i2" if little else ">i2").tobytes()
    original["PixelData"].VR = "OW"
    raw = DicomBytesIO()
    raw.is_implicit_VR, raw.is_little_endian = implicit, little
    write_dataset(raw, original)
    path.write_bytes(raw.getvalue())
    series, = scan_folder(tmp_path).series
    assert not series.issue
    assert preview_slice(series.slices[0])[0].shape == (5, 7)
    folder = export_series(series, 1, 1, False, tmp_path)
    result = dcmread(next(folder.glob("*.dcm")))
    np.testing.assert_array_equal(result.pixel_array, pixels)


def test_raw_encapsulated_without_declared_syntax_is_identified(tmp_path, make_ct):
    from pydicom.filebase import DicomBytesIO
    from pydicom.filewriter import write_dataset
    from pydicom.uid import RLELossless

    path = tmp_path / "image"
    original = make_ct(path, pixels=np.zeros((16, 16)))
    original.compress(RLELossless, generate_instance_uid=False)
    raw = DicomBytesIO()
    raw.is_implicit_VR, raw.is_little_endian = False, True
    write_dataset(raw, original)
    path.write_bytes(raw.getvalue())
    series, = scan_folder(tmp_path).series
    assert "缺少 DICOM 传输语法" in series.issue
