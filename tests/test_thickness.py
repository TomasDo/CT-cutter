import numpy as np
import pytest
from pydicom import dcmread, dcmwrite
from pydicom.pixels import apply_modality_lut
from pydicom.uid import EnhancedCTImageStorage, RLELossless

from ctcut.dicom import Cancelled, DicomError, export_series, scan_folder
from tests.test_enhanced import make_enhanced


def test_thick_slices_use_hu_and_keep_both_ends(tmp_path, make_ct):
    source, target = tmp_path / "source", tmp_path / "out"
    source.mkdir()
    target.mkdir()
    inputs = [
        make_ct(source / f"{4 - i}", i, np.full((4, 6), stored),
                RescaleSlope=slope, RescaleIntercept=intercept)
        for i, (stored, slope, intercept) in enumerate([
            (100, 1, -1000), (50, 2, -900), (300, 1, -1000), (200, 2, -1000), (500, 1, -1000),
        ])
    ]
    original = {p: p.read_bytes() for p in source.iterdir()}
    series, = scan_folder(source).series
    progress = []
    output = export_series(series, 1, 5, False, target,
                           progress=lambda item, total: progress.append((item, total)), thickness=5)
    files = sorted(output.glob("*.dcm"))
    assert len(files) == 3
    assert progress == [(1, 3), (2, 3), (3, 3)]
    assert {p: p.read_bytes() for p in source.iterdir()} == original

    for path, hu, center, members in zip(
        files, [-850, -700, -550], [1.25, 5.0, 8.75], [[0, 1], [1, 2, 3], [3, 4]], strict=True,
    ):
        ds = dcmread(path)
        np.testing.assert_array_equal(apply_modality_lut(ds.pixel_array, ds), hu)
        np.testing.assert_allclose(ds.ImagePositionPatient, [center, 20, 30])
        assert ds.SliceThickness == 5.0 and ds.SpacingBetweenSlices == 3.75
        assert ds.PixelSpacing == inputs[0].PixelSpacing
        assert ds.FrameOfReferenceUID == inputs[0].FrameOfReferenceUID
        assert ds.SOPInstanceUID not in [d.SOPInstanceUID for d in inputs]
        assert ds.SeriesInstanceUID != inputs[0].SeriesInstanceUID
        assert ds.DerivationCodeSequence[0].CodeValue == "113049"
        assert [ref.ReferencedSOPInstanceUID for ref in ds.SourceImageSequence] == [
            inputs[n].SOPInstanceUID for n in members
        ]
    # The support of the first and last slabs ends at the selected source grid's two edges.
    assert dcmread(files[0]).ImagePositionPatient[0] - 2.5 == -1.25
    assert dcmread(files[-1]).ImagePositionPatient[0] + 2.5 == 11.25


def test_thickness_padding_and_single_layer_output(tmp_path, make_ct):
    a = make_ct(tmp_path / "one", 1, np.array([[-2048, -2048], [100, 150]]), PixelPaddingValue=-2048)
    make_ct(tmp_path / "two", 2, np.array([[-2048, 160], [200, 150]]), PixelPaddingValue=-2048,
            SpacingBetweenSlices=2.5)
    series, = scan_folder(tmp_path).series
    out = export_series(series, 1, 2, False, tmp_path, thickness=5.0)
    result = dcmread(next(out.glob("*.dcm")))
    np.testing.assert_array_equal(result.pixel_array, [[-2048, 160], [150, 150]])
    assert result.SliceThickness == 5 and "SpacingBetweenSlices" not in result
    assert result.ImagePositionPatient[0] == a.ImagePositionPatient[0] + 1.25


def test_rounded_thickness_for_two_layers_keeps_central_position(tmp_path, make_ct):
    make_ct(tmp_path / "one", 1, np.full((2, 2), 100), ImagePositionPatient=[0, 20, 30], SliceThickness=0.5)
    make_ct(tmp_path / "two", 2, np.full((2, 2), 200), ImagePositionPatient=[0.300035, 20, 30], SliceThickness=0.5)
    series, = scan_folder(tmp_path).series
    out = export_series(series, 1, 2, False, tmp_path, thickness=0.6001)
    result = dcmread(next(out.glob("*.dcm")))
    assert result.ImagePositionPatient[0] == pytest.approx(0.1500175)
    assert result.SliceThickness == 0.6001
    np.testing.assert_array_equal(result.pixel_array, 150)


@pytest.mark.parametrize("reason, overrides", [
    ("间距不均匀", {"ImagePositionPatient": [6, 20, 30]}),
    ("层内方向有偏移", {"ImagePositionPatient": [5, 23, 30]}),
    ("未采样间隙", {"SliceThickness": 0.6}),
    ("缺少有效", {"SliceThickness": ""}),
    ("线性 HU", {"RescaleType": "MGML"}),
])
def test_ineligible_stack_can_still_be_exported_at_native_thickness(tmp_path, make_ct, reason, overrides):
    for i in range(3):
        make_ct(tmp_path / str(i), i, np.full((4, 4), i), **(overrides if i == 2 else {}))
    series, = scan_folder(tmp_path).series
    with pytest.raises(DicomError, match=reason):
        export_series(series, 1, 3, False, tmp_path, thickness=5)
    assert len(list(tmp_path.iterdir())) == 3
    assert len(list(export_series(series, 1, 3, False, tmp_path).glob("*.dcm"))) == 3


def test_thickness_respects_range_and_cancel(tmp_path, make_ct):
    source, target = tmp_path / "source", tmp_path / "out"
    source.mkdir()
    target.mkdir()
    for i in range(7):
        make_ct(source / str(i), i, np.full((8, 8), i * 10))
    series, = scan_folder(source).series
    for thickness, error in [(2, "大于"), (3, "相同层数"), (20, "超过")]:
        span = (2, 3) if thickness == 3 else (2, 6)
        with pytest.raises(DicomError, match=error):
            export_series(series, *span, False, target, thickness=thickness)
    done = []

    def stop():
        if done:
            raise Cancelled()

    with pytest.raises(Cancelled):
        export_series(series, 2, 6, False, target, stop, lambda n, total: done.append(n), thickness=5)
    assert done == [1] and list(target.iterdir()) == []
    out = export_series(series, 2, 5, False, target, thickness=5)
    first, last = [dcmread(p) for p in sorted(out.glob("*.dcm"))]
    np.testing.assert_array_equal(first.pixel_array, 15)
    np.testing.assert_array_equal(last.pixel_array, 35)
    assert first.ImagePositionPatient[0] == 3.75
    assert last.ImagePositionPatient[0] == 8.75


def test_target_must_exceed_max_imported_thickness_even_after_crop(tmp_path, make_ct):
    for i in range(5):
        make_ct(tmp_path / str(i), i, np.full((2, 2), i), SliceThickness=5 if i == 4 else 2.5)
    series, = scan_folder(tmp_path).series
    with pytest.raises(DicomError, match="大于 5 mm"):
        export_series(series, 1, 4, False, tmp_path, thickness=5)
    out = export_series(series, 1, 4, False, tmp_path, thickness=10)
    result = dcmread(next(out.glob("*.dcm")))
    assert result.SliceThickness == 10
    assert len(result.SourceImageSequence) == 4


def test_source_geometry_changed_after_scan_stops_thickness_export(tmp_path, make_ct):
    source, target = tmp_path / "source", tmp_path / "out"
    source.mkdir()
    target.mkdir()
    make_ct(source / "a", 1, np.full((2, 2), 100))
    changed = make_ct(source / "b", 2, np.full((2, 2), 200))
    series, = scan_folder(source).series
    changed.ImagePositionPatient[0] += 1
    dcmwrite(source / "b", changed, enforce_file_format=True)
    with pytest.raises(DicomError, match="源第 2 层的空间信息已变更"):
        export_series(series, 1, 2, False, target, thickness=5)
    assert list(target.iterdir()) == []


def test_thick_enhanced_ct_keeps_frame_references_and_can_resize(tmp_path, make_ct):
    path = tmp_path / "enhanced"
    original = make_enhanced(make_ct, path, EnhancedCTImageStorage, RLELossless)
    volume, = (v for v in scan_folder(tmp_path).series if "时相 1" in v.description)
    output = export_series(volume, 1, 3, True, tmp_path, thickness=4)
    exported, = scan_folder(output).series
    assert len(exported.slices) == 2 and not exported.issue
    assert exported.dimensions == (512, 512)
    for item, refs, position, expected_hu in zip(
        exported.slices, [[5, 2], [2, 4]], [3, 5], [102, 206], strict=True,
    ):
        ds = dcmread(item.path)
        shared = ds.SharedFunctionalGroupsSequence[0]
        frame = ds.PerFrameFunctionalGroupsSequence[0]
        measures = shared.PixelMeasuresSequence[0]
        assert ds.SOPClassUID == EnhancedCTImageStorage
        assert ds.VolumetricProperties == "VOLUME" and ds.ImageType[3] == "MEAN"
        assert measures.SliceThickness == 4 and measures.SpacingBetweenSlices == 2
        np.testing.assert_allclose(measures.PixelSpacing, [1, 0.75])
        np.testing.assert_allclose(frame.PlanePositionSequence[0].ImagePositionPatient, [position, 10.075, 20.1])
        calibration = frame.PixelValueTransformationSequence[0]
        np.testing.assert_array_equal(ds.pixel_array * calibration.RescaleSlope + calibration.RescaleIntercept,
                                      expected_hu)
        derivation = frame.DerivationImageSequence[0]
        assert [entry.CodeValue for entry in derivation.DerivationCodeSequence] == ["113049", "113085"]
        assert [ref.ReferencedFrameNumber for ref in derivation.SourceImageSequence] == refs
        assert {ref.ReferencedSOPInstanceUID for ref in derivation.SourceImageSequence} == {original.SOPInstanceUID}
