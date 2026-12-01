import numpy as np
import pytest
from pydicom import dcmread, dcmwrite
from pydicom.datadict import tag_for_keyword
from pydicom.dataset import Dataset
from pydicom.uid import (DeflatedExplicitVRLittleEndian, EnhancedCTImageStorage, ExplicitVRLittleEndian,
                         LegacyConvertedEnhancedCTImageStorage, RLELossless, generate_uid)

from ctcut.dicom import DicomError, export_series, preview_slice, scan_folder


def attrs(**values):
    result = Dataset()
    result.update(values)
    return result


def make_enhanced(make_ct, path, storage, syntax=ExplicitVRLittleEndian):
    size = 640
    source = make_ct(path, pixels=np.zeros((size, size), dtype=np.int16), SOPClassUID=storage)
    shared = attrs(
        PixelMeasuresSequence=[attrs(PixelSpacing=[0.8, 0.6], SliceThickness=2)],
        PlaneOrientationSequence=[attrs(ImageOrientationPatient=[0, 1, 0, 0, 0, 1])],
        CTImageFrameTypeSequence=[attrs(FrameType=["ORIGINAL", "PRIMARY", "AXIAL", "NONE"])],
    )
    dim_uid = generate_uid()
    source.DimensionOrganizationSequence = [attrs(DimensionOrganizationUID=dim_uid)]
    source.DimensionIndexSequence = [
        attrs(DimensionIndexPointer=tag_for_keyword(key), FunctionalGroupPointer=tag_for_keyword("FrameContentSequence"),
              DimensionOrganizationUID=dim_uid) for key in ("TemporalPositionIndex", "InStackPositionNumber")
    ]
    frames, arrays = [], []
    for phase, layer in [(2, 3), (1, 2), (2, 1), (1, 3), (1, 1), (2, 2)]:
        frames.append(attrs(
            PlanePositionSequence=[attrs(ImagePositionPatient=[layer * 2, 10, 20])],
            PixelValueTransformationSequence=[attrs(RescaleSlope=str(layer), RescaleIntercept="-50", RescaleType="HU")],
            FrameVOILUTSequence=[attrs(WindowCenter="500", WindowWidth="1200")],
            FrameContentSequence=[attrs(StackID="A", InStackPositionNumber=layer, TemporalPositionIndex=phase,
                                        DimensionIndexValues=[phase, layer])],
        ))
        arrays.append(np.full((size, size), 100 * phase + layer, dtype="<i2"))
    source.NumberOfFrames = len(frames)
    source.PerFrameFunctionalGroupsSequence = frames
    source.SharedFunctionalGroupsSequence = [shared]
    for key in ("ImagePositionPatient", "ImageOrientationPatient", "PixelSpacing", "SliceThickness",
                "RescaleSlope", "RescaleIntercept", "WindowCenter", "WindowWidth"):
        del source[key]
    source.PixelData = np.stack(arrays).tobytes()
    if syntax == RLELossless:
        source.compress(syntax, generate_instance_uid=False, encapsulate_ext=True)
    else:
        source.file_meta.TransferSyntaxUID = syntax
    dcmwrite(path, source, enforce_file_format=True)
    return source


@pytest.mark.parametrize("storage, syntax, resize", [
    (EnhancedCTImageStorage, ExplicitVRLittleEndian, False),
    (LegacyConvertedEnhancedCTImageStorage, RLELossless, True),
    (EnhancedCTImageStorage, DeflatedExplicitVRLittleEndian, False),
])
def test_enhanced_phases_per_frame_geometry_values_and_references(tmp_path, make_ct, storage, syntax, resize):
    source_dir = tmp_path / "source"
    source_dir.mkdir()
    path = source_dir / "enhanced"
    source = make_enhanced(make_ct, path, storage, syntax)
    originals = path.read_bytes()
    volumes = scan_folder(source_dir).series
    assert len(volumes) == 2 and all(not v.issue for v in volumes)
    volume, = (v for v in volumes if "时相 1" in v.description)
    assert [item.frame_index for item in volume.slices] == [4, 1, 3]
    for layer, item in enumerate(volume.slices, 1):
        image, spacing = preview_slice(item)
        np.testing.assert_allclose(spacing, [0.8, 0.6])
        units = layer * (100 + layer) - 50
        assert image[0, 0] == int(np.clip((units - 499.5) / 1199 + 0.5, 0, 1) * 255)
    folder = export_series(volume, 2, 3, resize, tmp_path)
    out_series, = scan_folder(folder).series
    assert not out_series.issue and len(out_series.slices) == 2
    organization_uids = set()
    for n, item in enumerate(out_series.slices, 1):
        result = dcmread(item.path)
        shared = result.SharedFunctionalGroupsSequence[0]
        frame, = result.PerFrameFunctionalGroupsSequence
        organization_uids.add(result.DimensionOrganizationSequence[0].DimensionOrganizationUID)
        assert result.NumberOfFrames == 1
        assert result.SOPClassUID == result.file_meta.MediaStorageSOPClassUID == storage
        assert result.ImageType[:2] == shared.CTImageFrameTypeSequence[0].FrameType[:2] == ["DERIVED", "PRIMARY"]
        assert result.FrameOfReferenceUID == source.FrameOfReferenceUID
        assert result.file_meta.TransferSyntaxUID == ExplicitVRLittleEndian
        assert "ExtendedOffsetTable" not in result
        size = 512 if resize else 640
        assert result.pixel_array.shape == (size, size)
        np.testing.assert_array_equal(result.pixel_array, 101 + n)
        assert frame.PixelValueTransformationSequence[0].RescaleSlope == n + 1
        assert frame.FrameContentSequence[0].TemporalPositionIndex == 1
        assert frame.FrameContentSequence[0].DimensionIndexValues == [1, n]
        reference = frame.DerivationImageSequence[0].SourceImageSequence[0]
        assert reference.ReferencedSOPClassUID == storage
        assert reference.ReferencedSOPInstanceUID == source.SOPInstanceUID
        assert reference.ReferencedFrameNumber == [2, 4][n - 1]
        spacing = np.asarray([0.8, 0.6]) * 640 / size
        np.testing.assert_allclose(shared.PixelMeasuresSequence[0].PixelSpacing, spacing)
        delta = (spacing - [0.8, 0.6]) / 2
        np.testing.assert_allclose(frame.PlanePositionSequence[0].ImagePositionPatient,
                                   [2 * (n + 1), 10 + delta[1], 20 + delta[0]])
        assert "ImagePositionPatient" not in result and "WindowCenter" not in result
        assert preview_slice(item)[0][0, 0] == preview_slice(volume.slices[n])[0][0, 0]
    assert len(organization_uids) == 1
    assert path.read_bytes() == originals


def test_enhanced_ambiguous_positions_and_changed_source(tmp_path, make_ct):
    path = tmp_path / "multi"
    source = make_enhanced(make_ct, path, EnhancedCTImageStorage)
    volume = scan_folder(tmp_path).series[0]
    for frame in source.PerFrameFunctionalGroupsSequence:
        frame.FrameContentSequence[0].TemporalPositionIndex = 1
        frame.FrameContentSequence[0].DimensionIndexValues[0] = 1
    dcmwrite(path, source, enforce_file_format=True)
    with pytest.raises(DicomError, match="已变更"):
        preview_slice(volume.slices[0])
    ambiguous, = scan_folder(tmp_path).series
    assert "重叠" in ambiguous.issue
    with pytest.raises(DicomError, match="重叠"):
        export_series(ambiguous, 1, 1, False, tmp_path)


def test_stack_ids_are_scoped_to_a_dimension_organization(tmp_path, make_ct):
    path = tmp_path / "a"
    first = make_enhanced(make_ct, path, EnhancedCTImageStorage)
    second = make_enhanced(make_ct, tmp_path / "b", EnhancedCTImageStorage)
    organization_uid = second.DimensionOrganizationSequence[0].DimensionOrganizationUID
    assert first.DimensionOrganizationSequence[0].DimensionOrganizationUID != organization_uid
    for frame in second.PerFrameFunctionalGroupsSequence:
        position = frame.PlanePositionSequence[0].ImagePositionPatient
        position[0] = str(float(position[0]) + 100)
    dcmwrite(tmp_path / "b", second, enforce_file_format=True)
    volumes = scan_folder(tmp_path).series
    assert len(volumes) == 4
    assert all(not v.issue and len(v.slices) == 3 and len({s.path for s in v.slices}) == 1 for v in volumes)


def test_enhanced_value_mapping_is_preserved_on_native_crop(tmp_path, make_ct):
    source = make_enhanced(make_ct, tmp_path / "image", EnhancedCTImageStorage)
    source.SharedFunctionalGroupsSequence[0].RealWorldValueMappingSequence = [
        attrs(RealWorldValueSlope=0.2, RealWorldValueIntercept=-40)
    ]
    dcmwrite(tmp_path / "image", source, enforce_file_format=True)
    volume, *_ = scan_folder(tmp_path).series
    assert not volume.issue and volume.resize_issue
    with pytest.raises(DicomError, match="像素值映射"):
        export_series(volume, 1, 1, True, tmp_path)
    folder = export_series(volume, 1, 1, False, tmp_path)
    result = dcmread(next(folder.glob("*.dcm")))
    mapping = result.SharedFunctionalGroupsSequence[0].RealWorldValueMappingSequence[0]
    assert mapping.RealWorldValueSlope == 0.2 and mapping.RealWorldValueIntercept == -40
    assert "RealWorldValueMappingSequence" not in result
