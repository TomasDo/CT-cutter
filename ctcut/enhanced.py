"""Patient-space slice views of Enhanced CT functional groups."""

from copy import deepcopy
from dataclasses import dataclass
from pathlib import Path

from pydicom.datadict import keyword_for_tag, tag_for_keyword
from pydicom.dataset import Dataset
from pydicom.uid import EnhancedCTImageStorage, LegacyConvertedEnhancedCTImageStorage

from ctcut import DicomError


ENHANCED_CLASSES = (EnhancedCTImageStorage, LegacyConvertedEnhancedCTImageStorage)
# The existing grayscale/geometry operations consume these as a single image plane.
PLANE_FIELDS = {
    "PlanePositionSequence": ("ImagePositionPatient",),
    "PlaneOrientationSequence": ("ImageOrientationPatient",),
    "PixelMeasuresSequence": ("PixelSpacing", "SliceThickness", "SpacingBetweenSlices"),
    "PixelValueTransformationSequence": ("RescaleSlope", "RescaleIntercept", "RescaleType"),
    "FrameVOILUTSequence": ("WindowCenter", "WindowWidth", "WindowCenterWidthExplanation", "VOILUTFunction"),
}
SPATIAL_INDICES = {"InStackPositionNumber", "ImagePositionPatient", "SliceLocation"}


def _group(shared: Dataset, frame: Dataset, key: str) -> Dataset | None:
    owner = frame if key in frame else shared
    sequence = owner.get(key)
    if sequence is None:
        return None
    if len(sequence) != 1 or (key in frame and key in shared):
        raise DicomError(f"增强型 CT 的 {key} 功能组不明确。")
    return sequence[0]


def _code(value: str, meaning: str) -> Dataset:
    code = Dataset()
    code.CodeValue, code.CodingSchemeDesignator, code.CodeMeaning = value, "DCM", meaning
    return code


def _spatial_dimension(keyword: str, uid: str) -> Dataset:
    dimension = Dataset()
    dimension.DimensionOrganizationUID = uid
    dimension.DimensionIndexPointer = tag_for_keyword(keyword)
    dimension.FunctionalGroupPointer = tag_for_keyword("FrameContentSequence")
    return dimension


@dataclass(eq=False)
class EnhancedFrames:
    # The header is split once. Creating a slice never copies the other frames.
    header: Dataset
    shared: Dataset
    frames: list[Dataset]
    signature: tuple[int, int]
    scope: tuple[str, ...]

    @classmethod
    def from_header(cls, header: Dataset, path: Path) -> "EnhancedFrames":
        count = int(header.get("NumberOfFrames") or 0)
        per_frame = header.get("PerFrameFunctionalGroupsSequence", [])
        shared = header.get("SharedFunctionalGroupsSequence", [])
        if count < 1 or len(per_frame) != count or len(shared) > 1:
            raise DicomError("增强型 CT 的帧数与逐帧功能组不一致。")
        for key in ("SharedFunctionalGroupsSequence", "PerFrameFunctionalGroupsSequence"):
            if key in header:
                del header[key]
        # Stack IDs are local to their dimension organization or concatenation.
        organizations = {str(item.DimensionOrganizationUID) for item in header.get("DimensionOrganizationSequence", [])
                         if item.get("DimensionOrganizationUID")}
        organizations.update(str(item.DimensionOrganizationUID) for item in header.get("DimensionIndexSequence", [])
                             if item.get("DimensionOrganizationUID"))
        scope = tuple(sorted(organizations)) or (str(header.get("ConcatenationUID") or header.SOPInstanceUID),)
        stat = path.stat()
        return cls(header, shared[0] if shared else Dataset(), per_frame, (stat.st_size, stat.st_mtime_ns), scope)

    def plane(self, index: int, *, full: bool = False) -> Dataset:
        """Expose this frame's effective attributes for geometry, preview and resizing."""
        base = self.header
        if full:
            plane = deepcopy(base)
        else:
            plane = Dataset()
            for key in ("Rows", "Columns", "FrameOfReferenceUID", "SamplesPerPixel", "BitsAllocated",
                        "BitsStored", "HighBit", "PixelRepresentation", "PhotometricInterpretation",
                        "ImageType", "PixelPresentation", "MultienergyCTAcquisition", "VolumetricProperties"):
                if key in base:
                    plane.add(deepcopy(base[key]) if key == "ImageType" else base[key])
        frame = self.frames[index]
        for macro, keys in PLANE_FIELDS.items():
            group = _group(self.shared, frame, macro)
            if group is not None:
                for key in keys:
                    if key in group:
                        plane.add(deepcopy(group[key]) if full else group[key])
        for key in ("ImagePositionPatient", "ImageOrientationPatient", "PixelSpacing"):
            if key not in plane:
                raise DicomError(f"增强型 CT 缺少逐帧空间信息 {key}。")
        if ("RescaleSlope" in plane) != ("RescaleIntercept" in plane):
            raise DicomError("增强型 CT 的像素值转换参数不完整。")
        frame_type = _group(self.shared, frame, "CTImageFrameTypeSequence")
        if frame_type is not None and "FrameType" in frame_type:
            plane.ImageType = list(frame_type.FrameType)
        if frame_type is not None:
            for key in ("PixelPresentation", "VolumetricProperties", "VolumeBasedCalculationTechnique"):
                if key in frame_type:
                    plane.add(deepcopy(frame_type[key]) if full else frame_type[key])
        owner = frame if "RealWorldValueMappingSequence" in frame else self.shared
        if "RealWorldValueMappingSequence" in owner:
            mapping = owner["RealWorldValueMappingSequence"]
            plane.add(deepcopy(mapping) if full else mapping)
        return plane

    def volume_key(self, index: int) -> tuple:
        frame = self.frames[index]
        content = _group(self.shared, frame, "FrameContentSequence")
        if content is None:
            if self.header.get("DimensionIndexSequence"):
                raise DicomError("增强型 CT 缺少帧维度信息，无法区分体积。")
            return ()
        axes = {}
        for key in ("StackID", "TemporalPositionIndex"):
            if key in content:
                axes[key] = str(content.get(key))
        indices = content.get("DimensionIndexValues", [])
        if isinstance(indices, int):
            indices = [indices]
        dimensions = self.header.get("DimensionIndexSequence", [])
        if len(dimensions) != len(indices):
            raise DicomError("增强型 CT 的帧维度索引不完整，无法区分体积。")
        for dim, value in zip(dimensions, indices):
            pointer = dim.get("DimensionIndexPointer")
            if pointer is None:
                raise DicomError("增强型 CT 缺少帧维度指针。")
            name = keyword_for_tag(pointer) or str(pointer)
            if name not in SPATIAL_INDICES and name not in axes:
                # Ordinal indices are meaningful only within their dimension organization.
                axes[(name, str(dim.get("DimensionOrganizationUID", "")))] = str(value)
        return tuple(sorted(axes.items(), key=lambda entry: str(entry[0])))

    def finish_output(
        self, plane: Dataset, index: int, number: int, dimension_uid: str, resized: bool, *, thickened: bool = False,
    ) -> None:
        """Restore the Enhanced CT IOD with one functional-group item and references to its input frames."""
        shared, frame = deepcopy(self.shared), deepcopy(self.frames[index])
        for macro, keys in PLANE_FIELDS.items():
            group = _group(shared, frame, macro)
            for key in keys:
                if key in plane:
                    if group is not None and (key in group or (thickened and key in ("SpacingBetweenSlices", "RescaleType"))):
                        group.add(plane[key])
                    del plane[key]
                elif thickened and group is not None and key == "SpacingBetweenSlices":
                    group.pop(key, None)
        if "RealWorldValueMappingSequence" in plane:
            del plane.RealWorldValueMappingSequence
        plane.ImageType[1] = "PRIMARY"
        if thickened:
            plane.ImageType = [*plane.ImageType[:3], "MEAN", *plane.ImageType[4:]]
            plane.VolumetricProperties = "VOLUME"
            plane.VolumeBasedCalculationTechnique = "MPR"
        elif resized and len(plane.ImageType) >= 4:
            plane.ImageType[3] = "RESAMPLED"
        frame_type = _group(shared, frame, "CTImageFrameTypeSequence")
        if frame_type is not None:
            frame_type.FrameType = list(plane.ImageType)
            if thickened:
                frame_type.VolumetricProperties = plane.VolumetricProperties
                frame_type.VolumeBasedCalculationTechnique = plane.VolumeBasedCalculationTechnique

        references = plane.SourceImageSequence
        instances = {}
        for reference in references:
            reference.SpatialLocationsPreserved = "NO" if resized or thickened else "YES"
            reference.PurposeOfReferenceCodeSequence = [_code("121322", "Source image for image processing operation")]
            uid = reference.ReferencedSOPInstanceUID
            if uid not in instances:
                sop = Dataset()
                sop.ReferencedSOPClassUID = reference.ReferencedSOPClassUID
                sop.ReferencedSOPInstanceUID = uid
                instances[uid] = sop
        series = Dataset()
        series.SeriesInstanceUID = self.header.SeriesInstanceUID
        series.ReferencedSOPSequence = list(instances.values())
        study = Dataset()
        study.StudyInstanceUID = self.header.StudyInstanceUID
        study.ReferencedSeriesSequence = [series]
        plane.SourceImageEvidenceSequence = [study]
        derivation = Dataset()
        derivation.SourceImageSequence = references
        derivation.DerivationDescription = plane.DerivationDescription
        codes = (list(plane.DerivationCodeSequence) if thickened
                 else [_code("113091", "Spatially-related frames extracted from the volume")])
        if resized:
            codes.append(_code("113085", "Spatial resampling"))
        derivation.DerivationCodeSequence = codes
        shared.pop("DerivationImageSequence", None)
        frame.DerivationImageSequence = [derivation]
        del plane.SourceImageSequence, plane.DerivationDescription
        plane.pop("DerivationCodeSequence", None)

        content = _group(shared, frame, "FrameContentSequence")
        if content is None:
            content = Dataset()
        shared.pop("FrameContentSequence", None)
        frame.FrameContentSequence = [content]
        content.StackID, content.InStackPositionNumber = "1", number
        content.DimensionIndexValues = [1, number]
        organization = Dataset()
        organization.DimensionOrganizationUID = dimension_uid
        plane.DimensionOrganizationSequence = [organization]
        plane.DimensionIndexSequence = [_spatial_dimension(key, dimension_uid)
                                       for key in ("StackID", "InStackPositionNumber")]
        for key in ("ConcatenationUID", "InConcatenationNumber", "InConcatenationTotalNumber",
                    "ConcatenationFrameOffsetNumber", "SOPInstanceUIDOfConcatenationSource",
                    "DimensionOrganizationType", "RepresentativeFrameNumber", "NumberOfTemporalPositions",
                    "TotalNumberOfFramesInConcatenation",
                    "FrameIncrementPointer", "FrameTimeVector", "FrameExtractionSequence"):
            plane.pop(key, None)
        plane.NumberOfFrames = 1
        plane.SharedFunctionalGroupsSequence = [shared]
        plane.PerFrameFunctionalGroupsSequence = [frame]
        if resized or thickened:
            plane.remove_private_tags()
