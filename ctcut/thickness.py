"""Geometry for averaging matching image planes into thicker CT slabs."""

from collections.abc import Iterator
from dataclasses import dataclass
from math import ceil, floor, isfinite

import numpy as np

from ctcut import DicomError


# Compare rounded DICOM coordinates at micrometre precision.
POSITION_TOLERANCE = 0.001


@dataclass(frozen=True)
class StackGeometry:
    positions: tuple[tuple[float, float, float], ...]
    orientation: tuple[float, ...]
    pixel_spacing: tuple[float, float]
    thicknesses: tuple[float, ...]
    frame_of_reference_uid: str


@dataclass(frozen=True)
class Slab:
    position: tuple[float, float, float]
    weights: tuple[tuple[int, float], ...]


@dataclass(frozen=True)
class ThicknessRange:
    first_index: int
    count: int
    origin: np.ndarray
    normal: np.ndarray
    input_spacing: float
    source_thickness: float

    @property
    def coverage(self) -> float:
        return self.count * self.input_spacing

    @classmethod
    def from_stack(cls, geometry: StackGeometry, first: int, last: int) -> "ThicknessRange":
        if not 1 <= first < last <= len(geometry.positions):
            raise DicomError("厚层重建至少需要选中两层。")
        positions = np.asarray(geometry.positions[first - 1:last])
        imported_thicknesses = np.asarray(geometry.thicknesses)
        thicknesses = imported_thicknesses[first - 1:last]
        if not (np.isfinite(thicknesses).all() and (thicknesses > 0).all()):
            raise DicomError("所选切片缺少有效的原始层厚。")

        orientation = np.asarray(geometry.orientation)
        normal = np.cross(orientation[:3], orientation[3:])
        normal /= np.linalg.norm(normal)
        offsets = positions - positions[0]
        distances = offsets @ normal
        if np.max(np.linalg.norm(offsets - distances[:, None] * normal, axis=1)) > POSITION_TOLERANCE:
            raise DicomError("切片在层内方向有偏移，厚层重建需要先配准到同一网格。")
        count = len(positions)
        step = float(distances[-1] / (count - 1))
        if step <= 0 or np.max(np.abs(distances - np.arange(count) * step)) > POSITION_TOLERANCE:
            raise DicomError("所选范围的层间距不均匀或有缺层。")
        if thicknesses.min() + POSITION_TOLERANCE < step:
            raise DicomError("所选切片之间存在未采样间隙。")
        # Cropping the selection does not lower the imported series' thickness bound.
        maximum = float(imported_thicknesses[np.isfinite(imported_thicknesses)].max())
        if maximum >= count * step:
            raise DicomError("所选范围不足以生成更厚的切片，请扩大起止层范围。")
        return cls(first - 1, count, positions[0] - step / 2 * normal, normal, step, maximum)

    def plan(self, target: float) -> "ThicknessPlan":
        target = float(target)
        minimum = max(self.source_thickness, self.input_spacing)
        if not isfinite(target) or target <= minimum:
            raise DicomError(f"目标层厚须大于 {minimum:.4g} mm（原最大层厚和层间距中的较大值）。")
        # A rounded target at the coverage limit can still form a single centred slab.
        if target > self.coverage + POSITION_TOLERANCE:
            raise DicomError(f"目标层厚超过所选范围 {self.coverage:.4f} mm。")
        count = (1 if abs(self.coverage - target) <= POSITION_TOLERANCE
                 else ceil(self.coverage / target - 1e-9))
        if count >= self.count:
            raise DicomError("该层厚仍需相同层数，请增大目标层厚。")
        spacing = (self.coverage - target) / (count - 1) if count > 1 else None
        return ThicknessPlan(self, target, count, spacing)


@dataclass(frozen=True)
class ThicknessPlan:
    source: ThicknessRange
    thickness: float
    count: int
    spacing: float | None

    def slabs(self) -> Iterator[Slab]:
        source = self.source
        step = source.input_spacing
        for number in range(self.count):
            # The first and last slabs end at the two edges of the selected sampling grid.
            lower = number * self.spacing if self.spacing is not None else (source.coverage - self.thickness) / 2
            upper = min(lower + self.thickness, source.coverage)
            start = max(0, floor(lower / step))
            end = min(source.count, ceil(upper / step))
            weights = []
            for index in range(start, end):
                overlap = min((index + 1) * step, upper) - max(index * step, lower)
                if overlap > 1e-9:
                    weights.append((source.first_index + index, overlap))
            center = lower + self.thickness / 2
            position = source.origin + center * source.normal
            yield Slab(tuple(position.tolist()), tuple(weights))
