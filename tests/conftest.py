from pathlib import Path

import numpy as np
import pytest
from pydicom import dcmwrite
from pydicom.dataset import FileDataset, FileMetaDataset
from pydicom.uid import CTImageStorage, ExplicitVRLittleEndian, generate_uid


@pytest.fixture
def make_ct():
    study, series, frame = (generate_uid() for _ in range(3))

    def create(path: Path, layer=0, pixels=None, **attributes):
        if pixels is None:
            pixels = np.full((768, 768), layer, dtype=np.int16)
        file_meta = FileMetaDataset()
        file_meta.TransferSyntaxUID = ExplicitVRLittleEndian
        dataset = FileDataset(path, {}, file_meta=file_meta, preamble=bytes(128))
        dataset.update(dict(
            StudyInstanceUID=study,
            SeriesInstanceUID=series,
            FrameOfReferenceUID=frame,
            SOPClassUID=CTImageStorage,
            SOPInstanceUID=generate_uid(),
            PatientID="CTCUT-SYNTHETIC",
            PatientName="CTCUT^SYNTHETIC",
            PatientBirthDate="",
            PatientSex="",
            StudyID="1",
            StudyDate="20000101",
            StudyTime="120000",
            AccessionNumber="",
            ReferringPhysicianName="",
            SeriesNumber=7,
            SeriesDescription="Synthetic CT",
            InstanceNumber=999 - layer,
            Manufacturer="CT-cut",
            Modality="CT",
            ImageType=["ORIGINAL", "PRIMARY", "AXIAL"],
            ImageOrientationPatient=[0, 1, 0, 0, 0, 1],
            ImagePositionPatient=[2.5 * layer, 20, 30],
            PixelSpacing=[0.8, 0.6],
            SliceThickness=2.5,
            KVP=120,
            Rows=pixels.shape[0],
            Columns=pixels.shape[1],
            SamplesPerPixel=1,
            PhotometricInterpretation="MONOCHROME2",
            BitsAllocated=16,
            BitsStored=12,
            HighBit=11,
            PixelRepresentation=1,
            RescaleSlope=1,
            RescaleIntercept=-1024,
            WindowCenter=300,
            WindowWidth=1800,
            PixelData=pixels.astype("<i2").tobytes(),
        ))
        dataset.update(attributes)
        dcmwrite(path, dataset, enforce_file_format=True)
        return dataset

    return create
