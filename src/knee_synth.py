"""Synthetic DICOM writer used by pytest and by the K00 env-check notebook.

It builds small MR-like series with known geometry and re-encodes them into the
transfer syntaxes seen in the competition (04, section 2.6, item 4).
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pydicom
from pydicom.dataset import Dataset, FileMetaDataset
from pydicom.uid import (ExplicitVRLittleEndian, ImplicitVRLittleEndian, JPEG2000Lossless,
                         JPEGLosslessSV1, generate_uid)

SYNTAXES = ("explicit", "implicit", "jpeg_lossless", "jpeg2000")
MR_STORAGE = "1.2.840.10008.5.1.4.1.1.4"


def write_slice(path: Path, arr: np.ndarray, ipp, iop, instance: int, ps=(0.5, 0.5), thickness=3.0,
                syntax: str = "explicit", laterality: str | None = None, series_uid: str | None = None,
                study_uid: str | None = None, photometric: str = "MONOCHROME2",
                slope: float | None = None, intercept: float | None = None) -> str:
    """Write one uint16 slice. Returns the transfer syntax UID actually used."""
    assert arr.dtype == np.uint16
    fm = FileMetaDataset()
    fm.MediaStorageSOPClassUID = MR_STORAGE
    fm.MediaStorageSOPInstanceUID = generate_uid()
    fm.TransferSyntaxUID = ImplicitVRLittleEndian if syntax == "implicit" else ExplicitVRLittleEndian
    ds = Dataset()
    ds.file_meta = fm
    ds.SOPClassUID = MR_STORAGE
    ds.SOPInstanceUID = fm.MediaStorageSOPInstanceUID
    ds.StudyInstanceUID = study_uid or generate_uid()
    ds.SeriesInstanceUID = series_uid or generate_uid()
    ds.Modality = "MR"
    ds.InstanceNumber = int(instance)
    ds.ImagePositionPatient = [float(v) for v in ipp]
    ds.ImageOrientationPatient = [float(v) for v in iop]
    ds.PixelSpacing = [float(ps[0]), float(ps[1])]
    ds.SliceThickness = float(thickness)
    ds.Rows, ds.Columns = arr.shape
    ds.SamplesPerPixel = 1
    ds.PhotometricInterpretation = photometric
    ds.BitsAllocated, ds.BitsStored, ds.HighBit, ds.PixelRepresentation = 16, 16, 15, 0
    if laterality:
        ds.Laterality = laterality
    if slope is not None:
        ds.RescaleSlope, ds.RescaleIntercept = slope, intercept or 0.0
    ds.PixelData = arr.tobytes()
    ds["PixelData"].VR = "OW"
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    if syntax in ("explicit", "implicit"):
        ds.save_as(path, enforce_file_format=True)
        return str(fm.TransferSyntaxUID)
    if syntax == "jpeg2000":
        ds.compress(JPEG2000Lossless)
        ds.save_as(path, enforce_file_format=True)
        return str(JPEG2000Lossless)
    if syntax == "jpeg_lossless":
        _write_gdcm_lossless(ds, path)
        return str(JPEGLosslessSV1)
    raise ValueError(f"unknown syntax {syntax}")


def _write_gdcm_lossless(ds: Dataset, path: Path) -> None:
    """Re-encode to JPEG Lossless SV1 (1.2.840.10008.1.2.4.70) with python-gdcm."""
    import gdcm
    src = path.with_suffix(".tmp_raw.dcm")
    ds.save_as(src, enforce_file_format=True)
    reader = gdcm.ImageReader()
    reader.SetFileName(str(src))
    if not reader.Read():
        raise RuntimeError("gdcm cannot read the temporary file")
    change = gdcm.ImageChangeTransferSyntax()
    change.SetTransferSyntax(gdcm.TransferSyntax(gdcm.TransferSyntax.JPEGLosslessProcess14_1))
    change.SetInput(reader.GetImage())
    if not change.Change():
        raise RuntimeError("gdcm ImageChangeTransferSyntax failed")
    writer = gdcm.ImageWriter()
    writer.SetFileName(str(path))
    writer.SetFile(reader.GetFile())
    writer.SetImage(change.GetOutput())
    if not writer.Write():
        raise RuntimeError("gdcm cannot write the JPEG Lossless file")
    src.unlink()


def make_series(out_dir: Path, n: int = 6, size: tuple[int, int] = (64, 48), plane: str = "Sagittal",
                syntax: str = "explicit", laterality: str | None = None, seed: int = 0,
                x0: float = -60.0, series_uid: str | None = None, study_uid: str | None = None,
                thickness: float = 3.0, duplicate_first: bool = False) -> dict:
    """Write a synthetic series. Returns {"arrays": [uint16 ...], "iop", "files"}."""
    rng = np.random.default_rng(seed)
    iops = {
        "Sagittal": [0, 1, 0, 0, 0, -1],     # columns -> +y, rows -> -z, normal -> -x
        "Coronal": [1, 0, 0, 0, 0, -1],      # columns -> +x, rows -> -z, normal -> +y
        "Axial": [1, 0, 0, 0, 1, 0],         # columns -> +x, rows -> +y, normal -> +z
    }
    iop = iops[plane]
    nvec = np.cross(iop[:3], iop[3:])
    series_uid = series_uid or generate_uid()
    study_uid = study_uid or generate_uid()
    arrays, files = [], []
    start = np.array([x0, 0.0, 0.0])
    for i in range(n):
        arr = rng.integers(0, 1000, size=size).astype(np.uint16)
        arr[: size[0] // 4, : size[1] // 4] = 3000 + 10 * i
        ipp = start + nvec * thickness * i
        f = Path(out_dir) / f"{i:03d}.dcm"
        write_slice(f, arr, ipp, iop, instance=i + 1, thickness=thickness, syntax=syntax,
                    laterality=laterality, series_uid=series_uid, study_uid=study_uid)
        arrays.append(arr)
        files.append(f)
        if duplicate_first and i == 0:
            write_slice(Path(out_dir) / "dup.dcm", arr, ipp, iop, instance=99, thickness=thickness,
                        syntax=syntax, laterality=laterality, series_uid=series_uid, study_uid=study_uid)
    return {"arrays": arrays, "iop": iop, "files": files, "series_uid": series_uid, "study_uid": study_uid}


def decoders_available() -> dict:
    """Which optional codecs can be imported in this environment."""
    out = {}
    for name in ("gdcm", "pylibjpeg", "openjpeg", "libjpeg"):
        try:
            __import__(name)
            out[name] = True
        except Exception:  # noqa: BLE001
            out[name] = False
    out["pydicom"] = pydicom.__version__
    return out
