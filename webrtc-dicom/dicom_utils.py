# dicom_utils.py
import os
import numpy as np
import pydicom
from pydicom.multival import MultiValue

class SimpleSeries:
    """Minimal wrapper the server expects + helpful stats."""
    def __init__(self, frames, wc=None, ww=None, stats=None):
        self._frames = frames  # list[np.ndarray], int16
        self.num_slices = len(frames)
        self.window_center = wc
        self.window_width = ww
        self.stats = stats or {}

    def get_slice(self, idx: int) -> np.ndarray:
        return self._frames[idx]

def _first_number(x):
    if isinstance(x, MultiValue) and len(x):
        try:
            return float(x[0])
        except Exception:
            return None
    try:
        return float(x)
    except Exception:
        return None

def _collect_dicom_paths(root_path: str):
    files = []
    for r, _, fs in os.walk(root_path):
        for f in fs:
            if f.lower().endswith((".dcm", ".ima")) or "." not in f:
                files.append(os.path.join(r, f))
    return files

def load_series(path: str) -> SimpleSeries:
    """
    Load image frames from DICOMs in a folder (recursively),
    skipping non-image objects (no PixelData) and expanding multiframe.
    """
    if not os.path.exists(path):
        raise ValueError(f"Path does not exist: {path}")

    files_all = _collect_dicom_paths(path)
    if not files_all:
        raise ValueError(f"No DICOM-like files found under: {path}")

    dsets_with_pixels = []
    for fp in files_all:
        try:
            ds = pydicom.dcmread(fp, stop_before_pixels=False, force=True)
            if hasattr(ds, "PixelData"):
                dsets_with_pixels.append(ds)
        except Exception:
            pass

    if not dsets_with_pixels:
        raise ValueError(
            "Found DICOM files but none with PixelData. "
            "Point to a series folder with image slices, or install JPEG decoders "
            "(pylibjpeg, pylibjpeg-libjpeg, pylibjpeg-openjpeg, gdcm) if images are compressed."
        )

    def sort_key(ds):
        inum = getattr(ds, "InstanceNumber", 0) or 0
        ipp = getattr(ds, "ImagePositionPatient", None)
        z = None
        if ipp is not None:
            try:
                z = float(ipp[2])
            except Exception:
                z = None
        return (str(getattr(ds, "SeriesInstanceUID", "")),
                z if z is not None else float(inum),
                int(inum))

    dsets_with_pixels.sort(key=sort_key)

    frames = []
    first = None
    for ds in dsets_with_pixels:
        try:
            arr = ds.pixel_array  
            # Expand multiframe (frames, h, w)
            if arr.ndim == 3:
                for k in range(arr.shape[0]):
                    frames.append(arr[k].astype(np.int16))
            else:
                frames.append(arr.astype(np.int16))
            if first is None:
                first = ds
        except Exception:
            pass

    if not frames:
        raise ValueError(
            "Image datasets found but none could be decoded. "
            "Install JPEG decoders: pip install pylibjpeg pylibjpeg-libjpeg pylibjpeg-openjpeg gdcm"
        )

    try:
        if getattr(first, "PhotometricInterpretation", "") == "MONOCHROME1":
            maxv = max(f.max() for f in frames)
            frames = [maxv - f for f in frames]
    except Exception:
        pass

    wc = _first_number(getattr(first, "WindowCenter", None))
    ww = _first_number(getattr(first, "WindowWidth", None))

    stats = {
        "files_total": len(files_all),
        "files_with_pixeldata": len(dsets_with_pixels),
        "frames_decoded": len(frames),
        "series_uid": str(getattr(first, "SeriesInstanceUID", "")) if first is not None else "",
        "modality": str(getattr(first, "Modality", "")) if first is not None else "",
    }

    return SimpleSeries(frames, wc, ww, stats)
