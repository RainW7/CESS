"""Persist a conditional single-source expectation with embedded provenance."""
import json
import math
from pathlib import Path
import numpy as np
from astropy.io import fits


def _json_safe(value):
    """Represent infinities in open geometry limits as explicit JSON strings."""
    if isinstance(value, dict):
        return {str(k): _json_safe(v) for k, v in value.items()}
    if isinstance(value, (list, tuple, np.ndarray)):
        return [_json_safe(v) for v in value]
    if isinstance(value, (np.integer, np.floating, np.bool_)):
        value = value.item()
    if isinstance(value, float) and not math.isfinite(value):
        if math.isnan(value):
            raise ValueError("NaN provenance is not permitted")
        return "+inf" if value > 0 else "-inf"
    return value


def write_fits(path, image, budget, *, overwrite=False):
    """Write expected-electron image and UTF-8 JSON provenance to one FITS.

    ``image`` is a noiseless 2D array [y,x], and ``budget`` is the dictionary
    returned by a renderer, including the integer global detector ``origin_xy``.
    Extensions EXPECTED and PROVENANCE contain the image and UTF-8 JSON bytes;
    X0/Y0 are detector pixel-center coordinates and BUNIT is electron. No noise,
    background, WCS, or flux renormalization is added. Existing files are not
    overwritten unless explicitly requested.
    """
    data = np.asarray(image, dtype=float)
    if data.ndim != 2 or not data.size or not np.isfinite(data).all() or np.any(data < 0):
        raise ValueError("image must be finite, nonnegative and two-dimensional")
    if not isinstance(budget, dict):
        raise ValueError("budget must be a renderer provenance dictionary")
    origin = np.asarray(budget.get("origin_xy"), dtype=float)
    if (origin.shape != (2,) or not np.isfinite(origin).all() or
            np.any(origin != np.floor(origin))):
        raise ValueError("budget must include integer detector origin_xy")
    if tuple(budget.get("shape_yx", ())) != data.shape:
        raise ValueError("image shape must match the renderer budget")
    if not np.isclose(data.sum(), budget.get("captured_e", np.nan), rtol=1e-12, atol=1e-12):
        raise ValueError("image total must match the renderer budget")
    payload = json.dumps(_json_safe(budget), ensure_ascii=False, allow_nan=False,
                         sort_keys=True, separators=(",", ":")).encode("utf-8")
    image_hdu = fits.ImageHDU(data, name="EXPECTED")
    image_hdu.header["BUNIT"] = ("electron", "expected electrons over total exposure")
    image_hdu.header["X0"] = (int(origin[0]), "global detector x of array [0,0]")
    image_hdu.header["Y0"] = (int(origin[1]), "global detector y of array [0,0]")
    image_hdu.header["MODEL"] = ("CONDITIONAL", "not a calibrated CSST observation")
    meta_hdu = fits.ImageHDU(np.frombuffer(payload, dtype=np.uint8), name="PROVENANCE")
    meta_hdu.header["ENCODING"] = ("UTF-8", "JSON metadata encoding")
    fits.HDUList([fits.PrimaryHDU(), image_hdu, meta_hdu]).writeto(
        Path(path), overwrite=overwrite, checksum=True)
