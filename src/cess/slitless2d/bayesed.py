"""Read one original BayeSED source for the experimental 2-D renderer.

The current CESS input convention is a shared rest wavelength in micrometres
and source-aligned, already observed-normalized f_nu in microJy. Redshift moves
the wavelength axis only. See src/cess/pipeline/common.py:prepare_input and
src/cess/spectra/operator.py:kernels_convolve. This adapter never reads CESS
``flux_ujy`` products, modifies the input, or infers a template LSF line shape.

Only the selected SED and parameter rows, one redshift/ID, shared wavelength
and parameter names are loaded.
ID-only lookup scans ID in bounded blocks to reject duplicate matches. File
stat plus selected-array hashes identify the read selection; they are not a
whole-file hash or a certificate that other catalogue rows are unchanged.
"""
from __future__ import annotations

from dataclasses import dataclass
import hashlib
import json
from numbers import Integral
from pathlib import Path
from typing import Any, Mapping

import h5py
import numpy as np
from cess.io.input_quality import REQUIRED_PARAMETERS, input_quality_flags, FLAG_MEANINGS
from .models import Spectrum


class InputContractError(ValueError):
    """An explicit source selection or the original input contract is invalid."""


class InvalidSourceRow(InputContractError):
    """Row-local quality or wavelength support failure in a readable catalogue."""


@dataclass(frozen=True)
class BayeSEDSource:
    """Detached single-source arrays and JSON-serializable read provenance.

    ``source_id`` preserves a bytes ID as bytes, including non-UTF8 content.
    Wavelength and fnu arrays are float64, one dimensional and read-only.
    ``template_lsf`` is always ``{'mode': 'unknown'}``; nominal information is
    provenance only and never authorizes smoothing or deconvolution.
    """

    source_id: bytes | str | int | float
    source_row: int
    wavelength_rest_um: np.ndarray
    wavelength_observed_aa: np.ndarray
    fnu_ujy: np.ndarray
    redshift: float
    template_lsf: dict[str, str]
    nominal_lsf_evidence: dict[str, Any]
    provenance: dict[str, Any]


_WAVE_PATH = "best_fit/wavelength_rest"
_Z_PATH = "best_fit/z"
_CONTRACT_REFERENCES = [
    "src/cess/pipeline/common.py:prepare_input",
    "src/cess/spectra/operator.py:kernels_convolve",
    "src/cess/io/input_quality.py:input_quality_flags",
    "docs/USER_GUIDE_zh-CN.md:Input HDF5 contract",
]


def _text(value: Any) -> str:
    if isinstance(value, bytes):
        return value.decode("utf-8", errors="strict")
    return str(value)


def _identity(value: Any) -> bytes | str | int | float:
    value = value.item() if isinstance(value, np.generic) else value
    if isinstance(value, (bytes, str)):
        return value
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise InputContractError("ID must contain scalar byte/string or numeric values")
    if isinstance(value, float) and not np.isfinite(value):
        raise InputContractError("Nonfinite catalogue ID is unsupported")
    return value


def _same_id(actual: Any, requested: Any) -> bool:
    actual, requested = _identity(actual), _identity(requested)
    if isinstance(actual, bytes) and isinstance(requested, str):
        requested = requested.encode("utf-8")
    elif isinstance(actual, str) and isinstance(requested, bytes):
        actual = actual.encode("utf-8")
    # Do not coerce b'001' to numeric 1 or stringify numeric identifiers.
    if isinstance(actual, (bytes, str)) != isinstance(requested, (bytes, str)):
        return False
    if isinstance(actual, (int, float)) and type(actual) is not type(requested):
        return False
    return actual == requested


def _json_id(value: Any) -> dict[str, Any]:
    value = _identity(value)
    if isinstance(value, bytes):
        return {"type": "bytes", "hex": value.hex(),
                "display_utf8_backslashreplace": value.decode("utf-8", errors="backslashreplace")}
    return {"type": type(value).__name__, "value": value}


def _stat(path: Path) -> dict[str, int]:
    stat = path.stat()
    return {"size_bytes": stat.st_size, "mtime_ns": stat.st_mtime_ns,
            "device": stat.st_dev, "inode": stat.st_ino}


def _dataset(handle: h5py.File, name: str) -> h5py.Dataset:
    """Resolve only local hard-linked datasets, with no external/VDS storage."""
    current: h5py.Group | h5py.Dataset = handle
    for part in name.strip("/").split("/"):
        if not isinstance(current, h5py.Group) or part not in current:
            raise InputContractError("Missing required dataset /" + name.strip("/"))
        if not isinstance(current.get(part, getlink=True), h5py.HardLink):
            raise InputContractError("Linked/external source datasets are unsupported: /" + name.strip("/"))
        current = current[part]
    if not isinstance(current, h5py.Dataset):
        raise InputContractError("Expected a dataset at /" + name.strip("/"))
    if current.is_virtual or current.external:
        raise InputContractError("Virtual/external source storage is unsupported: " + current.name)
    return current


def _numeric(dataset: h5py.Dataset) -> None:
    if dataset.dtype.kind not in "iuf":
        raise InputContractError("Expected real numeric data: " + dataset.name)


def _unit(dataset: h5py.Dataset, expected: str) -> dict[str, Any]:
    aliases = {
        "um": {"um", "micron", "microns", "micrometer", "micrometre"},
        "uJy": {"ujy", "microjy", "microjansky"},
        "1": {"1", "dimensionless", ""},
    }
    attrs: dict[str, str] = {}
    for key in ("unit", "units"):
        if key in dataset.attrs:
            raw = dataset.attrs[key]
            if np.ndim(raw) != 0:
                raise InputContractError("Unit attribute must be scalar: " + dataset.name)
            value = _text(raw)
            normalized = value.strip().replace("μ", "u").replace("µ", "u").casefold()
            if normalized not in aliases[expected]:
                raise InputContractError(
                    f"Unit conflicts with CESS input contract at {dataset.name}: {key}={value!r}; expected {expected}")
            attrs[key] = value
    return {"interpreted_unit": expected, "attributes": attrs,
            "basis": "explicit attribute consistent with CESS input contract" if attrs else
                     "CESS BayeSED input contract; no unit attribute present"}


def _array_record(dataset: h5py.Dataset, selected: np.ndarray,
                  selection: str) -> dict[str, Any]:
    selected = np.asarray(selected)
    if selected.dtype.hasobject:
        # Object-array bytes contain process pointers. Hash logical vlen values
        # with length framing instead, retaining the HDF5 dtype in metadata.
        payload = bytearray()
        for item in selected.flat:
            value = _identity(item)
            raw = value if isinstance(value, bytes) else _text(value).encode("utf-8")
            payload.extend(len(raw).to_bytes(8, "little"))
            payload.extend(raw)
        encoding = "length-prefixed logical vlen ID values (8-byte little-endian lengths)"
    else:
        payload = np.ascontiguousarray(selected).tobytes(order="C")
        encoding = "selected array C-order raw bytes; dtype and shape recorded separately"
    return {"dataset_path": dataset.name, "dataset_shape": list(dataset.shape),
            "dataset_dtype": dataset.dtype.str, "selection": selection,
            "selected_shape": list(selected.shape), "selected_dtype": selected.dtype.str,
            "selected_array_sha256": hashlib.sha256(payload).hexdigest(),
            "hash_encoding": encoding}


def _lsf_attributes(objects: list[h5py.Group | h5py.Dataset]) -> dict[str, Any]:
    evidence = {}
    for obj in objects:
        for key in obj.attrs:
            if not any(token in key.casefold() for token in ("lsf", "resolution", "resolving")):
                continue
            raw = obj.attrs[key]
            array = np.asarray(raw)
            if array.size > 64:
                evidence[obj.name + ":" + key] = {"status": "not copied: large metadata attribute",
                                                     "shape": list(array.shape)}
            elif array.dtype.kind in "iufb" and np.isfinite(array).all():
                evidence[obj.name + ":" + key] = array.tolist()
            else:
                evidence[obj.name + ":" + key] = repr(raw)
    return evidence


def load_bayesed_source(
    path: str | Path, *, source_row: int | None = None,
    source_id: bytes | str | int | float | None = None,
    sed_dataset: str | None = None,
    required_observed_range_aa: tuple[float, float] | None = None,
    nominal_lsf_evidence: Mapping[str, Any] | None = None,
    id_scan_chunk_rows: int = 65536,
) -> BayeSEDSource:
    """Load a source from the original input without extra fnu/z scaling.

    ``source_row`` is the original zero-based file row, not a CESS product row.
    ID-only selection rejects duplicate IDs; a supplied row resolves duplicates
    and, when ID is also supplied, must match it exactly. String input matches
    byte IDs by UTF8 encoding; numeric/string coercion is never performed.

    ``sed_dataset`` explicitly selects a direct ``best_fit/spec_*`` dataset.
    When omitted, exactly one such dataset must exist; multiple candidates are
    an error, including when one happens to be named spec_total. No component
    addition or physical meaning is inferred from a name. Unit attrs, if given,
    must agree with the current um/uJy contract; absent attrs are recorded as a
    contract assumption. Redshift follows the current broad CESS safety bounds
    [1e-8,10], not a population or instrument calibration criterion.

    Optional coverage checks require native observed endpoints to bracket the
    requested interval. They do not certify LSF padding, spectral resolution,
    or narrow-feature sampling. Returned arrays remain on their native knots.
    """
    if source_row is None and source_id is None:
        raise InputContractError("Provide source_row or source_id")
    if source_row is not None and (isinstance(source_row, (bool, np.bool_)) or
                                   not isinstance(source_row, Integral)):
        raise InputContractError("source_row must be an integer original input row")
    if isinstance(id_scan_chunk_rows, (bool, np.bool_)) or not isinstance(id_scan_chunk_rows, Integral) or id_scan_chunk_rows < 1:
        raise InputContractError("id_scan_chunk_rows must be a positive integer")
    requested_range = None
    if required_observed_range_aa is not None:
        requested_range = np.asarray(required_observed_range_aa, dtype=float)
        if (requested_range.shape != (2,) or not np.isfinite(requested_range).all() or
                requested_range[0] <= 0 or requested_range[0] >= requested_range[1]):
            raise InputContractError("required_observed_range_aa must be positive increasing finite endpoints")
    supplied_evidence = {} if nominal_lsf_evidence is None else dict(nominal_lsf_evidence)
    try:
        # Copy to detach caller-owned containers and enforce portable metadata.
        supplied_evidence = json.loads(json.dumps(supplied_evidence, allow_nan=False))
    except (TypeError, ValueError) as error:
        raise InputContractError("nominal_lsf_evidence must be finite JSON-serializable metadata") from error
    resolved = Path(path).expanduser().resolve(strict=True)
    before = _stat(resolved)
    with h5py.File(resolved, "r") as handle:
        if ("product_kind" in handle.attrs or "parameters_grism" in handle or
                ("catalog" in handle and "provenance" in handle)):
            raise InputContractError("Expected original BayeSED input, not a CESS simulation product")
        ids = _dataset(handle, "ID")
        if ids.ndim != 1 or ids.size == 0 or ids.dtype.kind not in "SUOiu f".replace(" ", ""):
            raise InputContractError("ID must be a nonempty one-dimensional scalar-ID dataset")
        if "best_fit" not in handle or not isinstance(handle["best_fit"], h5py.Group):
            raise InputContractError("Missing original BayeSED best_fit group")
        group = handle["best_fit"]
        # Do not hide an additional soft/external link from ambiguity checks.
        candidates = sorted(name for name in group if name.startswith("spec_"))
        if sed_dataset is None:
            if len(candidates) != 1:
                raise InputContractError("Explicit sed_dataset required; best_fit/spec_* candidates: " + repr(candidates))
            sed_name = "best_fit/" + candidates[0]
            sed_selection = "sole spec_* dataset; exact path recorded, no component semantics inferred"
        else:
            sed_name = str(sed_dataset).strip("/")
            parts = sed_name.split("/")
            if len(parts) != 2 or parts[0] != "best_fit" or not parts[1].startswith("spec_"):
                raise InputContractError("sed_dataset must explicitly name best_fit/spec_*, never CESS flux_ujy")
            sed_selection = "caller-selected exact dataset path"
        wave_ds, z_ds, sed_ds = (_dataset(handle, name) for name in (_WAVE_PATH, _Z_PATH, sed_name))
        params_ds = _dataset(handle, 'parameters')
        names_ds = _dataset(handle, 'parameters_name')
        for dataset in (wave_ds, z_ds, sed_ds):
            _numeric(dataset)
        _numeric(params_ds)
        if wave_ds.ndim != 1 or wave_ds.size < 2:
            raise InputContractError("best_fit/wavelength_rest must be shared shape (W,), W >= 2")
        if z_ds.shape != (ids.size,) or sed_ds.shape != (ids.size, wave_ds.size):
            raise InputContractError("Source alignment requires z (N,) and selected spec_* (N,W) aligned with ID and wavelength_rest")
        if (params_ds.ndim != 2 or params_ds.shape[0] != ids.size or
                names_ds.ndim != 1 or names_ds.shape[0] != params_ds.shape[1]):
            raise InputContractError('parameters and parameters_name must align with the original ID rows')
        if source_row is None:
            requested = _identity(source_id)
            matches = []
            for start in range(0, ids.size, int(id_scan_chunk_rows)):
                block = ids[start:start + int(id_scan_chunk_rows)]
                for offset, value in enumerate(block):
                    if _same_id(value, requested):
                        matches.append(start + offset)
                        if len(matches) > 1:
                            raise InputContractError("Ambiguous duplicate source_id; provide the original source_row")
            if not matches:
                raise InputContractError("source_id not found in original input")
            row = matches[0]
        else:
            row = int(source_row)
            if not 0 <= row < ids.size:
                raise InputContractError(f"source_row must be in [0,{ids.size})")
        id_raw = ids[row:row + 1]
        selected_id = _identity(id_raw[0])
        if source_id is not None and not _same_id(selected_id, source_id):
            raise InputContractError("source_row and source_id do not match the original input")
        wave_raw, z_raw, sed_raw = wave_ds[:], z_ds[row:row + 1], sed_ds[row]
        names_raw, params_raw = names_ds[:], params_ds[row]
        try:
            names = [_text(name) for name in names_raw]
        except UnicodeDecodeError as error:
            raise InputContractError('parameters_name must contain UTF-8 names') from error
        required_indices = {}
        for name in REQUIRED_PARAMETERS:
            matches = [i for i, item in enumerate(names) if item == name]
            if len(matches) != 1:
                raise InputContractError('parameters_name must contain exactly one ' + name)
            required_indices[name] = matches[0]
        rest, z, fnu = np.asarray(wave_raw, dtype=float), float(z_raw[0]), np.asarray(sed_raw, dtype=float)
        if (not np.isfinite(rest).all() or np.any(rest <= 0) or np.any(np.diff(rest) <= 0)):
            raise InputContractError("Rest wavelength must be finite, positive and strictly increasing; no sorting or repair")
        if not np.isfinite(z) or not 1e-8 <= z <= 10.:
            raise InvalidSourceRow("best_fit/z must be finite within current CESS safety range [1e-8,10]")
        if not np.isfinite(fnu).all() or np.any(fnu < 0) or np.any(fnu > 1e100):
            raise InvalidSourceRow("Selected intrinsic fnu must be finite, nonnegative and <=1e100; no clipping")
        parameters = {name: np.array([params_raw[index]], dtype=float)
                      for name, index in required_indices.items()}
        quality = int(input_quality_flags(parameters, fnu[None, :], np.array([z]))[0])
        if quality:
            reasons = [meaning for bit, meaning in FLAG_MEANINGS.items() if quality & bit]
            raise InvalidSourceRow(f'Selected input row fails CESS quality flags {quality}: {reasons}')
        units = {wave_ds.name: _unit(wave_ds, "um"), z_ds.name: _unit(z_ds, "1"),
                 sed_ds.name: _unit(sed_ds, "uJy")}
        observed = rest * 1e4 * (1. + z)
        if not np.isfinite(observed).all() or np.any(np.diff(observed) <= 0):
            raise InputContractError("Observed wavelength conversion overflowed or lost monotonicity")
        if requested_range is not None and (observed[0] > requested_range[0] or observed[-1] < requested_range[1]):
            raise InvalidSourceRow(
                f"Insufficient observed wavelength coverage: [{observed[0]}, {observed[-1]}] AA does not bracket {requested_range.tolist()}")
        selected_arrays = {
            "ID": _array_record(ids, id_raw, f"[{row}:{row + 1}]"),
            "wavelength_rest": _array_record(wave_ds, wave_raw, "[:] shared wavelength only"),
            "redshift": _array_record(z_ds, z_raw, f"[{row}:{row + 1}]"),
            "fnu": _array_record(sed_ds, sed_raw, f"[{row},:]"),
            "parameters": _array_record(params_ds, params_raw, f"[{row},:]"),
            "parameter_names": _array_record(names_ds, names_raw, "[:]"),
        }
        lsf_attrs = _lsf_attributes([handle, group, wave_ds, sed_ds])
    after = _stat(resolved)
    if before != after:
        raise InputContractError("Input file stat changed during selection read; retry against a stable input")
    nominal = {"caller_supplied": supplied_evidence, "hdf5_attribute_evidence": lsf_attrs,
               "status": "recorded only; applicability and LSF shape unverified",
               "used_for_broadening_or_deconvolution": False,
               "filename_or_sampling_implies_lsf": False}
    summary = {"source_row": row, "source_id": _json_id(selected_id), "arrays": selected_arrays}
    provenance = {
        "adapter": "cess-plus-2d-original-bayesed-v1", "source_path": str(resolved),
        "file_stat_before": before, "file_stat_after": after,
        "file_sha256": None, "file_hash_status": "not computed; entire large file was not loaded or hashed",
        "content_summary_scope": "selected ID/z/SED/parameter row, shared wavelength and parameter names; unselected content is not certified",
        "selected_content_sha256": hashlib.sha256(json.dumps(summary, sort_keys=True, separators=(",", ":")).encode()).hexdigest(),
        **summary, "sed_selection": sed_selection, "unit_evidence": units,
        "input_contract_references": _CONTRACT_REFERENCES,
        "transformation": {"wavelength_observed_aa": "wavelength_rest_um * 1e4 * (1 + best_fit/z)",
                           "fnu_ujy": "unchanged upstream observed-normalized fnu; no distance/redshift flux factor",
                           "sed_interpolation": "none; native knots retained"},
        "coverage": {"observed_endpoints_aa": [float(observed[0]), float(observed[-1])],
                     "required_observed_range_aa": None if requested_range is None else requested_range.tolist(),
                     "check": "not requested" if requested_range is None else "endpoint bracketing passed; no extrapolation",
                     "limitations": "not an LSF-padding, narrow-feature sampling or physical resolution validation"},
        "template_lsf": {"mode": "unknown"}, "nominal_lsf_evidence": nominal,
        "quality": {"flags": quality, "policy": "cess.input-quality.v1",
                    "scope": "selected raw parameters, SED and redshift; not the 1D band support flag 256 or a scientific certification"},
        "raw_input_modified": False,
    }
    for array in (rest, observed, fnu):
        array.setflags(write=False)
    return BayeSEDSource(selected_id, row, rest, observed, fnu, z,
                         {"mode": "unknown"}, nominal, provenance)


def load_bayesed_spectrum(path: str | Path, **selection) -> Spectrum:
    """Return a renderer-ready Spectrum with full selected-row provenance.

    See :func:`load_bayesed_source` for selection, native wavelength handling,
    quality checks, and the limited scope of content hashes. This function does
    not infer a spatial model, detector, instrument response, or template LSF.
    """
    source = load_bayesed_source(path, **selection)
    return Spectrum(source.wavelength_observed_aa, source.fnu_ujy, source.provenance)


__all__ = ["BayeSEDSource", "InputContractError", "load_bayesed_source",
           "load_bayesed_spectrum"]
