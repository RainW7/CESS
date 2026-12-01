"""Strict, read-only association of one raw BayeSED file and one CESS product.

This is an input-quality and lineage bridge, not a sky/CCD selection or
scientific calibration. Product rows remain in product order and refer to
zero-based rows of the verified original input. Only simulation products with
explicit schema 2.5/3.0, original-input digest and current quality policy are
accepted. No CESS spectral arrays are used as intrinsic spectra.
"""
from __future__ import annotations

from dataclasses import dataclass
import hashlib
import json
from numbers import Integral
from pathlib import Path

import h5py
import numpy as np

from cess.io.input_quality import FLAG_MEANINGS, POLICY, POLICY_VERSION
from cess.io.products import open_product
from .bayesed import load_bayesed_spectrum


def _text(value):
    return value.decode('utf-8') if isinstance(value, bytes) else str(value)


def _signature(path):
    s = path.stat()
    return (s.st_dev, s.st_ino, s.st_size, s.st_mtime_ns)


def _hash_input(path):
    before = _signature(path)
    h = hashlib.sha256()
    with path.open('rb') as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b''):
            h.update(block)
    if _signature(path) != before:
        raise ValueError('Original input changed during SHA256 calculation')
    return before, h.hexdigest()


@dataclass(frozen=True)
class LinkedRows:
    """Association snapshot. All arrays align with the CESS product rows.

    ``source_rows`` are original BayeSED row indices, ``ids`` are raw IDs,
    ``data_mask`` and ``quality_flags`` preserve the original product values.
    Re-open after either file changes. Product signature is a stat fingerprint,
    not a product content hash; input_sha256 is the whole original file hash.
    """
    input_path: Path
    product_path: Path
    input_signature: tuple
    product_signature: tuple
    input_sha256: str
    schema_version: str
    scientific_revision: str
    source_rows: np.ndarray
    ids: np.ndarray
    data_mask: np.ndarray
    quality_flags: np.ndarray

    def spectrum(self, product_row, *, sed_dataset=None,
                 required_observed_range_aa=None, allow_1d_support_only=False):
        """Read a raw spectrum subject to an explicit historical-quality policy.

        Normally all product mask-2 rows return None. If the caller explicitly
        sets ``allow_1d_support_only=True``, a row whose product flags are
        exactly 256 may instead be checked as a 2-D candidate. Other flag bits,
        including combinations with 256, always remain skipped. This is not a
        finding that the source is valid for 2-D: the original adapter still
        checks raw source quality. When the exception applies, the caller must
        provide ``required_observed_range_aa`` for the target response; this
        checks native endpoint bracketing only, not LSF padding, sampling or
        instrument and morphology assumptions.

        Checks both file stat identities before/after the read; this is not an
        OS-level lock against changes. Explicit ``sed_dataset`` is mandatory if
        the original has multiple candidates. Association by hash and ID alone
        does not identify which component a historical 1D run selected.
        """
        if (isinstance(product_row, (bool, np.bool_)) or
                not isinstance(product_row, Integral) or
                not 0 <= product_row < len(self.source_rows)):
            raise IndexError('product_row must be a zero-based product row')
        if not isinstance(allow_1d_support_only, bool):
            raise TypeError('allow_1d_support_only must be a bool')
        self._check_unchanged()
        flags = int(self.quality_flags[product_row])
        exception_applied = (self.data_mask[product_row] == 2 and flags == 256
                             and allow_1d_support_only)
        if self.data_mask[product_row] == 2 and not exception_applied:
            return None
        if exception_applied and required_observed_range_aa is None:
            raise ValueError('required_observed_range_aa is required for a 1D support-only exception')
        spectrum = load_bayesed_spectrum(
            self.input_path, source_row=int(self.source_rows[product_row]),
            source_id=self.ids[product_row], sed_dataset=sed_dataset,
            required_observed_range_aa=required_observed_range_aa)
        self._check_unchanged()
        spectrum.provenance['cess_product_link'] = {
            'product_path': str(self.product_path), 'product_row': int(product_row),
            'schema_version': self.schema_version, 'scientific_revision': self.scientific_revision,
            'input_sha256': self.input_sha256, 'data_mask': int(self.data_mask[product_row]),
            'input_quality_flags': flags,
            'selection_policy': 'allow_1d_support_only' if allow_1d_support_only else 'strict_product_mask',
            'support_only_exception_applied': bool(exception_applied),
            'two_dimensional_validity': 'not established; evaluate response coverage and 2-D model separately',
            'product_file_stat': list(self.product_signature), 'product_hash': None,
            'spectral_component_equivalence_to_1d': 'not established by row/ID/input hash'}
        return spectrum

    def _check_unchanged(self):
        if (_signature(self.input_path) != self.input_signature or
                _signature(self.product_path) != self.product_signature):
            raise ValueError('Input or product changed after association; rebuild link')


def link_product(input_path, product_path, *, chunk_rows=65536):
    """Verify original-file SHA and all product-to-input row/ID associations.

    No rows are discarded or reordered. Mask 2 is conservatively skipped by
    :meth:`LinkedRows.spectrum` by default; an explicit per-call exception may
    consider rows with exactly flag 256. Bit 256 is a 1D spectral-support
    status and does not mean the underlying SED is damaged. Both files are read-only.
    Output/product stat is recorded but not a full output SHA256. The caller
    must supply an unchanging, complete product, not a live writer's output.
    """
    if isinstance(chunk_rows, bool) or not isinstance(chunk_rows, Integral) or chunk_rows < 1:
        raise ValueError('chunk_rows must be a positive integer')
    raw_path = Path(input_path).expanduser().resolve(strict=True)
    out_path = Path(product_path).expanduser().resolve(strict=True)
    raw_sig, raw_sha = _hash_input(raw_path)
    product_sig = _signature(out_path)
    with h5py.File(raw_path, 'r') as raw, open_product(out_path) as view:
        if view.schema_version not in ('2.5', '3.0'):
            raise ValueError('Require simulation product schema 2.5 or 3.0')
        legacy = view.legacy_view()
        if _text(legacy.attrs.get('pipeline_stage', '')) != 'simulation':
            raise ValueError('Only simulation products can be linked')
        if view.structured and _text(view.attrs.get('product_kind', '')) != 'simulation':
            raise ValueError('Product kind must be simulation')
        declared = _text(legacy.attrs.get('input_sha256', ''))
        if len(declared) != 64 or any(c not in '0123456789abcdef' for c in declared):
            raise ValueError('Product requires a valid original input_sha256')
        if declared != raw_sha:
            raise ValueError('Original input SHA256 does not match product')
        if not isinstance(raw.get('ID', getlink=True), h5py.HardLink):
            raise ValueError('Original ID must be a local hard-linked dataset')
        source_ids = raw['ID']
        if not isinstance(source_ids, h5py.Dataset) or source_ids.ndim != 1 or source_ids.is_virtual or source_ids.external:
            raise ValueError('Original ID must be a local one-dimensional dataset')
        catalog = view.catalog
        catalog_group = view.handle['catalog'] if view.structured else view.handle
        required = ('ID', 'input_row_indices', 'data_mask', 'input_quality_flags')
        if any(key not in catalog for key in required):
            raise ValueError('Product lacks required ID, input rows, mask or quality flags')
        for key in required:
            if not isinstance(catalog_group.get(key, getlink=True), h5py.HardLink):
                raise ValueError('Product association datasets must be local hard links')
            dataset = catalog_group[key]
            if not isinstance(dataset, h5py.Dataset) or dataset.is_virtual or dataset.external:
                raise ValueError('Product association datasets must use local storage')
        ids_ds, rows_ds, mask_ds, flags_ds = (catalog[key] for key in required)
        if ids_ds.ndim != 1:
            raise ValueError('Product ID must be one-dimensional')
        count = len(ids_ds)
        if count == 0:
            raise ValueError('Empty simulation products cannot define an association')
        if any(ds.shape != (count,) for ds in (ids_ds, rows_ds, mask_ds, flags_ds)):
            raise ValueError('Product ID, rows, mask and quality flags must be aligned 1D arrays')
        if source_ids.dtype != ids_ds.dtype or h5py.check_string_dtype(source_ids.dtype) != h5py.check_string_dtype(ids_ds.dtype):
            raise ValueError('Input and product ID dtypes differ')
        if rows_ds.dtype.kind not in 'iu' or mask_ds.dtype.kind not in 'iu' or flags_ds.dtype != np.dtype('uint32'):
            raise ValueError('Input rows/mask must be integer and quality flags must be uint32')
        attrs = flags_ds.attrs
        if (_text(attrs.get('policy_version', '')) != POLICY_VERSION or
                _text(attrs.get('unit', '')) != '1' or _text(attrs.get('axis_order', '')) != 'source' or
                _text(attrs.get('flag_meanings', '')) != ' '.join(FLAG_MEANINGS.values()) or
                not np.array_equal(attrs.get('flag_masks'), np.array(list(FLAG_MEANINGS), dtype=np.uint32))):
            raise ValueError('Missing or incompatible input-quality policy metadata')
        try:
            policy = json.loads(_text(attrs.get('policy_json', '')))
        except (ValueError, TypeError):
            raise ValueError('Invalid input-quality policy JSON') from None
        if policy != POLICY:
            raise ValueError('Input-quality policy differs from current CESS policy')
        rows, ids, masks, flags = rows_ds[:], ids_ds[:], mask_ds[:], flags_ds[:]
        if np.any(rows >= len(source_ids)) or (rows.dtype.kind == 'i' and np.any(rows < 0)):
            raise ValueError('Product contains out-of-range original input rows')
        if len(np.unique(rows)) != count:
            raise ValueError('Duplicate original input rows in product')
        known = sum(FLAG_MEANINGS)
        if np.any(flags & np.uint32(~known & 0xffffffff)):
            raise ValueError('Product contains unknown input-quality flag bits')
        if (not np.all(np.isin(masks, (1, 2))) or
                not np.array_equal(masks == 1, flags == 0)):
            raise ValueError('Product data_mask and quality flags are inconsistent')
        for first in range(0, count, int(chunk_rows)):
            end = min(first + int(chunk_rows), count)
            order = np.argsort(rows[first:end])
            # h5py requires strictly increasing indices. Duplicate rows were rejected above.
            actual = source_ids[rows[first:end][order].astype(np.int64)]
            if not np.array_equal(actual, ids[first:end][order]):
                raise ValueError('Input/product ID mismatch at original source row')
        revision = _text(legacy.attrs.get('cess_repair_revision', 'unknown'))
    if _signature(raw_path) != raw_sig or _signature(out_path) != product_sig:
        raise ValueError('Input or product changed while building association')
    for array in (rows, ids, masks, flags):
        array.setflags(write=False)
    return LinkedRows(raw_path, out_path, raw_sig, product_sig, raw_sha,
                      view.schema_version, revision, rows, ids, masks, flags)
