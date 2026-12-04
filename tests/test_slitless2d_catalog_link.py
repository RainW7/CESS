"""Lineage checks with synthetic, read-only input/product pairs."""
import hashlib

import h5py
import numpy as np
import pytest

from cess.io.input_quality import write_input_quality
from cess.io.products import convert_product
from cess.slitless2d import catalog_link
from cess.slitless2d.catalog_link import link_product
from cess.slitless2d.bayesed import InputContractError


def pair(tmp_path, *, rows=(2, 0, 1), flags=(0, 256, 64)):
    raw, product = tmp_path / 'raw.h5', tmp_path / 'product.h5'
    ids = np.array([b'a', b'b', b'c'], dtype='S5')
    with h5py.File(raw, 'w') as f:
        f['ID'] = ids
        f['parameters_name'] = np.array(['RA', 'DEC', 'MAG_G', 'MAG_R', 'MAG_Z',
                                        'log(M*)[0,1]_{MAL}', 'z_{MAL}'], dtype='S40')
        f['parameters'] = np.tile([10., 20., 21., 21., 21., 10., .5], (3, 1))
        g = f.create_group('best_fit')
        g['wavelength_rest'] = [.1, .3, .5, 1.]
        g['wavelength_rest'].attrs['unit'] = 'um'
        g['z'] = [.5, .5, .5]
        g['spec_total'] = np.ones((3, 4))
        g['spec_total'].attrs['unit'] = 'uJy'
    digest = hashlib.sha256(raw.read_bytes()).hexdigest()
    with h5py.File(product, 'w') as f:
        f.attrs['schema_version'] = '2.5'
        f.attrs['pipeline_stage'] = 'simulation'
        f.attrs['input_sha256'] = digest
        f.attrs['cess_repair_revision'] = 'synthetic'
        f['ID'] = ids[list(rows)]
        f['input_row_indices'] = np.array(rows, dtype=np.int64)
        f['data_mask'] = np.where(np.array(flags) == 0, 1, 2)
        write_input_quality(f, flags)
    return raw, product


@pytest.mark.parametrize('schema', ['2.5', '3.0'])
def test_verified_association_preserves_order_and_skips_masked(tmp_path, schema):
    raw, product = pair(tmp_path)
    if schema == '3.0':
        new = tmp_path / 'structured.h5'
        convert_product(product, new)
        product = new
    before_raw, before_product = raw.read_bytes(), product.read_bytes()
    linked = link_product(raw, product, chunk_rows=2)
    assert linked.schema_version == schema
    assert linked.ids.tolist() == [b'c', b'a', b'b']
    assert linked.source_rows.tolist() == [2, 0, 1]
    assert linked.quality_flags.tolist() == [0, 256, 64]
    assert linked.spectrum(1) is None and linked.spectrum(2) is None
    spec = linked.spectrum(0)
    assert spec.provenance['source_row'] == 2
    assert spec.provenance['cess_product_link']['product_row'] == 0
    assert not linked.source_rows.flags.writeable
    assert raw.read_bytes() == before_raw and product.read_bytes() == before_product


@pytest.mark.parametrize('mutate, message', [
    ('digest_missing', 'input_sha256'), ('digest_wrong', 'does not match'),
    ('duplicate', 'Duplicate'), ('out_of_range', 'out-of-range'),
    ('id', 'ID mismatch'), ('mask', 'inconsistent'), ('policy', 'policy metadata'),
    ('unknown_flag', 'unknown input-quality'), ('missing_flag', 'lacks required'),
    ('kind', 'Only simulation'),
])
def test_inconsistent_pair_fails_closed(tmp_path, mutate, message):
    raw, product = pair(tmp_path)
    with h5py.File(product, 'r+') as f:
        if mutate == 'digest_missing': del f.attrs['input_sha256']
        if mutate == 'digest_wrong': f.attrs['input_sha256'] = '0' * 64
        if mutate == 'duplicate': f['input_row_indices'][0] = 0
        if mutate == 'out_of_range': f['input_row_indices'][0] = 3
        if mutate == 'id': f['ID'][0] = b'wrong'
        if mutate == 'mask': f['data_mask'][0] = 2
        if mutate == 'policy': f['input_quality_flags'].attrs['policy_version'] = 'unknown'
        if mutate == 'unknown_flag': f['input_quality_flags'][0] = 512
        if mutate == 'missing_flag': del f['input_quality_flags']
        if mutate == 'kind': f.attrs['pipeline_stage'] = 'emission_line_postprocess'
    with pytest.raises(ValueError, match=message):
        link_product(raw, product)


@pytest.mark.parametrize('which', ['raw', 'product'])
def test_file_change_after_association_rejected(tmp_path, which):
    raw, product = pair(tmp_path)
    linked = link_product(raw, product)
    path = raw if which == 'raw' else product
    with h5py.File(path, 'r+') as f:
        f.attrs['new'] = 'file changed'
    with pytest.raises(ValueError, match='changed after association'):
        linked.spectrum(0)


def test_no_rehash_during_row_access(tmp_path, monkeypatch):
    raw, product = pair(tmp_path)
    linked = link_product(raw, product)
    def forbidden(*args):
        raise AssertionError('source was unexpectedly rehashed')
    monkeypatch.setattr(catalog_link, '_hash_input', forbidden)
    assert linked.spectrum(0).provenance['source_row'] == 2
    assert linked.spectrum(1) is None


def test_external_product_link_rejected(tmp_path):
    raw, product = pair(tmp_path)
    with h5py.File(product, 'r+') as f:
        del f['ID']
        f['ID'] = h5py.ExternalLink(str(raw), '/ID')
    with pytest.raises(ValueError, match='local hard links'):
        link_product(raw, product)


def test_duplicate_ids_are_disambiguated_by_original_row(tmp_path):
    raw, product = pair(tmp_path, rows=(0, 1, 2), flags=(0, 0, 0))
    with h5py.File(raw, 'r+') as f:
        f['ID'][1] = b'a'
    digest = hashlib.sha256(raw.read_bytes()).hexdigest()
    with h5py.File(product, 'r+') as f:
        f.attrs['input_sha256'] = digest
        f['ID'][1] = b'a'
    linked = link_product(raw, product)
    assert linked.ids.tolist() == [b'a', b'a', b'c']
    assert linked.spectrum(0).provenance['source_row'] == 0
    assert linked.spectrum(1).provenance['source_row'] == 1


def test_subset_association_does_not_imply_entire_catalogue(tmp_path):
    raw, product = pair(tmp_path, rows=(2, 0), flags=(0, 0))
    linked = link_product(raw, product)
    assert linked.source_rows.tolist() == [2, 0]
    assert len(linked.ids) == 2
    assert linked.spectrum(0).provenance['source_row'] == 2


def test_empty_product_rejected(tmp_path):
    raw, product = pair(tmp_path, rows=(), flags=())
    with pytest.raises(ValueError, match='Empty simulation products'):
        link_product(raw, product)


def test_1d_support_only_requires_opt_in_and_records_original_status(tmp_path):
    raw, product = pair(tmp_path, flags=(0, 256, 320))
    linked = link_product(raw, product)
    assert linked.spectrum(1) is None
    with pytest.raises(ValueError, match='required_observed_range_aa is required'):
        linked.spectrum(1, allow_1d_support_only=True)
    spectrum = linked.spectrum(1, allow_1d_support_only=True,
                               required_observed_range_aa=(2000., 10000.))
    p = spectrum.provenance['cess_product_link']
    assert p['scientific_revision'] == 'synthetic'
    assert p['input_quality_flags'] == 256 and p['data_mask'] == 2
    assert p['selection_policy'] == 'allow_1d_support_only'
    assert p['support_only_exception_applied'] is True
    assert spectrum.provenance['coverage']['required_observed_range_aa'] == [2000., 10000.]
    assert linked.spectrum(2, allow_1d_support_only=True) is None
    ordinary = linked.spectrum(0, allow_1d_support_only=True)
    assert not ordinary.provenance['cess_product_link']['support_only_exception_applied']
    with pytest.raises(TypeError, match='must be a bool'):
        linked.spectrum(1, allow_1d_support_only='false')


def test_1d_support_exception_still_checks_2d_range_and_raw_quality(tmp_path):
    raw, product = pair(tmp_path)
    linked = link_product(raw, product)
    with pytest.raises(InputContractError, match='coverage'):
        linked.spectrum(1, allow_1d_support_only=True,
                        required_observed_range_aa=(1000., 16000.))
    with h5py.File(raw, 'r+') as f:
        f['best_fit/spec_total'][0, 0] = -1.
    with h5py.File(product, 'r+') as f:
        f.attrs['input_sha256'] = hashlib.sha256(raw.read_bytes()).hexdigest()
    linked = link_product(raw, product)
    with pytest.raises(InputContractError, match='nonnegative'):
        linked.spectrum(1, allow_1d_support_only=True,
                        required_observed_range_aa=(2000., 10000.))
