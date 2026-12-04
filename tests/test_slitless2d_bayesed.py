"""Targeted adapter checks using only synthetic tmp_path input catalogues."""
import hashlib
import json
from pathlib import Path

import h5py
import numpy as np
import pytest

from cess.slitless2d import bayesed as input_adapter
from cess.slitless2d.bayesed import InputContractError, load_bayesed_source, load_bayesed_spectrum


def make_input(tmp_path, *, ids=None, wave=None, flux=None, redshift=None,
               units=True, sed_name="spec_total"):
    path = tmp_path / "synthetic_bayesed.hdf5"
    ids = np.asarray([b"001", b"second", b"third"], dtype="S12") if ids is None else np.asarray(ids)
    wave = np.array([.1, .3, .5, 1.]) if wave is None else np.asarray(wave)
    flux = np.arange(ids.size * wave.size, dtype=float).reshape(ids.size, wave.size) if flux is None else np.asarray(flux)
    redshift = np.full(ids.size, .5) if redshift is None else np.asarray(redshift)
    with h5py.File(path, "x") as handle:
        handle["ID"] = ids
        names = ['RA', 'DEC', 'MAG_G', 'MAG_R', 'MAG_Z', 'log(M*)[0,1]_{MAL}', 'z_{MAL}']
        handle['parameters_name'] = np.array(names, dtype='S40')
        handle['parameters'] = np.tile([10., 20., 21., 21., 21., 10., .5], (ids.size, 1))
        group = handle.create_group("best_fit")
        group["wavelength_rest"] = wave
        group["z"] = redshift
        group[sed_name] = flux
        if units:
            group["wavelength_rest"].attrs["unit"] = "um"
            group[sed_name].attrs["unit"] = "uJy"
    return path


def file_sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def test_single_row_units_normalization_hashes_and_readonly(tmp_path):
    path = make_input(tmp_path)
    original = file_sha(path)
    source = load_bayesed_source(path, source_row=1, source_id="second",
                                 required_observed_range_aa=(1500., 15000.))
    assert source.source_id == b"second"
    assert source.source_row == 1 and source.redshift == .5
    np.testing.assert_array_equal(source.wavelength_observed_aa, np.array([1500., 4500., 7500., 15000.]))
    np.testing.assert_array_equal(source.fnu_ujy, [4., 5., 6., 7.])
    assert not source.fnu_ujy.flags.writeable
    assert source.template_lsf == {"mode": "unknown"}
    p = source.provenance
    assert p["source_id"]["hex"] == b"second".hex()
    assert p["arrays"]["fnu"]["dataset_path"] == "/best_fit/spec_total"
    assert p["arrays"]["fnu"]["dataset_shape"] == [3, 4]
    assert p["arrays"]["fnu"]["selected_array_sha256"] == hashlib.sha256(np.arange(4., 8.).tobytes()).hexdigest()
    assert p["file_sha256"] is None
    assert p["file_stat_before"] == p["file_stat_after"]
    assert json.loads(json.dumps(p, allow_nan=False)) == p
    assert file_sha(path) == original


def test_renderer_spectrum_and_invalid_metadata_flags(tmp_path):
    path = make_input(tmp_path)
    spec = load_bayesed_spectrum(path, source_row=1, source_id='second')
    np.testing.assert_array_equal(spec.wave_A, [1500., 4500., 7500., 15000.])
    assert spec.provenance['source_row'] == 1
    assert spec.provenance['quality']['flags'] == 0
    with h5py.File(path, 'r+') as handle:
        handle['parameters'][1, 0] = 500.
    with pytest.raises(InputContractError, match='ra_out_of_range'):
        load_bayesed_spectrum(path, source_row=1)


def test_missing_and_duplicate_quality_parameter_rejected(tmp_path):
    path = make_input(tmp_path)
    with h5py.File(path, 'r+') as handle:
        handle['parameters_name'][0] = b'DEC'
    with pytest.raises(InputContractError, match='exactly one RA'):
        load_bayesed_spectrum(path, source_row=0)


def test_lookup_scans_id_blocks_and_preserves_non_utf8(tmp_path):
    path = make_input(tmp_path, ids=np.array([b"first", b"\xffa", b"last"], dtype="S12"))
    source = load_bayesed_source(path, source_id=b"\xffa", id_scan_chunk_rows=1)
    assert source.source_row == 1 and source.source_id == b"\xffa"
    assert source.provenance["source_id"]["hex"] == "ff61"


def test_duplicate_id_requires_row_even_across_blocks(tmp_path):
    path = make_input(tmp_path, ids=np.array([b"same", b"other", b"same"]))
    with pytest.raises(InputContractError, match="Ambiguous duplicate"):
        load_bayesed_source(path, source_id=b"same", id_scan_chunk_rows=1)
    source = load_bayesed_source(path, source_row=2, source_id=b"same")
    assert source.source_row == 2


@pytest.mark.parametrize("selection, message", [
    ({}, "Provide source_row"),
    ({"source_row": -1}, "source_row must be in"),
    ({"source_row": 3}, "source_row must be in"),
    ({"source_row": True}, "must be an integer"),
    ({"source_row": .5}, "must be an integer"),
    ({"source_id": b"missing"}, "not found"),
    ({"source_id": 1}, "not found"),
    ({"source_row": 0, "source_id": "1"}, "do not match"),
    ({"source_row": 0, "id_scan_chunk_rows": 0}, "positive integer"),
])
def test_invalid_or_mismatched_selection(tmp_path, selection, message):
    path = make_input(tmp_path)
    with pytest.raises(InputContractError, match=message):
        load_bayesed_source(path, **selection)


def test_integer_ids_are_not_string_coerced(tmp_path):
    path = make_input(tmp_path, ids=np.array([21, 22, 23], dtype="i8"))
    assert load_bayesed_source(path, source_id=22).source_id == 22
    with pytest.raises(InputContractError, match="not found"):
        load_bayesed_source(path, source_id="22")
    with pytest.raises(InputContractError, match="not found"):
        load_bayesed_source(path, source_id=22.0)


def test_sed_link_is_not_hidden_from_ambiguity_check(tmp_path):
    path = make_input(tmp_path)
    with h5py.File(path, 'r+') as handle:
        handle['best_fit/spec_other'] = h5py.SoftLink('/best_fit/spec_total')
    with pytest.raises(InputContractError, match='Explicit sed_dataset'):
        load_bayesed_source(path, source_row=0)


def test_multiple_components_require_exact_explicit_path(tmp_path):
    path = make_input(tmp_path)
    with h5py.File(path, "r+") as handle:
        handle["best_fit/spec_line"] = np.full((3, 4), 42.)
        handle["best_fit/spec_line"].attrs["unit"] = "uJy"
        handle["GI/flux_ujy"] = np.full((3, 4), -999.)
    with pytest.raises(InputContractError, match="Explicit sed_dataset required"):
        load_bayesed_source(path, source_row=0)
    source = load_bayesed_source(path, source_row=0, sed_dataset="/best_fit/spec_line")
    np.testing.assert_array_equal(source.fnu_ujy, np.full(4, 42.))
    assert source.provenance["arrays"]["fnu"]["dataset_path"] == "/best_fit/spec_line"
    with pytest.raises(InputContractError, match="never CESS flux_ujy"):
        load_bayesed_source(path, source_row=0, sed_dataset="GI/flux_ujy")
    with pytest.raises(InputContractError, match="Missing required dataset"):
        load_bayesed_source(path, source_row=0, sed_dataset="best_fit/spec_missing")


def test_unusual_sole_upstream_name_and_absent_unit_evidence(tmp_path):
    name = "spec_csp_sfh200_bc2003_hr_stelib_chab_neb_300r_i0100_2dal8[0,1]"
    path = make_input(tmp_path, units=False, sed_name=name)
    source = load_bayesed_source(path, source_row=0)
    assert source.provenance["arrays"]["fnu"]["dataset_path"] == "/best_fit/" + name
    assert "no unit attribute" in source.provenance["unit_evidence"]["/best_fit/" + name]["basis"]
    assert source.template_lsf == {"mode": "unknown"}
    assert not source.nominal_lsf_evidence["filename_or_sampling_implies_lsf"]


@pytest.mark.parametrize("dataset, value", [
    ("wavelength_rest", "AA"), ("spec_total", "Jy"), ("z", "km/s"),
])
def test_conflicting_units_are_rejected(tmp_path, dataset, value):
    path = make_input(tmp_path)
    with h5py.File(path, "r+") as handle:
        handle["best_fit/" + dataset].attrs["unit"] = value
    with pytest.raises(InputContractError, match="Unit conflicts"):
        load_bayesed_source(path, source_row=0)


@pytest.mark.parametrize("wave", [
    [.1, .3, .3, 1.], [.1, .5, .3, 1.], [-.1, .3, .5, 1.],
    [.1, np.nan, .5, 1.], [.1, .3, np.inf, 1.],
])
def test_invalid_wave_no_sorting_or_repair(tmp_path, wave):
    path = make_input(tmp_path, wave=wave)
    with pytest.raises(InputContractError, match="Rest wavelength"):
        load_bayesed_source(path, source_row=0)


@pytest.mark.parametrize("bad", [-1., np.nan, np.inf, 1e101])
def test_invalid_flux_no_clipping(tmp_path, bad):
    flux = np.ones((3, 4))
    flux[1, 2] = bad
    path = make_input(tmp_path, flux=flux)
    # Invalid unselected sources do not require loading or rejecting that row.
    np.testing.assert_array_equal(load_bayesed_source(path, source_row=0).fnu_ujy, np.ones(4))
    with pytest.raises(InputContractError, match="Selected intrinsic fnu"):
        load_bayesed_source(path, source_row=1)


@pytest.mark.parametrize("bad", [0., -1., 11., np.nan, np.inf])
def test_redshift_follows_current_cess_safety_bounds(tmp_path, bad):
    path = make_input(tmp_path, redshift=[bad, .2, .3])
    with pytest.raises(InputContractError, match="CESS safety range"):
        load_bayesed_source(path, source_row=0)


@pytest.mark.parametrize("interval", [(1000., 15000.), (1500., 16000.), (0., 2.), (3., 2.), (1., np.nan)])
def test_coverage_errors_are_explicit(tmp_path, interval):
    path = make_input(tmp_path)
    with pytest.raises(InputContractError, match="coverage|endpoints"):
        load_bayesed_source(path, source_row=0, required_observed_range_aa=interval)


def test_bad_source_axis_is_not_guessed_from_shape(tmp_path):
    path = make_input(tmp_path)
    with h5py.File(path, "r+") as handle:
        del handle["best_fit/spec_total"]
        handle["best_fit/spec_total"] = np.ones((4, 3))
    with pytest.raises(InputContractError, match="Source alignment"):
        load_bayesed_source(path, source_row=0)


def test_nominal_information_never_sets_template_lsf(tmp_path):
    path = make_input(tmp_path)
    with h5py.File(path, "r+") as handle:
        handle["best_fit/spec_total"].attrs["nominal_resolving_power"] = 300.
    supplied = {"nominal_R": 300., "scope": "synthetic test only", "shape": "unverified"}
    source = load_bayesed_source(path, source_row=0, nominal_lsf_evidence=supplied)
    supplied["nominal_R"] = 999.
    assert source.template_lsf == {"mode": "unknown"}
    assert source.nominal_lsf_evidence["caller_supplied"]["nominal_R"] == 300.
    assert source.nominal_lsf_evidence["hdf5_attribute_evidence"]["/best_fit/spec_total:nominal_resolving_power"] == 300.
    assert not source.nominal_lsf_evidence["used_for_broadening_or_deconvolution"]


def test_product_and_external_storage_are_rejected(tmp_path):
    path = make_input(tmp_path)
    with h5py.File(path, "r+") as handle:
        handle.attrs["product_kind"] = "simulation"
    with pytest.raises(InputContractError, match="not a CESS simulation product"):
        load_bayesed_source(path, source_row=0)
    with h5py.File(path, "r+") as handle:
        del handle.attrs["product_kind"]
        handle["best_fit/internal_sed"] = handle["best_fit/spec_total"]
        del handle["best_fit/spec_total"]
        handle["best_fit/spec_total"] = h5py.SoftLink("/best_fit/internal_sed")
    with pytest.raises(InputContractError, match="Linked/external"):
        load_bayesed_source(path, source_row=0, sed_dataset="best_fit/spec_total")


def test_selected_digest_changes_only_when_selected_content_changes(tmp_path):
    path = make_input(tmp_path)
    first = load_bayesed_source(path, source_row=0)
    with h5py.File(path, "r+") as handle:
        handle["best_fit/spec_total"][1, 0] = 123.
    other_row_changed = load_bayesed_source(path, source_row=0)
    assert first.provenance["selected_content_sha256"] == other_row_changed.provenance["selected_content_sha256"]
    assert first.provenance["file_stat_before"] != other_row_changed.provenance["file_stat_before"]
    with h5py.File(path, "r+") as handle:
        handle["best_fit/spec_total"][0, 0] = 456.
    selected_changed = load_bayesed_source(path, source_row=0)
    assert first.provenance["selected_content_sha256"] != selected_changed.provenance["selected_content_sha256"]


def test_sed_reads_are_single_row_and_id_scan_is_bounded(tmp_path, monkeypatch):
    path = make_input(tmp_path)
    reads = []
    original = h5py.Dataset.__getitem__
    def track(dataset, selection, *args, **kwargs):
        reads.append((dataset.name, selection))
        if dataset.name == "/best_fit/spec_total":
            assert selection == 2
        if dataset.name == "/ID":
            assert isinstance(selection, slice)
            assert selection.stop - selection.start <= 1
        return original(dataset, selection, *args, **kwargs)
    monkeypatch.setattr(h5py.Dataset, "__getitem__", track)
    source = load_bayesed_source(path, source_id="third", id_scan_chunk_rows=1)
    assert source.source_row == 2
    assert sum(name == "/best_fit/spec_total" for name, _ in reads) == 1


def test_vlen_byte_ids_have_stable_content_hash(tmp_path):
    path = make_input(tmp_path)
    with h5py.File(path, "r+") as handle:
        del handle["ID"]
        handle.create_dataset("ID", data=np.array([b"first", b"second", b"third"], dtype=object),
                              dtype=h5py.string_dtype(encoding="utf-8"))
    first = load_bayesed_source(path, source_id=b"second")
    second = load_bayesed_source(path, source_row=1)
    assert first.source_id == b"second"
    assert first.provenance["selected_content_sha256"] == second.provenance["selected_content_sha256"]
    assert "length-prefixed" in first.provenance["arrays"]["ID"]["hash_encoding"]


def test_detectable_file_change_during_read_is_rejected(tmp_path, monkeypatch):
    path = make_input(tmp_path)
    original = input_adapter._stat
    calls = 0
    def changed_stat(value):
        nonlocal calls
        calls += 1
        record = original(value)
        if calls > 1:
            record["mtime_ns"] += 1
        return record
    monkeypatch.setattr(input_adapter, "_stat", changed_stat)
    with pytest.raises(InputContractError, match="stat changed"):
        load_bayesed_source(path, source_row=0)
