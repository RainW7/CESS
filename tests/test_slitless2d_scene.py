import numpy as np
import pytest
from astropy.io import fits
import json

from cess.slitless2d.scene import Stamp, compose_scene, write_scene_fits


def test_overlaps_and_edge_clipping_use_global_xy():
    stamps = [Stamp(np.array([[1., 2.], [3., 4.]]), (10, 20)),
              Stamp(np.full((2, 2), 5.), (11, 21)),
              Stamp(np.ones((2, 3)), (8, 19)),
              Stamp(np.ones((2, 2)), (100, 100))]
    scene = compose_scene(stamps, (3, 3), origin_xy=(10, 20),
                          background_electrons=2, rng=np.random.default_rng(2))
    np.testing.assert_array_equal(scene.source_electrons,
                                  [[2, 2, 0], [3, 9, 5], [0, 5, 5]])
    np.testing.assert_array_equal(scene.expected_electrons, scene.source_electrons + 2)
    assert scene.stamp_electrons == (10, 20, 6, 4)
    assert scene.captured_electrons == (10, 20, 1, 0)
    assert scene.source_electrons.sum() == sum(scene.captured_electrons)


def test_noise_added_once_per_exposure_and_seed_reproducible():
    stamps = [Stamp(np.full((300, 300), 3.), (0, 0)) for _ in range(2)]
    def run():
        return compose_scene(stamps, (300, 300), background_electrons=4,
                             read_noise_electrons=2, rng=np.random.default_rng(42))
    a, b = run(), run()
    np.testing.assert_array_equal(a.observed_electrons, b.observed_electrons)
    np.testing.assert_array_equal(a.variance_electrons2, 14)
    assert abs(a.observed_electrons.mean() - 10) < 0.08
    assert abs(a.observed_electrons.var() - 14) < 0.3


def test_background_map_and_empty_scene():
    background = np.array([[0., 3.], [6., 9.]])
    scene = compose_scene([], (2, 2), background_electrons=background,
                          rng=np.random.default_rng(0))
    np.testing.assert_array_equal(scene.source_electrons, np.zeros((2, 2)))
    np.testing.assert_array_equal(scene.expected_electrons, background)
    assert scene.stamp_electrons == scene.captured_electrons == ()


@pytest.mark.parametrize('stamp', [
    Stamp(np.array([[np.nan]]), (0, 0)),
    Stamp(np.array([[-1.]]), (0, 0)),
    Stamp(np.ones((1, 1)), (0.5, 0)),
    Stamp(np.ones(2), (0, 0)),
    Stamp(np.ones((0, 1)), (0, 0)),
])
def test_invalid_stamps_rejected(stamp):
    with pytest.raises(ValueError):
        compose_scene([stamp], (2, 2), rng=np.random.default_rng(0))


@pytest.mark.parametrize('kwargs', [
    {'shape_yx': (2, 0)},
    {'shape_yx': (2.0, 2)},
    {'shape_yx': (2, 2), 'background_electrons': np.ones((1, 2))},
    {'shape_yx': (2, 2), 'background_electrons': -1},
    {'shape_yx': (2, 2), 'read_noise_electrons': np.inf},
])
def test_invalid_scene_inputs_rejected(kwargs):
    with pytest.raises(ValueError):
        compose_scene([], rng=np.random.default_rng(0), **kwargs)


def test_explicit_generator_required():
    with pytest.raises(TypeError):
        compose_scene([], (2, 2), rng=42)


def test_fits_exposure_arrays_metadata_and_no_overwrite(tmp_path):
    scene = compose_scene([Stamp(np.array([[2.]]), (7, 9))], (2, 2),
                          origin_xy=(7, 9), background_electrons=3,
                          read_noise_electrons=1.5, rng=np.random.default_rng(15))
    metadata = {'exposure_seconds': 100, 'source_provenance': 'synthetic stamp',
                'instrument_scenario': 'uncalibrated test',
                'rng_provenance': 'numpy default_rng seed 15'}
    path = tmp_path / 'scene.fits'
    write_scene_fits(path, scene, metadata=metadata)
    with fits.open(path) as hdus:
        assert hdus[0].header['ORIGINX'] == 7 and hdus[0].header['ORIGINY'] == 9
        assert hdus[0].header['EXPTIME'] == 100
        assert hdus[0].header['BUNIT'] == 'electron'
        assert hdus['VARIANCE'].header['BUNIT'] == 'electron2'
        np.testing.assert_array_equal(hdus[0].data, scene.observed_electrons)
        np.testing.assert_array_equal(hdus['EXPECTED'].data, scene.expected_electrons)
        np.testing.assert_array_equal(hdus['SOURCE'].data, scene.source_electrons)
        np.testing.assert_array_equal(hdus['BACKGROUND'].data, scene.background_electrons)
        np.testing.assert_array_equal(hdus['VARIANCE'].data, scene.variance_electrons2)
        provenance = json.loads(hdus['PROVENANCE'].data['JSON'][0])
        assert provenance['rng_provenance'] == metadata['rng_provenance']
        assert provenance['scene_origin_xy'] == [7, 9]
        assert provenance['captured_electrons'] == [2.]
    contents = path.read_bytes()
    with pytest.raises(FileExistsError):
        write_scene_fits(path, scene, metadata=metadata)
    assert path.read_bytes() == contents


def test_fits_missing_provenance_rejected(tmp_path):
    scene = compose_scene([], (1, 1), rng=np.random.default_rng(0))
    with pytest.raises(ValueError, match='source_provenance'):
        write_scene_fits(tmp_path / 'bad.fits', scene, metadata={'exposure_seconds': 1})
    assert not (tmp_path / 'bad.fits').exists()
