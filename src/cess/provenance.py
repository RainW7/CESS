"""Shared identities for package source files, independent of cwd and shims.

The byte hashes are intentionally not cached: resume and HDF5 provenance must
agree on current bytes, including nested modules and package initializers.
Calling source_files/hash helpers performs filesystem I/O; importing does not
enumerate or read source/configuration/calibration files.
"""
import hashlib
from pathlib import Path


PACKAGE_ROOT = Path(__file__).resolve().parent


def source_files():
    """Return sorted absolute Paths of every Python source below ``cess``.

    Installed wheels include these .py files. Legacy compatibility wrappers,
    tests, private catalogues and working-directory files are not package code.
    """
    return tuple(sorted(path.resolve() for path in PACKAGE_ROOT.rglob('*.py') if path.is_file()))


def sha256_file(path):
    """SHA256 of current file bytes, with bounded read memory and no cache."""
    digest = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b''):
            digest.update(block)
    return digest.hexdigest()


def code_sha256():
    """Return the absolute-path -> SHA256 map shared by runner and manifest."""
    return {str(path): sha256_file(path) for path in source_files()}


def resource_identities(config, digest):
    """Use the same path and order identities for publication and resume."""
    import os
    from cess.config import ADAPTIVE_MODES

    def identity(path):
        return dict(path=str(Path(path).resolve()), sha256=digest(path))

    adaptive = config.get('spectral_extraction', {}).get('mode') in ADAPTIVE_MODES
    result = {}
    for name, value in config.items():
        if name.endswith('_sky_order_paths'):
            result[name] = [identity(path) for path in value]
        elif adaptive and name in ('widthlib_pkl', 'heightlib_pkl'):
            continue
        elif (name.endswith(('_path', '_pkl')) and isinstance(value, (str, os.PathLike))
              and Path(value).is_file()):
            result[name] = identity(value)
    if adaptive or config.get('photometry_aperture_model') == 'kron_elliptical':
        from cess.morphology.fast_mge import BASIS_PATH
        result['sersic_mge_1d_v11'] = identity(BASIS_PATH)
    return result
