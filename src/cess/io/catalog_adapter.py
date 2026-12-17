"""Read-only catalog adapters. Shared wavelengths are rest Å, observed fnu is µJy.

A custom schema maps dataset keys (catalog, id, wavelength_rest_aa,
wavelength_rest_um, fnu_ujy, continuum_*, emission_lines, spectral_redshift)
to HDF5 paths and 'columns' to a canonical-name -> metadata-field mapping.
Dataset keys can also be nested in 'datasets'. Mstar is linear solar mass,
log_mstar is dex. Line source_row is zero-based in the original catalog.
"""
from collections.abc import Mapping
from dataclasses import dataclass, field

import h5py
import numpy as np
from astropy.table import Table

from cess.constants import C_AA_S, C_M_S, c_aa
from .selection import SourceSelection

_MASS = 'log(M*)[0,1]_{MAL}'
_Z = 'z_{MAL}'
_ALIASES = {
    'RA': ('ra',), 'DEC': ('dec', 'Dec'), _Z: ('z', 'redshift', 'z_best'),
    _MASS: ('log_mstar', 'logMstar', 'Mstar'),
    'MAG_G': ('mag_g',), 'MAG_R': ('mag_r',), 'MAG_Z': ('mag_z',),
    'SFR': ('sfr',), 'log_sfr': ('LOG_SFR', 'logSFR', 'log(SFR)[0,1]_{MAL}'),
    **{key: (key.lower(),) for key in ('TYPE', 'SHAPE_R', 'SHAPE_E1', 'SHAPE_E2', 'SERSIC')},
}
_LINE_FIELDS = ('source_row', 'wave_rest_aa', 'flux_cgs', 'sigma_kms')


def validate_schema(schema):
    if isinstance(schema, str) and schema in ('auto', 'legacy_bayesed'):
        return schema
    if not isinstance(schema, Mapping) or not schema:
        raise ValueError('input_schema must be auto, legacy_bayesed or a nonempty mapping')
    result = {}
    for key, value in schema.items():
        if key in ('columns', 'datasets', 'line_columns'):
            if not isinstance(value, Mapping) or not all(
                    isinstance(k, str) and isinstance(v, str) and v.strip() for k, v in value.items()):
                raise ValueError('input_schema requires string column and dataset names')
            if key == 'datasets':
                result.update(value)
            else:
                result[key] = dict(value)
        elif isinstance(key, str) and isinstance(value, str) and value.strip():
            result[key] = value
        else:
            raise ValueError('Invalid input_schema mapping')
    return result


def _columns(table):
    return tuple(table.keys()) if isinstance(table, h5py.Group) else table.dtype.names or ()


def _read(table, name, rows):
    if isinstance(table, h5py.Group):
        return table[name][rows]
    return table.fields(name)[rows]


def _parameters(handle, rows, paths):
    names = handle[paths.get('parameters_name', 'parameters_name')].asstr()[:]
    return Table(handle[paths.get('parameters', 'parameters')][rows], names=list(names), copy=False)


@dataclass
class CatalogSpectra:
    parameters: Table
    wave: np.ndarray
    flux: np.ndarray
    redshift: np.ndarray
    spec_name: str
    lines: dict = field(default_factory=dict)
    invalid_lines: set = field(default_factory=set)

    def photometry(self, i):
        """Return observed Å and cgs fnu, with no additional distance factor."""
        wave, flux = self.wave, self.flux[i]
        if i in self.lines:
            grid, line = self.lines[i]
            flux = np.interp(grid, wave, flux) + line
            wave = grid
        return wave * (1. + self.redshift[i]), flux * 1.e-29


class LegacyCatalogAdapter:
    def __init__(self, handle, schema=None):
        self.handle = handle

    @property
    def ids(self):
        if 'ID' not in self.handle or self.handle['ID'].ndim != 1:
            raise ValueError('Input is missing ID or requires one-dimensional ID')
        return self.handle['ID']

    def dimensions(self):
        h = self.handle
        if 'best_fit/wavelength_rest' not in h or 'best_fit/z' not in h:
            raise ValueError('Expected a BayeSED best_fit SED input: ' + h.filename)
        return len(self.ids), len(h['best_fit/wavelength_rest']), h['parameters'].shape[1]

    def read(self, rows, settings):
        h = self.handle
        params = _parameters(h, rows, {})
        if settings.get('morphology_sampling_model') == 'vdw14_physical':
            from cess.morphology.physical import LOG_SFR_NAMES
            for name in ('TYPE', 'SHAPE_R', 'SHAPE_E1', 'SHAPE_E2', 'SERSIC', 'sfr', 'SFR', *LOG_SFR_NAMES):
                if name in h and name not in params.colnames:
                    params[name] = h[name][rows]
        best = h['best_fit']
        name = next(k for k in best if k.startswith('spec_'))
        return CatalogSpectra(params, best['wavelength_rest'][:] * 1.e4,
                              best[name][rows], best['z'][rows], name)


class ModernCatalogAdapter:
    def __init__(self, handle, schema=None):
        self.handle = handle
        self.paths = validate_schema(schema) if schema else {}
        self.catalog = handle.get(self.paths.get('catalog', 'catalog'))
        self.names = _columns(self.catalog) if self.catalog is not None else ()
        self.columns = self.paths.get('columns', {})

    def path(self, key):
        return self.paths.get(key, 'sed/' + key)

    @property
    def ids(self):
        h = self.handle
        explicit = self.paths.get('id', self.paths.get('ID', self.columns.get('id', self.columns.get('ID'))))
        for key in ([explicit] if explicit else ['ID', 'TARGETID', 'id', 'targetid']):
            if key in h:
                ids = h[key]
            elif key in self.names:
                ids = _read(self.catalog, key, slice(None))
            else:
                continue
            if ids.ndim != 1:
                raise ValueError('Expected one-dimensional ID')
            return ids
        if explicit:
            raise ValueError('Missing mapped ID column')
        # Deterministic absolute row indices for catalogs without identifiers.
        flux = self.handle.get(self.path(self.flux_key))
        if flux is None or flux.ndim != 2:
            raise ValueError('Missing modern SED flux or continuum coefficients')
        return np.arange(len(flux), dtype=np.int64)

    @property
    def flux_key(self):
        return 'fnu_ujy' if self.path('fnu_ujy') in self.handle else 'continuum_coeffs'

    @property
    def wave_key(self):
        if self.flux_key == 'continuum_coeffs':
            return 'continuum_wavelength_rest_aa'
        return 'wavelength_rest_aa' if self.path('wavelength_rest_aa') in self.handle else 'wavelength_rest_um'

    def dimensions(self):
        h = self.handle
        n = len(self.ids)
        wave = h.get(self.path(self.wave_key))
        flux = h.get(self.path(self.flux_key))
        if wave is None or wave.ndim != 1 or len(wave) < 2 or flux is None or flux.ndim != 2 or len(flux) != n:
            raise ValueError('Expected aligned SED wavelength and source arrays')
        width = len(wave)
        if self.flux_key == 'continuum_coeffs':
            basis = h.get(self.path('continuum_basis'))
            if basis is None or basis.shape != (flux.shape[1], width):
                raise ValueError('Incompatible continuum_basis and continuum_coeffs')
        elif flux.shape[1] != width:
            raise ValueError('SED wavelength and fnu lengths differ')
        if self.names:
            columns = len(self.names)
            if isinstance(self.catalog, h5py.Dataset) and self.catalog.shape != (n,):
                raise ValueError('Catalog rows must align with SEDs')
        else:
            params = h.get(self.paths.get('parameters', 'parameters'))
            if params is None or params.ndim != 2 or len(params) != n:
                raise ValueError('Missing or misaligned modern catalog metadata')
            columns = params.shape[1]
        return n, width, columns

    def metadata(self, rows):
        h = self.handle
        raw = None if self.catalog is not None else _parameters(h, rows, self.paths)
        names = self.names if raw is None else raw.colnames
        output = Table()
        for key, aliases in _ALIASES.items():
            choices = (key, *aliases)
            logical = next((k for k in choices if k in self.columns or k in self.paths), None)
            if logical:
                name = self.columns.get(logical, self.paths.get(logical))
            else:
                name = next((k for k in choices if k in names or k in h), None)
            if name is None:
                continue
            if name in names:
                value = raw[name] if raw is not None else _read(self.catalog, name, rows)
            else:
                value = h[name][rows]
            if key == _MASS and (logical or name) == 'Mstar':
                with np.errstate(invalid='ignore', divide='ignore'):
                    value = np.log10(value)
            output[key] = value
        output.meta['missing_mag_z'] = 'MAG_Z' not in output.colnames
        for key in ('MAG_G', 'MAG_R', 'MAG_Z'):
            if key not in output.colnames:
                output[key] = np.full(len(output), np.nan)
        if _Z not in output.colnames:
            raise ValueError('Missing redshift in catalog')
        return output

    def read(self, rows, settings):
        n, _, _ = self.dimensions()
        h = self.handle
        params = self.metadata(rows)
        z = (h[self.paths['spectral_redshift']][rows] if 'spectral_redshift' in self.paths
             else np.asarray(params[_Z]))
        wave = np.asarray(h[self.path(self.wave_key)][:], float)
        if self.wave_key.endswith('_um'):
            wave *= 1.e4
        flux = np.asarray(h[self.path(self.flux_key)][rows], float)
        if self.flux_key == 'continuum_coeffs':
            basis = np.asarray(h[self.path('continuum_basis')][:], float)
            flux = flux @ basis
        data = CatalogSpectra(params, wave, flux, z, self.flux_key)
        if self.path('emission_lines') in h:
            self._render_lines(data, rows, n, settings)
        return data

    def _render_lines(self, data, rows, n, settings):
        """Render observed integrated cgs line fluxes on source-local rest grids.

        Use 16 samples per sigma over ±9 sigma. No line knots from another
        source can change this source's integration mesh or chunk results.
        """
        table = self.handle[self.path('emission_lines')]
        fields = self.paths.get('line_columns', {})
        row = _read(table, fields.get('source_row', 'source_row'), slice(None))
        if row.ndim != 1 or (row.size and row.dtype.kind not in 'iu') or np.any((row < 0) | (row >= n)):
            raise ValueError('Invalid emission line source_row')
        start, stop, _ = rows.indices(n)
        take = np.flatnonzero((row >= start) & (row < stop))
        if not len(take):
            return
        if isinstance(table, h5py.Group) and any(
                table[fields.get(k, k)].shape != row.shape for k in _LINE_FIELDS[1:]):
            raise ValueError('Misaligned emission line columns')
        values = [_read(table, fields.get(k, k), take) for k in _LINE_FIELDS[1:]]
        groups = {}
        for idx, center, flux, sigma in zip(row[take], *values, strict=True):
            i = int(idx) - start
            if not np.isfinite([center, flux, sigma]).all() or center <= 0 or flux < 0 or sigma <= 0:
                data.invalid_lines.add(i)
                continue
            if flux > 0:
                groups.setdefault(i, []).append((center, flux, center*sigma/(C_M_S/1000.)))
        speed = C_AA_S if settings.get('constants_standard') == 'codata2018' else c_aa
        for i, lines in groups.items():
            stretch = 1. + data.redshift[i]
            if not np.isfinite(stretch) or stretch <= 0:
                continue
            knots = np.linspace(-9., 9., 289)
            grid = np.unique(np.concatenate([data.wave] + [x+s*knots for x, _, s in lines]))
            grid = grid[(grid >= data.wave[0]) & (grid <= data.wave[-1])]
            flam = np.zeros_like(grid)
            for x, flux, s in lines:
                flam += flux*np.exp(-.5*((grid-x)/s)**2)/(np.sqrt(2*np.pi)*s*stretch)
            line = flam*(grid*stretch)**2 / (speed*1.e-29)
            if not np.isfinite(line).all() or np.any(line > 1.e100):
                data.invalid_lines.add(i)
            else:
                data.lines[i] = grid, line


def catalog_adapter(handle, settings):
    schema = settings.get('input_schema', 'auto')
    if schema == 'legacy_bayesed' or (schema == 'auto' and 'sed' not in handle):
        return LegacyCatalogAdapter(handle)
    return ModernCatalogAdapter(handle, schema if isinstance(schema, Mapping) else None)


def select_catalog(handle, settings, start=0, stop=None):
    adapter = catalog_adapter(handle, settings)
    return SourceSelection(handle, start, stop, ids=adapter.ids)
