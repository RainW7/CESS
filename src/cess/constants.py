"""Physical constants used by the retained C13 numerical operators.

Lower-case names retain the v1.0 values. Upper-case constants are exact SI
definitions converted to the indicated units.
"""
c = 2.9979e8  # m/s
c_aa = 2.9979e18  # Angstrom/s
h = 6.626e-27  # erg*s

C_M_S = 2.99792458e8
C_AA_S = 2.99792458e18
H_ERG_S = 6.62607015e-27


def planck(standard):
    if standard == 'codata2018':
        return H_ERG_S
    if standard == 'legacy':
        return h
    raise ValueError('Invalid constants_standard')
