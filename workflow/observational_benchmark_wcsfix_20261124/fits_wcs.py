"""Normalize the documented CLAWS legacy velocity unit on a header copy only."""
from astropy.wcs import WCS


def cube_wcs(header):
    """Retain all axis values; M/S in this release means metres per second."""
    assert header['NAXIS'] == 3
    assert header['CTYPE3'].strip().upper() == 'VELO-LSR'
    assert header['CUNIT3'].strip() in ('M/S', 'm/s')
    normalized = header.copy()
    normalized['CUNIT3'] = 'm/s'
    return WCS(normalized)


def celestial_wcs(header):
    return cube_wcs(header).celestial
