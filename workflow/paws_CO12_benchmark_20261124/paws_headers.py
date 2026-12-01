"""Explicit legacy PAWS frequency/velocity convention; metadata only."""
import numpy as np
from astropy.wcs import WCS

LAB_CO10_HZ = 115271201800.
C_KM_S = 299792.458


def velocity_lsr(header):
    assert header['NAXIS'] == 4 and header['NAXIS4'] == 1
    assert header['CTYPE3'].strip() == 'VRAD' and header['VELREF'] == 257
    assert header['CRVAL3'] == 0. and header['VELO-LSR'] == 0.
    assert header.get('CUNIT3', '').strip() in ('', 'm/s')
    assert header['ALTRPIX'] == header['CRPIX3']
    assert header['ALTRVAL'] == header['RESTFREQ']
    assert np.isclose(header['ALTRVAL'], 115090003700., rtol=0., atol=1.)
    relative = (header['CRVAL3']+(np.arange(header['NAXIS3'])+1-header['CRPIX3'])*header['CDELT3'])/1000.
    # ALTRVAL specifies the LSR frequency at ALTRPIX. The exported RESTFREQ
    # equals this tuning frequency, rather than the molecular rest frequency.
    # Reconstruct frequency first, then use the laboratory radio-velocity axis.
    frequency = header['ALTRVAL']*(1-relative/C_KM_S)
    return C_KM_S*(1-frequency/LAB_CO10_HZ)


def sky_wcs(header):
    assert header['CTYPE1'].strip() == 'RA---GLS'
    assert header['CTYPE2'].strip() == 'DEC--GLS'
    return WCS(header).celestial
