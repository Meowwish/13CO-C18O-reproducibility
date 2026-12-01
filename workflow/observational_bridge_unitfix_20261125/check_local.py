"""Synthetic tests for flux conservation, baseline integration and weak ratios."""
import ast
import io
from pathlib import Path
import subprocess
import sys

import numpy as np

from methods import fieller, rebin_shift, velocity_unit_scale, weighted_quantile, weights

ROOT = Path(__file__).resolve().parent


def main():
    velocity = np.arange(-300., 301., 4.)
    spectrum = 2.+.001*velocity+np.exp(-.5*(velocity/12.)**2)
    off = (abs(velocity) >= 100) & (abs(velocity) <= 160)
    w, design = weights(velocity, (-50, 50), off, 1)
    np.testing.assert_allclose(w @ design, 0, atol=1e-12)
    np.testing.assert_allclose(w @ spectrum, np.sqrt(2*np.pi)*12., rtol=1e-4)
    relative = np.arange(-160., 161., 4.)
    shifted = rebin_shift(velocity, np.ones(len(velocity)), 37.5, relative)
    np.testing.assert_allclose(shifted, 1., rtol=0, atol=0)
    # Independent exact channel-overlap sum for a noninteger shift.
    values = np.arange(len(velocity), dtype=float)**2
    result = rebin_shift(velocity, values, 17.3, relative)
    lo, hi = relative[0]-2+17.3, relative[-1]+2+17.3
    overlap = np.maximum(0., np.minimum(velocity+2, hi)-np.maximum(velocity-2, lo))
    np.testing.assert_allclose(result.sum()*4, overlap@values, rtol=1e-13)
    assert rebin_shift(velocity, values, 290., relative) is None
    assert weighted_quantile(np.array([1., 2., 100.]), np.array([1., 8., 1.]), .5) == 2.
    assert not fieller(1., .01, np.eye(2))['bounded']
    assert fieller(10., 2., np.eye(2)*1e-4)['bounded']
    assert velocity_unit_scale('K (Tmb)') is None
    assert velocity_unit_scale('km s-1') == 1.
    assert velocity_unit_scale('m/s') == .001
    # Real-header regression: no cube data or spectrum is read on login.
    from astropy.io import fits
    header = fits.getheader(ROOT/'data/paws-30m-12co10-23as-mom1.fits.gz')
    assert header['BUNIT'] == 'K (Tmb)'
    assert velocity_unit_scale(header['BUNIT']) is None
    sys.path.insert(0, '/scratch/jh2/cz4203/codex-tools/python311/pyflakes320')
    from pyflakes.api import checkRecursive
    from pyflakes.reporter import Reporter
    out, err = io.StringIO(), io.StringIO()
    paths = sorted(ROOT.glob('*.py'))
    assert checkRecursive([str(p) for p in paths], Reporter(out, err)) == 0, out.getvalue()+err.getvalue()
    for path in paths:
        ast.parse(path.read_text(), filename=str(path))
    subprocess.run(['bash', '-n', str(ROOT/'run.pbs')], check=True)
    print('Flux-overlap, affine-baseline nulling, weighted-median, Fieller, Pyflakes, AST and Bash checks passed.')


if __name__ == '__main__':
    main()
