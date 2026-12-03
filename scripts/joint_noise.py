"""Joint moving-block noise for the observed annular contrast.

All three coarse annuli and all three lines share the same resampled block
indices, so the cross-annulus covariance of the off-line residual noise is
retained instead of being assumed zero. Conditional spectral noise only: no
baseline-model, window, calibration, velocity-prior or spatial-noise-field term.
"""
import json
import os
from pathlib import Path

import numpy as np

import argparse
import radial_annuli as radial

ROOT = Path(__file__).resolve().parent
SEED = 2026120102
REPEATS = 4000
parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument('--workflow')
parser.add_argument('--results')
parser.add_argument('--output', required=True)
args = parser.parse_args()
if os.uname().nodename.startswith('gadi-'):
    assert os.environ.get('PBS_JOBID'), 'run under PBS on Gadi'
radial.configure(args.workflow, args.results)
methods = radial.methods
counts = [r['original_pixels'] for r in json.loads(radial.GATE_JSON.read_text())['rows']]
mix = radial.combos(counts)
spectra = np.load(radial.BRIDGE / 'aligned_spectra.npz')
v = spectra['relative_velocity']
nested = np.stack([spectra[f'b33_a{i}'] for i in range(5)])
annuli = np.stack([np.einsum('a,avl->vl', mix[k], nested) for k in radial.COARSE])      # annulus, channel, line
off = (np.abs(v) >= 100) & (np.abs(v) <= 160)
out = dict(definition=__doc__.strip(), repeats=REPEATS, seed=SEED, annuli=[f'{a:g}-{b:g}' for a, b in radial.COARSE], rows=[])
for width, window in ((60, (-30., 30.)), (100, (-50., 50.)), (164, (-82., 82.))):
    w, design = methods.weights(v, window, off, 1)
    point = np.einsum('avl,v->al', annuli, w)                                         # annulus, line
    residual = annuli - np.einsum('vi,ail->avl', design, np.einsum('ij,ajl->ail', np.linalg.pinv(design[off]), annuli[:, off]))
    logr = np.log10(point[:, 1] / point[:, 2])
    for block in (1, 2, 4):
        starts = np.array([j for j in range(len(v) - block + 1) if off[j:j + block].all()])
        rng = np.random.default_rng(SEED + 10 * width + block)
        chosen = rng.choice(starts, (REPEATS, int(np.ceil(len(v) / block))))
        index = (chosen[:, :, None] + np.arange(block)).reshape(REPEATS, -1)[:, :len(v)]
        noise = np.einsum('abvl,v->bal', residual[:, index, :], w)                   # repeat, annulus, line
        trial = point[None] + noise
        ok = (trial[:, :, 1:] > 0).all(axis=(1, 2))
        lr = np.log10(trial[ok, :, 1] / trial[ok, :, 2])
        contrast = lr[:, 2] - lr[:, 0]
        cov = np.cov(lr, rowvar=False)
        independent = float(np.sqrt(cov[0, 0] + cov[2, 2]))
        out['rows'].append(dict(
            integrated_width_km_s=width, block_channels=block, valid_fraction=float(ok.mean()),
            log_R13_18=logr.tolist(), contrast_4_6_minus_0p5_2=float(logr[2] - logr[0]),
            joint_noise_se=float(contrast.std(ddof=1)), independent_annuli_se=independent,
            correlation_inner_outer=float(cov[0, 2] / np.sqrt(cov[0, 0] * cov[2, 2])),
            percentile_95=[float(np.quantile(contrast, .025)), float(np.quantile(contrast, .975))],
            middle_minus_inner=dict(point=float(logr[1] - logr[0]), joint_noise_se=float((lr[:, 1] - lr[:, 0]).std(ddof=1))),
            outer_minus_middle=dict(point=float(logr[2] - logr[1]), joint_noise_se=float((lr[:, 2] - lr[:, 1]).std(ddof=1)))))
Path(args.output).write_text(json.dumps(out, indent=1, allow_nan=False) + '\n')
for r in out['rows']:
    print(r['integrated_width_km_s'], r['block_channels'], 'contrast %.3f joint se %.3f indep %.3f corr %.2f' %
          (r['contrast_4_6_minus_0p5_2'], r['joint_noise_se'], r['independent_annuli_se'], r['correlation_inner_outer']), [round(x, 3) for x in r['percentile_95']])
