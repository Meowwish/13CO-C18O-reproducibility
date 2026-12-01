"""Matched-beam radial comparison in M51-like annuli from existing products.

Observed and model nested apertures (0.5-6, 1-6, 2-6, 3-6, 4-6 kpc at 33 arcsec)
share one sky footprint. Because aperture means are linear in pixels, annular
means follow exactly from pixel-count-weighted differences. No new cube
reduction, no new chemical solutions, no independent-test data.
"""
import argparse
import hashlib
import json
import os
import sys
from pathlib import Path

import h5py
import numpy as np

ROOT = Path(__file__).resolve().parent
ISO = ROOT.parent
# Defaults follow the project working tree; configure() relocates to an
# unpacked data bundle (--workflow) and a release results/ directory (--results).
BRIDGE = ISO / 'observational_bridge_unitfix_20261125'
DISK = ISO / 'disk_only_benchmark_envfix_20261124'
SIGMA = ISO / 'sigmaNT_fullparent_20261124'
CACHE = ISO / 'derived_cache_population_20261120'
GATE_JSON = DISK / 'spatial_support_gate.json'
MODEL_JSON = DISK / 'model_three_line_profiles.json'
OUTPUT = ROOT / 'results.json'
methods = None


def configure(workflow=None, results=None, output=None):
    global BRIDGE, DISK, SIGMA, CACHE, GATE_JSON, MODEL_JSON, OUTPUT, methods
    if workflow is not None:
        workflow = Path(workflow)
        BRIDGE = workflow / 'observational_bridge_unitfix_20261125'
        DISK = workflow / 'disk_only_benchmark_envfix_20261124'
        SIGMA = workflow / 'sigmaNT_fullparent_20261124'
        CACHE = workflow / 'derived_cache_population_20261120'
    if results is not None:
        GATE_JSON = Path(results) / 'model/spatial_support_gate.json'
        MODEL_JSON = Path(results) / 'model/model_three_line_profiles.json'
    if output is not None:
        OUTPUT = Path(output)
    sys.path.insert(0, str(BRIDGE))
    import methods as estimator  # the observational estimator used for the paper
    methods = estimator


NU = np.array([115271201800., 110201354300., 109782173400.])
CONVERSION = 2.99792458e10**3 / (8 * np.pi * 1.380649e-16 * NU**3 * 1e5 * 3.0856775814913673e18**2)
NESTED = ((.5, 6.), (1., 6.), (2., 6.), (3., 6.), (4., 6.))
FINE = ((.5, 1.), (1., 2.), (2., 3.), (3., 4.), (4., 6.))
COARSE = ((.5, 2.), (2., 4.), (4., 6.))
MODELS = ('clump_sigma1', 'clump_sigma2', 'clump_sigma4', 'no_clump_sigma2')
SEED = 2026120101


def sha(path):
    with Path(path).open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def combos(counts):
    """Linear combinations of nested aperture means giving annular means."""
    n = np.asarray(counts, float)
    out = {}
    for lo, hi in (*FINE, *COARSE):
        i = [r[0] for r in NESTED].index(lo)
        c = np.zeros(5)
        if hi == 6.:
            c[i] = 1.
        else:
            j = [r[0] for r in NESTED].index(hi)
            c[i], c[j] = n[i] / (n[i] - n[j]), -n[j] / (n[i] - n[j])
        out[(lo, hi)] = c
    return out


def stratified_se(score, strata, population):
    v = 0.
    for h in np.unique(strata):
        x = score[strata == h]
        m, big = len(x), int(population[h])
        assert 0 < m <= big and (m >= 2 or m == big)
        if m < big:
            v += m * (1 - m / big) / (m - 1) * np.sum((x - x.mean())**2)
    return float(np.sqrt(v))


def observed(counts):
    spectra = np.load(BRIDGE / 'aligned_spectra.npz')
    v = spectra['relative_velocity']
    nested = np.stack([spectra[f'b33_a{i}'] for i in range(5)])     # aperture, channel, line
    mix = combos(counts)
    # Exactness check against the two annuli that were stacked directly.
    for key, stored in (((.5, 2.), spectra['b33_a5']), ((2., 4.), spectra['b33_a6'])):
        np.testing.assert_allclose(np.einsum('a,avl->vl', mix[key], nested), stored, rtol=0, atol=2e-12)
    off = (np.abs(v) >= 100) & (np.abs(v) <= 160)
    rows = {}
    for key, c in mix.items():
        spectrum = np.einsum('a,avl->vl', c, nested)
        row = {}
        for width, window in ((60, (-30., 30.)), (100, (-50., 50.)), (164, (-82., 82.))):
            m = methods.measurement(spectrum, v, window, off, 1, SEED)
            assert m['integrated_channel_width_km_s'] == width
            b = m['noise_by_block_length']['4']
            w, cov = np.array(m['mean_W']), np.array(b['covariance'])
            g = np.array([0., 1 / w[1], -1 / w[2]]) / np.log(10)
            row[str(width)] = dict(mean_W=m['mean_W'], line_se=b['line_standard_errors'],
                                   R13_18=b['ratios']['CO13_to_18'], R12_13=b['ratios']['CO12_to_13'],
                                   log_R13_18=float(np.log10(w[1] / w[2])), log_R13_18_noise_se=float(np.sqrt(g @ cov @ g)),
                                   C18O_signal_to_noise=float(w[2] / b['line_standard_errors'][2]))
        rows[key] = row
    return rows


def model(counts):
    with h5py.File(SIGMA / 'sample.h5', 'r') as f:
        g = f['global']
        nuclei, pi, strata, population = [g[k][:] for k in ('nuclei', 'pi', 'stratum', 'population')]
        parent = g['parent_row'][:]
    with np.load(DISK / 'geometry.npz') as geo:
        np.testing.assert_array_equal(parent, geo['parent_rows'])
        kernel = geo['kernel'][:, 0, :]                              # rotation 0, nested aperture means
    with np.load(SIGMA / 'population_sigma.npz') as f:
        clump, good = f['values'][:2048, :, 0].copy(), f['qualified'][:2048, :, 0].copy()
    with np.load(CACHE / 'population_diagnostic.npz') as f:
        no = f['audit_values'].reshape(4096, 2, 5, 27)[:2048, 0, 0].copy()
        no_good = f['audit_inclusion_mask'].reshape(4096, 2, 5)[:2048, 0, 0].copy()
    mask = good.all(axis=1) & no_good
    assert mask.sum() == 1875
    values = np.concatenate([clump, no[:, None]], axis=1)             # draw, model, 27
    mix = combos(counts)
    reference = json.loads(MODEL_JSON.read_text())['rows']
    rows = {}
    for m, label in enumerate(MODELS):
        state = np.where(mask[:, None], values[:, m, 6:9], 0.) * CONVERSION
        base = nuclei[:, None] / pi[:, None]
        # Replay the published nested 2-6 kpc value before forming annuli.
        part = base * kernel[:, 2, None] * state
        old = next(r for r in reference if r['model'] == label and r['rotation_deg'] == 0. and r['region_kpc'] == [2., 6.])
        np.testing.assert_allclose(part.sum(axis=0), [x['point'] for x in old['mean_W_CO12_CO13_C18O']], rtol=5e-10)
        per, scores = {}, {}
        for key, c in mix.items():
            k = kernel @ c
            part = base * k[:, None] * state
            total = part.sum(axis=0)
            assert (total > 0).all()
            s1318 = (part[:, 1] / total[1] - part[:, 2] / total[2]) / np.log(10)
            s1213 = (part[:, 0] / total[0] - part[:, 1] / total[1]) / np.log(10)
            scores[key] = s1318
            x = part[:, 2]
            per[key] = dict(mean_W=total.tolist(), R13_18=float(total[1] / total[2]), R12_13=float(total[0] / total[1]),
                            log_R13_18=float(np.log10(total[1] / total[2])),
                            log_R13_18_sampling_se=stratified_se(s1318, strata, population),
                            log_R12_13_sampling_se=stratified_se(s1213, strata, population),
                            C18O_effective_draws=float(x.sum()**2 / (x**2).sum()),
                            C18O_top_draw_share=float(x.max() / x.sum()))
        contrast = scores[(4., 6.)] - scores[(.5, 2.)]
        per['contrast_4_6_minus_0p5_2'] = dict(
            delta_log_R13_18=per[(4., 6.)]['log_R13_18'] - per[(.5, 2.)]['log_R13_18'],
            sampling_se=stratified_se(contrast, strata, population))
        rows[label] = per
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--workflow')
    parser.add_argument('--results')
    parser.add_argument('--output')
    args = parser.parse_args()
    configure(args.workflow, args.results, args.output)
    if os.uname().nodename.startswith('gadi-'):
        assert os.environ.get('PBS_JOBID'), 'run under PBS on Gadi'
    gate = json.loads(GATE_JSON.read_text())['rows']
    assert [tuple(r['region_kpc']) for r in gate] == list(NESTED)
    counts = [r['original_pixels'] for r in gate]
    obs, mod = observed(counts), model(counts)
    o_hi, o_lo = obs[(4., 6.)], obs[(.5, 2.)]
    obs_contrast = {w: dict(delta_log_R13_18=o_hi[w]['log_R13_18'] - o_lo[w]['log_R13_18'],
                            noise_se_independent_annuli=float(np.hypot(o_hi[w]['log_R13_18_noise_se'], o_lo[w]['log_R13_18_noise_se'])))
                    for w in ('60', '100', '164')}
    name = lambda key: f'{key[0]:g}-{key[1]:g}'
    result = dict(
        inputs_sha256={p.name: sha(p) for p in (BRIDGE / 'aligned_spectra.npz', DISK / 'geometry.npz', SIGMA / 'sample.h5',
                                                SIGMA / 'population_sigma.npz', GATE_JSON)},
        definition='Annular means from pixel-count-weighted differences of nested 33 arcsec aperture means; identical '
                   'operation on observed aligned spectra and on model aperture kernels (rotation 0, 1875 common draws). '
                   'Observed: affine baseline at |v|=100-160 km/s, four-channel moving blocks, new fixed seed. '
                   'Fine 1 kpc annuli are narrower than the 1.37 kpc beam and are strongly correlated; coarse annuli are primary.',
        pixel_counts_nested=counts,
        observed={name(k): v for k, v in obs.items()},
        observed_contrast_4_6_minus_0p5_2=obs_contrast,
        model={label: {(name(k) if isinstance(k, tuple) else k): v for k, v in per.items()} for label, per in mod.items()},
        limits='Observed noise terms exclude baseline, window, calibration and beam-correlation between annuli. Model terms are '
               'nominal first-stage sampling errors on the known component. One galaxy, unmatched gas content.')
    OUTPUT.write_text(json.dumps(result, indent=2, allow_nan=False) + '\n')
    print('radial comparison complete')


if __name__ == '__main__':
    main()
