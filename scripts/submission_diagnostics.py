"""Three small submission diagnostics from the existing direct reference.

A. Unqualified-state rate versus density (sigma_NT = 2 km/s, both frames).
B. Projected elemental isotope ratios in the 2-6 kpc comparison aperture.
C. Replay of existing matched-aperture observational numbers.

Reads only the direct probability samples and existing observational JSON.
Never touches the independent surrogate test set. No luminosity imputation,
no renormalisation by the qualified fraction.
"""
import argparse
import hashlib
import json
import os
from pathlib import Path

import h5py
import numpy as np

ROOT = Path(__file__).resolve().parent
# Defaults follow the project working tree. For the public release pass
# --workflow <unpacked bundle>/workflow and --results <release>/results.
ISO = ROOT.parent
SIGMA = ISO / 'sigmaNT_fullparent_20261124'
DISK = ISO / 'disk_only_benchmark_envfix_20261124'
CACHE = ISO / 'derived_cache_population_20261120'
MODEL_JSON = DISK / 'model_three_line_profiles.json'
STACK_JSON = ISO / 'observational_bridge_unitfix_20261125/stacking_results.json'
GAS_JSON = ISO / 'observational_bridge_unitfix_20261125/model_gas_decomposition.json'
OUTPUT = ROOT / 'results.json'


def configure(workflow=None, results=None, output=None):
    global SIGMA, DISK, CACHE, MODEL_JSON, STACK_JSON, GAS_JSON, OUTPUT
    if workflow is not None:
        workflow = Path(workflow)
        SIGMA = workflow / 'sigmaNT_fullparent_20261124'
        DISK = workflow / 'disk_only_benchmark_envfix_20261124'
        CACHE = workflow / 'derived_cache_population_20261120'
    if results is not None:
        results = Path(results)
        MODEL_JSON = results / 'model/model_three_line_profiles.json'
        STACK_JSON = results / 'bridge/stacking_results.json'
        GAS_JSON = results / 'bridge/model_gas_decomposition.json'
    if output is not None:
        OUTPUT = Path(output)


def inputs():
    return {'sample.h5': SIGMA / 'sample.h5', 'population_sigma.npz': SIGMA / 'population_sigma.npz',
            'geometry.npz': DISK / 'geometry.npz', 'population_diagnostic.npz': CACHE / 'population_diagnostic.npz',
            'model_three_line_profiles.json': MODEL_JSON, 'stacking_results.json': STACK_JSON,
            'model_gas_decomposition.json': GAS_JSON}


BRANCHES = ('Full', 'Source_removed', 'Actual_exchange_off', 'Uniform_exchange_on', 'Uniform_exchange_off')
BINS = ((0., 1e2), (1e2, 1e3), (1e3, 1e4), (1e4, np.inf))
# Column order of the seven solver inputs, as unpacked by
# chemTable_v4_full_direct/scripts/solve_direct_chunk.py:84
#   n_h, n_col, dvdr, x12, x13, x16, x18 = row
COLUMNS = ('n_H', 'N_H', 'dVdr', 'x12C', 'x13C', 'x16O', 'x18O')
REGIONS = ((.5, 6.), (1., 6.), (2., 6.), (3., 6.), (4., 6.))  # disk geometry_engine.REGIONS
ROTATIONS = (0., 90.)


def sha(path):
    with Path(path).open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def share(weight, mask):
    total = float(weight.sum())
    return float(weight[mask].sum() / total) if total > 0 else None


def failure_by_density(sample, population):
    """Counts and design-weighted shares of unqualified sigma=2 states."""
    out = {}
    for cohort, offset in (('global', 0), ('outer', 2048)):
        g = sample[cohort]
        assert int(g.attrs['offset']) == offset and len(g['pi']) == 2048
        pi, nuclei, mass = g['pi'][:], g['nuclei'][:], g['mass'][:]
        sl = slice(offset, offset + 2048)
        raw = population['raw'][sl]                 # draws, branch, 7 inputs
        good = population['qualified'][sl, 1]       # sigma index 1 = 2 km/s
        physical = population['physical'][sl, 1]
        # Every qualified state must report sigma_NT = 2 km/s (cm/s in column 3).
        assert np.allclose(physical[good][:, 3], 2e5)
        # Density, column and velocity gradient are branch-independent inputs,
        # and Full-branch inputs equal the stored sample inputs.
        assert np.array_equal(raw[:, :, :3], np.repeat(raw[:, :1, :3], 5, axis=1))
        np.testing.assert_array_equal(raw[:, 0], g['actual'][:])
        n_h = raw[:, 0, 0]
        assert np.isfinite(n_h).all() and (n_h > 0).all()
        common = good.all(axis=1)
        rows = []
        for lo, hi in (*BINS, (0., np.inf)):
            m = (n_h >= lo) & (n_h < hi)
            row = dict(n_H_range_cm3=[lo, None if np.isinf(hi) else hi], draws=int(m.sum()),
                       bin_share_of_design_weighted_nuclei=share(nuclei / pi, m),
                       bin_share_of_design_weighted_mass=share(mass / pi, m),
                       any_of_five_unqualified=dict(
                           draws=int((m & ~common).sum()),
                           fraction_of_draws_in_bin=float((m & ~common).sum() / m.sum()) if m.any() else None,
                           fraction_of_weighted_nuclei_in_bin=share((nuclei / pi)[m], ~common[m]) if m.any() else None,
                           fraction_of_weighted_mass_in_bin=share((mass / pi)[m], ~common[m]) if m.any() else None),
                       per_branch_unqualified={})
            for b, name in enumerate(BRANCHES):
                bad = m & ~good[:, b]
                row['per_branch_unqualified'][name] = dict(
                    draws=int(bad.sum()),
                    fraction_of_draws_in_bin=float(bad.sum() / m.sum()) if m.any() else None)
            rows.append(row)
        out[cohort] = dict(draws=2048, five_state_common=int(common.sum()),
                           per_branch_qualified=good.sum(axis=0).tolist(), rows=rows)
    assert out['global']['five_state_common'] == 1904 and out['outer']['five_state_common'] == 1911
    return out


def isotope_inputs(sample, population):
    """Ratios of projected element totals, never means of particle ratios."""
    g = sample['global']
    pi, nuclei = g['pi'][:], g['nuclei'][:]
    # Per-draw aperture means from the frozen projection (geometry_engine.geometry).
    with np.load(DISK / 'geometry.npz') as projected:
        np.testing.assert_array_equal(g['parent_row'][:], projected['parent_rows'])
        np.testing.assert_array_equal(projected['rotations'], np.array(ROTATIONS))
        kernel = projected['kernel'].copy()
    assert kernel.shape == (2048, len(ROTATIONS), len(REGIONS))
    good = population['qualified'][:2048, 1]
    five = good.all(axis=1)
    with np.load(CACHE / 'population_diagnostic.npz') as f:
        no_good = f['audit_inclusion_mask'].reshape(4096, 2, 5)[:2048, 0]
    disk = population['qualified'][:2048, :, 0].all(axis=1) & no_good[:, 0]
    assert disk.sum() == 1875 and five.sum() == 1904
    field = g['kernel'][:, 1, 18]                      # whole 30 kpc field, operator 1
    inputs = dict(Full=g['actual'][:], Source_removed=g['slug'][:], Uniform=g['uniform'][:])
    np.testing.assert_array_equal(inputs['Full'], population['raw'][:2048, 0])
    np.testing.assert_array_equal(inputs['Source_removed'], population['raw'][:2048, 1])
    np.testing.assert_array_equal(inputs['Uniform'], population['raw'][:2048, 3])
    rows = []
    apertures = [('aperture_2_6kpc_33arcsec_rotation%g' % rot, kernel[:, a, REGIONS.index((2., 6.))])
                 for a, rot in enumerate(ROTATIONS)] + [('whole_field_125pc', field)]
    for label, k in apertures:
        for domain, mask in (('all_2048_draws', np.ones(2048, bool)), ('disk_common_1875', disk),
                             ('five_state_common_1904', five)):
            for name, raw in inputs.items():
                totals = (nuclei / pi * k * mask) @ raw[:, 3:7]
                rows.append(dict(region=label, domain=domain, composition=name,
                                 N12C_over_N13C=float(totals[0] / totals[1]),
                                 N16O_over_N18O=float(totals[2] / totals[3]),
                                 R_avail=float(totals[1] / totals[0] * totals[2] / totals[3])))
    return dict(definition='Ratio of design-weighted projected element number totals '
                           'sum(w k x_a)/sum(w k x_b), w=nuclei/pi; not a mean of particle ratios. '
                           'Aperture rows use the same sky aperture, 33 arcsec beam, inclination and '
                           'orientation operator as the model column of the disk table.',
                input_columns=list(COLUMNS), rows=rows)


def observational_replay():
    stack = json.loads(STACK_JSON.read_text())['rows']
    model = json.loads(MODEL_JSON.read_text())['rows']
    gas = json.loads(GAS_JSON.read_text())
    pick = [r for r in stack if r['beam_arcsec'] == 33. and r['region_kpc'] == [2., 6.]
            and r['method'] == 'CO10_velocity_aligned' and r['baseline_degree'] == 1]
    windows = {}
    for r in pick:
        w = r['mean_W']
        windows[str(r['integrated_channel_width_km_s'])] = dict(
            mean_W_CO12_CO13_C18O=w, CO13_to_18=w[1] / w[2], CO12_to_13=w[0] / w[1])
    reference = next(r for r in pick if r['integrated_channel_width_km_s'] == 100.)
    m = next(r for r in model if r['model'] == 'clump_sigma2' and r['rotation_deg'] == 0.
             and r['region_kpc'] == [2., 6.])
    mw = [x['point'] for x in m['mean_W_CO12_CO13_C18O']]
    ow = reference['mean_W']
    return dict(observed_100km_s_affine=ow, model_clump_sigma2_rotation0=mw,
                observed_over_model=[ow[i] / mw[i] for i in range(3)],
                window_sensitivity_affine=windows,
                window_note='Point ratios for different integrated widths; a sensitivity range, '
                            'not a systematic-error confidence interval.',
                model_gas_decomposition_keys=sorted(gas) if isinstance(gas, dict) else None)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--workflow', help='root holding sigmaNT_fullparent_20261124/ etc.')
    parser.add_argument('--results', help='release results/ directory')
    parser.add_argument('--output')
    args = parser.parse_args()
    configure(args.workflow, args.results, args.output)
    if os.uname().nodename.startswith('gadi-'):
        assert os.environ.get('PBS_JOBID'), 'run under PBS on Gadi'
    hashes = {name: sha(path) for name, path in inputs().items()}
    population = np.load(SIGMA / 'population_sigma.npz')
    with h5py.File(SIGMA / 'sample.h5', 'r') as sample:
        result = dict(
            inputs_sha256=hashes,
            scope='Existing direct reference only; sigma_NT=2 km/s; no independent-test data; '
                  'no imputation; no qualified-fraction renormalisation.',
            A_failure_by_density=failure_by_density(sample, population),
            B_isotope_inputs=isotope_inputs(sample, population),
            C_observational_replay=observational_replay())
    OUTPUT.write_text(json.dumps(result, indent=2, allow_nan=False) + '\n')
    print('diagnostics complete')


if __name__ == '__main__':
    main()
