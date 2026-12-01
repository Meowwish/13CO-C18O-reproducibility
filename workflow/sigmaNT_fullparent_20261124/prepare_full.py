"""Build a complete-parent two-branch extension on PBS;reuse every old call."""
import json
import shutil
import numpy as np
import h5py
import common_diag as c

PRIOR = c.ISO / 'sigmaNT_probability_20261123'
NATIVE = c.ISO / 'derived_cache_population_20261120'


def main():
    c.require_pbs()
    assert not (c.ROOT / 'manifest.json').exists()
    bootstrap = json.loads((c.ROOT / 'bootstrap_manifest.json').read_text())
    for path, digest in bootstrap['hashes'].items():
        assert c.sha(path) == digest, path
    finished = c.ISO / 'sampling_calibration_finalize_20261124'
    checked = json.loads((finished / 'review.json').read_text())
    assert checked['complete'] and checked['summary_rows_replayed'] == 112
    assert checked['manifest_sha256'] == c.sha(finished / 'manifest.json')
    source_review = json.loads((PRIOR / 'review.json').read_text())
    assert source_review['complete'] and source_review['strict_two_method_states'] == 12505
    shutil.copy2(c.SAMPLE, c.ROOT / 'sample.h5')
    with h5py.File(c.ROOT / 'sample.h5') as sample:
        for cohort, offset in (('global', 0), ('outer', 2048)):
            g = sample[cohort]
            assert len(g['mass']) == 2048 and int(g.attrs['offset']) == offset
            strata, population = g['stratum'][:], g['population'][:]
            m = np.bincount(strata, minlength=len(population))
            np.testing.assert_allclose(g['pi'][:], m[strata] / population[strata], atol=0, rtol=1e-14)
    cases = np.arange(4096)[:, None] * 10 + 5 + np.arange(5)
    with np.load(NATIVE / 'population_diagnostic.npz') as data:
        values, accepted, physical, abundances = [data[key][cases].copy() for key in
            ('audit_values', 'audit_inclusion_mask', 'audit_physical', 'audit_abundances')]
    with np.load(c.ISO / 'physical_model_radau_gate_20261119/cases.npz') as data:
        raw = data['raw'][cases].copy()
    c.atomic_npz(c.ROOT / 'baseline.npz', cases=cases, values=values, accepted=accepted,
                 physical=physical, abundances=abundances, raw=raw)
    source_tasks = json.loads((PRIOR / 'tasks.json').read_text())
    prior = {(t['physical_case'], t['sigma_km_s'], t['backend']): t for t in source_tasks if t['partition'] >= 0}
    tasks = []
    for old in source_tasks[:20]:
        assert old['partition'] == -1
        task = dict(old)
        task.pop('reuse_path', None)
        task.pop('reuse_sha256', None)
        path = PRIOR / f"output/task{old['task_id']:04d}.json"
        task.update(task_id=len(tasks), reuse_path=str(path), reuse_sha256=source_review['output_hashes'][str(path)])
        tasks.append(task)
    fresh_states, reused_states = 0, 0
    for sigma in (1., 4.):
        for i in range(4096):
            for branch in (0, 4):
                case = int(cases[i, branch])
                reused = (case, sigma, 0) in prior
                assert reused == ((case, sigma, 1) in prior)
                partition = (reused_states if reused else fresh_states) % 4
                reused_states += int(reused)
                fresh_states += int(not reused)
                for backend in (0, 1):
                    task = dict(task_id=len(tasks), role='candidate', cache_mode=1, backend=backend,
                        physical_case=case, sample_index=i, branch=branch, clumping=True,
                        sigma_km_s=sigma, raw=raw[i, branch].tolist(), partition=partition)
                    if reused:
                        old = prior[case, sigma, backend]
                        for name in ('physical_case', 'role', 'cache_mode', 'backend', 'branch', 'clumping', 'sigma_km_s', 'raw'):
                            assert task[name] == old[name], name
                        path = PRIOR / f"output/task{old['task_id']:04d}.json"
                        task.update(reuse_path=str(path), reuse_sha256=source_review['output_hashes'][str(path)])
                    tasks.append(task)
    assert (fresh_states, reused_states, len(tasks)) == (11264, 5120, 32788)
    assert len({(t['physical_case'], t['sigma_km_s'], t['backend']) for t in tasks}) == len(tasks)
    for part in range(4):
        group = [t for t in tasks if t['partition'] == part]
        assert len(group) == 8192 and sum('reuse_path' not in t for t in group) == 5632
        assert sum(t['backend'] == 0 and 'reuse_path' not in t for t in group) == 2816
    assert all(t['branch'] in (0, 4) and t['clumping'] for t in tasks if t['partition'] >= 0)
    c.save(c.ROOT / 'tasks.json', tasks)
    shutil.copy2(PRIOR / 'SFR_coefficients.json', c.ROOT / 'SFR_coefficients.json')
    hashes = dict(bootstrap['hashes'])
    for path in (c.ROOT / 'sample.h5', c.ROOT / 'baseline.npz', c.ROOT / 'tasks.json',
                 c.ROOT / 'SFR_coefficients.json', c.ROOT / 'bootstrap_manifest.json', finished / 'review.json'):
        hashes[str(path)] = c.sha(path)
    c.save(c.ROOT / 'manifest.json', dict(hashes=hashes, preparation='PBS',
        studied_branches=[0, 4], uncomputed_perturbed_branches=[1, 2, 3],
        full_parent_draws_per_cohort=2048, fresh_states=fresh_states, reused_states=reused_states,
        selection='Complete existing parent frames;no success/outcome selection,adaptive allocation,or pooling.',
        raw_call_reuse='Each reused call has its exact frozen source digest in tasks.json,verified before use,including failed calls.'))
    c.save(c.ROOT / 'prepared.json', dict(complete=True, manifest_sha256=c.sha(c.ROOT / 'manifest.json'),
        full_parent_draws=4096, studied_branches=[0,4], target_states=16384,
        fresh_target_calls=22528, reused_target_calls=10240, reused_control_calls=20,
        fresh_calls_per_partition=[5632]*4, native_sigma2_states_reused=True,
        no_solver_failure_retry=True, first_stage_uncertainty_removed=False))
    print('Full parent prepared:11264 new states,22528 fresh calls;all prior calls retained.', flush=True)


if __name__ == '__main__':
    main()
