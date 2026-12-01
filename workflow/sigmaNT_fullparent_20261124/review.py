"""Conservative two-backend parameter overlay and paired probability-sample science."""
from collections import Counter
import json
import numpy as np
import common_diag as c
import full_science as science


def main():
    c.require_pbs()
    digest = c.verify()
    gate = json.loads((c.ROOT / 'control_gate.json').read_text())
    assert gate['passed'] and gate['manifest_sha256'] == digest
    hashes = dict(gate['output_hashes'])
    for path, sha in hashes.items():
        assert c.sha(path) == sha, path
    c.load_parent_solver()
    from merge_rules import agreement
    with np.load(c.ROOT / 'baseline.npz') as data:
        cases, old, oldq, raw = [data[key].copy() for key in ('cases', 'values', 'accepted', 'raw')]
        oldphysical, oldabundances = data['physical'].copy(), data['abundances'].copy()
    n = len(cases)
    values = np.full((n, 3, 5, 27), np.nan)
    physical = np.full((n, 3, 5, 5), np.nan)
    abundances = np.full((n, 3, 5, 28), np.nan)
    qualified = np.zeros((n, 3, 5), bool)
    values[:, 1], qualified[:, 1] = old, oldq
    physical[:, 1], abundances[:, 1] = oldphysical, oldabundances
    tasks = [t for t in json.loads((c.ROOT / 'tasks.json').read_text()) if t['partition'] >= 0]
    assert len(tasks) == 32768
    unknown, counts, maxdex, maxdrift, reused = [], Counter(), 0., 0., 0
    accepted = 0
    for left, right in zip(tasks[::2], tasks[1::2]):
        assert [left['backend'], right['backend']] == [0, 1]
        assert (left['physical_case'], left['sigma_km_s']) == (right['physical_case'], right['sigma_km_s'])
        rows = []
        for task in (left, right):
            path = c.ROOT / f"output/task{task['task_id']:04d}.json"
            row = json.loads(path.read_text())
            assert row['manifest_sha256'] == digest
            for name in ('task_id', 'physical_case', 'backend', 'sample_index', 'branch', 'clumping', 'sigma_km_s'):
                assert row[name] == task[name], name
            np.testing.assert_array_equal(row['raw'], task['raw'])
            hashes[str(path)] = c.sha(path)
            counts[str(row['status'])] += 1
            reused += 'reused_call' in row
            rows.append(row)
        strict = all(r['strict'] for r in rows)
        delta = drift = None
        if strict:
            match, dd, ratio = agreement(np.array([rows[0]['values']]), np.array([rows[1]['values']]))
            a, b = [np.array(r['chemistry']) for r in rows]
            use = np.maximum(abs(a), abs(b)) >= 1e-15
            drift = float(np.max(abs(a[use] / (b[use] + 1e-100) - 1))) if use.any() else 0.
            delta = float(max(dd.max(), ratio.max()))
            strict = bool(match[0] and drift < .001)
        i, branch = left['sample_index'], left['branch']
        model = 0 if left['sigma_km_s'] == 1. else 2
        assert cases[i, branch] == left['physical_case']
        qualified[i, model, branch] = strict
        if strict:
            accepted += 1
            row = rows[0]
            assert row['physical'][3] == left['sigma_km_s'] * 1e5
            assert row['sigma_route_counts']['constructed'] > 0 and row['sigma_route_counts']['chemEvol'] > 0
            values[i, model, branch], physical[i, model, branch], abundances[i, model, branch] = row['values'], row['physical'], row['abundances']
            maxdex, maxdrift = max(maxdex, delta), max(maxdrift, drift)
        else:
            unknown.append(dict(sample_index=i, case=left['physical_case'], sigma_km_s=left['sigma_km_s'],
                branch=c.BRANCHES[branch], errors=[r['error'] for r in rows], statuses=[r['status'] for r in rows],
                strict_calls=[r['strict'] for r in rows], backend_delta_dex=delta, backend_chemistry_drift=drift,
                reused_calls=['reused_call' in r for r in rows]))
    c.atomic_npz(c.ROOT / 'population_sigma.npz', values=values, qualified=qualified,
                 physical=physical, abundances=abundances, raw=raw, original_cases=cases)
    c.save(c.ROOT / 'unknown_states.json', dict(states=unknown, note='No unknown-emission bound;no broad timeout retry or single-backend promotion.'))
    result = science.report(values, qualified, raw)
    c.save(c.ROOT / 'science.json', result)
    outputs = [c.ROOT / name for name in ('population_sigma.npz', 'unknown_states.json', 'science.json')]
    for path in outputs:
        hashes[str(path)] = c.sha(path)
    c.save(c.ROOT / 'review.json', dict(complete=True, controls_passed=True, manifest_sha256=digest,
        target_states=16384, newly_solved_states=11264, target_calls=32768, fresh_target_calls=32768-reused, reused_target_calls=reused,
        strict_two_method_states=accepted, unknown_states=len(unknown), call_statuses=dict(counts),
        studied_branches=[0,4], uncomputed_branches=[1,2,3], full_parent_draws_per_cohort=2048,
        first_stage_or_physical_uncertainty_removed=False,
        max_accepted_backend_dex=maxdex, max_accepted_backend_chemistry_drift=maxdrift,
        output_hashes=hashes, source_labels_promoted=0, surrogate_training=False, production_approved=False))
    print('Probability sigma sensitivity complete:', accepted, '/16384 strict two-method states.', flush=True)


if __name__ == '__main__':
    main()
