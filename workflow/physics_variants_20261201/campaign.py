"""prepare | controls | solve | review stages of the physics-variant probes."""
from concurrent.futures import ProcessPoolExecutor, as_completed
import hashlib
import json
import multiprocessing
import os
from pathlib import Path
import sys

import h5py
import numpy as np

ROOT = Path(__file__).resolve().parent
ISO = ROOT.parent
SIGMA = ISO / 'sigmaNT_fullparent_20261124'
DISK = ISO / 'disk_only_benchmark_envfix_20261124'
VARIANTS = ('rad', 'dust', 'rad_dust')
PER_PART = 416
assert int(os.environ.get('PBS_NCPUS', '0')) > 0, 'run under PBS'


def sha(path):
    with Path(path).open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def save(name, value):
    tmp = ROOT / (name + '.tmp')
    tmp.write_text(json.dumps(value, indent=1, allow_nan=False) + '\n')
    tmp.replace(ROOT / name)


def prepare():
    with h5py.File(SIGMA / 'sample.h5', 'r') as f:
        g = f['global']
        nuclei, pi, actual, parent = [g[k][:] for k in ('nuclei', 'pi', 'actual', 'parent_row')]
    with np.load(DISK / 'geometry.npz') as geo:
        np.testing.assert_array_equal(parent, geo['parent_rows'])
        kernel, xyz = geo['kernel'][:, 0, 0], geo['selected_xyz_pc']       # rotation 0, 0.5-6 kpc aperture
    with np.load(SIGMA / 'population_sigma.npz') as f:
        raw, good, values, cases = f['raw'][:2048, 0], f['qualified'][:2048, 1, 0], f['values'][:2048, 1, 0], f['original_cases'][:2048, 0]
    np.testing.assert_array_equal(raw, actual)
    radius = np.hypot(xyz[:, 0], xyz[:, 1]) / 1e3
    # Radiation factor from the simulation's own fixed 10 Myr SFR bins.
    bins = [r for r in json.loads((ISO / 'sfr_column_direct_20261122/bin_predictors.json').read_text())['rows'] if r['window_Myr'] == 10]
    profiles = json.loads((ISO / 'conditional_reference_20261124/profiles.json').read_text())['rows']
    lattice = {a: next(r['lattice_points'] for r in profiles if r['cohort'] == 'global' and r['branch'] == 'Full'
                       and r['region'] == f'annulus_{a}_{a + 1}') for a in range(1, 8)}
    sfr = {a: sum(r['count'] * 10**r['log_SFR_midpoint'] for r in bins if r['annulus'] == a) / lattice[a] for a in range(1, 8)}
    assert all(v > 0 for v in sfr.values())
    annulus = np.clip(np.floor(radius).astype(int), 1, 7)
    rad = np.clip(np.array([sfr[a] / sfr[7] for a in annulus]), .1, 30.)
    metal = actual[:, 3] + actual[:, 5]
    ring = (radius >= 7) & (radius < 9)
    reference = float(np.sum((nuclei / pi * metal)[ring]) / np.sum((nuclei / pi)[ring]))
    dust = np.clip(metal / reference, .05, 5.)
    chosen = np.flatnonzero(kernel > 0)
    factors = dict(rad=(rad, np.ones(2048)), dust=(np.ones(2048), dust), rad_dust=(rad, dust))
    tasks, task_id = [], 0

    def add(i, variant, fr, fd, partition):
        nonlocal task_id
        for backend in (0, 1):
            tasks.append(dict(task_id=task_id, physical_case=int(cases[i]), sample_index=int(i), backend=backend, branch=0,
                              clumping=True, sigma_km_s=2., role='candidate', cache_mode=1, raw=raw[i].tolist(),
                              variant=variant, rad_factor=float(fr), dust_factor=float(fd), partition=partition))
            task_id += 1
    controls = [int(i) for i in chosen if good[i] and values[i, 7] > 0][:8]
    for i in controls:
        add(i, 'control', 1., 1., -1)
    n = 0
    for i in chosen:
        for variant in VARIANTS:
            add(int(i), variant, factors[variant][0][i], factors[variant][1][i], n // (PER_PART // 2))
            n += 1
    save('tasks.json', tasks)
    weight = nuclei / pi * kernel
    def wq(x, q):
        o = np.argsort(x[chosen]); c = np.cumsum(weight[chosen][o]) / weight[chosen].sum()
        return float(x[chosen][o][np.searchsorted(c, q)])
    save('prepared.json', dict(
        selected_draws=int(len(chosen)), fiducial_qualified_among_selected=int(good[chosen].sum()),
        tasks=len(tasks), partitions=int(max(t['partition'] for t in tasks) + 1), control_draws=controls,
        SFR_surface_density_relative_to_7_8kpc={str(a): sfr[a] / sfr[7] for a in sfr},
        dust_reference_x12C_plus_x16O=reference,
        weighted_quantiles_selected=dict(radius_kpc=[wq(radius, q) for q in (.05, .5, .95)],
                                         rad_factor=[wq(rad, q) for q in (.05, .5, .95)],
                                         dust_factor=[wq(dust, q) for q in (.05, .5, .95)]),
        clipped=dict(rad=int(((rad == .1) | (rad == 30.))[chosen].sum()), dust=int(((dust == .05) | (dust == 5.))[chosen].sum())),
        inputs_sha256={p.name: sha(p) for p in (SIGMA / 'sample.h5', SIGMA / 'population_sigma.npz', DISK / 'geometry.npz')},
        code_sha256={n: sha(ROOT / n) for n in ('campaign.py', 'variant_worker.py')}))
    print(json.dumps(json.loads((ROOT / 'prepared.json').read_text()), indent=1))


def run(stage):
    import variant_worker
    tasks = json.loads((ROOT / 'tasks.json').read_text())
    if stage == 'controls':
        chosen = [t for t in tasks if t['partition'] == -1]
    else:
        assert json.loads((ROOT / 'control_gate.json').read_text())['passed']
        chosen = [t for t in tasks if t['partition'] == int(os.environ['PARTITION'])]
    todo = [t for t in chosen if not (ROOT / f"output/task{t['task_id']:05d}.json").exists()]
    if todo:
        with ProcessPoolExecutor(max_workers=min(len(todo), int(os.environ['PBS_NCPUS'])),
                                 mp_context=multiprocessing.get_context('spawn'), initializer=variant_worker.initialize) as pool:
            for future in as_completed([pool.submit(variant_worker.solve, t) for t in todo]):
                row = future.result()
                tmp = ROOT / f"output/task{row['task_id']:05d}.json.tmp"
                tmp.write_text(json.dumps(row, allow_nan=False))
                tmp.replace(ROOT / f"output/task{row['task_id']:05d}.json")
    if stage == 'controls':
        sys.path.insert(0, str(ISO / 'clumping_recheck_population_20261117'))
        from merge_rules import agreement
        with np.load(SIGMA / 'population_sigma.npz') as f:
            stored = f['values'][:2048, 1, 0]
        rows = [json.loads((ROOT / f"output/task{t['task_id']:05d}.json").read_text()) for t in chosen]
        worst, passed, detail = 0., True, []
        for r in rows:
            ok = bool(r['strict'])
            if ok:
                match, d, ratio = agreement(np.array([r['values']]), stored[[r['sample_index']]])
                ok = bool(match[0]); worst = max(worst, float(max(d.max(), ratio.max())))
            detail.append(dict(sample_index=r['sample_index'], backend=r['backend'], strict=bool(r['strict']), agrees=ok,
                               clouds_modified=r.get('clouds_modified'), seconds=r['seconds'], error=r.get('error')))
            passed = passed and ok
        save('control_gate.json', dict(passed=bool(passed), calls=len(rows), max_dex_vs_stored_reference=worst, rows=detail))
        print(json.dumps(dict(passed=passed, worst=worst)))
        assert passed, 'wrapper is not neutral at unit factors; no variant solves'


def review():
    sys.path.insert(0, str(ISO / 'clumping_recheck_population_20261117'))
    from merge_rules import agreement
    tasks = [t for t in json.loads((ROOT / 'tasks.json').read_text()) if t['partition'] >= 0]
    values = np.full((2048, len(VARIANTS), 27), np.nan)
    qualified = np.zeros((2048, len(VARIANTS)), bool)
    attempted = np.zeros((2048, len(VARIANTS)), bool)
    factors = np.full((2048, len(VARIANTS), 2), np.nan)
    counts, missing = {}, 0
    for left, right in zip(tasks[::2], tasks[1::2]):
        assert (left['sample_index'], left['variant'], left['backend'], right['backend']) == (right['sample_index'], right['variant'], 0, 1)
        i, v = left['sample_index'], VARIANTS.index(left['variant'])
        attempted[i, v] = True
        factors[i, v] = left['rad_factor'], left['dust_factor']
        paths = [ROOT / f"output/task{t['task_id']:05d}.json" for t in (left, right)]
        if not all(p.exists() for p in paths):
            missing += 1
            continue
        rows = [json.loads(p.read_text()) for p in paths]
        for r in rows:
            counts[str(r['status'])] = counts.get(str(r['status']), 0) + 1
        strict = all(r['strict'] for r in rows)
        if strict:
            match, _, _ = agreement(np.array([rows[0]['values']]), np.array([rows[1]['values']]))
            a, b = [np.array(r['chemistry']) for r in rows]
            use = np.maximum(abs(a), abs(b)) >= 1e-15
            drift = float(np.max(abs(a[use] / (b[use] + 1e-100) - 1))) if use.any() else 0.
            strict = bool(match[0] and drift < .001)
        qualified[i, v] = strict
        if strict:
            values[i, v] = rows[0]['values']
    np.savez_compressed(ROOT / 'variants.npz', values=values, qualified=qualified, attempted=attempted, factors=factors)
    save('review.json', dict(complete=missing == 0, states_attempted=int(attempted.sum()), states_missing_output=missing,
                             qualified_by_variant={v: int(qualified[:, k].sum()) for k, v in enumerate(VARIANTS)},
                             call_status_counts=counts, variants_sha256=sha(ROOT / 'variants.npz'),
                             note='Unqualified states stay unknown; no retries or imputation.'))
    print((ROOT / 'review.json').read_text())


if __name__ == '__main__':
    stage = os.environ['STAGE']
    if stage == 'prepare':
        prepare()
    elif stage in ('controls', 'solve'):
        run(stage)
    elif stage == 'review':
        review()
    else:
        raise SystemExit(2)
