"""Solve chemistry at fixed T and root-find the original net heating rate."""
from concurrent.futures import ProcessPoolExecutor, as_completed
import copy
import fcntl
import json
import math
import multiprocessing
import os

import numpy as np
import balanced_common as c
from root_search import find_roots
import solve_diagnostics as runtime
import engine

PROFILE = 0
BASE_CLOUD = None
BACKEND = None
LSODA_BACKEND = None
ORIGINAL_CHEMISTRY = None
RECORD = None


def clone_cloud(model):
    # The installed emitter.__deepcopy__ copies only a subset of attributes;
    # restore numerical tolerances/damping and every other instance setting.
    cloned = copy.deepcopy(model)
    for name, original in model.emitters.items():
        memo = {id(original.data): original.data}
        cloned.emitters[name].__dict__.update(copy.deepcopy(original.__dict__, memo))
    assert cloned.chemnetwork.cloud is cloned
    return cloned


def observed_ode(*args, **kwargs):
    assert 'rtol' not in kwargs and 'atol' not in kwargs
    RECORD['ode_calls'] += 1
    value, info = BACKEND(*args, rtol=1e-8, atol=c.PROFILES[PROFILE][2], **kwargs)
    if info.get('message') == 'Integration successful.' and np.all(np.isfinite(value)):
        RECORD['accepted_negative_species_calls'] += int(np.any(value[-1] < -1e-15))
    return value, info


def fixed_chemistry(model, options, initialize=True):
    from balanced_chemistry import equilibrate
    RECORD['active_chemistry'] = dict(temperature_K=float(model.Tg), AUTO_initialization_used=bool(initialize))
    result = equilibrate(model, options, ORIGINAL_CHEMISTRY, initialize=initialize)
    RECORD.setdefault('chemical_checks', []).append(result)
    RECORD['chemical_checks'] = RECORD['chemical_checks'][-16:]
    return model.chemnetwork.x.copy()


def energy_residual(model, thermal_options):
    rates = model.dEdt(gasOnly=True, sumOnly=True, **thermal_options)
    scale = float(rates['maxAbsdEdtGas'])
    total = float(rates['dEdtGas'])
    if not np.isfinite(scale) or scale <= 0 or not np.isfinite(total):
        raise RuntimeError('Invalid heating/cooling balance')
    return total / scale


def coupled_equilibrium(model, **options):
    assert options['evolveTemp'] == 'iterate' and options['tEqGuess'] is None
    assert options['smallabd'] == 1e-15 and options['tol'] == .001
    assert not options.get('isobaric', False)
    assert options['maxTime'] == 1e18
    record = dict(attempt=len(RECORD['attempts']) + 1, profile=c.PROFILES[PROFILE][0],
                  seed_kind=c.PROFILES[PROFILE][1], validated=False)
    RECORD['attempts'].append(record)
    template = clone_cloud(model)
    assert template.chemnetwork.cloud is template
    thermal_options = dict(options['tempEqParam'])
    assert set(thermal_options) == {'noClump', 'escapeProbGeom'}
    assert thermal_options['noClump'] == template.chemnetwork.info['noClump']
    seed = template.chemnetwork.x.copy()
    seed_kind = c.PROFILES[PROFILE][1]
    if seed_kind != 'initial':
        seed_model = clone_cloud(template)
        seed_model.Tg = 10. if seed_kind == 'cold' else 10000.
        seed = fixed_chemistry(seed_model, options)
        record['seed_temperature_K'] = float(seed_model.Tg)
    cache = {}

    def evaluate(log_temperature):
        point = clone_cloud(template)
        assert point.chemnetwork.cloud is point
        point.Tg = math.exp(log_temperature)
        point.chemnetwork.x = seed.copy()
        point.chemnetwork.applyAbundances(addEmitters=options['addEmitters'])
        fixed_chemistry(point, options)
        residual = energy_residual(point, thermal_options)
        cache[float(log_temperature)] = point
        return residual

    search = find_roots(evaluate, np.log(c.TEMPERATURE_GRID), tolerance=options['tol'])
    record.update(search)
    if len(search['roots']) != 1:
        raise RuntimeError(f"Thermal root count {len(search['roots'])}; no unique accepted root on diagnostic grid")
    logt = search['roots'][0]['log_temperature']
    candidate = cache[float(logt)]
    before = candidate.chemnetwork.x.copy()
    record['final_recheck_initialization'] = 'continued_fixed_temperature_without_AUTO_restart'
    after = fixed_chemistry(candidate, options, initialize=False)
    use = np.maximum(np.abs(before), np.abs(after)) >= options['smallabd']
    drift = float(np.max(np.abs(before[use] / (after[use] + 1e-100) - 1))) if use.any() else 0.
    energy = energy_residual(candidate, thermal_options)
    record.update(temperature_K=float(candidate.Tg), reequilibration_species_residual=drift,
                  final_energy_residual=float(energy))
    if drift >= options['tol'] or abs(energy) >= options['tol']:
        raise RuntimeError('Independent chemical/thermal residual check failed')
    # Transfer the validated state to the worker's original cloud for its
    # unchanged 27-output capture and three-emitter success checks.
    model.__dict__.clear()
    model.__dict__.update(candidate.__dict__)
    model.chemnetwork.cloud = model
    record['final_flux_residual'] = RECORD['chemical_checks'][-1]['flux_residual']
    record['validated'] = True
    return True


def initialize():
    global BASE_CLOUD, BACKEND, LSODA_BACKEND, ORIGINAL_CHEMISTRY
    runtime.c.MXSTEP = 50000
    runtime.c.WALL_SECONDS = c.WALL_SECONDS
    runtime.initialize()
    direct = runtime.phase.worker.DIRECT
    BASE_CLOUD = copy.deepcopy(direct.CLOUD)
    LSODA_BACKEND = runtime.BACKEND
    BACKEND = LSODA_BACKEND
    runtime.BACKEND = observed_ode
    from despotic import cloud
    ORIGINAL_CHEMISTRY = cloud.setChemEq
    cloud.setChemEq = coupled_equilibrium


def solve(task):
    global PROFILE, RECORD, BACKEND
    index, integrator, branch, clumping, raw = task
    PROFILE = 0
    from bdf_adapter import odeint_compatible, reset_counters
    import radau_adapter
    reset_counters()
    radau_adapter.reset_counters()
    assert integrator in (0, 1)
    BACKEND = radau_adapter.odeint_compatible if integrator == 0 else odeint_compatible
    RECORD = dict(ode_calls=0, accepted_negative_species_calls=0, attempts=[],
                  integrator=('Radau', 'BDF')[integrator])
    direct = runtime.phase.worker.DIRECT
    direct.CLOUD = copy.deepcopy(BASE_CLOUD)
    direct.CLOUD['no_clumping'] = not bool(clumping)
    result, final, damping, events, trace = runtime.solve((index, 1, branch, raw))
    assert len(RECORD['attempts']) <= 3
    if integrator == 1:
        from bdf_adapter import counters
        RECORD['BDF_counters'] = counters()
    else:
        RECORD['Radau_counters'] = radau_adapter.counters()
    record = json.dumps(RECORD, sort_keys=True, allow_nan=False)
    assert len(record.encode()) < 64000
    if result[1] == 1:
        assert RECORD['attempts'][-1]['validated']
        if not np.all(final == 1) or not np.all(np.isfinite(result[7])):
            result = list(result)
            result[1] = -1
            result[7] = np.full(27, np.nan)
            result[8] = np.full(20, np.nan)
            result[9] = 'RuntimeError: Final emitter or finite-output qualification failed'
            result = tuple(result)
    return result, final, trace, record


def main():
    assert int(os.environ.get('PBS_NCPUS', '0')) > 0
    digest, prepared = c.ready()
    gate = json.loads((c.ROOT / 'smoke_flux.json').read_text())
    assert gate['passed'] and gate['manifest_sha256'] == digest
    assert gate['cases_sha256'] == prepared['cases_sha256']
    part = int(os.environ['PARTITION'])
    assert 0 <= part < c.PARTITIONS
    with np.load(c.ROOT / 'cases.npz') as f:
        data = {k: f[k] for k in ('raw', 'branch', 'clumping')}
    ids = np.arange(part, len(data['raw']) * 2, c.PARTITIONS)
    target = c.ROOT / f'output/part{part:02d}.npz'
    target.parent.mkdir(exist_ok=True)
    lock = target.with_suffix('.lock').open('a+')
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    state = c.core.empty_state(len(ids))
    final = np.full((len(ids), 3), -1, 'i1')
    traces = np.full(len(ids), b'', 'S4096')
    records = np.full(len(ids), b'', 'S64000')
    if target.exists():
        with np.load(target) as f:
            assert str(f['manifest_sha256']) == digest
            assert str(f['cases_sha256']) == prepared['cases_sha256']
            np.testing.assert_array_equal(f['task_ids'], ids)
            for key in state:
                state[key] = f[key].copy()
            final, traces, records = [f[k].copy() for k in ('final_returns', 'ode_trace', 'root_record')]

    def checkpoint():
        c.atomic_npz(target, manifest_sha256=np.asarray(digest),
            cases_sha256=np.asarray(prepared['cases_sha256']), task_ids=ids,
            complete=np.asarray(np.all(state['status'] != 0)), final_returns=final,
            ode_trace=traces, root_record=records, **state)
        c.save(target.with_suffix('.json'), dict(complete=bool(np.all(state['status'] != 0)), total=len(ids),
            pending=int(np.sum(state['status'] == 0)), qualified=int(np.sum(state['status'] == 1)),
            failed=int(np.sum(state['status'] == -1)), timeout=int(np.sum(state['status'] == -2))))
    try:
        checkpoint()
        with ProcessPoolExecutor(max_workers=min(104, int(os.environ['PBS_NCPUS'])),
                mp_context=multiprocessing.get_context('spawn'), initializer=initialize) as pool:
            futures = {}
            for i in np.flatnonzero(state['status'] == 0):
                case, integrator = divmod(int(ids[i]), 2)
                task = (int(i), integrator, c.BRANCHES[int(data['branch'][case])],
                        bool(data['clumping'][case]), tuple(data['raw'][case]))
                futures[pool.submit(solve, task)] = int(i)
            for future in as_completed(futures):
                i = futures[future]
                result, returns, trace, record = future.result()
                assert result[0] == i
                engine.apply_result(state, result)
                final[i], traces[i], records[i] = returns, trace.encode(), record.encode()
                checkpoint()
    finally:
        checkpoint()
        lock.close()
    assert np.all(state['status'] != 0)


if __name__ == '__main__':
    raise RuntimeError('Use this campaign run.pbs; radau_solver is a library, not an ancestor output writer')
