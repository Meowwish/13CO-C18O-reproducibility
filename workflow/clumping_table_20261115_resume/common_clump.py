"""Isolated clumping-table campaign; importing this module performs no solves."""
import hashlib
import json
import os
from pathlib import Path
import sys
import numpy as np

ROOT = Path(__file__).resolve().parent
ISO = ROOT.parent
for name in ('x8_full_direct_575_20261028', 'x8_bounded_reference_20261101',
             'x8_reference_recovery_20261101', 'x8_failure_diagnostics_20261102',
             'x8_sfr_validation_20261102', 'chemTable_v4_full_direct/scripts',
             'chemTable_v4_full_direct/despotic_runtime',
             'chemTable_temporal_550_575/final_test_600', 'highres_snapshot563_lookup_v11/scripts'):
    sys.path.append(str(ISO/name))
import core

BRANCHES = core.BRANCHES
RAW_NAMES = ('nH_cm3','NH_cm2','dVdr_km_s_pc','x12C','x13C','x16O','x18O')
PARTITIONS = {'calibration': 16, 'test600': 32}
COUNTS = {550: 49152, 575: 49152, 600: 16384}
SEED = 20261114
REGIONS = tuple([f'annulus_{i}_{i+1}' for i in range(15)] +
                ['inner_1_8','outer_8_15','disc_0_15','full_field'])

sha = core.digest
save = core.save_json


def atomic_npz(path, **values):
    path = Path(path); path.parent.mkdir(exist_ok=True, parents=True)
    tmp = Path(str(path)+'.tmp')
    with tmp.open('wb') as stream:
        np.savez_compressed(stream, **values)
        stream.flush(); os.fsync(stream.fileno())
    os.replace(tmp, path)


def verify():
    manifest = json.loads((ROOT/'manifest.json').read_text())
    for path, digest in manifest['hashes'].items():
        assert sha(path) == digest, path
    for path, identity in manifest['large_inputs'].items():
        st = Path(path).stat()
        assert (st.st_size, st.st_mtime_ns) == (identity['size'], identity['mtime_ns']), path
    return sha(ROOT/'manifest.json')


def ready():
    digest = verify()
    info = json.loads((ROOT/'prepared.json').read_text())
    assert info['complete'] and info['manifest_sha256'] == digest
    assert sha(ROOT/'sample.h5') == info['sample_sha256']
    if 'resume_plan_sha256' in info:
        assert sha(ROOT/'resume_plan.npz') == info['resume_plan_sha256']
    return digest, info


def allocate(population, count):
    """At least two draws per non-census stratum; outcome-independent allocation."""
    population = np.asarray(population, dtype='i8')
    allocation = np.minimum(population, 2)
    count = min(int(count), int(population.sum()))
    assert allocation.sum() <= count, 'Too many strata for the frozen budget'
    while allocation.sum() < count:
        capacity = population-allocation
        weights = np.sqrt(population)* (capacity > 0)
        ideal = (count-allocation.sum())*weights/weights.sum()
        extra = np.minimum(capacity, np.floor(ideal).astype('i8'))
        if not extra.any():
            extra[np.argmax(np.where(capacity > 0, ideal, -1))] = 1
        allocation += extra
    assert allocation.sum() == count and np.all(allocation <= population)
    return allocation


def spatial_split(xyz):
    cell = np.floor(np.asarray(xyz)[:, :2]/500).astype('i8')
    bucket = ((cell[:, 0]*73856093) ^ (cell[:, 1]*19349663)) % 10
    return np.where(bucket < 7, 0, np.where(bucket < 9, 1, 2)).astype('i1')


def uniform(raw, ratios):
    result = raw.copy()
    for main, rare, ratio in ((3,4,ratios[0]), (5,6,ratios[1])):
        total = raw[:,main]+raw[:,rare]
        result[:,rare] = total/(1+ratio)
        result[:,main] = total-result[:,rare]
        np.testing.assert_allclose(result[:,main]+result[:,rare], total, rtol=1e-14)
    return result


def load_sample(cohorts):
    import h5py
    with h5py.File(ROOT/'sample.h5') as f:
        assert f.attrs['complete']
        keys = ('actual','slug','uniform','mass','radius','xyz','pi','split','stratum','particle_index','particle_id')
        data = {k: np.concatenate([f[str(n)+'/'+k][:] for n in cohorts]) for k in keys}
        data['snapshot'] = np.concatenate([np.full(len(f[str(n)+'/mass']), n, 'i4') for n in cohorts])
    return data


def raw_for(data, particle, branch):
    return data['slug' if branch == 1 else 'uniform' if branch >= 3 else 'actual'][particle]


def combine(cohort):
    """Load complete, identity-checked partitions without treating failures as light."""
    digest, info = ready()
    n = info['calibration_particles' if cohort == 'calibration' else 'test600_particles']
    values = np.full((n*5,27), np.nan); qualified = np.zeros(n*5, bool)
    seen = np.zeros(n*5, bool); timings = np.full(n*5, np.nan)
    for p in range(PARTITIONS[cohort]):
        with np.load(ROOT/f'direct/{cohort}_{p:02d}.npz') as f:
            assert bool(f['complete']) and str(f['manifest_sha256']) == digest
            assert str(f['sample_sha256']) == info['sample_sha256']
            ids = f['task_ids']; assert not seen[ids].any()
            np.testing.assert_array_equal(ids, np.arange(p,n*5,PARTITIONS[cohort]))
            values[ids] = f['values']; timings[ids] = f['seconds']
            qualified[ids] = (f['status'] == 1) & np.all(f['final_returns'] == 1, axis=1)
            seen[ids] = True
    assert seen.all()
    return values.reshape(n,5,27), qualified.reshape(n,5), timings.reshape(n,5)
