"""Isolated physical diagnostics; importing this module never solves a cloud."""
import hashlib
import json
import os
from pathlib import Path
import sys
import numpy as np

ROOT = Path(__file__).resolve().parent
ISO = ROOT.parent
PARENT = ISO / 'clumping_recheck_population_20261117'
POP = ISO / 'clumping_population_audit_20261116'
RUNTIME = ISO / 'chemTable_v4_full_direct/despotic_runtime'
SAMPLE = POP / 'sample.h5'
REFERENCE = PARENT / 'trial_reference.npz'
SEED = 2026111703
PREVIOUS = ISO / 'physical_model_coupled_20261118'
INITIAL = ISO / 'physical_model_diagnostics_20261117'
SOURCE = ISO / 'physical_model_population_20261118'
RECOVERY = ISO / 'physical_model_recovery_20261118'
BUDGET = ISO / 'physical_model_lsoda_budget_20261118'
PARTITIONS = 12
WALL_SECONDS = 3600
TEMPERATURES = (10., 30., 100.)
BRANCHES = ('actual_on', 'slug_on', 'actual_off', 'uniform_on', 'uniform_off')
SHIELD_MODES = ('default', 'equal_CO', 'equal_CO_plus_equal_atomic_C', 'equal_atomic_C')
STUDY_BRANCHES = (0, 1, 2, 3, 4)


def sha_bytes(row):
    return hashlib.sha256(np.ascontiguousarray(row,dtype='<f8').tobytes()).hexdigest()


def sha(path):
    with Path(path).open('rb') as f:
        return hashlib.file_digest(f, 'sha256').hexdigest()


def save(path, obj):
    path = Path(path)
    tmp = path.with_name(path.name + '.tmp')
    tmp.write_text(json.dumps(obj, indent=2, sort_keys=True, allow_nan=False) + '\n')
    tmp.replace(path)


def atomic_npz(path, **data):
    path = Path(path)
    tmp = path.with_name(path.name + '.tmp.npz')
    np.savez_compressed(tmp, **data)
    tmp.replace(path)


def require_pbs():
    assert int(os.environ.get('PBS_NCPUS', '0')) > 0, 'Cloud solves/data scans require PBS'


def verify():
    m = json.loads((ROOT / 'manifest.json').read_text())
    for name, digest in m['hashes'].items():
        assert sha(name) == digest, name
    return sha(ROOT / 'manifest.json')


def ready():
    digest = verify()
    p = json.loads((ROOT / 'prepared.json').read_text())
    assert p['complete'] and p['manifest_sha256'] == digest
    assert sha(ROOT / 'cases.npz') == p['cases_sha256']
    return digest, p


def load_parent_solver():
    # Parent module names remain parent-owned; no copied common module can
    # accidentally redirect a frozen solver's imports or outputs.
    sys.path.insert(0, str(PARENT))
    import radau_solver
    return radau_solver
