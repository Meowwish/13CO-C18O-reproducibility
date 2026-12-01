"""New campaign lineage, preserving the completed clumping labels and their splits."""
import json
import os
from pathlib import Path
import sys
import numpy as np

ROOT=Path(__file__).resolve().parent
ISO=ROOT.parent
SOURCE=ISO/'clumping_table_20261115_resume'
sys.path.insert(0,str(SOURCE))
import common_clump as parent
import core

BRANCHES=parent.BRANCHES
REGIONS=parent.REGIONS
sha=parent.sha
save=parent.save
atomic_npz=parent.atomic_npz
load_sample=parent.load_sample
raw_for=parent.raw_for
SEED=20261116
PARTITIONS=16


def verify():
    m=json.loads((ROOT/'manifest.json').read_text())
    for path,digest in m['hashes'].items():assert sha(path)==digest,path
    for path,ident in m.get('large_inputs',{}).items():
        st=Path(path).stat();assert (st.st_size,st.st_mtime_ns)==(ident['size'],ident['mtime_ns']),path
    return sha(ROOT/'manifest.json')


def ready():
    digest=verify();r=json.loads((ROOT/'prepared.json').read_text())
    assert r['complete'] and r['manifest_sha256']==digest
    assert sha(ROOT/'cases.npz')==r['cases_sha256']
    assert sha(ROOT/'sample.h5')==r['sample_sha256']
    return digest,r


def old_labels(cohort):
    return parent.combine(cohort)


def combine(cohort):
    """Use original masks for fixed tests; augment only qualified hard-failure recovery."""
    values,q,times=old_labels(cohort)
    if os.environ.get('LABEL_MODE','augmented')=='fixed':return values,q,times
    info=json.loads((ROOT/'recovery_review.json').read_text())
    assert info['controls_passed'] and info['complete'] and info['manifest_sha256']==verify()
    assert sha(ROOT/'hard_failure_overlay.npz')==info['overlay_sha256']
    with np.load(ROOT/'hard_failure_overlay.npz') as f:
        assert str(f['manifest_sha256'])==verify()
        use=f['cohort']==(0 if cohort=='calibration' else 1)
        ids=f['state_id'][use];v=f['values'][use];elapsed=f['seconds'][use]
    flat=values.reshape(-1,27);good=q.ravel();clock=times.ravel()
    assert not good[ids].any()
    flat[ids]=v;good[ids]=True;clock[ids]=elapsed
    return values,q,times
