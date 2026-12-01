"""Bounded numerical study; no chemical or statistical model change on import."""
import json
from pathlib import Path
import sys
import numpy as np

ROOT=Path(__file__).resolve().parent
ISO=ROOT.parent
SOURCE=ISO/'clumping_recovery_refinement_20261116'
sys.path.insert(0,str(SOURCE))
import campaign as ancestry
parent=ancestry.parent
core=ancestry.core
sha=ancestry.sha
save=ancestry.save
atomic_npz=ancestry.atomic_npz
BRANCHES=ancestry.BRANCHES
PARTITIONS=8
PROFILES=(('legacy_default',None,None),('atol12',1e-8,1e-12),
          ('atol15',1e-8,1e-15),('atol17',1e-8,1e-17))
SEED=2026111602


def options(profile,kwargs):
    result=dict(kwargs)
    if profile:
        assert 'rtol' not in result and 'atol' not in result
        result.update(rtol=PROFILES[profile][1],atol=PROFILES[profile][2])
    return result


def verify():
    m=json.loads((ROOT/'manifest.json').read_text())
    for path,digest in m['hashes'].items():assert sha(path)==digest,path
    for path,ident in m.get('large_inputs',{}).items():
        s=Path(path).stat();assert (s.st_size,s.st_mtime_ns)==(ident['size'],ident['mtime_ns']),path
    return sha(ROOT/'manifest.json')


def ready():
    digest=verify();r=json.loads((ROOT/'prepared.json').read_text())
    assert r['complete'] and r['manifest_sha256']==digest
    assert sha(ROOT/'cases.npz')==r['cases_sha256']
    return digest,r
