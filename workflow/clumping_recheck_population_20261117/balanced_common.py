"""Isolated probability-sample continued-recheck trial; frozen physics."""
import json
from pathlib import Path
import sys

ROOT=Path(__file__).resolve().parent
ISO=ROOT.parent
SOURCE=ISO/'clumping_ode_tolerance_20261116'
POPULATION=ISO/'clumping_population_audit_20261116'
CLOSURE=ISO/'clumping_population_closure_20261117'
ASSESSMENT=ISO/'clumping_population_assessment_20261117'
PILOT=ISO/'clumping_recheck_pilot_20261117'
sys.path.insert(0,str(SOURCE))
import tolerance_common as ancestry
core,BRANCHES=ancestry.core,ancestry.BRANCHES
sha,save,atomic_npz=ancestry.sha,ancestry.save,ancestry.atomic_npz
PARTITIONS=36
WALL_SECONDS=1200
SEED=2026111702
PROFILES=(('initial_atol15','initial',1e-15),)
TEMPERATURE_GRID=(2.73,10.,30.,100.,300.,1000.,3000.,10000.,30000.)
sys.path.append(str(ISO/'physical_state_audit_20261110'))
import shield_common as survey
REGIONS=survey.REGIONS
MODES=('no_clumping','clumping')
SCIENCE_SOURCE=POPULATION
sys.path.insert(0,str(ROOT))


def verify():
    manifest=json.loads((ROOT/'manifest.json').read_text())
    for name,digest in manifest['hashes'].items():assert sha(name)==digest,name
    for name,entry in manifest.get('large_inputs',{}).items():
        stat=Path(name).stat()
        assert (stat.st_size,stat.st_mtime_ns)==(entry['size'],entry['mtime_ns']),name
    return sha(ROOT/'manifest.json')


def ready():
    digest=verify();prepared=json.loads((ROOT/'prepared.json').read_text())
    assert prepared['complete'] and prepared['manifest_sha256']==digest
    assert sha(ROOT/'cases.npz')==prepared['cases_sha256']
    return digest,prepared
