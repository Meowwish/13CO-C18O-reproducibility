"""Fixed-temperature diagnostics and unchanged frozen thermal controls."""
import copy
import importlib
import json
import time
import numpy as np
import common_diag as c
import physical_patch as patch

SOLVER=None
LAST_MODEL=None


def initialize():
    global SOLVER
    SOLVER=c.load_parent_solver()
    from canonical_search import find_roots
    SOLVER.find_roots=find_roots
    SOLVER.c.WALL_SECONDS=c.WALL_SECONDS
    SOLVER.initialize()
    patch.install()
    worker=SOLVER.runtime.phase.worker
    original=worker.capture
    def capture(model):
        global LAST_MODEL
        result=original(model)
        LAST_MODEL=model
        return result
    worker.capture=capture


def control(task):
    index,backend,branch,clumping,raw=task
    patch.reset(0)
    return SOLVER.solve((index,backend,c.BRANCHES[branch],clumping,tuple(raw)))


def interface_check(raw):
    """Exercise real matrices and patches without integrating or changing data."""
    direct=SOLVER.runtime.phase.worker.DIRECT
    direct.CLOUD=copy.deepcopy(SOLVER.BASE_CLOUD);direct.CLOUD['no_clumping']=True
    direct.CHEMISTRY['include_13C_fractionation']=False
    patch.reset(0)
    model=direct.make_cloud(tuple(raw),.25)
    original=patch.reaction_rates(model)
    gow=importlib.import_module('despotic.chemistry.GOW')
    factors=gow._ph.rate_fac.copy()
    patch.reset(1);equal=patch.reaction_rates(model)
    assert patch.COUNTS['CO_equalisations']>0
    abundance=model.chemnetwork.abundances
    kco=equal[12+2]/float(abundance['CO'])
    np.testing.assert_allclose(equal[12+8]/float(abundance['13CO']),kco,rtol=1e-12,atol=0)
    np.testing.assert_allclose(equal[12+10]/float(abundance['C18O']),kco,rtol=1e-12,atol=0)
    patch.reset(2);atomic=patch.reaction_rates(model)
    # Only13C photoionization can change between mode1 and2 at fixed chemistry.
    changed=np.flatnonzero(equal!=atomic)
    assert set(changed).issubset({12+6})
    patch.reset(3);atomic_only=patch.reaction_rates(model)
    assert patch.COUNTS['CO_equalisations']==0 and patch.COUNTS['atomic_C_equalisations']>0
    assert set(np.flatnonzero(original!=atomic_only)).issubset({12+6})
    np.testing.assert_array_equal(gow._ph.rate_fac,factors)
    patch.reset(0);restored=patch.reaction_rates(model)
    np.testing.assert_array_equal(original,restored)
    assert patch.COUNTS['CO_equalisations']==0 and patch.COUNTS['atomic_C_equalisations']==0
    return dict(real_network_RHS_preserved=True,atomic_patch_changes_only_13C_photo_rate=True,
        original_rate_coefficients_restored=True,baseline_reproduced_after_reset=True,
        equal_CO_destruction_coefficients_verified=True,
        atomic_only_preserves_original_CO_shielding=True,
        changed_reaction_indices_zero_based=changed.tolist())


def coupled(task):
    global LAST_MODEL
    index,backend,branch,clumping,shield,raw=task
    LAST_MODEL=None
    patch.reset(int(shield))
    result,final,trace,root_record=SOLVER.solve((index,backend,c.BRANCHES[branch],clumping,tuple(raw)))
    abundance=np.full(28,np.nan);rates=np.full(88,np.nan);physical=np.full(5,np.nan)
    extra=dict(complete=False,patch_counts=patch.COUNTS.copy())
    if result[1]==1:
        try:
            assert LAST_MODEL is not None
            model=LAST_MODEL
            np.testing.assert_array_equal(model.chemnetwork.x,result[8])
            abundance=np.asarray(model.chemnetwork.extendAbundances(),float)
            if not np.isfinite(abundance).all() or abundance.min() < -1e-15:
                raise RuntimeError('Nonphysical tracked or derived atomic reservoir')
            rates=patch.reaction_rates(model)
            physical=np.array([model.chemnetwork.AV,model.chemnetwork.cfac,
                model.nH*model.chemnetwork.cfac,model.sigmaNT,model.comp.mu])
            assert (patch.COUNTS['CO_equalisations']>0)==(shield in (1,2))
            assert (patch.COUNTS['atomic_C_equalisations']>0)==(shield in (2,3))
            extra.update(complete=True,patch_counts=patch.COUNTS.copy(),RHS_unchanged=True,
                physical_names=['AV_mag','chemistry_cfac','effective_nH_cm3','sigmaNT_cm_s','emitter_mu'])
        except Exception as exc:
            extra['error']=type(exc).__name__+': '+str(exc)
            abundance[:]=np.nan;rates[:]=np.nan;physical[:]=np.nan
    return result,final,root_record,abundance,rates,physical,json.dumps(extra,sort_keys=True,allow_nan=False)
