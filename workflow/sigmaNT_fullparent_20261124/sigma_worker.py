"""One process-local parameter intervention on an unchanged qualified solver."""
import copy
from functools import wraps
import numpy as np
import cache_worker as base

SIGMA=2e5
COUNTS={}


def reset(sigma_km_s):
    global SIGMA,COUNTS
    assert sigma_km_s in (1.,2.,4.)
    SIGMA=float(sigma_km_s)*1e5
    COUNTS=dict(constructed=0,chemEvol=0,dEdt=0,lineLum=0)


def check(model):
    assert float(model.sigmaNT)==SIGMA,'Requested velocity dispersion changed/misrouted'
    if model.chemnetwork is not None:
        assert float(model.chemnetwork.sigmaNT)==SIGMA


def initialize():
    base.initialize();reset(2.)
    direct=base.w.SOLVER.runtime.phase.worker.DIRECT
    original=direct.make_cloud
    @wraps(original)
    def make(*args,**kwargs):
        model=original(*args,**kwargs)
        # Source constructor only seeds thin,noClump=True level populations;
        # no chemical/thermal integration precedes this assignment.
        model.sigmaNT=SIGMA
        check(model);COUNTS['constructed']+=1
        return model
    direct.make_cloud=make
    from despotic import cloud
    def guarded(function,name):
        @wraps(function)
        def call(model,*args,**kwargs):
            check(model);COUNTS[name]+=1
            return function(model,*args,**kwargs)
        return call
    for name in ('chemEvol','dEdt','lineLum'):
        setattr(cloud,name,guarded(getattr(cloud,name),name))


def solve(task):
    reset(float(task['sigma_km_s']))
    row=base.solve(task)
    if row['strict']:
        assert COUNTS['constructed']>0 and COUNTS['chemEvol']>0 and COUNTS['dEdt']>0
        assert row['physical'][3]==SIGMA
    row.update(sigma_route_counts=COUNTS.copy(),
        parameter_scope='Global sigmaNT input affects chemistry/H2 shielding,thermal rates and excitation. CO Visser b=.3km/s,dVdr,NH,dust,UV/CR and isotope budgets retained. Not a pure clumping-factor change or a measured turbulence prior.')
    return row


def interface_check(raw):
    reset(2.);base.current_state.reset(1);base.cache_hook.reset(1)
    contract=base.w.interface_check(raw)
    direct=base.w.SOLVER.runtime.phase.worker.DIRECT
    raw=np.array(raw,copy=True);raw[0]=100.;raw[1]=2e15
    records=[]
    for clump in (False,True):
        photos=[];taus=[]
        for sigma in (1.,2.,4.):
            reset(sigma)
            direct.CLOUD=copy.deepcopy(base.w.SOLVER.BASE_CLOUD)
            direct.CLOUD['no_clumping']=not clump
            direct.CHEMISTRY['include_13C_fractionation']=False
            base.w.patch.reset(3)
            model=direct.make_cloud(tuple(raw),.25)
            from despotic.emitter import kB,mH
            cs2=kB*model.Tg/(model.chemnetwork.mu()*mH)
            expected=np.sqrt(1+.75*SIGMA**2/cs2)if clump else 1.
            np.testing.assert_allclose(model.chemnetwork.cfac,expected,rtol=1e-13,atol=0)
            rates=base.w.patch.reaction_rates(model);photos.append(rates[12:23])
            assert model.chemnetwork.visserBCO==.3
            em=model.emitters['13co'];em.setLevPopLTE(model.Tg)
            em.setEscapeProb(model,escapeProbGeom='LVG')
            taus.append(em.opticalDepth(transition=[np.array([1]),np.array([0])],escapeProbGeom='LVG')[0])
            records.append(dict(clumping=clump,sigma_km_s=sigma,cfac=float(expected),
                H2_photo_destruction_rate=float(rates[17]),frozen_LTE_LVG_tau=float(taus[-1])))
        changed=np.flatnonzero(photos[0]!=photos[2])
        assert set(changed)=={5},('Unexpected fixed-state photochemical routing',changed)
        np.testing.assert_allclose(taus,taus[0],rtol=0,atol=0)
    reset(2.)
    return dict(**contract,sigma_native_cloud_GOW_getter_agree=True,clumping_formula_verified=True,
        only_H2_photo_channel_directly_changes_at_fixed_abundance=True,
        fixed_population_LVG_opacity_has_no_explicit_sigma_dependence=True,
        CO_Visser_b_unchanged=True,real_clouds_no_integrations=True,records=records)
