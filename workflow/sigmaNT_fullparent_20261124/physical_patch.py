"""Process-local diagnostic switches; never edits frozen DESPOTIC sources."""
from functools import wraps
import importlib
from types import MethodType
import numpy as np

MODE = 0
INSTALLED = False
COUNTS = dict(CO_equalisations=0,atomic_C_equalisations=0)


def reset(mode):
    global MODE,COUNTS
    assert mode in (0,1,2,3)
    MODE=int(mode)
    COUNTS=dict(CO_equalisations=0,atomic_C_equalisations=0)


def install():
    global INSTALLED
    assert not INSTALLED
    from despotic.chemistry.visser_shielding import VisserCOShielding
    from despotic.chemistry.shielding import fShield_C_TH
    gow=importlib.import_module('despotic.chemistry.GOW')
    assert gow._ph_react[6]['spec']==['13C','13C+','e-']
    assert 'shield_fac' not in gow._ph_react[6]
    base_factor=VisserCOShielding.factor
    @wraps(base_factor)
    def factor(self,species,*args,**kwargs):
        if MODE in (1,2) and species in ('13C16O','12C18O'):
            species='12C16O';COUNTS['CO_equalisations']+=1
        return base_factor(self,species,*args,**kwargs)
    VisserCOShielding.factor=factor
    original=gow._ph.dxdt
    @wraps(original)
    def photo(self,x,n,chi,AV,shield_args=None,shield_kw_args=None):
        if MODE not in (2,3):
            return original(x,n,chi,AV,shield_args,shield_kw_args)
        assert shield_args is not None and len(shield_args)==5
        # Use the SAME total-major-carbon/H2 shielding approximation as the
        # existing12C channel, without inserting a sixth positional function
        # that would shift GOW's hard-coded shielding-argument ordering.
        sf=float(fShield_C_TH(*shield_args[0]))
        assert np.isfinite(sf) and 0<=sf<=1
        old=float(self.rate_fac[6]);self.rate_fac[6]=old*sf
        COUNTS['atomic_C_equalisations']+=1
        try:return original(x,n,chi,AV,shield_args,shield_kw_args)
        finally:self.rate_fac[6]=old
    gow._ph.dxdt=MethodType(photo,gow._ph)
    INSTALLED=True


class RateObserver:
    def __init__(self,matrix):
        self.original=matrix
        self.rates=np.zeros(matrix.shape[1])
    def dot(self,rates):
        self.rates+=np.asarray(rates).ravel()
        return self.original.dot(rates)


def reaction_rates(model):
    gow=importlib.import_module('despotic.chemistry.GOW')
    reactions=(gow._cr,gow._ph,gow._twobody)
    matrices=[r.mat for r in reactions]
    observers=[RateObserver(m) for m in matrices]
    before=np.asarray(model.chemnetwork.dxdt(model.chemnetwork.x,0.)).ravel()
    try:
        for r,o in zip(reactions,observers):r.mat=o
        after=np.asarray(model.chemnetwork.dxdt(model.chemnetwork.x,0.)).ravel()
    finally:
        for r,m in zip(reactions,matrices):r.mat=m
    np.testing.assert_array_equal(after,before)
    assert all(r.mat is m for r,m in zip(reactions,matrices))
    result=np.concatenate([o.rates for o in observers])
    assert len(result)==88 and np.isfinite(result).all() and np.all(result>=0)
    return result
