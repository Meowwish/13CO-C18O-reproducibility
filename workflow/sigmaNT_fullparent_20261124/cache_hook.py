"""Process-local current-composition derived fields, with exact legacy off mode."""
from functools import wraps
import importlib

MODE=0
UPDATES=0


def reset(mode):
    global MODE,UPDATES
    assert mode in(0,1)
    MODE=int(mode);UPDATES=0


def refresh(cloud):
    global UPDATES
    if MODE and cloud is not None:
        cloud.comp.computeDerived(cloud.nH);UPDATES+=1


def install():
    from despotic import cloud
    gow=importlib.import_module('despotic.chemistry.GOW')
    original=gow.GOW.applyAbundances
    @wraps(original)
    def apply(self,*args,**kwargs):
        result=original(self,*args,**kwargs);refresh(self.cloud);return result
    gow.GOW.applyAbundances=apply
    def wrap(function):
        @wraps(function)
        def call(self,*args,**kwargs):
            refresh(self);return function(self,*args,**kwargs)
        return call
    cloud.dEdt=wrap(cloud.dEdt);cloud.lineLum=wrap(cloud.lineLum)
