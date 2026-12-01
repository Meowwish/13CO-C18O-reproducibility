"""Optional process-local incoming-state binding; original rate formula retained."""
from functools import wraps
import importlib

MODE=0
INSTALLED=False


def reset(mode):
    global MODE
    assert mode in(0,1)
    MODE=int(mode)


def bind_incoming(function):
    @wraps(function)
    def evaluate(self,xin,*args,**kwargs):
        if MODE==0:return function(self,xin,*args,**kwargs)
        stored=self.x
        existed=hasattr(self,'_abundances')
        cached=getattr(self,'_abundances',None)
        self.x=xin
        try:return function(self,xin,*args,**kwargs)
        finally:
            self.x=stored
            if existed:self._abundances=cached
            elif hasattr(self,'_abundances'):del self._abundances
    return evaluate


def install():
    global INSTALLED
    assert not INSTALLED
    gow=importlib.import_module('despotic.chemistry.GOW')
    gow.GOW.dxdt=bind_incoming(gow.GOW.dxdt)
    gow.GOW.dxdt_type=bind_incoming(gow.GOW.dxdt_type)
    INSTALLED=True
