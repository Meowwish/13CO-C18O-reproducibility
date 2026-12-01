"""Paired cached/current-derived coupled solves; no labels promoted."""
import json
import signal
import time
import numpy as np
import common_diag as c
import worker_diag as w
import current_state
import cache_hook
from qualification import classify

FULL_FINAL=False
NATIVE=None


def equilibrate(model,options,original,diagnostic=None,initialize=True):
    if initialize or not FULL_FINAL:
        return NATIVE(model,options,original,diagnostic=diagnostic,initialize=initialize)
    from balanced_chemistry import TIME_GRID,check_species,drift,flux_balance
    assert options['tEqGuess']is None and options['smallabd']==1e-15 and options['tol']==.001 and options['maxTime']==1e18
    fixed=(float(model.Tg),float(model.Td));previous=0.;checks=[]
    for end in TIME_GRID:
        before=model.chemnetwork.x.copy()
        model.chemEvol(tInit=float(previous),tFin=float(end),nOut=3,evolveTemp='fixed',addEmitters=options['addEmitters'])
        assert (float(model.Tg),float(model.Td))==fixed
        check_species(model);model.chemnetwork.applyAbundances(addEmitters=options['addEmitters'])
        abundance=np.asarray(model.chemnetwork.extendAbundances())
        if not np.isfinite(abundance).all()or abundance.min() < -1e-15:raise RuntimeError('Nonphysical continued reservoir')
        flux=(diagnostic or flux_balance)(model)
        checks.append(dict(time_s=float(end),species_residual=drift(before,model.chemnetwork.x),flux_residual=float(flux['flux_residual'])))
        previous=float(end)
    assert len(checks)==12 and checks[-1]['time_s']==1e18
    if any(max(r['species_residual'],r['flux_residual'])>=.001 for r in checks[-2:]):
        raise RuntimeError('Final-two-decade full-horizon stationarity failed')
    return dict(AUTO_initialization_used=False,temperature_K=float(model.Tg),integrated_to_s=1e18,
        species_residual=checks[-1]['species_residual'],flux_residual=checks[-1]['flux_residual'],
        worst_species=flux['worst_species'],checks=checks,full_time_horizon=True,
        reaction_flux_observer_RHS_unchanged=True,clumping_RHS_state='incoming')


def initialize():
    global NATIVE
    c.require_pbs()
    w.initialize();current_state.install();cache_hook.install()
    import balanced_chemistry
    NATIVE=balanced_chemistry.equilibrate;balanced_chemistry.equilibrate=equilibrate


def plain(value):
    if isinstance(value,dict):return {str(k):plain(v)for k,v in value.items()}
    if isinstance(value,(list,tuple,np.ndarray)):return [plain(v)for v in value]
    if isinstance(value,np.generic):return plain(value.item())
    if isinstance(value,float)and not np.isfinite(value):return None
    return value


def solve(task):
    global FULL_FINAL
    FULL_FINAL=task['role']=='candidate'
    current_state.reset(1 if FULL_FINAL else 0);cache_hook.reset(int(task['cache_mode']))
    start=time.monotonic();row=dict(**task,strict=False,source_labels_promoted=0)
    try:
        result,returns,record,abundance,rates,physical,extra=w.coupled((task['task_id'],task['backend'],task['branch'],task['clumping'],3,task['raw']))
        parsed=json.loads(record);details=json.loads(extra)
        details.update(RHS_unchanged=not FULL_FINAL,derived_cache_updated=bool(task['cache_mode']),
            incoming_state_clumping=FULL_FINAL,cache_refresh_calls=cache_hook.UPDATES)
        numeric,incomplete,ambiguity,strict=classify(result[1],result[7],returns,parsed,details)
        if strict and FULL_FINAL:
            last=parsed['chemical_checks'][-1]
            strict=bool(last.get('full_time_horizon')and last['integrated_to_s']==1e18)
        if strict and task['cache_mode']:assert cache_hook.UPDATES>0
        row.update(status=int(result[1]),strict=bool(strict),numeric=bool(numeric),incomplete=bool(incomplete),ambiguous=bool(ambiguity),
            values=result[7],chemistry=result[8],abundances=abundance,reaction_rates=rates,physical=physical,
            final_returns=returns,root_record=parsed,extra=details,error=result[9])
    except BaseException as exc:row.update(status=-9,error=type(exc).__name__+': '+str(exc))
    finally:signal.alarm(0)
    row.update(seconds=time.monotonic()-start,production_approved=False,
        scope='Selected finite-grid coupled equilibrium diagnostic; original AUTO retained. Candidate final check spans all1e7..1e18s decades without restart. Neither formal labels nor populations changed.')
    return plain(row)
