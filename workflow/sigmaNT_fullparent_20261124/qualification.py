"""Explicit acceptance gate shared by review and meaningful failure tests."""
import numpy as np


def classify(status,values,returns,record,extra):
    ambiguity=any(len(a.get('roots',[]))>1 for a in record['attempts'])
    numeric=bool(status==1 and np.all(np.asarray(returns)==1) and np.isfinite(values).all())
    incomplete=True
    if numeric:
        last=record['attempts'][-1]
        assert last['validated'] and len(last['roots'])==1
        residual=[last['reequilibration_species_residual'],abs(last['final_energy_residual']),last['final_flux_residual']]
        assert np.all(np.isfinite(residual)) and max(residual)<.001
        assert last['final_recheck_initialization']=='continued_fixed_temperature_without_AUTO_restart'
        assert record['chemical_checks'][-1]['AUTO_initialization_used'] is False
        incomplete=bool(last['unresolved_grid_points'] or last['failures'])
    canonical=all(a.get('root_counting_method') == 'sign_brackets_exact_zeros_near_zero_guards_v1' for a in record['attempts'] if a.get('validated'))
    strict=bool(canonical and numeric and not incomplete and not ambiguity and extra.get('complete',False))
    return numeric,incomplete,ambiguity,strict
