"""Radiation/dust factors applied to the unchanged qualified solver (process-local)."""
from functools import wraps
import sigma_worker
import cache_worker as base

FACTORS = dict(rad=1., dust=1.)
APPLIED = 0


def initialize():
    sigma_worker.initialize()
    direct = base.w.SOLVER.runtime.phase.worker.DIRECT
    original = direct.make_cloud

    @wraps(original)
    def make(*args, **kwargs):
        global APPLIED
        model = original(*args, **kwargs)          # fresh cloud from the template each call
        model.rad.chi *= FACTORS['rad']
        model.rad.ionRate *= FACTORS['rad']
        for name in ('Zd', 'sigmaPE', 'sigma10', 'sigmaISRF', 'alphaGD'):
            setattr(model.dust, name, getattr(model.dust, name) * FACTORS['dust'])
        assert model.chemnetwork.chi == model.rad.chi and model.chemnetwork.ionRate == model.rad.ionRate
        assert model.chemnetwork.Zd == model.dust.Zd
        APPLIED += 1
        return model
    direct.make_cloud = make


def solve(task):
    global APPLIED
    FACTORS.update(rad=float(task['rad_factor']), dust=float(task['dust_factor']))
    APPLIED = 0
    row = sigma_worker.solve(task)
    if row['strict']:
        assert APPLIED > 0
    row.update(variant=task['variant'], rad_factor=FACTORS['rad'], dust_factor=FACTORS['dust'], clouds_modified=APPLIED)
    return row
