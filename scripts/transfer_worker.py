"""Actual thin level-population solution, not a saved-L/beta approximation."""
import copy
import importlib
import os
from pathlib import Path
import signal
import time
import numpy as np

DIRECT = None
FORBIDDEN = 0
COLLIDERS = ('xHI', 'xHplus', 'xe', 'xpH2', 'xoH2', 'xHe')
SPECIES = ('co', '13co', 'c18o')


def forbidden(*args, **kwargs):
    global FORBIDDEN
    FORBIDDEN += 1
    raise RuntimeError('Chemical/thermal evolution forbidden in fixed-state transfer test')


def initialize():
    global DIRECT
    import solve_direct_chunk
    DIRECT = solve_direct_chunk
    stage = os.environ.get('FULL575_STAGE')
    if stage:
        DIRECT.CLOUD_FILE = Path(stage)/'MilkyWayGMC.desp'
        os.environ['VISSER_CO_SHIELDING_DIR'] = str(Path(stage)/'visser')
    from despotic import cloud
    for name in ('setChemEq', 'setGasTempEq', 'setTempEq', 'setDustTempEq',
                 'chemEvol', 'tempEvol', 'dEdt'):
        setattr(cloud, name, forbidden)
    # Ban both exported scipy integrators and existing module-local aliases.
    import scipy.integrate
    scipy.integrate.odeint = forbidden
    scipy.integrate.solve_ivp = forbidden
    for name in ('despotic.cloud', 'despotic.chemistry.chemEvol', 'despotic.chemistry.setChemEq'):
        module = importlib.import_module(name)
        for attr in ('odeint', 'solve_ivp'):
            if hasattr(module, attr):
                setattr(module, attr, forbidden)


def timeout(*args):
    raise TimeoutError('Fixed-state transfer pair exceeded 120 seconds')


def level_residual(rate, pop):
    incoming = rate@pop
    outgoing = rate.sum(axis=0)*pop
    scale = max(np.max(np.abs(incoming)), np.max(np.abs(outgoing)), 1e-300)
    return float(np.max(np.abs(incoming-outgoing))/scale)


def fields(model):
    return np.array([model.Tg, model.Td, model.nH, model.colDen, model.dVdr,
                     model.sigmaNT, *[getattr(model.comp, k) for k in COLLIDERS],
                     *model.chemnetwork.x])


def solve(task):
    ident, raw, source, chemistry, physical, control = task
    started = time.monotonic()
    before_forbidden = FORBIDDEN
    case = ident % 40960
    clump = bool(case//5 % 2)
    lines = np.full((2, 3, 5), np.nan)
    ok = np.zeros(2, bool)
    residual = np.full(3, np.nan)
    pop_change = np.full(3, np.nan)
    shortcut = np.full(3, np.nan)
    replay = np.nan
    poison = np.full((3, 2), np.nan)
    error = ''
    signal.signal(signal.SIGALRM, timeout)
    signal.alarm(120)
    try:
        direct = DIRECT
        direct.CLOUD = copy.deepcopy(direct.CONFIG['cloud'])
        direct.CLOUD['no_clumping'] = not clump
        direct.CHEMISTRY['include_13C_fractionation'] = case % 5 in (0, 1, 3)
        model = direct.make_cloud(tuple(raw), .25)
        model.Tg, model.Td = source[:2]
        model.chemnetwork.x = np.array(chemistry, copy=True)
        model.chemnetwork.applyAbundances(addEmitters=False)
        for key, value in zip(COLLIDERS, source[21:27]):
            setattr(model.comp, key, float(value))
        model.sigmaNT = float(physical[3])
        model.comp.computeDerived(model.nH)
        np.testing.assert_allclose(model.comp.mu, physical[4], rtol=1e-8, atol=0)
        fixed = fields(model)
        molecular = [model.chemnetwork.abundances[k] for k in ('H2', 'CO', '13CO', 'C18O')]
        np.testing.assert_allclose(molecular, source[2:6], rtol=1e-13, atol=1e-30)
        transition = [np.array([1]), np.array([0])]
        for j, species in enumerate(SPECIES):
            em = model.emitters[species]
            result = em.setLevPopEscapeProb(model, noClump=not clump, escapeProbGeom='LVG')
            assert result is True, 'LVG level-population solver failed: '+species
            native_pop = em.levPop.copy()
            row = model.lineLum(species, transition=transition, noRecompute=True,
                                noClump=not clump, escapeProbGeom='LVG')[0]
            lines[0, j, :4] = [row[k] for k in ('lumPerH', 'tau', 'Tex', 'intTB')]
            lines[0, j, 4] = em.escapeProb[1, 0]
            info = em.setLevPop(model, thin=True, noClump=not clump)
            pop = em.levPop.copy()
            assert np.isfinite(pop).all() and (pop >= 0).all()
            np.testing.assert_allclose(pop.sum(), 1., rtol=0, atol=1e-12)
            residual[j] = level_residual(info['inRateCoef'], pop)
            assert residual[j] <= 1e-6, 'Thin stationary rate-balance residual too large'
            pop_change[j] = np.max(np.abs(pop-native_pop))
            row = model.lineLum(species, transition=transition, thin=True, noRecompute=True,
                                noClump=not clump, escapeProbGeom='LVG')[0]
            lines[1, j, :4] = [row[k] for k in ('lumPerH', 'tau', 'Tex', 'intTB')]
            lines[1, j, 4] = 1.  # assumed effective beta, not measured physical opacity
            assert row['tau'] == 0., 'Thin output must be labelled as assumed zero opacity'
            if lines[0, j, 0] > 0 and row['lumPerH'] > 0 and lines[0, j, 4] > 0:
                shortcut[j] = np.log10(row['lumPerH']/(lines[0, j, 0]/lines[0, j, 4]))
            if control:
                saved_beta = em.escapeProb.copy()
                em.escapeProb[:] = .314159
                again = em.setLevPop(model, thin=True, noClump=not clump)
                check = model.lineLum(species, transition=transition, thin=True,
                                      noRecompute=True, noClump=not clump)[0]
                poison[j, 0] = np.max(np.abs(em.levPop-pop))
                poison[j, 1] = abs(check['lumPerH']/row['lumPerH']-1)
                assert level_residual(again['inRateCoef'], em.levPop) <= 1e-6
                assert np.max(poison[j]) <= 1e-10, 'Thin result depends on saved beta'
                em.escapeProb[:] = saved_beta
        np.testing.assert_array_equal(fields(model), fixed)
        assert np.isfinite(lines).all() and (lines[:, :, 0] > 0).all()
        replay = float(np.max(np.abs(np.log10(lines[0, :, 0]/source[6:9]))))
        assert replay <= .001, 'Native replay exceeds .001 dex'
        assert FORBIDDEN == before_forbidden, 'Forbidden evolution was attempted'
        ok[:] = True
    except Exception as exc:
        error = type(exc).__name__+': '+str(exc)
    finally:
        signal.alarm(0)
    return (ident, lines, ok, replay, residual, pop_change, shortcut, poison,
            FORBIDDEN-before_forbidden, time.monotonic()-started, error[:4096])
