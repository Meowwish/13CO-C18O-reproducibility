"""Read-only reaction-flux diagnostics and stronger numerical stationarity."""
import importlib
import numpy as np

MINIMUM_TIME = 1e12
TIME_GRID = 10. ** np.arange(7, 19)


class MatrixObserver:
    """Return unchanged matrix products while counting absolute fluxes."""
    def __init__(self, matrix, accumulator):
        self.original = matrix
        self.absolute = abs(matrix)
        self.accumulator = accumulator

    def dot(self, rates):
        value = self.original.dot(rates)
        self.accumulator[:] += np.asarray(self.absolute.dot(np.abs(rates))).ravel()
        return value


def flux_balance(model, gow=None):
    network = model.chemnetwork
    x = np.asarray(network.x)
    if gow is None:
        gow = importlib.import_module('despotic.chemistry.GOW')
    reactions = (gow._cr, gow._ph, gow._twobody)
    matrices = [reaction.mat for reaction in reactions]
    gross = np.zeros(matrices[0].shape[0])
    reference = np.asarray(network.dxdt(x, 0.)).ravel()
    try:
        for reaction, matrix in zip(reactions, matrices):
            reaction.mat = MatrixObserver(matrix, gross)
        net = np.asarray(network.dxdt(x, 0.)).ravel()
    finally:
        for reaction, matrix in zip(reactions, matrices):
            reaction.mat = matrix
    # The diagnostic must return exactly the same RHS as the normal matrices.
    np.testing.assert_array_equal(net, reference)
    assert all(reaction.mat is matrix for reaction, matrix in zip(reactions, matrices))
    # GOW adds these three H/H2 cosmic-ray terms outside its reaction matrices.
    abundance = network.extendAbundances(x, outdict=True)
    gamma = (2.3 * abundance['H2'] + 1.5 * abundance['H']) * network.ionRate
    gross[0] += abs(2 * gamma * abundance['H2'])
    gross[1] += abs(gamma * abundance['H'])
    gross[2] += abs(2 * gamma * abundance['H2'])
    gross = gross[:len(x)]
    if not np.all(np.isfinite(net)) or not np.all(np.isfinite(gross)):
        raise RuntimeError('Nonfinite reaction-flux diagnostic')
    fraction = np.abs(net) / np.maximum(gross, 1e-100)
    if np.any(fraction > 1 + 1e-10):
        raise RuntimeError('Net/gross reaction-flux accounting failed')
    use = x >= 1e-15
    residual = float(np.max(fraction[use])) if use.any() else 0.
    return dict(flux_residual=residual,
                worst_species=int(np.argmax(np.where(use, fraction, -1))),
                net=net.tolist(), gross=gross.tolist())


def drift(before, after):
    use = np.maximum(np.abs(before), np.abs(after)) >= 1e-15
    return float(np.max(np.abs(before[use] / (after[use] + 1e-100) - 1))) if use.any() else 0.


def check_species(model):
    x = np.asarray(model.chemnetwork.x)
    if not np.all(np.isfinite(x)) or np.any(x < -1e-15):
        raise RuntimeError('Nonphysical tracked chemical species')


def equilibrate(model, options, original, diagnostic=None, initialize=True):
    """Retain AUTO initialization, then demand drift and flux self-consistency."""
    if diagnostic is None:
        diagnostic = flux_balance
    assert options['tEqGuess'] is None and options['smallabd'] == 1e-15
    assert options['tol'] == .001 and options['maxTime'] == 1e18
    local = dict(options)
    local.update(evolveTemp='fixed', tempEqParam=None)
    if initialize:
        if original(model, **local) is not True:
            raise RuntimeError('Initial AUTO chemical solve failed')
    check_species(model)
    fixed_temperature = (float(model.Tg), float(model.Td))
    previous_time, consecutive = 0., 0
    checks = []
    for end in TIME_GRID:
        before = model.chemnetwork.x.copy()
        model.chemEvol(tInit=float(previous_time), tFin=float(end), nOut=3,
                      evolveTemp='fixed', addEmitters=options['addEmitters'])
        assert (float(model.Tg), float(model.Td)) == fixed_temperature
        check_species(model)
        model.chemnetwork.applyAbundances(addEmitters=options['addEmitters'])
        residual = drift(before, model.chemnetwork.x)
        flux = diagnostic(model)
        checks.append(dict(time_s=float(end), species_residual=residual,
                           flux_residual=flux['flux_residual']))
        if end >= MINIMUM_TIME and residual < options['tol'] and flux['flux_residual'] < options['tol']:
            consecutive += 1
        else:
            consecutive = 0
        if consecutive >= 2:
            return dict(AUTO_initialization_used=bool(initialize), temperature_K=float(model.Tg), integrated_to_s=float(end),
                species_residual=residual, flux_residual=flux['flux_residual'],
                worst_species=flux['worst_species'], checks=checks,
                diagnostic_RHS_unchanged=True)
        previous_time = float(end)
    raise RuntimeError('Chemical drift/flux balance failed by maximum numerical time')
