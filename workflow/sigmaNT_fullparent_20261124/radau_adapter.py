"""Explicit native-Radau success adapter for the existing checked ODE interface."""
import copy
from types import SimpleNamespace
import numpy as np
from scipy.integrate import solve_ivp

COUNTERS = None


def reset_counters():
    global COUNTERS
    COUNTERS = dict(calls=0, native_successes=0, native_failures=0, rhs_calls=0,
                    nfev=0, njev=0, nlu=0, exceptions=0)


def counters():
    return copy.deepcopy(COUNTERS)


def odeint_compatible(function, initial, times, *, rtol=1e-8, atol=1e-15,
                      full_output=True, mxstep=50000, max_rhs_calls=2000000):
    """Use solve_ivp:Radau; mxstep belongs to LSODA and is not a Radau setting."""
    if COUNTERS is None:
        reset_counters()
    assert full_output is True and mxstep == 50000
    t = np.asarray(times, float)
    y0 = np.asarray(initial, float)
    if t.ndim != 1 or len(t) < 2 or not np.all(np.diff(t) > 0):
        raise ValueError('Radau adapter needs a strictly increasing output grid')
    assert y0.ndim == 1 and np.all(np.isfinite(y0)) and np.all(np.isfinite(t))
    COUNTERS['calls'] += 1
    used = 0

    def rhs(time, state):
        nonlocal used
        used += 1
        COUNTERS['rhs_calls'] += 1
        if used > max_rhs_calls:
            raise RuntimeError('Radau RHS evaluation budget exceeded')
        return np.asarray(function(state, time), float)

    try:
        result = solve_ivp(rhs, (float(t[0]), float(t[-1])), y0, method='Radau',
            t_eval=t, rtol=rtol, atol=atol, vectorized=False)
    except BaseException:
        COUNTERS['exceptions'] += 1
        raise
    for key in ('nfev', 'njev', 'nlu'):
        COUNTERS[key] += int(getattr(result, key))
    success = (bool(result.success) and int(result.status) == 0 and
               result.y.shape == (len(y0), len(t)) and np.array_equal(result.t, t)
               and np.all(np.isfinite(result.y)))
    COUNTERS['native_successes' if success else 'native_failures'] += 1
    # This message is an explicitly normalized interface status, not an LSODA
    # result. Native Radau status/message are retained and checked separately.
    info = dict(message='Integration successful.' if success else 'Radau failed: ' + str(result.message),
        integrator='scipy.solve_ivp:Radau', native_success=bool(result.success), native_status=int(result.status),
        native_message=str(result.message), nfe=np.array([result.nfev]), nje=np.array([result.njev]),
        Radau_nlu=int(result.nlu), rhs_calls=used, LSODA_mxstep_not_applicable=int(mxstep))
    values = result.y.T.copy() if success else np.full((len(t), len(y0)), np.nan)
    return values, info


def analytical_checks():
    # A small analytical stiff system, not a DESPOTIC cloud solve.
    times = np.linspace(0, 1, 4)
    lam = 1e6
    def stiff(state, time):
        return np.array([-lam * (state[0] - state[1]), -state[1]])
    reset_counters()
    value, info = odeint_compatible(stiff, np.ones(2), times)
    expected = np.column_stack((lam / (lam - 1) * np.exp(-times) - np.exp(-lam * times) / (lam - 1), np.exp(-times)))
    np.testing.assert_allclose(value, expected, rtol=2e-6, atol=1e-9)
    assert info['native_success'] and info['message'] == 'Integration successful.'
    try:
        odeint_compatible(stiff, np.ones(2), times, max_rhs_calls=2)
    except RuntimeError as exc:
        assert 'budget exceeded' in str(exc)
    else:
        raise AssertionError('RHS budget was ignored')
    original = globals()['solve_ivp']
    globals()['solve_ivp'] = lambda *args, **kwargs: SimpleNamespace(success=False, status=-1,
        message='injected native failure', t=times[:2], y=np.ones((2, 2)), nfev=5, njev=1, nlu=2)
    try:
        value, info = odeint_compatible(stiff, np.ones(2), times)
        assert not info['native_success'] and info['message'].startswith('Radau failed:') and np.all(np.isnan(value))
    finally:
        globals()['solve_ivp'] = original
