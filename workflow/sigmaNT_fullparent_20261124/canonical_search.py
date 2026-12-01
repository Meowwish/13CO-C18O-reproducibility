"""Count refined sign-changing roots, not near-zero tolerance-band samples.

Uniqueness remains conditional on a finite grid. Near-zero samples trigger
additional local grid checks; neither a small residual nor proximity alone
merges roots or proves a separate equilibrium.
"""
import math
from scipy.optimize import brentq


METHOD = 'sign_brackets_exact_zeros_near_zero_guards_v1'


def find_roots(evaluate, log_grid, tolerance=1e-3, max_evaluations=128):
    cache, failures, brackets, roots = {}, [], [], []
    calls = 0

    def value(logt):
        nonlocal calls
        key = float(logt)
        if key not in cache:
            if calls >= max_evaluations:
                raise RuntimeError('Root evaluation budget exceeded')
            calls += 1
            result = float(evaluate(key))
            if not math.isfinite(result):
                raise RuntimeError('Nonfinite thermal residual')
            cache[key] = result
        return cache[key]

    def row(logt):
        result = dict(log_temperature=float(logt))
        try:
            result['residual'] = value(logt)
        except Exception as exc:
            result['error'] = (type(exc).__name__ + ': ' + str(exc))[:500]
        return result

    initial = [row(t) for t in sorted(set(map(float, log_grid)))]
    near_zero = [g for g in initial if 'residual' in g and 0 < abs(g['residual']) <= tolerance]
    extra = set()
    lower, upper = initial[0]['log_temperature'], initial[-1]['log_temperature']
    for i, g in enumerate(initial):
        if g not in near_zero:
            continue
        t = g['log_temperature']
        # Resolve a tolerance-band sample both locally and over its neighbouring
        # coarse cells. These are additional evidence, never algebraic labels.
        for candidate in (t - .01, t + .01):
            if lower < candidate < upper:
                extra.add(candidate)
        for j in (i - 1, i + 1):
            if 0 <= j < len(initial):
                extra.add((t + initial[j]['log_temperature']) / 2)
    grid = sorted(initial + [row(t) for t in sorted(extra)
                             if t not in {g['log_temperature'] for g in initial}],
                  key=lambda g: g['log_temperature'])

    def accept(logt, evidence):
        residual = value(logt)
        if abs(residual) > tolerance:
            raise RuntimeError('Root has excessive true energy residual')
        # Distinct brackets are not merged using the chemical/energy tolerance.
        if not any(float(logt) == r['log_temperature'] for r in roots):
            roots.append(dict(log_temperature=float(logt), residual=residual,
                              evidence=evidence))

    for g in grid:
        if g.get('residual') == 0:
            accept(g['log_temperature'], 'exact_grid_zero')
    for left, right in zip(grid[:-1], grid[1:]):
        if 'residual' not in left or 'residual' not in right:
            continue
        if left['residual'] * right['residual'] >= 0:
            continue
        lo, hi = left['log_temperature'], right['log_temperature']
        brackets.append([lo, hi])
        try:
            root = brentq(value, lo, hi, xtol=1e-6, rtol=1e-10, maxiter=60)
            accept(root, 'refined_sign_change')
        except Exception as exc:
            failures.append(dict(bracket=[lo, hi], error=(type(exc).__name__ + ': ' + str(exc))[:500]))
    roots.sort(key=lambda r: r['log_temperature'])
    return dict(grid=grid, brackets=brackets, roots=roots, failures=failures,
                unresolved_grid_points=sum('error' in g for g in grid), evaluations=calls,
                finite_grid_uniqueness_only=True, root_counting_method=METHOD,
                original_grid_points=len(initial), near_zero_grid_points=near_zero,
                added_guard_points=len(grid) - len(initial))
