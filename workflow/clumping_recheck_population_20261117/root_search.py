"""Bracket roots of a deterministic residual; no DESPOTIC imports."""
import math
from scipy.optimize import brentq


def find_roots(evaluate, log_grid, tolerance=1e-3, max_evaluations=96):
    cache, failures, grid, brackets, roots = {}, [], [], [], []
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

    def accept(logt):
        residual = value(logt)
        if abs(residual) > tolerance:
            raise RuntimeError('Root has excessive true energy residual')
        if not any(abs(logt - r['log_temperature']) < 1e-3 for r in roots):
            roots.append(dict(log_temperature=float(logt), residual=residual))

    for logt in log_grid:
        row = dict(log_temperature=float(logt))
        try:
            row['residual'] = value(logt)
        except Exception as exc:
            row['error'] = (type(exc).__name__ + ': ' + str(exc))[:500]
        grid.append(row)
    for row in grid:
        if 'residual' in row and abs(row['residual']) <= tolerance:
            accept(row['log_temperature'])
    for left, right in zip(grid[:-1], grid[1:]):
        # Failed points divide the domain; do not bridge an unsolved interval.
        if 'residual' not in left or 'residual' not in right:
            continue
        if left['residual'] * right['residual'] >= 0:
            continue
        lo, hi = left['log_temperature'], right['log_temperature']
        brackets.append([lo, hi])
        try:
            root = brentq(value, lo, hi, xtol=1e-6, rtol=1e-10, maxiter=60)
            accept(root)
        except Exception as exc:
            failures.append(dict(bracket=[lo, hi], error=(type(exc).__name__ + ': ' + str(exc))[:500]))
    return dict(grid=grid, brackets=brackets, roots=roots, failures=failures,
                unresolved_grid_points=sum('error' in row for row in grid),
                evaluations=calls, finite_grid_uniqueness_only=True)
