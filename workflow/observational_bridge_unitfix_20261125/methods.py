"""Explicit linear spectral operators and declared observational statistics."""
import numpy as np
from scipy.ndimage import gaussian_filter, map_coordinates


def velocity_unit_scale(unit):
    """Return km/s per declared unit; ambiguous/nonvelocity metadata stays unknown."""
    normalized = str(unit).lower().replace(' ', '').replace('**', '^')
    if normalized in ('km/s', 'kms-1', 'kms^-1', 'km.s-1', 'km.s^-1'):
        return 1.
    if normalized in ('m/s', 'ms-1', 'ms^-1', 'm.s-1', 'm.s^-1'):
        return .001
    return None


def weights(velocity, window, off, degree):
    on = (velocity >= window[0]) & (velocity <= window[1])
    assert on.any() and not (on & off).any()
    dv = abs(float(np.median(np.diff(velocity))))
    if degree < 0:
        return on.astype(float)*dv, np.zeros((len(velocity), 0))
    assert off.sum() >= degree+3
    t = (velocity-float(np.mean(velocity)))/max(float(np.ptp(velocity)), 1.)
    design = np.column_stack([t**j for j in range(degree+1)])
    weight = on.astype(float)
    weight[off] -= design[on].sum(axis=0) @ np.linalg.pinv(design[off])
    return weight*dv, design


def fieller(x, y, covariance):
    z2 = 1.96**2
    a = y*y-z2*covariance[1, 1]
    b = -2*(x*y-z2*covariance[0, 1])
    cc = x*x-z2*covariance[0, 0]
    disc = b*b-4*a*cc
    result = dict(point=float(x/y) if y != 0 else None, bounded=False, interval_95=None)
    if a > 0 and disc >= 0:
        result.update(bounded=True, interval_95=[float((-b-np.sqrt(disc))/(2*a)), float((-b+np.sqrt(disc))/(2*a))])
    return result


def measurement(spectrum, velocity, window, off, degree, seed, repeats=2000):
    w, design = weights(velocity, window, off, degree)
    point = w @ spectrum
    residual = spectrum.copy()
    if degree >= 0:
        residual -= design @ (np.linalg.pinv(design[off]) @ spectrum[off])
    noise = {}
    for block in (1, 2, 4):
        starts = np.array([j for j in range(len(velocity)-block+1) if off[j:j+block].all()])
        assert len(starts) >= 6
        rng = np.random.default_rng(seed+block)
        chosen = rng.choice(starts, (repeats, int(np.ceil(len(velocity)/block))))
        indices = (chosen[:, :, None]+np.arange(block)).reshape(repeats, -1)[:, :len(velocity)]
        variates = np.einsum('bvl,v->bl', residual[indices], w)
        covariance = np.atleast_2d(np.cov(variates, rowvar=False))
        ratios = {}
        for name, a, b in (('CO12_to_13', 0, 1), ('CO12_to_18', 0, 2), ('CO13_to_18', 1, 2)):
            if b < len(point):
                ratios[name] = fieller(point[a], point[b], covariance[np.ix_([a, b], [a, b])])
        noise[str(block)] = dict(covariance=covariance.tolist(), ratios=ratios,
            line_standard_errors=np.sqrt(np.diag(covariance)).tolist())
    return dict(mean_W=point.tolist(), noise_by_block_length=noise, baseline_degree=degree,
                integration_window_km_s=list(window),
                integrated_channel_width_km_s=float(np.sum((velocity >= window[0]) & (velocity <= window[1]))*abs(np.median(np.diff(velocity)))))


def rebin_shift(velocity, spectrum, center, relative):
    """Flux-conserving overlap of piecewise-constant input/output channels."""
    order = np.argsort(velocity)
    v, s = np.asarray(velocity)[order], np.asarray(spectrum)[order]
    dv = float(np.median(np.diff(v)))
    np.testing.assert_allclose(np.diff(v), dv, rtol=0, atol=1e-8)
    edges = np.r_[v-dv/2, v[-1]+dv/2]
    dr = float(np.median(np.diff(relative)))
    target = np.r_[relative-dr/2, relative[-1]+dr/2]+center
    if target[0] < edges[0] or target[-1] > edges[-1] or not np.isfinite(s).all():
        return None
    integral = np.r_[0., np.cumsum(s)*dv]
    return np.diff(np.interp(target, edges, integral))/dr


def weighted_quantile(values, weight, q):
    assert np.isfinite(values).all() and np.isfinite(weight).all() and (weight >= 0).all() and weight.sum() > 0
    order = np.argsort(values)
    cumulative = np.cumsum(weight[order])/weight.sum()
    return float(np.asarray(values)[order[np.searchsorted(cumulative, q)]])


def smooth_sample(cube, valid, sigma, sx, sy):
    coverage = gaussian_filter(valid.astype(float), sigma=sigma[::-1], mode='constant', cval=0., truncate=4.)
    smooth = gaussian_filter(np.where(valid[None] & np.isfinite(cube), cube, 0.),
                             sigma=(0, *sigma[::-1]), mode='constant', cval=0., truncate=4.)
    support = map_coordinates(coverage, [sy, sx], order=1, mode='constant', cval=0.) >= .999
    images = np.stack([map_coordinates(image, [sy, sx], order=1, mode='constant', cval=0.) for image in smooth])
    return images, support
