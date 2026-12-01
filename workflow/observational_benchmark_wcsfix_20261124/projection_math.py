"""Exact frozen bilinear-sampling adjoint;no chemical solver."""
import numpy as np

def splat(mask, xy_pixel, shape):
    coordinates = np.clip(xy_pixel, 0., np.array(shape)-1.)
    lo = np.floor(coordinates).astype(int)
    hi = np.minimum(lo+1, np.array(shape)-1)
    fraction = coordinates-lo
    result = np.zeros(shape)
    for ix in (0, 1):
        for iy in (0, 1):
            x = hi[:, 0] if ix else lo[:, 0]
            y = hi[:, 1] if iy else lo[:, 1]
            weight = (fraction[:, 0] if ix else 1-fraction[:, 0])*(fraction[:, 1] if iy else 1-fraction[:, 1])
            np.add.at(result, (x, y), np.asarray(mask)*weight)
    return result
