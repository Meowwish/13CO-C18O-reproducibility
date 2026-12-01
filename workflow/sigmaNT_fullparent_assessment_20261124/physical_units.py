"""Frozen lattice and cgs-to-brightness conversion;no cloud integration."""
import numpy as np
PC = 3.0856775814913673e18
NU = np.array([115271201800.,110201354300.,109782173400.])

def lattice():
    spacing = 0.0625
    dy = spacing * np.sqrt(3) / 2
    xy = []
    for j, y in enumerate(np.arange(-15 + dy / 2, 15, dy)):
        x = np.arange(-15 + spacing / 2, 15, spacing) + (j % 2) * spacing / 2
        x = x[x < 15 - 0.01]
        xy.extend(zip(x, np.full(len(x), y)))
    return np.array(xy)

def conversion(nu):
    return 2.99792458e10**3/(8*np.pi*1.380649e-16*nu**3*1e5*PC**2)
