# Submission diagnostics, 2026-12-01

Script: `diagnostics.py` (run under PBS; job 185682352, exit 0; an earlier run
185682117 with hard-coded paths gave identical A, B and C values and is kept in
`first_run/`; job 185681993 failed on a wrong kernel file and produced nothing).
Output: `results.json`. Inputs and their SHA-256 are recorded in the output.
Only the existing direct reference at sigma_NT = 2 km/s is used: no independent
test data, no luminosity imputation, no renormalisation by the qualified fraction.

Input-column meaning is taken from the executed solver
(`chemTable_v4_full_direct/scripts/solve_direct_chunk.py:84`:
`n_h, n_col, dvdr, x12, x13, x16, x18 = row`), not inferred from values. The
script asserts that density, column and velocity gradient are identical across
the five states and that the Full inputs equal the stored sample inputs.

## A. Unqualified states versus density

Fraction of draws lacking a qualified solution in at least one of the five
states (count fractions; the JSON also gives design-weighted nuclei and mass
fractions, which are different quantities, and per-state rates).

| n_H (cm^-3) | global draws | global any-of-five | outer draws | outer any-of-five |
|---|---|---|---|---|
| < 1e2 | 1467 | 3.2% | 1436 | 1.7% |
| 1e2-1e3 | 263 | 9.9% | 258 | 13.2% |
| 1e3-1e4 | 241 | 17.0% | 273 | 15.0% |
| >= 1e4 | 77 | 39.0% | 81 | 45.7% |
| all | 2048 | 7.0% (144) | 2048 | 6.7% (137) |

Per-state rates are lower (about 2% overall, 14-19% at n_H >= 1e4). Gas at
n_H >= 1e3 carries 0.52% (global) and 0.55% (outer) of design-weighted mass.
These match the figures in the review report. Conclusion supported: the
exclusions depend on density and are not missing at random. Not supported:
any statement about how much light the excluded states emit.

## B. Projected elemental isotope ratios (ratios of element totals)

2-6 kpc aperture, 33 arcsec beam, same inclination/orientation operator as the
disc table (rotation 0; rotation 90 differs by <0.3%).

| Composition | Domain | 12C/13C | 16O/18O |
|---|---|---|---|
| Full | all 2048 draws | 98.4 | 845.1 |
| Full | disc common domain (1875) | 93.6 | 831.0 |
| Full | five-state common domain (1904) | 96.4 | 840.8 |
| Source removed | all 2048 draws | 157.0 | 843.6 |
| Uniform | any | 103.1 | 847.5 |

Whole 30 kpc field, Full, all draws: 103.5 and 890.5. The review-report values
(about 98 and 845) are confirmed for the all-draw aperture definition.

## C. Observational replay (existing records only)

Observed / model mean intensity in 2-6 kpc (aligned, 100 km/s, affine baseline;
model clumping 2 km/s, rotation 0): 15.95 (12CO), 17.53 (13CO), 28.12 (C18O).
W13/W18 point ratio for integrated widths 28, 60, 100, 164 km/s: 5.36, 5.49,
5.57, 6.20. This is a window sensitivity, not a confidence interval.
