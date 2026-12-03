# Physics-variant probes for the matched M51 radial comparison (2026-12-01)

Question: do the fixed Solar-neighbourhood radiation field / ionisation rate or the
fixed solar dust flatten the model's inner-disc 13CO/C18O gradient?

Scope: Full state, clumping on, sigma_NT = 2 km/s, global probability sample only,
draws with non-zero weight in the 0.5-6 kpc 33 arcsec aperture. Same solver,
qualification and dual Radau/BDF agreement as the reference. No surrogate, no
independent-test data, no change to the reference labels.

Variants (declared sensitivity probes, not calibrated models):
- `rad`: chi and the cosmic-ray ionisation rate multiplied by
  Sigma_SFR(R)/Sigma_SFR(7-8 kpc) from the simulation's fixed 10 Myr SFR bins
  (annuli 1-8 kpc; innermost value used inside 1 kpc, unity outside 8 kpc), clipped to [0.1, 30].
- `dust`: dust abundance, the three dust cross-sections and the dust-gas coupling
  multiplied by (x12C+x16O)_particle / design-weighted mean of the same at 7-9 kpc,
  clipped to [0.05, 5].
- `rad_dust`: both.

Gate: eight fiducial control draws (all factors unity) must reproduce the stored
reference values through the new wrapper to 1e-3 dex before any variant solve.
Unqualified variant states stay unknown; no retries, no imputation.
The Visser table clipping is not probed here: only two tabulated carbon ratios
exist, so an extrapolation would not be a defensible variant.
