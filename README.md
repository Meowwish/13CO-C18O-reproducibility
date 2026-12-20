# Reproduction materials: stellar enrichment and 13CO/C18O emission

Release `direct-reference-20261220`. It accompanies *How stellar enrichment and carbon exchange shape 13CO/C18O emission in a simulated galactic disc* (Zhang & Krumholz). See verification/verify_report.json for completed checks. The matching source
and PDF are in `paper/`. The manuscript repository is
https://github.com/Meowwish/13CO-C18O.

The simulated emission comes from direct chemical and radiative solutions for
probability samples of mass-refined RoSE output 575. The reference model uses
subgrid clumping and a nonthermal dispersion of 2 km/s. An earlier emulator
helped define sampling strata. All reported model line intensities use direct
solutions. The sensitivity tests vary selected physical assumptions.

The [verified build](https://github.com/Meowwish/13CO-C18O-reproducibility/tree/5ea1a574e3c96ab2e9a41b08ecbd3e1afb9953ba) preserves the exact manifest used by [the verification report](verification/verify_report.json). Its R9 identifier and manifest hash refer to that build. Only documentation, version metadata and archive locations changed for release. The manuscript, code, results and verification outputs are identical. The earlier tag mentioned in the PDF identifies the baseline available when the text was written.

## What can be reproduced

| Level | Content | Needs | Status |
|---|---|---|---|
| 1 | Rebuild the three original TeX files, paired.tex, shielding.tex, extraction.tex, gas.tex, inventory.tex and empire_table.tex and five figures from the result tables in `results/` | this repository | verified for TeX and PNG outputs |
| 2 | Recompute the statistical estimates (profiles, paired responses, radial and SFR slopes, matched-disc intensities, matched annular M51 comparison and its joint noise, submission diagnostics, sensitivity-probe contrasts) from cached direct solutions, inclusion probabilities and projection kernels | the three archives in `DATA_CATALOGUE.json` and public CLAWS files for the map check | verified |
| 3 | Repeat the chemical and radiative solutions | bundle inputs, DESPOTIC build, sources in `workflow/` | source provided; portable rerun **not verified** |
| 4 | Repeat the PAWS/CLAWS reduction from the public cubes | public cubes, sources in `workflow/` | source provided; portable rerun **not verified** |

Levels 3 and 4 are provenance: the scripts are the ones that produced the
results, but they retain the original directory layout and scheduler settings.
See `REPRODUCING.md` for commands and `RELEASE_STATUS.json` for what was checked.

These are numerical reproduction checks. They do not validate the physical
model, bound the emission of particles without an accepted solution, or
calibrate the nominal sampling intervals.

## Layout

- `paper/` manuscript source, PDF, tables, figures.
- `results/` machine-readable results: `native/` (five-state estimates, paired
  responses, covariances, paired slope differences), `model/` and `bridge/`
  (matched-disc comparison), `audit/`, `sensitivity/` (dispersion probes,
  common-operator slope contrasts, second-stage coverage experiment),
  `diagnostics/` (failure rate versus density, projected isotope ratios,
  observational replay), `radial/` (matched-beam annular comparison with M51 and the joint noise of the annular contrast), `variants/` (radiation and dust sensitivity probes of the Full state: configuration, control gate, accepted solutions, analysis).
- `reproduce.py` and `scripts/plot_annuli.py` level 1; `independent_replay.py`,
  `scripts/submission_diagnostics.py`, `scripts/radial_annuli.py`, `scripts/joint_noise.py` and `scripts/variants_common.py` level 2;
  `verify_release.py` runs all of them.
- `workflow/chemTable_v4_full_direct/` the modified DESPOTIC runtime, extended
  GOW network, Visser shielding tables, LAMDA files and cloud template.
- `workflow/sigmaNT_fullparent_20261124/` and the other `workflow/` directories:
  the executed solver protocol, including the runtime patches
  (`physical_patch.py`, `current_state.py`, `cache_hook.py`) that are applied on
  top of `GOW.py`, the statistics code and the observational reduction.

## Data not in this repository

The three archives of direct solutions, projection operators and aligned spectra (about 59 MB in total) are held on NCI
Gadi. See `DATA_CATALOGUE.json`. Request them from chuhan.zhang@anu.edu.au,
quoting the release and bundle identifiers. Upstream RoSE simulation code and
raw snapshots are not distributed. PAWS, CLAWS and EMPIRE cubes are available from the
IRAM archives.

## Statement-to-evidence table

`CLAIM_ARTIFACT_TABLE.md` links each quantitative statement of the manuscript to its result file, script, inputs and the check applied in `verify_release.py`, and says which checks are carried over from `direct-reference-20261201-r2` and which are new in this release.

## Earlier releases

The tag `direct-reference-20261203` holds earlier results with the manuscript before the final citation review; its statement-to-evidence table cites Table 2/3 and Appendix E where the manuscript has Table 3/4 and Appendix D, and it lacks the shielding-range diagnostic.

The tag `direct-reference-20261201-r2` holds earlier results without the joint noise estimate and the sensitivity probes, with an earlier and much shorter manuscript.

The tag `direct-reference-20261201` holds earlier results without the matched
annular comparison and matches the manuscript commit before that addition.

The tag `paper-e9e9d9e-20261109` holds the materials of a superseded analysis
without subgrid clumping. It does not reproduce the present manuscript.

Absolute paths inside archived JSON records and original job scripts are
provenance from the working system and are not needed for levels 1 and 2.

## Outer-disc shielding experiment

For Table 4, request `direct-states-and-operators` and `radial-shielding` from `DATA_CATALOGUE.json`. The original archive supplies survey weights, masks and geometry. The separate matched.npz file holds the radiative and chemical states. Use a fresh output directory and pass both files to the verifier.

```
python3 verify_release.py --bundle /path/to/direct-states-and-operators.tar --matched /path/to/matched.npz --output /path/to/new-output
```

The verifier always rebuilds paper/shielding.tex from results/native/shielding.json. With both files it runs scripts/shielding.py (matrix projections, stratum variances) and scripts/mechanisms.py (ratios of totals, particle scores). crosscheck.py compares the outer Full slope estimates, paired shifts and standard errors, annulus omissions, excluded light and weighted medians. The per-line diagnostics and additional intersection in shielding.json are exploratory outputs from the matrix implementation. A run without --matched skips the shielding replay. Check shielding_replayed in verify_report.json.

Arrays in matched.npz use shielding (standard, equal), draw (2,048 global followed by 2,048 outer), then state (Full, source removed, actual off, uniform on, uniform off). valid marks accepted solutions. The first two lv columns give gas and dust temperatures in K. Columns 2 through 5 give H2, CO, 13CO and C18O abundances per H nucleus. Subsequent triplets in CO, 13CO, C18O order give escaping luminosity per H nucleus, optical depth, excitation temperature, integrated brightness and escape probability. thin supplies the three luminosities after recomputing thin level populations. ion stores 12C+ and 13C+ abundances. physical stores visual extinction, clumping factor, effective density, nonthermal dispersion and mean particle mass in hydrogen units. disk is the original M51 comparison mask for the global draws. The primary shielding comparison uses valid across all ten states. Keep excluded draws at zero contribution when estimating the survey variance.

The shielding intervention reuses the 12CO shielding factor for both rare lines during the coupled solution. The atomic carbon correction stays active in both cases. The recorded code paths are in scripts/equal_shielding_patch.py (mode 2 for equal, mode 3 for standard) and scripts/transfer_worker.py. Diagnostics in results/native/control.json and prepared.json describe the original state and source checks. The portable verification starts from cached states and does not repeat chemistry or the excitation solver.

## Annular extraction in M51

Figure 5 and Sections 6 and 7 use results/radial/extraction.json alongside annular_comparison.json. The verifier checks the ratios of sums, the pixel-weighted 2–6 kpc aperture, changes in the individual lines and the model contrasts. With the bundle it integrates four velocity-aligned spectra with the same 25 channels (100 km/s) and tests the three annuli without subtracting any additional baseline. Symmetric off-line and on-line intervals make the integral of the fitted linear term zero. The conditional noise bands of the reference extraction do not apply to the released maps.

To also remeasure the CLAWS moments, install Astropy and SciPy and add `--maps /path/to/CLAWS` to the verification command above. Supply uncompressed ngc5194_c18o10.fits (sky grid), ngc5194_tco10_mom0_33as.fits and ngc5194_c18o10_mom0_33as.fits in that directory. We check the beam, line identifiers, units, finite sky coverage and counts using the original aligned mask. The released maps and aligned spectra share observations. The test does not reconstruct the original CO(2–1) velocity mask from scans. The optional rerun starts with the archive's mask and aligned spectra, without redoing velocity alignment.

The checks section of extraction.json gives records of the calibration input, negative optical depths, maximum 13CO share at 14–15 kpc, the outer carbon-table exposure and individual-draw omissions at fixed survey weights. These are historical numerical checks. The portable script verifies their use in the text without rerunning the underlying simulation audits.

## EMPIRE comparison

Table in Appendix C and Section 6. Run the command above with the additional argument --empire /path/to/empire.npz. The matched shielding data are optional for this comparison. The first archive supplies the direct solutions, weights and stratum sizes. The separate empire.npz supplies the 2–4, 4–6 and 2–6 kpc velocity-aligned aperture spectra and the same regions' kernels (rotation 0 and 90 degrees). The model uses the same 1,875 accepted draws throughout. The eight outputs share a single simulated galaxy. Spectra are channel by line, in K, ordered CO, 13CO and C18O. Projection kernels are indexed by draw, angle and aperture. Files can be requested from the data contact in DATA_CATALOGUE.json.

The verifier checks the table against results/radial/empire.json. With both requested inputs it runs scripts/empire_check.py to recompute aligned integrals, noise gates, model intensities, ratios, paired contrasts, sampling errors and maximum light fractions. The reference uses 100 km/s with a fitted affine baseline. Additional columns in the JSON preserve widths of 60 and 164 km/s, no further fit, a quadratic fit and an affine fit with off-line channels at absolute speeds of 120–160 km/s. These are sensitivities without fresh confidence intervals. Report the observed reference ratio only if its CI is present, and the contrast only if valid is true. A negative intensity is retained. The checks start from the aligned stacks and kernels. They do not regenerate the CO velocity prior, footprint or per-particle projection from raw data. The original 24 FITS hashes are in results/radial/EMPIRE_CUBES_SHA256. Public data from https://www.iram.fr/ILPA/LP015/EMPIRE_cubes/ use the target parameters in Table 1 of Jiménez-Donaire et al. (2019), https://doi.org/10.3847/1538-4357/ab2b95.

## Gas and CO luminosity budget

Use --bundle and --empire together. The verifier rebuilds paper/gas.tex and recalculates results/radial/gas_budget.json from the matched aperture spectra, geometric kernels and original solutions. Each profile refers to 2–6 kpc and the 0 degree model orientation. Four-element arrays are ordered by clumped dispersions 1, 2 and 4 km/s, followed by the unclumped 2 km/s control. The molecular surface densities and alpha_model_He use 1/0.76. Multiplication by 0.76 × 1.36 converts to the comparison convention. The earlier sample-based conversion threshold in gas_budget.json uses the entire active-sample mass, including draws excluded from the four-solution comparison. It is a hypothetical threshold at the observed brightness. No observed molecular mass is inferred. The all-particle inventory below supplies the additional gas mass records used for the published thresholds.

## Full-snapshot mass inventory and the limiting brightness test

The original masses projected over the nine footprints at orientation 0 degrees are in results/radial/census.json. Global totals are in census_totals.json. These records start from all gas particles at output 575. Classification first separates positions outside the original 30 kpc square, then particles above the specific-energy threshold, then the remaining particles above the ionised-hydrogen cut. The active set also has to pass the input checks described in the paper. The projection of all gas includes the contributions of particles outside the original square whose projected kernels enter the footprint. The categories describe particle masses, not masses of individual atomic or ionic species.

scripts/census_check.py recalculates the selection fractions and the ratio of observed to hypothetical brightness for each target. Projected masses in census.json include helium using 1/0.76. The conversion factor needed for all the gas to produce the observed brightness uses the 1.36 convention. The mass conversion cancels in the brightness ratio. The published comparison uses the fiducial model conversion factor of the accepted component at the reference window. The broader diagnostics retain four model choices, three widths plus a no-extra-baseline check. They do not hold the rate of CO emission fixed between models. The nominal lower endpoint uses only the linearised sampling variance of the log conversion factor, with the census and observed brightness held fixed.

Level 1 reproduces the calculations from inventory.json and the archived mass records. With --bundle and --empire, Level 2 also reconstructs the weighted active mass, its finite-population sampling error, the model conversion factors and their sampling errors, and the observed intensities from aligned spectra. The complete snapshot and its original projection are outside the portable verification. No chemistry or line emission was assigned to excluded particles during the inventory.
