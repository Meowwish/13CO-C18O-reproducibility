# Reproducing the results

Python 3.11 with the versions in `requirements.txt`. On NCI Gadi run
`module load python3/3.11.0` and use a PBS job for everything below.

## Replaying the full set of verified checks

Use the three files listed in `DATA_CATALOGUE.json`. The map comparison additionally needs the uncompressed CLAWS files listed under Annular extraction in M51, Astropy and SciPy. Use an output directory that does not exist yet.

```sh
python3 verify_release.py --bundle /path/direct-states-and-operators.tar --matched /path/matched.npz --empire /path/empire.npz --maps /path/to/CLAWS --output /fresh/full-check
```

Omit `--maps` to skip only the remeasurement of the CLAWS maps. The archived report records the R9 build before release metadata changed. See `RELEASE_STATUS.json` for its commit and inventory checksum.

## Level 1: tables and figures

```
python reproduce.py --verify-only
python reproduce.py --plots --output /fresh/output
```

The first command checks all listed files against `FILE_SHA256.json`. The second
rebuilds `numbers.tex`, `global_table.tex`, `disk_table.tex` and the four
figures and checks the TeX and PNG files for byte identity with those in `paper/`. The fifth
figure is rebuilt by
`python scripts/plot_annuli.py --results results/radial/annular_comparison.json --output /fresh/output`.

## Level 2: statistics from cached direct solutions

Obtain `direct-states-and-operators.tar` (see `DATA_CATALOGUE.json`), then

```
python verify_release.py --bundle /path/direct-states-and-operators.tar --output /fresh/verify
```

This checks the archive hash, unpacks it, and runs

- `independent_replay.py`: an independent implementation of the stratified
  estimators, compared with `results/native`, `results/model` and
  `results/bridge`;
- `scripts/submission_diagnostics.py`: failure rate versus density, projected
  elemental isotope ratios in the 2-6 kpc aperture, and the replay of the
  matched-aperture observational numbers, compared with
  `results/diagnostics/submission_diagnostics.json`;
- `scripts/radial_annuli.py`: annular means of the aligned M51 spectra and of
  the model from pixel-count-weighted differences of the nested apertures,
  compared with `results/radial/annular_comparison.json`;
- `scripts/joint_noise.py`: joint moving-block noise of the observed annular
  contrast, compared with `results/radial/joint_noise.json`;
- `scripts/variants_common.py`: the sensitivity-probe contrasts on the
  four-state common domain, from `results/variants/variants.npz` and the
  bundle, compared with `results/variants/common_domain.json`.

Without `--bundle`, `verify_release.py` runs level 1 and a syntax check of all
released Python sources only.

## Level 3: chemical and radiative solutions (not verified as portable)

The executed chain is
`workflow/sigmaNT_fullparent_20261124/sigma_worker.py` -> `cache_worker.py` ->
`worker_diag.py` -> `radau_solver.py` ->
`workflow/chemTable_v4_full_direct/scripts/solve_direct_chunk.py` -> the DESPOTIC
runtime in `workflow/chemTable_v4_full_direct/despotic_runtime/`. The search
path is recorded in `workflow/sigmaNT_fullparent_20261124/run.pbs`; the solver
settings are in `workflow.json`. Production always applies mode 3 of
`physical_patch.py`, which shields 13C photoionisation with the main-isotope
factor; the bare `GOW.py` alone does not reproduce the results. The seven
inputs of every sampled particle and state are the `raw` array of
`population_sigma.npz` in the data bundle (density, column, velocity gradient,
12C, 13C, 16O, 18O per H). The DESPOTIC collision helper must be compiled for
the local platform. A clean-room rerun on another system has not been done.

## Level 4: observational reduction (not verified as portable)

`workflow/observational_bridge_unitfix_20261125/analyze.py` and `methods.py`
perform the velocity-aligned stacking;
`workflow/disk_only_benchmark_envfix_20261124/` holds the aperture geometry and
model comparison; `workflow/paws_CO12_benchmark_20261124/paws_headers.py`
reconstructs the PAWS velocity axis. The scripts expect the public PAWS and
CLAWS cubes at the paths of the original working tree. The aligned spectra
themselves are in the data bundle and are used at level 2.

## Sensitivity probes (level 3 provenance)

`workflow/physics_variants_20261201/` holds the code that solved the probes:
`campaign.py` (selection of particles, factors, tasks, control gate, review),
`variant_worker.py` (the wrapper that scales the radiation field, cosmic-ray
rate and dust properties on top of the reference solver) and `analyze.py`.
`results/variants/prepared.json` records the factors and task counts and
`results/variants/control_gate.json` the unit-factor control. Re-solving the
probes requires the same environment as level 3 and has not been repeated on
an independent system.

The verification program also regenerates paper/paired.tex from results/native/paired_science.json. It compares all 20 paired SFR differences to an independent implementation and checks the common-sample outer contrast using two calculations. Additional contrasts and shielding fractions are reruns of scripts/paired_science.py. The dispersion assessment with 1,850 particles is a separate sensitivity record.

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
