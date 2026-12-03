# Reproduction materials: stellar enrichment and 13CO/C18O emission

Release `direct-reference-20261203`. It accompanies the manuscript *Stellar
enrichment changes global 13CO/C18O emission, but spatial trends require a
chemical and radiative interpretation* (Zhang & Krumholz); the matching source
and PDF are in `paper/`. The manuscript repository is
https://github.com/Meowwish/13CO-C18O.

All results use direct chemical and radiative solutions of probability-sampled
particles (subgrid clumping on, nonthermal dispersion 2 km/s) in the mass-refined
RoSE output 575. No surrogate model enters any result.

## What can be reproduced

| Level | Content | Needs | Status |
|---|---|---|---|
| 1 | Rebuild the three TeX tables and five figures from the result tables in `results/` | this repository | verified, byte-identical |
| 2 | Recompute the statistical estimates (profiles, paired responses, radial and SFR slopes, matched-disc intensities, matched annular M51 comparison and its joint noise, submission diagnostics, sensitivity-probe contrasts) from cached direct solutions, inclusion probabilities and projection kernels | the data bundle in `DATA_CATALOGUE.json` | verified |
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

Cached direct solutions and projection operators (about 50 MB) are held on NCI
Gadi; see `DATA_CATALOGUE.json`. Request them from chuhan.zhang@anu.edu.au,
quoting the release and bundle identifiers. Upstream RoSE simulation code and
raw snapshots are not distributed. PAWS and CLAWS cubes are available from the
IRAM archives.

## Statement-to-evidence table

`CLAIM_ARTIFACT_TABLE.md` links each quantitative statement of the manuscript to its result file, script, inputs and the check applied in `verify_release.py`, and says which checks are carried over from `direct-reference-20261201-r2` and which are new in this release.

## Earlier releases

The tag `direct-reference-20261201-r2` holds the same results without the joint noise estimate and the sensitivity probes, with an earlier and much shorter manuscript.

The tag `direct-reference-20261201` holds the same results without the matched
annular comparison and matches the manuscript commit before that addition.

The tag `paper-e9e9d9e-20261109` holds the materials of a superseded analysis
without subgrid clumping. It does not reproduce the present manuscript.

Absolute paths inside archived JSON records and original job scripts are
provenance from the working system and are not needed for levels 1 and 2.
