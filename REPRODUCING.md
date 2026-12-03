# Reproducing the results

Python 3.11 with the versions in `requirements.txt`. On NCI Gadi run
`module load python3/3.11.0` and use a PBS job for everything below.

## Level 1: tables and figures

```
python reproduce.py --verify-only
python reproduce.py --plots --output /fresh/output
```

The first command checks every file against `FILE_SHA256.json`. The second
rebuilds `numbers.tex`, `global_table.tex`, `disk_table.tex` and the four
figures and requires them to be byte-identical to those in `paper/`. The fifth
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
