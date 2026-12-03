# Statement-to-evidence table

Release `direct-reference-20261203`. Each row links a quantitative statement of
the manuscript (`paper/main.tex`) to the file that holds the number, the script
that produces it, the inputs that script needs, and the check that
`verify_release.py` applies. "Bundle" is the data archive listed in
`DATA_CATALOGUE.json`. Check status:

- **r2, rerun** — verified for `direct-reference-20261201-r2` and run again for this release.
- **new** — first verified in this release.
- **record** — a stored record of the original run is released; the number is not recomputed by `verify_release.py`.
- **not verified** — source is provided; no independent repetition.

| Statement (section) | Result file | Script | Inputs | Check | Status |
|---|---|---|---|---|---|
| Whole-field ratios of the five states; Table 2 (5.1) | `results/native/profiles.json`, `paper/global_table.tex` | `reproduce.py`; `independent_replay.py` | result tables; bundle | table rebuilt byte-identical; estimates replayed independently | r2, rerun |
| Source-removal and exchange responses and intervals (5.1) | `results/native/controls.json`, `paper/numbers.tex` | same | same | same | r2, rerun |
| Outer-sample whole-field value 7.04 (5.1) | `results/native/profiles.json` (cohort `outer`, region `full_field`) | `independent_replay.py` | bundle | replayed independently | r2, rerun |
| Annular profiles; Figures 1 and 2 (5.2) | `results/native/profiles.json` | `reproduce.py --plots`; `independent_replay.py` | result tables; bundle | figures rebuilt byte-identical (PNG); estimates replayed | r2, rerun |
| Outer slopes, all states (5.2) | `results/native/radial_covariance_and_shapes.json` | `independent_replay.py` | bundle | replayed independently | r2, rerun |
| Paired outer-slope difference, uniform/off minus Full (5.2) | `results/sensitivity/fullparent_dispersion_assessment.json` | original assessment script (not released as an entry point) | bundle | none | record |
| SFR slopes and paired slope differences; Figure 3 (5.3) | `results/native/SFR_controls.json` | `reproduce.py --plots`; `independent_replay.py` | result tables; bundle | figure rebuilt; slopes replayed | r2, rerun |
| Signs of responses at 1, 2 and 4 km/s on subsamples (5.1) | `results/sensitivity/nested_subsample_dispersion_assessment.json` | original assessment script | not in bundle | none | record |
| Second-stage coverage 0.78–0.81 (4.3) | `results/sensitivity/second_stage_coverage_calibration.json` | original calibration script | not in bundle | none | record |
| Qualified counts; unqualified fraction versus density (4.2, App. B) | `results/diagnostics/submission_diagnostics.json` | `scripts/submission_diagnostics.py` | bundle | rerun and compared (420 values) | r2, rerun |
| Luminosity concentration: 50 brightest particles, effective number (4.3) | `results/diagnostics/luminosity_concentration.json` | `scripts/luminosity_concentration.py` | bundle | rerun and compared | new |
| Projected isotope ratios in the 2–6 kpc aperture (6) | `results/diagnostics/submission_diagnostics.json` | `scripts/submission_diagnostics.py` | bundle | rerun and compared | r2, rerun |
| M51 aligned intensities, ratios, windows, baselines; Table 3 (6, App. C) | `results/bridge/stacking_results.json`, `results/audit/*.json`, `paper/disk_table.tex` | `reproduce.py`; reduction in `workflow/observational_bridge_unitfix_20261125/` | result tables; public cubes for the reduction | table rebuilt byte-identical; reduction not repeated | r2, rerun (table); not verified (reduction) |
| Model matched apertures, brightness factors, alpha_CO, gas surface density; Figure 4 (6) | `results/model/model_three_line_profiles.json`, `results/bridge/model_gas_decomposition.json` | `reproduce.py --plots`; `independent_replay.py` | result tables; bundle | figure rebuilt; estimates replayed | r2, rerun |
| Annular ratios and contrast, M51 and model; Figure 5 (6) | `results/radial/annular_comparison.json` | `scripts/radial_annuli.py`, `scripts/plot_annuli.py` | bundle; `results/model/` | rerun and compared (656 values); figure rebuilt | r2, rerun |
| Joint noise of the observed annular contrast (6, App. C) | `results/radial/joint_noise.json` | `scripts/joint_noise.py` | bundle; `results/model/spatial_support_gate.json` | rerun and compared | new |
| Sensitivity probes: factors, particle counts, control gate (App. E) | `results/variants/prepared.json`, `control_gate.json`, `campaign_review.json` | `workflow/physics_variants_20261201/campaign.py`, `variant_worker.py` | bundle; original solver environment | none | record; solutions not verified independently |
| Sensitivity probes: contrasts and aperture ratios on the common domain (7, App. E) | `results/variants/common_domain.json` | `scripts/variants_common.py` | `results/variants/variants.npz`; bundle | rerun and compared | new |
| EMPIRE disc-averaged ratios (7) | none (literature) | none | Jiménez-Donaire et al. 2017, table 2 | none | literature |
| Chemical solutions of all states (3, App. B) | bundle (`population_sigma.npz`) | `workflow/sigmaNT_fullparent_20261124/` and its search path | bundle inputs; DESPOTIC build | none | not verified |
