# Statement-to-evidence table

Release `direct-reference-20261220-r9-candidate`. Each row links a quantitative statement of
the manuscript (`paper/main.tex`) to the file that holds the number, the script
that produces it, the inputs that script needs, and the check that
`verify_release.py` applies. "Bundle" is the data archive listed in
`DATA_CATALOGUE.json`. Check status:

- **rerun** — verified for an earlier release (`direct-reference-20261201-r2` or `direct-reference-20261203`) and run again for this release.
- **new** — first verified in this release.
- **record** — a stored record of the original run is released; the number is not recomputed by `verify_release.py`.
- **not verified** — source is provided; no independent repetition.

| Statement (section) | Result file | Script | Inputs | Check | Status |
|---|---|---|---|---|---|
| Whole-field ratios of the five states; Table 3 (5.1) | `results/native/profiles.json`, `paper/global_table.tex` | `reproduce.py`; `independent_replay.py` | result tables; bundle | table rebuilt byte-identical; estimates replayed independently | rerun |
| Source-removal and exchange responses and intervals (5.1) | `results/native/controls.json`, `paper/numbers.tex` | same | same | same | rerun |
| Outer-sample whole-field value 7.04 (5.1) | `results/native/profiles.json` (cohort `outer`, region `full_field`) | `independent_replay.py` | bundle | replayed independently | rerun |
| Annular profiles; Figures 1 and 2 (5.2) | `results/native/profiles.json` | `reproduce.py --plots`; `independent_replay.py` | result tables; bundle | figures rebuilt byte-identical (PNG); estimates replayed | rerun |
| Outer slopes, all states (5.2) | `results/native/radial_covariance_and_shapes.json` | `independent_replay.py` | bundle | replayed independently | rerun |
| Full shielding and transfer experiment, outer sample, Table 4 (5.2) | results/native/shielding.json | scripts/shielding.py, scripts/mechanisms.py and crosscheck.py | both files in DATA_CATALOGUE.json | two implementations of slopes, paired changes and SE | new |
| Four-state interaction in both samples and annulus omission check (5.1, 5.2) | results/native/paired_science.json | scripts/paired_science.py | bundle | script rerun | new |
| Line responses, inner and outer exchange, exposure, excluded known light and disk-only contrast (5-7) | results/native/paired_science.json and results/radial/joint_noise.json | scripts/paired_science.py and scripts/joint_noise.py | bundle, archived tables | rerun | new |
| Outer slope differences, uniform/off minus Full and five paired interventions, 1911 draws (5.2) | results/native/paired_science.json | scripts/paired_science.py and independent_replay.py | bundle | two implementations of point and SE | new |
| SFR slopes and all 20 paired differences (5.3) | results/native/SFR_controls.json | independent_replay.py | bundle | independent point, SE and interval checks | new paired checks |
| Signs of responses at 1, 2 and 4 km/s on subsamples (5.1) | `results/sensitivity/nested_subsample_dispersion_assessment.json` | original assessment script | not in bundle | none | record |
| Second-stage coverage 0.78–0.81 (4.3) | `results/sensitivity/second_stage_coverage_calibration.json` | original calibration script | not in bundle | none | record |
| Qualified counts; unqualified fraction versus density (4.2, App. B) | `results/diagnostics/submission_diagnostics.json` | `scripts/submission_diagnostics.py` | bundle | rerun and compared (420 values) | rerun |
| Luminosity concentration: share of the 50 largest weighted contributions, concentration measure (4.3) | `results/diagnostics/luminosity_concentration.json` | `scripts/luminosity_concentration.py` | bundle | rerun and compared | rerun |
| Share of gas inside the tabulated 12C/13C shielding range, by composition (3.2, 7) | `results/diagnostics/shielding_range.json` | `scripts/shielding_range.py` | bundle | rerun and compared | new |
| Projected isotope ratios in the 2–6 kpc aperture (6) | `results/diagnostics/submission_diagnostics.json` | `scripts/submission_diagnostics.py` | bundle | rerun and compared | rerun |
| M51 aligned intensities, ratios, windows, baselines; Table 5 (6, App. C) | `results/bridge/stacking_results.json`, `results/audit/*.json`, `paper/disk_table.tex` | `reproduce.py`; reduction in `workflow/observational_bridge_unitfix_20261125/` | result tables; public cubes for the reduction | table rebuilt byte-identical; reduction not repeated | rerun (table); not verified (reduction) |
| Model matched apertures, brightness factors, alpha_CO, gas surface density; Figure 4 (6) | `results/model/model_three_line_profiles.json`, `results/bridge/model_gas_decomposition.json` | `reproduce.py --plots`; `independent_replay.py` | result tables; bundle | figure rebuilt; estimates replayed | rerun |
| All-particle masses by gas selection and sky footprint (Sections 2, 6) | results/radial/census.json and census_totals.json | projected mass records | upstream snapshot excluded | no reprojection | record |
| Mass estimate check and required conversion factors (Section 6) | results/radial/inventory.json and paper/inventory.tex | scripts/census_check.py | mass records, direct archive and empire.npz | replay of sampling errors, densities and limits | new |
| Nine 2–6 kpc gas and light budgets, Section 6 | results/radial/gas_budget.json and paper/gas.tex | scripts/gas_budget.py | direct archive and empire.npz | cached state rerun and TeX check | new |
| EMPIRE, eight matched projections, Section 6 and Appendix C | results/radial/empire.json | scripts/empire_check.py and scripts/empire_tex.py | direct archive and empire.npz | rerun from aligned spectra and saved kernels, original cube reduction and kernel construction outside verifier | new |
| Fig. 5 CLAWS moments and alternative baseline, Section 6 | results/radial/extraction.json | scripts/extraction.py, scripts/plot_annuli.py | bundle and external CLAWS FITS | rebuild text and plot, replay spectra and optionally remeasure maps | rerun |
| Sections 2, 5 and 7, oxygen check, maximum share, clipping in 1831 draws, negative optical depths and individual omissions | results/radial/extraction.json checks | scripts/extraction.py for formatting | numerical audit summaries | records only | record |
| Annular ratios and contrast, M51 and model; Figure 5 (6) | `results/radial/annular_comparison.json` | `scripts/radial_annuli.py`, `scripts/plot_annuli.py` | bundle; `results/model/` | rerun and compared (656 values); figure rebuilt | rerun |
| Joint noise of the observed annular contrast (6, App. C) | `results/radial/joint_noise.json` | `scripts/joint_noise.py` | bundle; `results/model/spatial_support_gate.json` | rerun and compared | rerun |
| Sensitivity probes: factors, particle counts, control gate (App. D) | `results/variants/prepared.json`, `control_gate.json`, `campaign_review.json` | `workflow/physics_variants_20261201/campaign.py`, `variant_worker.py` | bundle; original solver environment | none | record; solutions not verified independently |
| Sensitivity probes: contrasts and aperture ratios on the common domain (7, App. D) | `results/variants/common_domain.json` | `scripts/variants_common.py` | `results/variants/variants.npz`; bundle | rerun and compared | rerun |
| EMPIRE disc-averaged ratios (7) | none (literature) | none | Jiménez-Donaire et al. 2017, table 2 | none | literature |
| Chemical solutions of all states (3, App. B) | bundle (`population_sigma.npz`) | `workflow/sigmaNT_fullparent_20261124/` and its search path | bundle inputs; DESPOTIC build | none | not verified |
