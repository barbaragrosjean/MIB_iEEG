# Analysis workflow with explicit participant pairings

Executable Python scripts contain `_run_` after their `vs` stage code; helper modules contain `_utils_`. Notebook filenames and analysis output-folder names are unchanged.

Run the commands below from the repository root (the directory containing `iEEGvsMEG`). The recording and demographic inputs require the cluster. Edit the existing JSON files before running; notebooks read them without overwriting them.

## 1. Select participants and create the 22 pairings

Edit `out/vs0_pairs/config.json`, including the cluster input paths, then run:

```bash
python -u iEEGvsMEG/vs0_run_create_pairs.py --config iEEGvsMEG/out/vs0_pairs/config.json
```

This creates 44 CSV files: demographic and electrode/source tables for `match`, `order`, and `random_001` through `random_020`. iEEG participants remain fixed. Each pairing samples distinct MEG participants; participants may recur across different pairings. Demographic matching follows the notebook's greedy standardized-age/sex cost, with no instrument term. Equal-distance source ties are seeded and saved explicitly. Each electrode CSV also stores `coverage_source_indices` (a JSON dictionary of source indices for every MEG participant selected in that pairing) and `random_source_index` for the control. These are resolved only by pair creation; analyses never regenerate participant associations or nearest-source matches.

MEG eligibility requires accuracy >=0.5 separately in old and new conditions, using actual condition-specific trial denominators, and >=24 trials across those conditions. The pairing config now also enables `require_fmri=true`: each eligible MEG participant must have corresponding `design.fsf`, `filtered_func_data.nii.gz`, and `mask.nii.gz` files under `fmri_dir/<ID>/<ID>.feat/`. This restriction is applied to the candidate pool before demographic matching, ordered selection, or any random sampling. Missing/incomplete fMRI is recorded as `missing_fmri_data` in `selection_audit.csv`. Numeric recording IDs map to four-digit fMRI IDs; verified nonstandard identities can use `fmri_subject_map_csv` (`meg_subject,fmri_subject`). Saved demographic pairings retain the fMRI identity as `meg_fmri_subject`, which vs5 reuses. The audit is saved even if fewer than the required number of candidates remain; the iEEG cohort is never automatically reduced. This is a basic availability criterion, not a replacement for vs5 timing, motion, and registration validation. Missing/invalid responses count as incorrect. Available behavioral Blocks 3–6 are combined within each condition. Missing age, sex, behavior, or required recording/metadata files excludes the participant. The iEEG demographic roster is already behaviorally screened. The selection audit records exclusions.

Electrode CSVs generated before `coverage_source_indices` and `random_source_index` were added must be regenerated once with `--recompute`; incomplete correspondence now raises an error instead of triggering rematching. Existing pairing files are protected; deliberate regeneration requires `--recompute`. Previous pairing CSVs, manifest, and audit are copied to a timestamped `archive/` folder before regeneration. The same flag is used by all configuration-driven analyses, including pair creation through `vs0_run_analysis.py`. Regenerating pairings invalidates analyses referencing changed CSVs.

## 2. Review an analysis configuration and its run plan

Every analysis has an editable `out/<analysis>/config.json`. Its first field is the execution command. The default pairing selection is `all` (22 pairings).

```bash
python iEEGvsMEG/vs0_run_analysis.py --config iEEGvsMEG/out/vs1_pca/config.json --dry-run
```

This lists the selected analysis and its pairing-specific output paths. Dependencies are reused when their manifests match. Each analysis is launched explicitly using its own configuration.

## 3. Execute

One analysis across all pairings:

```bash
python -u iEEGvsMEG/vs0_run_analysis.py --config iEEGvsMEG/out/vs1_pca/config.json
```

One selected pairing:

```bash
python -u iEEGvsMEG/vs0_run_analysis.py --config iEEGvsMEG/out/vs1_pca/config.json --pairing random_001
```

Existing entry-point scripts also accept these managed configs. For example, `vs1_run_coverage.py --config .../vs1_pca/config.json` dispatches to the same runner. Legacy command-line interfaces remain available for existing results; use managed configs for this organization.

The runner checks dependencies, pairing identities, input provenance, and result completion. Changed settings raise an explicit stale-results error. Use `--recompute` for the affected analysis; prior completed outputs move to its `archive/` directory. Dependencies must be recomputed separately if they are stale. Interrupted PLSSVD fit jobs resume their saved iterations. Shared caches with changed source data require explicit invalidation or a separate output root; they are not silently overwritten.

## vs4 decoding

Edit `out/vs4_decoding/config.json`. Its top-level `pairings` field accepts `"match"`, `"order"`, `"random_001"` through `"random_020"`, or `"all"` (all 22). A list of selected pairing IDs is also accepted. The initial selection is `"match"`.

```bash
python -u iEEGvsMEG/vs4_1_run_decoding.py --config iEEGvsMEG/out/vs4_decoding/config.json --dry-run
python -u iEEGvsMEG/vs4_1_run_decoding.py --config iEEGvsMEG/out/vs4_decoding/config.json
```

The equivalent shared entry point is `vs0_run_analysis.py --config iEEGvsMEG/out/vs4_decoding/config.json`. There is no all-analysis pipeline launcher.

Configure the projection (`method`: PCA or PLSSVD), zero-based component index (`pc_use`), classifier (`model`), condition representation (`method_pls`), augmentation (`data_aug_method`), decoding iterations, classifier-label permutations, pseudo-trial count, block scaling, seed, and optional classifier parameters in `parameters`. These are passed to the existing `mainTS`/`decodingTS` functions without changing their computations. `bs_decoding` retains the existing pre-stimulus cropping option. `band` labels the output; it does not filter data.

A prepared **individual-trial** cache is required at `cache_dir`, initially `{OUT}/vs1_construct/shared/trials`. The vs4 runner does not rerun condition-average construction or export/map the full union cache. Only participants in the selected pairing are loaded, and the saved source/control/coverage indices are used. Missing cache files or pairing correspondence raise explicit errors. The decoder's preprocessing and classifier controls are unchanged; label shuffling remains a conditional classifier control rather than a refitted full-analysis null.

Outputs retain the decoder's existing filenames inside:

```text
out/vs4_decoding/
├── config.json
├── match/
│   ├── manifest.json
│   ├── ieeg/<band>/fullmodel/*.csv
│   ├── ieeg/<band>/fullmodel/*_iteration0_time_courses.npz
│   ├── meg/<band>/fullmodel/*.csv
│   └── meg/<band>/fullmodel/*_iteration0_time_courses.npz
├── order/
├── random_001/ ... random_020/
└── summary/manifest.json
```

Only selected pairing folders are created. A changed numerical configuration requires `--recompute`; previous outputs are archived. Changing only the selected pairing list or command reuses compatible completed pairing outputs. The manifest also tracks the selected trial-cache files. The vs4 notebook and the currently empty behavior helper are not modified by this runner adaptation.

## Storage

Each result lives in `out/<analysis>/<pairing>/`, with a manifest recording its actual configuration, pairing files, source signatures, code hashes, dependencies, and output inventory. `summary/manifest.json` indexes completed pairings without duplicating their results. `match` and `order` remain distinct from the 20 random pairings; random pairings are not independent cohort samples.

`vs1_construct/shared/` holds common iEEG condition means, per-MEG condition averages, and a union trial cache. Trial-cache reads select the exact participants in the requested pairing without rewriting or truncating that cache. Source correspondence is read from the electrode CSV and checked against recording coordinates.

PLSSVD fits, evaluation, PCA comparison, permutation comparison, and selection outputs reside in their respective analysis folders. Fit variants (baseline and nulls), trial iterations, and folds remain nested below their outer participant pairing.

Within each outer pairing, participant correspondence stays fixed through trial folds. `vs3_weight_stability` defaults to trial-only repetitions; participant-association variation is represented by the 20 outer random pairings. `vs3_pairing_weights` uses one fixed-half-trial fit per outer pairing, avoiding repeated identical association fits. SD across associations is undefined within a single pairing; cross-pair summaries should use the outer random results. The dedicated `vs1_stability` analysis compares each explicit baseline against the random pairing CSVs listed in its `comparison_pairings` configuration. It excludes the baseline itself when it is in that list. It does not generate further permutations. Spatial comparisons with a baseline full-concatenated PCA are omitted when a comparison pairing contains MEG participants absent from that baseline; time-course comparisons remain available.

Canonical modality-specificity results use CSV tables, compressed numerical arrays, and `result_index.json`, without a duplicate pickle copy. Existing legacy completion/configuration records may remain inside result subdirectories for compatibility; only the analysis-root `config.json` is editable.

## Notebooks

For vs1, use `vs1_coverage_visualization.ipynb` and select `MODE` (`match`, `order`, or `random`); the earlier notebook is preserved at `OLD/vs1_coverage_matching.ipynb`. In the other notebooks, select `PAIRING_ID` in the header. Header/loading cells display the saved JSON parameters, validate results, and load the selected pairing. Figure cells, stored figure outputs, and plotting definitions are preserved. Computations are run by the printed commands, not by notebook loading cells.

## Validation

`tests/test_pairing_workflow.py` uses synthetic recordings and local atlas-label stubs. It exercises all analysis types, nearest-source ties, unequal behavioral denominators, explicit participant/source correspondence, analysis execution with nearest-source matching disabled, saved-association stability comparisons, PLSSVD output routing, and actual PCA runs for all 22 pairings. Full cluster validation still requires the real inputs. Packages include NumPy, pandas, SciPy, scikit-learn, Matplotlib, nilearn, nibabel, openpyxl, and mat73 for MATLAB v7.3 files.

## vs5 fMRI: participant OLS → group PCA → controls

The active schema is **3**. Each stage has its own `out/<analysis>/config.json`.
The default participant lists are `match`, `order`, and `random_001`.

```bash
python -u iEEGvsMEG/vs5_fMRI_BOLD_estimation.py --config iEEGvsMEG/out/vs5_fMRI_BOLD_estimation/config.json
python -u iEEGvsMEG/vs5_fMRI_pca.py --config iEEGvsMEG/out/vs5_fMRI_pca/config.json
python -u iEEGvsMEG/vs5_fMRI_ctrl.py --config iEEGvsMEG/out/vs5_fMRI_ctrl/config.json
```

Controls automatically prepare their dependencies. The existing
`vs0_run_analysis.py --config ...` entry point also supports these configurations.
`--pairing match order random_001` overrides the selection; `--pairing all` means
these three lists for vs5. `--dry-run` prints the plan without data access;
`--check-inputs` reports missing recordings without changing the cohort.
`--recompute` rebuilds the selected stage and archives previous output. Rebuilding
downstream stages reuses unchanged participant estimates. Use `--recompute` on the
BOLD estimation stage explicitly to refit participants; each shared subject is
refitted at most once per invocation.

### Participant estimation

`vs5_fMRI_BOLD_estimation.py` fits one coefficient per trial with a fixed
single-gamma HRF at first-pitch onset and OLS. The default event model is an
impulse; `event_model: duration` instead convolves the HRF with each recorded event
duration. The gamma parameters are mean 6 s and SD 3 s, giving an impulse peak at
4.5 s. HRFs are truncated at 32 s and normalized to unit peak. There are no
pitch-specific coefficients, ridge penalties, FIR stages, or condition averaging.

The input is FEAT's `filtered_func_data.nii.gz`. Task and nuisance columns receive
the logged FEAT high-pass filter. Nuisance includes motion, its first differences,
and an intercept. If `Q` spans those columns, both data and task design use the
same projection: `Y_clean = (I-QQ.T)Y`, `D = (I-QQ.T)D_filtered`.
OLS fits `B = pinv(D) Y_clean` after checking normalized task-design rank,
conditioning, and residual degrees of freedom. Unidentifiable trials stop the
analysis; no trials are silently dropped and no regularization is substituted.
There is no temporal prewhitening or inferential GLM testing.

The default units are percent signal change relative to the positive native run
mean, calculated before nuisance projection. Set `signal_units: input` for data
already expressed in appropriate units. Native beta maps and nuisance-adjusted
recordings receive the same existing FEAT-to-MNI transform. Anatomical registration
still requires visual inspection. No additional spatial smoothing is applied.

Content-keyed participant caches live under
`out/vs5_fMRI_BOLD_estimation/shared/subjects/<subject>/<signature>/` and are shared
across cohorts. They save `betas.npy` (trials × voxels), `clean.npy` (scans × voxels),
`design.npy`, the raw and filtered designs, event identities, frame times, atlas
labels, mean OLD/NEW beta maps, and design diagnostics. The complete task signal is
`design.npy @ betas.npy`; its residual is `clean.npy - design.npy @ betas.npy`.
This avoids storing duplicate full recordings. The gamma shape is assumed, not
estimated. Task effects not represented by this design remain in residuals.
Cohort `subjects.csv` files point to these shared caches; preserve shared folders
and references when transferring outputs. Input/settings changes require matching
new estimates; old schema-2 outputs are never reused.

### Group PCA

`vs5_fMRI_pca.py` stacks recordings as observations on the intersection of valid
MNI voxels, retaining all trial amplitudes. Trial order is not aligned across
participants. Each participant/voxel is temporally centered separately. The default
`equal_participant` weighting fits the average participant covariance by multiplying
each centered recording by `1/sqrt(n_scans-1)`; `equal_observation` uses unweighted
observations. Voxels are not variance-standardized. The scalable linear-operator
SVD avoids a full concatenated recording or quadratic observation-Gram matrix.

Each `out/vs5_fMRI_pca/<pairing>/` saves unit-length spatial `weights.npy`,
unweighted continuous `scores.npy`, `condition_scores.npy`, per-participant feature
means, trial component amplitudes, mean condition beta maps, recording boundaries,
common feature metadata, and the retained spectrum. OLD/NEW contributions are
additive: their sum plus `subject_score_offsets` reproduces centered total scores.
Explained variance uses the fitted participant weighting. `rank_upper_bound` is a
bound derived from the participant designs, not an estimated network count or a
full numerical-rank calculation. Signs are arbitrary. A group basis alone does not
establish statistical independence or consistent expression in every participant.

### Controls and visualization

`vs5_fMRI_ctrl.py` fits PCA to nuisance-adjusted measured BOLD with no task
reconstruction/subtraction, using exactly the task PCA cohort, voxels, centering,
and participant weights. It saves spatial subspace overlap and directional captured
variance fractions. Component ranks/signs are not matched across representations.
Event-aligned measured, fitted and residual ROI means are saved separately by
participant and condition over the configurable interval (default `[-2.8,21)` s,
1.4-s sampling). Boundary-incomplete epochs are audited, not extrapolated. These
are in-sample descriptive diagnostics; ROI averaging can cancel opposing effects,
overlapping epochs are dependent, and flat residuals do not validate the HRF.

Two active notebooks separate HRF evaluation from PCA. Run each from the
`iEEGvsMEG` directory and select `GROUP` at the top:

- `vs5_HRF_evaluation.ipynb`: HRF/design/residual diagnostics, reconstruction
  fidelity, participant OLD/NEW coefficient maps, and bilateral ROI heatmaps.
  It reads saved estimation, PCA feature-mask, and control outputs. Its saved HRF
  lag comparison selects three fits and a bilateral AAL ROI, aligns to original
  task onsets, and displays regional trajectories, participant residual curves,
  and participant × bilateral AAL ROI heatmaps of mean voxelwise residual RMSE for OLD and NEW.
  Run `vs5_vs5_estimate_HRF_functions.py --group order --output
  out/vs5_estimate_HRF/lag_summary_order.npz` from `iEEGvsMEG` to compute
  the summaries on the cluster. Set `LAG_SUMMARY_PATH` in the notebook to load
  the all-ROI archive; select `LAG_ROI` in the notebook without recomputing.
  All figure code remains inside the notebook. Use `--subjects`
  to specify a cohort explicitly and `--help` for lag and epoch options.
- `vs5_fMRI_pca.ipynb`: reconstructed-versus-measured PCA comparisons, complete
  recording and trial-averaged component scores, spatial weights, and ROI polar
  plots. It reads saved estimation and PCA outputs; missing mean task PCA outputs
  can be computed from saved designs and beta maps without refitting the HRF.

Each notebook has independent setup cells; neither requires running the other.
All figures are coded inline. The old implementation and obsolete tests are
preserved in `OLD/vs5_before_ols/` as historical material.

### Fixed-fold PLSSVD temporal nulls

`out/vs2_plssvd_fit/config.json` now uses `cv_design: "fixed"`, five folds (`repeats: 5`), and `n_permutations: 100`. Each saved participant pairing gets one observed five-fold evaluation. Every temporal null draw refits all five folds using exactly the same trial assignments; only the temporal transform changes. The existing MEG-only, iEEG-only, and both-modality null variants are retained, with 100 draws **per variant**. Thus each pairing requires 5 observed fits plus 3 × 100 × 5 null fits, rather than 100 repeated observed partitions.

The fit folders retain `none/iteration_000` and `<null>/iteration_000` through `iteration_099`. Metadata records the actual iteration counts, the CV design, and the requested null count. Comparison tables keep the single observed result once; they broadcast it only when calculating null-minus-observed differences. Full split audits must agree before comparison. Legacy repeated-CV output remains supported with `cv_design: "repeated"` and `n_iterations`. Resuming with changed design/options is rejected; old fit outputs require explicit recomputation, followed by evaluation, PCA, permutation comparison, and selection.

Component selection uses `selection_rule: "fixed_null_quantile"`: retain the leading rank prefix whose observed held-out fold-mean signed covariance strictly exceeds the per-rank 95th null percentile, floored at zero. The displayed exceedance fraction is diagnostic, not the former repeated-split support rule. Selection is descriptive and has no multiple-comparison correction. The evaluation notebook retains match/order/random modes, distinguishes fold SD from pairing SD/SEM, and labels unavailable within-fold PCA SD for the sole observed fit.


### Final measured-fMRI PCA and individual-trial correlations

`vs5_fMRI_final.py` runs `match`, `order`, and `random_001`–`random_020` by
reading the demographic pairing CSVs in `out/vs0_pairs`. Run from the project root:

```bash
python -u iEEGvsMEG/vs5_fMRI_final.py
```

It reuses compatible unshifted `clean.npy` estimates in
`out/vs5_fMRI_BOLD_estimation/shared/subjects`; missing estimates use the existing
estimator. `--existing-only` forbids estimation and fails for missing caches.
`--shared-root` accepts either the shared directory or its `subjects` directory.
`--cache-overrides` accepts a JSON subject-ID-to-cache-directory mapping when
multiple compatible revisions exist. `--dry-run` prints all requested cohorts
without reading BOLD or creating analysis output. No requested group or
participant is silently omitted.

PCA uses nuisance-adjusted measured BOLD, participant temporal centering, common
MNI voxels, and equal-participant covariance weighting by default. It retains
all positive modes supported above the saved observation-Gram roundoff threshold;
there is no requested component count or explained-variance cutoff. This exact
full-rank decomposition needs a dense scan × scan Gram matrix. Feature chunks
bound recording allocations, but eigendecomposition still requires RAM;
`--max-gram-gb` controls a conservative workspace guard (default 16 GiB).

Scores are unweighted projections in original signal units. Individual trials
are extracted after PCA over integer scan offsets in `[0, 10)` seconds, aligned
to the nearest acquired volume (ties earlier), without interpolation or trial
averaging. Boundary-incomplete epochs are audited and excluded. Recordings must
have uniform, matching TRs. OLD and NEW remain labeled in the pooled trial table.
Pearson correlations across acquired epoch samples include within- and
between-participant trials; constant epochs produce NaN rows and columns.
Overlapping epochs remain dependent; no significance test is performed.

Results are saved under `out/vs5_fMRI_final`. Identical sorted fMRI cohorts share
numeric output under `_cohorts/<signature>`; each group folder contains its own
participant/trial correspondence and `results.json` pointing to the numeric
folder. Numeric outputs include `weights.npy` (voxel × component), `scores.npy`
(scan × component), voxel metadata, PCA variance, recording boundaries, epoch
scan indices, and `correlations.json` indexing component-chunk `.npy` arrays
(component × trial × trial). `--component-chunk` and `--trial-chunk` bound
correlation calculations; chunking does not reduce total disk requirements.
Completed results are reused; `--recompute` archives and replaces final outputs.

`vs5_fMRI_final.ipynb` only loads the correlation chunks and trial metadata using
inline code. Arrays remain memory-mapped; it does not concatenate them, plot,
select components, or recompute analyses.
