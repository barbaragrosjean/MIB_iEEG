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

## vs5 fMRI extension

The shared `vs0_run_analysis.py` runner accepts all vs0–vs5 configurations. It dispatches fMRI work to the vs5 implementation, preserving its preparation, provenance, and output structure. The direct `vs5_0_run_fmri.py` command remains compatible. Edit the configs under `out/vs5_fMRI_*/config.json`. All stages enforce an equal-weight **mean of old and new**, never condition stacking. Select `pairings` as `match`, `order`, a specific random pairing, a list, or `all`; `--pairing` overrides that selection.

```bash
python -u iEEGvsMEG/vs0_run_analysis.py --config iEEGvsMEG/out/vs5_fMRI_construct/config.json --dry-run
python -u iEEGvsMEG/vs0_run_analysis.py --config iEEGvsMEG/out/vs5_fMRI_pca/config.json --pairing match
python -u iEEGvsMEG/vs0_run_analysis.py --config iEEGvsMEG/out/vs5_fMRI_activity/config.json --pairing match
python -u iEEGvsMEG/vs0_run_analysis.py --config iEEGvsMEG/out/vs5_fMRI_joint/config.json --pairing match
```

Before processing server recordings, check the complete selected cohort without opening image data:

```bash
python -u iEEGvsMEG/vs0_run_analysis.py --config iEEGvsMEG/out/vs5_fMRI_construct/config.json --check-inputs
```

Add `--pairing all` to inspect all saved pairings. This reports the configured/resolved fMRI root, exact MEG–fMRI identities, all missing participant directories/basic FEAT inputs, and the numbered folders present. Construction also performs this check automatically before preparing its first participant. Missing data never trigger implicit exclusion or substitution. A subject map is for verified identity differences, not replacing one participant with another.

PCA and activity jobs prepare their construction dependency automatically, then reuse compatible outputs. `--recompute` permits replacement of stale inputs/configurations and archives previous pairing outputs after a successful replacement. Interrupted jobs never publish a completed result. The joint command writes only an explicitly `not_implemented` placeholder, not a fitted model.

`vs5_fMRI_construct` config controls the existing electrophysiological input paths, atlas, fMRI root/reference, FIR settings, and five configurations. The selected pairing CSVs determine exactly which iEEG and MEG participants are loaded. Numeric MEG identities such as `SUBJ_0002` map to fMRI directory `0002`; ambiguous IDs require an explicit `subject_map_csv` with `meg_subject,fmri_subject` columns. A missing or invalid selected fMRI participant stops preparation rather than silently changing the cohort. Existing vs0 participant/source mappings remain authoritative for MEG; new nearest-valid-voxel and seeded random fMRI mappings are saved explicitly.

Subject-level fMRI preparation reproduces the inspection notebook's onset FIR regression, jointly fitted with motion parameters, their derivatives, and an intercept. Regressors receive the high-pass filter found in the preprocessing logs. Named condition timing files recover missing FSF titles; zero-amplitude rows are ignored and non-unit active amplitudes are rejected. Preprocessing history, motion, event counts, model conditioning, and the actual registration transform are recorded. Profiles are transformed using the saved functional-to-standard transform; this does not replace visual registration QA. The reference must match FEAT's standard grid. No additional spatial smoothing or voxel z-scoring is applied.

The five fMRI constructions are `full_average` (intersection mask), `full_concatenated` (each participant's own valid mask), `coverage_average` (nearest voxel per electrode in every selected participant, then average), `paired_coverage` (voxel from the associated participant), and `random_control` (seeded random valid voxel from the associated participant, preserving repeated draws). The native mean profiles, feature identities, original condition counts, and anatomical correspondence tables are saved. Optional block scaling follows the existing vs1 whole-constructed-dataset normalization and is applied at PCA fitting, not separately before participant averaging. Atlas metadata retain both original project labels, when present, and the common atlas labels. Default AAL-SPM12 requires a cached atlas or network access; local `maps` and an `index,label` CSV can be supplied instead.

`vs5_fMRI_pca` fits separate native PCAs for fMRI, MEG, and iEEG, plus separate PCAs of HRF-convolved MEG/iEEG profiles. It saves scores, weights, original variance ranks, complete-spectrum effective dimensionality, and the native observation times. Quantitative cross-modality component correlations and subspace comparisons are intentionally deferred. The HRF fits are refitted PCAs, not matched native component ranks. The plotting notebooks show the first five supported components and do not define plotting functions.

`vs5_fMRI_activity` calculates every iEEG–fMRI and MEG–fMRI feature pair in each requested configuration. The default is `full_average`; changing to `full_concatenated` retains participant-specific voxels and sources and can greatly increase output size. There is no distance cutoff. Compressed blocks store `reference_index`, `target_index`, `correlation` and `distance_mm`. Both endpoint identities, MNI-mm coordinates, and atlas indices/labels are stored in normalized feature CSVs; joining the IDs recovers each pair's anatomy. Reference and target indices are row positions in those CSVs. Target mean-condition profiles are stored in the construction outputs, and convolved reference profiles are saved with the activity outputs. The notebook streams blocks, uses adjustable distance bins, averages targets within reference features, then features within participants and participants equally. It also plots reference-atlas-region curves. Target pooling is voxel weighted within each reference/distance bin; no SEM or inferential test is computed over correlated voxels or lag samples.

The HRF config defaults to a gamma response with mean delay 6 s and standard deviation 3 s, following the inspected FEAT design. Alternative `spm` double-gamma and `signed_evoked`, `absolute_evoked`, or `squared_evoked` representations are available. Convolution uses the observed post-onset electrophysiological epoch and assumes zero contribution outside it. **Signed ERP convolution is an evoked-response shape proxy, not an estimate of band-power coupling.** Squaring/rectifying a trial-averaged ERP does not recover average trial power. Short epochs followed by hemodynamic smoothing can yield high correlations driven mainly by the assumed HRF; these descriptive correlations do not demonstrate shared generators or simultaneous neurovascular coupling.

Results are separate by analysis and pairing:

```text
out/vs5_fMRI_construct/<pairing>/   # mean profiles, feature tables, mappings, audit
out/vs5_fMRI_pca/<pairing>/         # native/, hrf/, pca_index.csv
out/vs5_fMRI_activity/<pairing>/    # <configuration>/<reference>_fmri/blocks.csv and pairs_*.npz
out/vs5_fMRI_joint/<pairing>/       # joint_model.json; status not_implemented
```

Use `vs5_fMRI_coverage_visualization.ipynb`, `vs5_fMRI_pca.ipynb`, `vs5_fMRI_activity.ipynb`, and the reserved `vs5_fMRI_joint.ipynb`. All figure code is inline in the notebooks. Notebooks read results without launching analyses or modifying configs. Paths using `{ROOT}`/`{OUT}` are expanded as in vs0; other relative input paths resolve against the config's directory.


### Fixed-fold PLSSVD temporal nulls

`out/vs2_plssvd_fit/config.json` now uses `cv_design: "fixed"`, five folds (`repeats: 5`), and `n_permutations: 100`. Each saved participant pairing gets one observed five-fold evaluation. Every temporal null draw refits all five folds using exactly the same trial assignments; only the temporal transform changes. The existing MEG-only, iEEG-only, and both-modality null variants are retained, with 100 draws **per variant**. Thus each pairing requires 5 observed fits plus 3 × 100 × 5 null fits, rather than 100 repeated observed partitions.

The fit folders retain `none/iteration_000` and `<null>/iteration_000` through `iteration_099`. Metadata records the actual iteration counts, the CV design, and the requested null count. Comparison tables keep the single observed result once; they broadcast it only when calculating null-minus-observed differences. Full split audits must agree before comparison. Legacy repeated-CV output remains supported with `cv_design: "repeated"` and `n_iterations`. Resuming with changed design/options is rejected; old fit outputs require explicit recomputation, followed by evaluation, PCA, permutation comparison, and selection.

Component selection uses `selection_rule: "fixed_null_quantile"`: retain the leading rank prefix whose observed held-out fold-mean signed covariance strictly exceeds the per-rank 95th null percentile, floored at zero. The displayed exceedance fraction is diagnostic, not the former repeated-split support rule. Selection is descriptive and has no multiple-comparison correction. The evaluation notebook retains match/order/random modes, distinguishes fold SD from pairing SD/SEM, and labels unavailable within-fold PCA SD for the sole observed fit.

### Trial-window fMRI PCA (`vs5_fMRI_models`)

The shared runner accepts `out/vs5_fMRI_models/config.json`. This stage reads the
construction configuration for paths, participant identities, and atlas settings;
it does not run the legacy FIR construction. `--recompute` replaces completed
results only after staging succeeds and archives previous results.

The three models are `signal` (measured run-demeaned BOLD), `hrf_trial` (one fixed
HRF convolved with the timing-file event duration per trial), and `hrf_pitch`
(five fixed impulse HRFs per trial). Pitch offsets are provisionally 0, 0.35,
0.70, 1.05, and 1.40 seconds. Actual pitch durations are not assumed. HRF amplitudes
are fitted jointly on the full run, with motion, motion derivatives, and an
intercept as unpenalized nuisance terms. Task and nuisance designs receive the
logged FEAT high-pass filter. The configurable ridge penalty acts on unit-L2,
nuisance-residualized task regressors. There is no AR prewhitening or inferential
GLM interpretation. Saved diagnostics report conditioning, rank, effective degrees
of freedom, and descriptive in-sample fit.

All models produce target-trial windows at lags in `[0, 7)` seconds. With TR=1.4 s,
these are 0, 1.4, 2.8, 4.2, and 5.6 s. Measured windows use linear interpolation
without extrapolation; HRF windows reconstruct only that trial's fitted component,
without neighboring-trial contributions. These are model-dependent signals, not
HRF amplitude coefficients. The 7-s window does not cover the full BOLD tail.

Let `B[s,c,r,l,v]` denote participant, condition, ordinal trial, lag, and voxel.
The common retained trial count is the minimum over participants and conditions.
For `condition_mode="average"`, the participant block is
`X_s[(r,l),v] = (B[s,OLD,r,l,v] + B[s,NEW,r,l,v])/2`.
For `condition_mode="concatenate"`, it is
`X_s[(c,r,l),v] = B[s,c,r,l,v]`.
Participants are concatenated along features: `X = [X_1 ... X_S]`. Each feature is
centered over the fitted observations; voxels are not standardized. Optional
block scaling is one global scalar and does not change PCA directions. Both
conditions are projected using the same fitted feature means and PCA basis.
Trial order across participants is not verified stimulus correspondence.

Outputs include a separate directory for each model (`pca.npz`, `weights.npy`),
`features.csv` (subject, MNI voxel, coordinates, atlas), `trial_selection.csv`,
participant/audit tables, and a small preparation preview. Subject-window caches
can be large. Exact observation-Gram PCA enforces `max_gram_gib`. The beginning of
`vs5_fMRI_coverage_visualization.ipynb` and the standalone `vs5_fMRI_models.ipynb`
show preparation profiles, the first five condition-projected PCA time courses,
and thresholded spatial loadings. Notebook plotting code is inline.
