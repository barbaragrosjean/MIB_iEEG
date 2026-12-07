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

## vs5 fMRI: shared preparation -> construction -> PCA

All active stages use schema version 2. Old FIR-based results are historical and
are never interpreted as the new trial-window representation. Existing output
folders are archived when rebuilt with `--recompute`. The activity stage and its
submission command have been removed. The three-modality joint stage remains an
unimplemented placeholder.

Run the complete pipeline for any selected pairing(s):

```bash
python -u iEEGvsMEG/vs0_run_analysis.py --config iEEGvsMEG/out/vs5_fMRI_pca/config.json --pairing match --recompute
python -u iEEGvsMEG/vs0_run_analysis.py --config iEEGvsMEG/out/vs5_fMRI_pca/config.json --pairing all --recompute
```

The PCA runner automatically prepares participants and constructs spatial
mappings. Use `--dry-run` to list selections or `--check-inputs` to inspect cohort
availability without computing. A missing participant stops the pipeline; no
replacement or cohort reduction is performed. Numeric MEG identities map to the
same fMRI participant; an explicit verified subject-map CSV is also supported.

### Preparation (`vs5_fMRI_prep.py`)

`out/vs5_fMRI_prep/config.json` controls source paths, MNI reference, atlas,
three preparation models, fixed HRF shape, nuisance handling, and sampling.

* `signal`: measured BOLD from each task onset in the half-open interval `[0,7)` s.
  Linear interpolation is used without extrapolation; incomplete sampled windows
  are excluded. Whole-run voxel means are subtracted if configured. No additional
  nuisance regression is applied to measured windows.
* `hrf_trial`: one fixed HRF convolved with the timing-file event duration per trial
  (or a configurable impulse). Trial amplitudes are fitted jointly over the run.
* `hrf_pitch`: five fixed impulse HRFs per trial, with provisional offsets 0,
  0.35, 0.70, 1.05, and 1.40 s. Acoustic pitch durations are not assumed.

HRF fits use motion, motion derivatives and an intercept as unpenalized nuisance
terms. Designs receive the logged FEAT high-pass filter. The configurable ridge
penalty acts on unit-L2 nuisance-residualized task columns; its default 0.1 is a
numerical choice, not a validated optimum. There is no AR prewhitening or
inferential GLM interpretation. Diagnostics report rank, conditioning, effective
degrees of freedom and descriptive in-sample fit.

Participant caches save MNI amplitudes, response templates, events, interpolation
indices, and spatial metadata. They do not save reconstructed or measured trial
windows. HRF reconstructions include only the target event, excluding neighboring
trials and nuisance components. Raw windows retain those contributions. At the
explicit default lag step of 1.4 s, the samples are 0, 1.4, 2.8, 4.2, 5.6 s. The
7-s window does not cover the full BOLD tail.

Preparation caches are keyed by participant inputs/settings and code, independently
of condition mode and pairing. Valid expensive participant preparations are reused
even when downstream stages are rebuilt with `--recompute`.

### Construction (`vs5_fMRI_construct.py`)

`out/vs5_fMRI_construct/config.json` selects the five spatial constructions:

| Configuration | Construction |
| --- | --- |
| `full_concatenated` | All participant voxel features concatenated |
| `full_average` | Participant mean over common MNI voxels |
| `coverage_average` | Nearest valid voxel to each electrode in every participant, then participant mean |
| `paired_coverage` | Nearest voxel in the fMRI participant paired with each electrode owner |
| `random_control` | Seeded random voxels from the corresponding paired participant |

Identical spatial instruction/feature tables are shared across pairings using
content-keyed files and hard links (symlinks across filesystems).
Only spatial instructions, feature metadata, atlas labels, distances, participant
correspondence and retained-trial indices are saved. No full constructed signal
matrix is written. Electrode coordinates come from the existing pairing CSVs;
The optional electrophysiology comparison (enabled by default) also loads the
paired MEG/iEEG condition averages using the existing vs1 data configuration. Per-contributor atlas
regions are retained even for spatial averages.

For every construction/model, OLD and NEW trials are ordered chronologically and
truncated to `R = min(subject, condition) trial_count` over the selected cohort.
Let `B[s,c,r,l,v]` denote participant, condition, ordinal trial, lag and voxel.
With `condition_modes=["average"]`, the fitting block is
`X_s[(r,l),v] = (B[s,OLD,r,l,v] + B[s,NEW,r,l,v])/2`.
With `["concatenate"]`, it is `X_s[(c,r,l),v] = B[s,c,r,l,v]`.
With both modes listed, both are fitted separately. Trial rank across participants
is not verified stimulus correspondence. The full-concatenated participant axis
is features, not observations. Preparation itself never averages away conditions.

### PCA (`vs5_fMRI_pca.py`)

`out/vs5_fMRI_pca/config.json` selects models, spatial configurations, condition
modes, component count, chunk size and memory budget. The defaults request all
3 x 5 x 2 combinations, with the first five supported components.

Features are centered over the fitting observations, without voxel-wise variance
standardization. Optional scaling applies one scalar to the complete dataset.
Both conditions are projected with the fitted feature means, scale and basis.
The exact observation-Gram method enforces `max_gram_gib`; observation counts are
`R*L` or `2*R*L`. This still has quadratic memory and potentially substantial
computation for many trials.

Only one model's trial-window arrays are materialized at a time in temporary disk
storage, reused across configurations/modes, and removed after fitting. Set
`temporary_dir` to cluster scratch storage if the system temporary directory has
insufficient space. The source run is loaded once per participant preparation or
raw-window materialization; regression and spatial construction use voxel chunks.

Final results are shared by content, not pairing name. Equivalent whole-brain or
coverage-average inputs reuse PCA fits across pairings; pair-dependent mappings
produce distinct fits. `--recompute` forces each distinct PCA once per invocation,
while later equivalent pairings reuse it. Immutable result generations preserve
previous references and permit review of earlier results.

Each shared fit saves `pca.npz` (scores, OLD/NEW projections, variance and rank),
`weights.npy`, `feature_means.npy`, `features.csv`, configuration and manifest.
Pairing-specific `pca_index.csv` files point to those shared fits without copying
large weights. Small preparation previews are also shared. Copy the complete
`shared/` folders with results; the index files alone do not contain PCA arrays.

`vs5_fMRI_coverage_visualization.ipynb`, `vs5_fMRI_pca.ipynb`, and
`vs5_fMRI_models.ipynb` visualize the same active pipeline. Plotting is inline,
with no function definitions or imported plotting helpers. The model-evaluation notebook additionally reads matched electrophysiological
proxies constructed by the active pipeline; it does not depend on old cross-modality
result folders.

### Fixed-fold PLSSVD temporal nulls

`out/vs2_plssvd_fit/config.json` now uses `cv_design: "fixed"`, five folds (`repeats: 5`), and `n_permutations: 100`. Each saved participant pairing gets one observed five-fold evaluation. Every temporal null draw refits all five folds using exactly the same trial assignments; only the temporal transform changes. The existing MEG-only, iEEG-only, and both-modality null variants are retained, with 100 draws **per variant**. Thus each pairing requires 5 observed fits plus 3 × 100 × 5 null fits, rather than 100 repeated observed partitions.

The fit folders retain `none/iteration_000` and `<null>/iteration_000` through `iteration_099`. Metadata records the actual iteration counts, the CV design, and the requested null count. Comparison tables keep the single observed result once; they broadcast it only when calculating null-minus-observed differences. Full split audits must agree before comparison. Legacy repeated-CV output remains supported with `cv_design: "repeated"` and `n_iterations`. Resuming with changed design/options is rejected; old fit outputs require explicit recomputation, followed by evaluation, PCA, permutation comparison, and selection.

Component selection uses `selection_rule: "fixed_null_quantile"`: retain the leading rank prefix whose observed held-out fold-mean signed covariance strictly exceeds the per-rank 95th null percentile, floored at zero. The displayed exceedance fraction is diagnostic, not the former repeated-split support rule. Selection is descriptive and has no multiple-comparison correction. The evaluation notebook retains match/order/random modes, distinguishes fold SD from pairing SD/SEM, and labels unavailable within-fold PCA SD for the sole observed fit.

### Model-evaluation notebook and matched electrophysiology

`vs5_fMRI_models.ipynb` contains three inline plotting sections. Controls select
`PARTICIPANT_CONFIGURATION` (default `full_average`), `CONFIGURATION_MODEL`
(`0to7`, `HRF`, `HRF_pitch`), `CONDITION_MODE`, and an optional independent
`HEATMAP_MODEL`. The first section shows OLD/NEW projections into each fitted PCA,
thresholded maps and feature-level trial-reproducibility SNR. The second shows
three coverage montages and the same three manipulation comparisons as vs1 MEG.
Available random associations are summarized with mean and SD; these are dependent
associations, not independent participant samples. A single association has no SD
band. Unsupported component counts are marked rather than silently truncated.

SNR is `Var_l(mean_r B) / mean_l Var_r(B)`, separately by OLD/NEW and feature,
using `ddof=1`. It is not noise-bias corrected or multiplied by trial count.
Undefined zero-noise or single-trial ratios are NaN. The notebook plots positive
finite ratios in dB (`10 log10`) and reports excluded feature counts. This is a
model-dependent reproducibility diagnostic; HRF constraints can inflate it.
`snr.npz` stores ratios only, rather than duplicate signal/noise volumes.

Diagnostic functions are in `vs5_fMRI_construct.py`. SNR and full comparison
spectra are accumulated during the existing PCA passes, avoiding another read of
all trial windows. `comparison_components` controls the saved temporal comparison
basis (default 10); spatial PCA weights still follow `n_components` (default 5).
`configuration_summary.csv`, `configuration_spectra.csv` and
`configuration_metrics.csv` are written automatically with each PCA analysis.

`electrophysiology` in the construct configuration enables matched iEEG/MEG
proxies, with paths/preprocessing taken from `data_config` (default vs1_construct).
MEG uses the authoritative saved vs0 spatial mappings for the same configurations;
iEEG retains its electrodes. The construction stage writes compact
`electrophysiology_index.csv` and relative `.npz` files containing projected
condition trajectories and electrode-sampled weights, not full source arrays.
The default signal representation is signed evoked activity, not a power envelope.

For `0to7`, the observed pitch-sequence epoch is HRF-convolved and sampled at the
BOLD lags. Only requested convolution samples are evaluated, avoiding long dense
convolutions per source. For `HRF`, one mean evoked amplitude over the sequence
multiplies the mean condition-specific fMRI trial template. For `HRF_pitch`, five
mean evoked amplitudes in provisional 0.35-s pitch windows multiply the shifted
HRF templates. Those windows are amplitude-estimation intervals, not a claim
about verified acoustic durations. Short epochs are never padded to create a
measured seven-second electrophysiological signal.

Heatmaps report signed Pearson r of (1) condition-average projected trajectories
on identical BOLD lags, averaging or stacking conditions according to the fit;
and (2) loadings sampled on the same ordered electrodes. Whole-brain feature
concatenation samples each electrode owner's paired participant in both modalities.
No cross-modality trial identity is assumed. The common HRF, particularly one
fixed trial HRF, can impose high temporal correlations. These are exploratory
shape similarities, with arbitrary component signs and no significance tests.
Rerun the PCA command with `--recompute` after updating to generate these outputs;
its construct dependency creates the electrophysiology proxies automatically.
