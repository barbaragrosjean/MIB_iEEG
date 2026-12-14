"""Fit independent single-trial gamma-HRF models at onset shifts of -1, 0, +1 s.

Use the existing BOLD estimation configuration and preprocessing. By default,
select the fMRI participants in the random_001 pairing cohort. Each shift saves
reconstructed_signal.npy (frames x MNI features), betas.npy (trials x features),
events.csv (original and shifted onsets), and frame_times.npy, alongside the
standard estimator outputs. The reconstruction uses the nuisance-residualized
task design, matching the existing BOLD estimation workflow.

Example:
    python vs5_estimate_HRF.py --dry-run
    python vs5_estimate_HRF.py
    python vs5_estimate_HRF.py --subjects 0001 0002
"""
import argparse
from copy import deepcopy
import json
from pathlib import Path

from vs5_0_utils_config import ROOT, check_fmri_inputs, read_config
from vs5_fMRI_BOLD_estimation import prepare_subject


SHIFTS = ((-1., 'lag_minus_1s'), (0., 'lag_0s'), (1., 'lag_plus_1s'))


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', type=Path,
                        default=ROOT / 'out/vs5_fMRI_BOLD_estimation/config.json')
    parser.add_argument('--pairing', choices=('match', 'order', 'random_001'), default='random_001')
    parser.add_argument('--subjects', nargs='+', help='Explicit fMRI folder IDs; overrides the pairing cohort.')
    parser.add_argument('--output', type=Path, default=ROOT / 'out/vs5_estimate_HRF')
    parser.add_argument('--recompute', action='store_true')
    parser.add_argument('--dry-run', action='store_true')
    args = parser.parse_args(argv)
    cfg = read_config(args.config)
    if cfg['analysis'] != 'vs5_fMRI_BOLD_estimation':
        parser.error('--config must be a vs5_fMRI_BOLD_estimation configuration.')
    if args.subjects is None:
        correspondence, report = check_fmri_inputs(cfg, args.pairing)
        if not args.dry_run and not report.available.all():
            raise FileNotFoundError(f'Incomplete fMRI cohort; no subjects were dropped.\n{report.to_string(index=False)}')
        subjects = correspondence.fmri_subject.tolist()
    else:
        subjects = args.subjects
    if len(set(subjects)) != len(subjects):
        parser.error('Subject IDs must be unique.')
    for subject in subjects:
        if not subject or Path(subject).name != subject or subject in ('.', '..'):
            parser.error('Subject IDs must be fMRI folder names.')
    destination = args.output.resolve()
    jobs = [dict(fmri_subject=subject, onset_shift_seconds=shift,
                 output_root=str(destination / label))
            for shift, label in SHIFTS for subject in subjects]
    if args.dry_run:
        print(json.dumps(jobs, indent=2))
        return
    # Each participant result is published atomically by the existing estimator.
    for shift, label in SHIFTS:
        shifted_cfg = deepcopy(cfg)
        shifted_cfg['parameters']['cache_dir'] = str(destination / label)
        for subject in subjects:
            print(f'Fitting {subject}: onset shift {shift:+g} s', flush=True)
            result = prepare_subject(shifted_cfg, subject, args.recompute,
                                     onset_shift_seconds=shift)
            print(result, flush=True)


if __name__ == '__main__':
    main()
