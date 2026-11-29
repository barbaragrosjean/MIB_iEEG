from pathlib import Path
import json
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from vs2_1_run_plssvd_postprocess import snapshot_path, comparison_directory


def load_evaluation(run_dir, n_components):
    folder=snapshot_path(run_dir,n_components)
    meta=json.loads((folder/'manifest.json').read_text())
    with np.load(folder/'arrays.npz') as z:arrays=dict(z)
    tables={name:pd.read_csv(folder/(name+'.csv')) for name in
            ('fold_metrics','components','iteration_metrics','metric_summary','fold_stability','iteration_stability')}
    first=meta['iterations'][0]
    with np.load(folder/f'iteration_{first:03d}.npz') as z:
        primary={p:{m:z[f'{p}_{m}'] for m in ('ieeg','meg')} for p in ('train','test')}
        first_corr=z['test_correlation_absolute']
    print(f"Prepared evaluation: {len(meta['iterations'])}/{meta['n_requested']} iterations; "
          f"{n_components}/{meta['options']['n_components']} fitted components. No fitting or evaluation is run.")
    if not meta['pca_available']:print('PCA comparison is not prepared. Run the evaluation job with --cache-dir to recover missing PCA scores.')
    if not meta['spectra_available']:print('Full input spectra are not prepared. Run the evaluation job with --cache-dir to recover them.')
    return dict(folder=folder,metadata=meta,arrays=arrays,primary_scores=primary,
                first_test_correlation=first_corr,**tables)


def plot_first_iteration(data):
    """Reuse existing figure layouts with compact first-iteration metrics/scores."""
    from vs2_1_utils_plssvd_eval import plot_plssvd_validation
    meta=data['metadata'];first=meta['iterations'][0];k=meta['n_components']
    folds=data['fold_metrics'].query('iteration == @first').drop(columns='iteration')
    original=dict(validation_options=dict(meta['options'],n_components=k,schema_version=5),
                  fold_metrics=folds,fold_stability=data['fold_stability'],primary_scores=data['primary_scores'],
                  times=data['arrays']['times'],null_tests=pd.DataFrame())
    plot_plssvd_validation(original)
    return None


def plot_correlation_matrix(mean, sd=None, title='Held-out mean |Pearson r|'):
    from vs2_1_utils_plssvd_eval import _annotate_matrix
    fig,ax=plt.subplots(figsize=(8,7),layout='constrained');k=len(mean)
    im=ax.imshow(mean,vmin=0,vmax=1,cmap='viridis')
    if k<=20:_annotate_matrix(ax,mean,sd)
    ax.set(title=title,xlabel='MEG component',ylabel='iEEG component',
           xticks=np.arange(k),xticklabels=np.arange(k)+1,yticks=np.arange(k),yticklabels=np.arange(k)+1)
    fig.colorbar(im,ax=ax);return fig


def plot_evaluation_summary(data):
    from vs2_1_utils_plssvd_eval import _annotate_matrix
    arrays=data['arrays'];meta=data['metadata'];k=meta['n_components'];n=len(meta['iterations'])
    fig=plt.figure(figsize=(20,12),layout='constrained')
    grid=fig.add_gridspec(3,2,width_ratios=[1,1.8],height_ratios=[1,1,.8])
    covgrid=grid[0,0].subgridspec(1,2)
    limit=max(np.nanmax(abs(arrays[p+'_covariance_mean'])) for p in ('train','test')) or 1.
    for col,part in enumerate(('train','test')):
        ax=fig.add_subplot(covgrid[0,col]);mean=arrays[part+'_covariance_mean'];sd=arrays[part+'_covariance_std']
        im=ax.imshow(mean,cmap='RdBu_r',vmin=-limit,vmax=limit)
        if k<=20:_annotate_matrix(ax,mean,sd,fmt='.1f')
        ax.set(title=f'Fold 1 {part}: mean ± SD',xlabel='MEG component',ylabel='iEEG component')
        ax.set(xticks=np.arange(k),xticklabels=np.arange(k)+1,yticks=np.arange(k),yticklabels=np.arange(k)+1)
        fig.colorbar(im,ax=ax,shrink=.7)
    ax=fig.add_subplot(grid[1:,0]);mean=arrays['test_correlation_absolute_mean'];sd=arrays['test_correlation_absolute_std']
    im=ax.imshow(mean,vmin=0,vmax=1,cmap='viridis')
    if k<=20:_annotate_matrix(ax,mean,sd)
    ax.set(title='Held-out |Pearson r|: mean ± SD of fold means',xlabel='MEG component',ylabel='iEEG component')
    ax.set(xticks=np.arange(k),xticklabels=np.arange(k)+1,yticks=np.arange(k),yticklabels=np.arange(k)+1)
    fig.colorbar(im,ax=ax,shrink=.7)
    tcgrid=grid[:2,1].subgridspec(min(k,3),1)
    for pc in range(min(k,3)):
        ax=fig.add_subplot(tcgrid[pc,0])
        for modality,color in [('ieeg','navy'),('meg','darkorange')]:
            for part,style in [('train','--'),('test','-')]:
                key=f'{part}_{modality}_normalized';mean=arrays[key+'_mean'][:,pc];sd=arrays[key+'_std'][:,pc]
                ax.plot(arrays['times'],mean,color=color,ls=style,label=f'{modality} {part}')
                if n>1:ax.fill_between(arrays['times'],mean-sd,mean+sd,color=color,alpha=.12)
        ax.set(title=f'Component {pc+1}: fold 1',xlabel='Time (s)',ylabel='Score / training SD')
        if pc==0:ax.legend(ncol=4,fontsize=8)
    mg=grid[2,1].subgridspec(1,3)
    for col,(metric,title) in enumerate([('crosscov_energy_fraction','Cross-covariance energy retained'),
        ('mean_paired_covariance','Paired score covariance'),('mean_r','Paired Pearson r')]):
        ax=fig.add_subplot(mg[0,col])
        for part in ('train','test'):
            g=data['fold_metrics'].query('partition == @part').groupby('repeat')[metric]
            ax.errorbar(g.mean().index+1,g.mean(),yerr=g.std() if n>1 else None,marker='o',capsize=3,label=part)
        ax.set(title=title,xlabel='Fold',ylabel='Mean ± SD');ax.legend()
    fig.suptitle(f'{n}/{meta["n_requested"]} evaluated iterations · k={k} · descriptive SD, not confidence intervals')
    return fig


def plot_prepared_permutations(runs_dir, n_components):
    from vs2_1_utils_plssvd_eval import PERMUTATION_TYPES, validation_run_name
    def read(name):
        try:folder=snapshot_path(Path(runs_dir)/name,n_components)
        except FileNotFoundError:return None
        table=pd.read_csv(folder/'iteration_metrics.csv')
        return table.query("partition == 'test'").mean_r.to_numpy(),json.loads((folder/'manifest.json').read_text())
    baseline=read('none');fig,axes=plt.subplots(3,len(PERMUTATION_TYPES),figsize=(4.5*len(PERMUTATION_TYPES),11),layout='constrained',sharex=True)
    for row,perm in enumerate(('ieeg','meg','both')):
        for col,kind in enumerate(PERMUTATION_TYPES):
            ax=axes[row,col];values=read(validation_run_name(perm,kind))
            if baseline is not None and values is not None:
                for key in ('seed','repeats','meg_kind','split_unit','block_scaling','ridge','condition_mode'):
                    if baseline[1]['options'].get(key)!=values[1]['options'].get(key):
                        raise ValueError(f'Incompatible prepared permutation overview: {key}.')
            if baseline is not None:ax.hist(baseline[0],bins=np.linspace(-1,1,31),density=True,histtype='step',lw=2,label=f'Unpermuted (n={len(baseline[0])})')
            if values is not None:ax.hist(values[0],bins=np.linspace(-1,1,31),density=True,alpha=.6,label=f'Permuted (n={len(values[0])})')
            else:ax.text(.5,.5,'Evaluation not prepared',transform=ax.transAxes,ha='center')
            ax.set(title=f'{perm.upper()} · {kind}',xlabel='Iteration mean held-out Pearson r',ylabel='Density',xlim=(-1,1))
            if baseline is not None or values is not None:ax.legend(fontsize=8)
    fig.suptitle(f'Prepared permutation evaluations · k={n_components} · all available iterations (unpaired overview)')
    return fig


def load_comparison(runs_dir, name, n_components):
    root=Path(runs_dir);folder=comparison_directory(root/name,n_components)
    if not (folder/'CURRENT.json').exists():
        raise FileNotFoundError('Matched comparison not prepared. Run plssvd_postprocess.py for this permutation and component count.')
    path=folder/json.loads((folder/'CURRENT.json').read_text())['snapshot']
    meta=json.loads((path/'manifest.json').read_text())
    signatures=[json.loads((snapshot_path(root/n,n_components)/'manifest.json').read_text())['signature'] for n in ('none',name)]
    if signatures!=meta['source_signatures']:
        raise ValueError('Matched comparison is stale. Rerun plssvd_postprocess.py; cached fold evaluations will be reused.')
    with np.load(path/'arrays.npz') as z:arrays=dict(z)
    tables={n:pd.read_csv(path/(n+'.csv')) for n in ('metrics','components','differences','delta_summary')}
    if meta.get('comparison_design') == 'fixed_cv':
        print(f'Prepared fixed-CV comparison: one observed evaluation and {len(meta["iterations"])} null draws.')
    else:
        print(f'Prepared matched comparison: {len(meta["iterations"])} shared iterations.')
    return dict(folder=path,metadata=meta,arrays=arrays,**tables)


def plot_prepared_diagnostics(data):
    from vs2_1_utils_plssvd_diagnostics import plot_permutation_diagnostics
    meta=data['metadata'];components=data['components']
    wide=components.pivot(index=['run','iteration','component'],columns='partition',values=['r','covariance'])
    wide.columns=[part+'_'+metric for metric,part in wide.columns]
    summary={}
    if meta['spectra_available']:
        for label in ('Unpermuted','Permuted'):
            for p in ('train','test'):
                for m in ('ieeg','meg'):
                    for metric,key in [('singular_value',f'spectrum_{p}_{m}'),('energy_fraction',f'spectrum_energy_{p}_{m}')]:
                        summary[label,p,m,metric]=(data['arrays'][f'{label}_{key}_mean'],data['arrays'][f'{label}_{key}_std'])
    return plot_permutation_diagnostics(dict(components=wide.reset_index(),metrics=data['metrics'],
        differences=data['differences'],matched_iterations=meta['iterations'],n_components=meta['n_components'],
        comparison_design=meta.get('comparison_design','matched_iterations'),
        permutation=meta['permutation'],full_spectra=meta['spectra_available'],spectrum_summaries=summary))


def plot_prepared_pca(data, absolute=True, comparison=False):
    from vs2_1_utils_plssvd_pca import plot_plssvd_pca_comparison
    meta=data['metadata']
    if not meta['pca_available']:
        raise FileNotFoundError('PCA evaluation not prepared. Run plssvd_postprocess.py with --cache-dir outside the notebook.')
    stat='absolute' if absolute else 'signed';rows=[];deltas=[]
    labels=['Unpermuted','Permuted','Difference'] if comparison else ['Unpermuted']
    for label in labels:
        for modality in ('ieeg','meg'):
            key=f'pca_{modality}_{stat}';prefix=label+'_' if comparison else ''
            mean=data['arrays'][prefix+key+'_mean'];sd=data['arrays'][prefix+key+'_std']
            for (i,j),value in np.ndenumerate(mean):
                row=dict(run=label,modality=modality,pls_component=i+1,pca_component=j+1,mean=value,std=sd[i,j])
                (deltas if label=='Difference' else rows).append(row)
    return plot_plssvd_pca_comparison(dict(summary=pd.DataFrame(rows),delta_summary=pd.DataFrame(deltas),
        n_components=meta['n_components'],iterations=meta['iterations'],absolute=absolute,
        permutation=meta.get('permutation','none')))


def plot_null_comparison(runs_dir, n_components, perm_type='phase', modes=('meg','ieeg','both')):
    """Matched-iteration held-out distributions from prepared snapshots only.

    Each value averages the folds of one iteration. Baseline spread reflects
    repeated trial splits; surrogate spread also varies the selected permutation. These overlapping
    iterations are not independent observations; no inferential p-value is shown.
    """
    from vs2_1_utils_plssvd_eval import PERMUTATION_TYPES
    if perm_type == 'time_circular_shift':
        perm_type = 'time_cirular_shift'  # Existing output-folder spelling.
    if perm_type not in PERMUTATION_TYPES:
        raise ValueError(f'Unknown permutation type: {perm_type!r}; choose from {PERMUTATION_TYPES}.')
    labels = dict(phase='Coherent phase surrogates', time_cirular_shift='Circular time shifts',
                  time_block='Time-block permutations', time_point='Time-point permutations',
                  time_point_shared='Shared time-point permutations', space='Spatial permutations')
    null_label = 'Phase null' if perm_type == 'phase' else 'Permutation null'
    modes = tuple(modes)
    if not modes or any(m not in ('meg','ieeg','both') for m in modes):
        raise ValueError('modes must contain meg, ieeg or both.')
    panels = [('mean_paired_covariance','Mean paired covariance'),
              ('mean_r','Mean signed Pearson correlation'),
              ('ieeg_reconstruction_fraction','iEEG reconstruction fraction'),
              ('meg_reconstruction_fraction','MEG reconstruction fraction')]
    fig, axes = plt.subplots(len(modes), len(panels), figsize=(18,3.4*len(modes)), squeeze=False, layout='constrained')
    for row, mode in enumerate(modes):
        try:
            data = load_comparison(runs_dir, mode+'__'+perm_type, n_components)
        except FileNotFoundError:
            for ax, (_, title) in zip(axes[row], panels):
                ax.text(.5,.5,f'{perm_type} comparison not prepared\nRun plssvd_postprocess.py for this mode and k',ha='center',transform=ax.transAxes)
                ax.set_title(f'{mode}: {title}')
            continue
        frame = data['metrics'].query("partition == 'test'")
        for ax, (metric, title) in zip(axes[row], panels):
            values = {label: frame.loc[frame.run == label, metric].dropna().to_numpy()
                      for label in ('Unpermuted','Permuted')}
            values = {label: a[np.isfinite(a)] for label,a in values.items()}
            combined = np.concatenate(list(values.values()))
            if not len(combined):
                ax.text(.5,.5,'No finite values',ha='center',transform=ax.transAxes)
                continue
            bins = np.histogram_bin_edges(combined, bins=min(25,max(5,int(np.sqrt(len(combined))))))
            for label, color in [('Unpermuted','tab:blue'),('Permuted','tab:orange')]:
                a = values[label]
                if len(a):
                    ax.hist(a,bins=bins,histtype='step',linewidth=2,color=color,
                            label=f'{"Baseline" if label == "Unpermuted" else null_label} (n={len(a)})')
                    ax.axvline(np.median(a),color=color,linestyle=':',alpha=.7)
            ax.set(title=f'{mode.upper()} randomized: {title}',xlabel='Held-out fold mean per iteration',ylabel='Iterations')
            ax.legend(fontsize=8)
    fig.suptitle(f'{labels[perm_type]} vs baseline · k={n_components}\nMatched trial splits; dotted lines: medians; descriptive distributions, not independent replicates')
    return fig


def plot_phase_null_comparison(runs_dir, n_components, modes=('meg','ieeg','both')):
    """Backward-compatible phase-only entry point for cluster scripts."""
    return plot_null_comparison(runs_dir, n_components, perm_type='phase', modes=modes)


def plot_null_timecourses(runs_dir, n_components=3, perm='both', prepared_components=10,
                          partition='test'):
    """Fold means then iteration mean/SD of training-oriented normalized scores.

    Read saved fold scores and prepared comparison metadata only. Null phases vary across iterations, so
    their mean can cancel; this is not evidence of low single-run amplitude.
    """
    if perm not in ('ieeg','meg','both') or partition not in ('train','test'):
        raise ValueError('Choose perm ieeg/meg/both and partition train/test.')
    if not 1 <= n_components <= prepared_components:
        raise ValueError('Require 1 <= n_components <= prepared_components.')
    root=Path(runs_dir)
    comparison=load_comparison(root,perm+'__phase',prepared_components)
    ids=comparison['metadata']['iterations']
    from vs2_1_run_plssvd_postprocess import Moments
    stats={}
    times=None
    for label,name in [('Baseline','none'),('Phase null',perm+'__phase')]:
        snapshot=snapshot_path(root/name,prepared_components)
        meta=json.loads((snapshot/'manifest.json').read_text())
        with np.load(snapshot/'arrays.npz') as z:
            axis=z['times']
        if times is not None and not np.array_equal(times,axis):
            raise ValueError('Baseline and null time axes differ.')
        times=axis
        moments={m:Moments() for m in ('ieeg','meg')}
        selected_ids = comparison['metadata'].get('observed_iterations',ids) if name == 'none' else ids
        for iteration in selected_ids:
            totals={}
            for fold in range(meta['options']['repeats']):
                from vs2_1_utils_plssvd_eval import _saved_scores
                child=root/name/f'iteration_{iteration:03d}'
                with _saved_scores(child,fold) as z:
                    train_ieeg=z['train_ieeg'][:,:n_components]
                    signs=np.sign(train_ieeg[np.argmax(abs(train_ieeg),axis=0),np.arange(n_components)])
                    signs[signs==0]=1
                    for modality in moments:
                        sd=z[f'train_{modality}'][:,:n_components].std(0)
                        values=z[f'{partition}_{modality}'][:,:n_components]*signs/np.where(sd>0,sd,1.)
                        if values.shape!=(len(times),n_components) or not np.isfinite(values).all():
                            raise ValueError(f'Invalid saved scores: {child}, fold {fold}')
                        totals[modality]=totals.get(modality,0)+values
            for modality in moments:
                moments[modality].add(totals[modality]/meta['options']['repeats'])
        for modality,stat in moments.items():stats[label,modality]=stat.arrays()[:2]
    fig,axes=plt.subplots(n_components,2,figsize=(13,2.8*n_components),squeeze=False,layout='constrained')
    for pc in range(n_components):
        for col,modality in enumerate(('ieeg','meg')):
            ax=axes[pc,col]
            for label,color in [('Baseline','tab:blue'),('Phase null','tab:orange')]:
                mean,sd=stats[label,modality]
                ax.plot(times,mean[:,pc],color=color,label=label)
                if len(ids)>1:ax.fill_between(times,mean[:,pc]-sd[:,pc],mean[:,pc]+sd[:,pc],color=color,alpha=.18)
            ax.set(title=f'{modality} · component {pc+1}',xlabel='Time (s)',ylabel='Score / training SD')
            if pc==0:ax.legend()
    fig.suptitle(f'{perm} phase null vs baseline · {partition} · {len(ids)} matched iterations\n'
                 'Fold means, then mean ± SD across iterations; training sign orientation; no component matching')
    return fig
