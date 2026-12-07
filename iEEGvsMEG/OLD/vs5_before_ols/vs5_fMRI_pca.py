"""Chunked PCA for every selected preparation, condition mode and construction."""
import warnings
import numpy as np
from scipy.linalg import eigh


def fit_pca(folder, chunks, model, lags, n_trials, params):
    """Exact observation-Gram PCA over participant-concatenated voxel features."""
    folder.mkdir(parents=True, exist_ok=True)
    mode = params['condition_mode']
    n = n_trials*len(lags)*(1 if mode=='average' else 2)
    if 5*n*n*8/2**30 > params['max_gram_gib']:
        raise MemoryError('PCA observation-Gram budget exceeded.')
    gram = np.zeros((n,n))
    n_features = 0
    for start,stop,x,_,_ in chunks():
        x -= x.mean(axis=0)
        gram += x@x.T
        n_features = stop
    total = float(np.trace(gram))
    if total <= 0:
        raise ValueError(f'{model}: no variance for PCA.')
    scale = np.sqrt((n-1)/total) if params['block_scaling'] else 1.
    eigenvalues,u = eigh(gram*scale**2)
    order = np.argsort(eigenvalues)[::-1]
    eigenvalues,u = np.maximum(eigenvalues[order],0),u[:,order]
    keep = eigenvalues > eigenvalues[0]*np.finfo(float).eps*max(n,n_features)
    rank = int(keep.sum())
    k = min(params['n_components'], rank)
    if not k:
        raise ValueError(f'{model}: no nonzero components.')
    if k < params['n_components']:
        warnings.warn(f'{model}: only {k} supported components.')
    u_all=u
    singular = np.sqrt(eigenvalues[:k]); u=u[:,:k]
    scores = u*singular
    weights = np.lib.format.open_memmap(folder/'weights.npy', mode='w+', dtype=np.float32,shape=(n_features,k))
    means = np.lib.format.open_memmap(folder/'feature_means.npy', mode='w+', dtype=np.float64, shape=(n_features,))
    snr = np.full((2,n_features),np.nan,dtype=np.float32)
    conditions = np.zeros((2,n_trials,len(lags),k))
    for start,stop,x,old,new in chunks():
        from vs5_fMRI_construct import trial_snr
        ratio,signal,noise = trial_snr(np.stack([old,new]))
        snr[:,start:stop]=ratio
        mean = x.mean(axis=0)
        means[start:stop] = mean
        x -= mean
        w = (x*scale).T@u/singular
        weights[start:stop] = w
        conditions[0] += ((old-mean)@w)*scale
        conditions[1] += ((new-mean)@w)*scale
    reproduced = conditions.mean(axis=0).reshape(n,k) if mode=='average' else conditions.reshape(n,k)
    if not np.allclose(reproduced,scores,rtol=1e-6,atol=max(1e-7, np.max(np.abs(conditions))*np.sqrt(np.finfo(float).eps))):
        raise ValueError('Condition projections do not reproduce the fitted PCA scores.')
    # One shared orientation per component; signs have no physiological meaning.
    extreme = np.zeros(k)
    for start in range(0,n_features,params['feature_chunk']):
        w = weights[start:start+params['feature_chunk']]
        candidate = w[np.argmax(np.abs(w),axis=0),np.arange(k)]
        replace = np.abs(candidate)>np.abs(extreme);extreme[replace]=candidate[replace]
    signs=np.where(extreme<0,-1.,1.)
    for start in range(0,n_features,params['feature_chunk']):
        weights[start:start+params['feature_chunk']] *= signs
    weights.flush(); means.flush()
    np.savez_compressed(folder/'snr.npz',snr=snr,condition_labels=['old','new'],n_trials=n_trials,definition='Var_l(mean_r B) / mean_l Var_r B; ddof=1; not noise-bias corrected')
    comparison_k=min(params.get('comparison_components',10),rank)
    np.savez_compressed(folder/'pca.npz', scores=scores*signs, condition_scores=conditions*signs,
                        condition_mean_scores=conditions.mean(axis=1)*signs, condition_labels=['old','new'],
                        lags=lags, comparison_basis=u_all[:,:comparison_k], spectrum=eigenvalues/(n-1), explained_variance_ratio=eigenvalues[:k]/(total*scale**2),
                        explained_variance=eigenvalues[:k]/(n-1), dataset_scale=scale,
                        n_features=n_features,n_observations=n,n_trials_per_condition=n_trials,
                        condition_mode=mode, rank=rank,
                        effective_dimensionality=total**2/float(np.sum(gram**2)))
    return dict(model=model,n_components=k,n_features=n_features,n_observations=n,rank=rank)

