"""Summarize trial correlations and optionally match spatial PCs across groups.

Run from the project root: python iEEGvsMEG/vs5_fMRI_corr.py
Only correlation summaries run by default. Uncomment the matching call in main
to enable constrained complete-linkage clustering. Neither step changes PCA data
or its manifest. Component numbers in CSV outputs are one-based.
"""
import argparse
import heapq
import json
from pathlib import Path

import numpy as np
import pandas as pd

from vs0_utils_pairing import PAIRING_IDS


def summarize_correlations(output_root, groups=PAIRING_IDS):
    """Save/return one DataFrame per group: components, pearson_score, n_valid_pairs.

    Arithmetic mean r over the strict upper triangle, pooling conditions and
    participants. Nonfinite pairs are excluded; no valid pairs gives NaN.
    Memory mapping and row-wise reduction avoid copying a full trial matrix.
    The producer's correlation index is authoritative for chunk completeness.
    Existing summary CSVs are loaded unchanged, without recomputing correlations.
    """
    output_root = Path(output_root)
    summaries = {}
    for group in groups:
        folder = output_root / group
        summary_path = folder / 'component_correlations.csv'
        if summary_path.exists():
            summaries[group] = pd.read_csv(summary_path)
            print(f'{group}: using existing component correlations.', flush=True)
            continue
        index = json.loads((folder / 'correlations.json').read_text())
        k, nt, nt_again = index['shape']
        if nt != nt_again or k < 1:
            raise ValueError(f'{group}: invalid correlation dimensions.')
        rows, seen = [], set()
        for chunk in index['chunks']:
            start, stop = chunk['component_start'], chunk['component_stop']
            if not 0 <= start < stop <= k or seen.intersection(range(start, stop)):
                raise ValueError(f'{group}: invalid or overlapping component chunks.')
            data = np.load(folder / chunk['path'], mmap_mode='r', allow_pickle=False)
            if data.shape != (stop-start, nt, nt):
                raise ValueError(f'{group}: incorrect shape for {chunk["path"]}.')
            for local, component in enumerate(range(start, stop)):
                total, count = 0.0, 0
                for trial in range(nt-1):
                    values = data[local, trial, trial+1:]
                    finite = np.isfinite(values)
                    total += np.sum(values[finite], dtype=np.float64)
                    count += int(finite.sum())
                rows.append((component+1, total/count if count else np.nan, count))
            seen.update(range(start, stop))
            del data
        if seen != set(range(k)):
            raise ValueError(f'{group}: missing component chunks.')
        table = pd.DataFrame(rows, columns=['components', 'pearson_score', 'n_valid_pairs'])
        table = table.sort_values('components').reset_index(drop=True)
        table.to_csv(summary_path, index=False)
        summaries[group] = table
        print(f'{group}: saved {len(table)} component correlations.', flush=True)
    return summaries


def match_components(output_root, groups=PAIRING_IDS, sync_threshold=0.7,
                     spatial_threshold=0.7):
    """Match selected PCs without a reference, retaining unmatched singletons.

    Similarity is absolute Pearson r of spatial weights on the intersection of
    voxel identities across all requested groups (which must share an MNI grid).
    Greedy complete linkage merges the most similar eligible clusters, requiring
    every cross-cluster pair to meet the spatial threshold and at most one PC
    per group. Ties use lexical group/component ordering for reproducibility.
    Constant maps cannot match, but remain singleton rows. Every selected PC
    appears exactly once. Rows descend by summed explained-variance ratios;
    this sum is a ranking score, not pooled variance explained.

    Returns/saves a nullable-integer matrix with one column per group. A JSON
    sidecar records thresholds, ranking scores, and the common voxel count.
    Spatial similarities require O(M**2) memory for M selected components.
    """
    for name, value in [('sync', sync_threshold), ('spatial', spatial_threshold)]:
        if not np.isfinite(value) or not 0 <= value <= 1:
            raise ValueError(f'{name} threshold must be finite and in [0, 1].')
    groups = list(groups)
    if not groups or len(set(groups)) != len(groups):
        raise ValueError('Provide nonempty, unique groups.')
    root = Path(output_root)
    metadata, selected, variances = {}, {}, {}
    common, grid = None, None
    for group in sorted(groups):
        folder = root / group
        features = pd.read_csv(folder / 'features.csv')
        voxels = pd.Index(features.voxel_index)
        if voxels.has_duplicates:
            raise ValueError(f'{group}: duplicate voxel identities.')
        metadata[group] = voxels
        common = voxels.to_numpy() if common is None else np.intersect1d(common, voxels)
        with np.load(folder / 'spatial.npz', allow_pickle=False) as spatial:
            current = (spatial['shape'], spatial['affine'])
            if grid is not None and (not np.array_equal(grid[0], current[0])
                                    or not np.allclose(grid[1], current[1])):
                raise ValueError('Groups have different spatial grids.')
            grid = current
        table = pd.read_csv(folder / 'component_correlations.csv')
        with np.load(folder / 'pca.npz', allow_pickle=False) as pca:
            variances[group] = pca['explained_variance_ratio']
        ids = table.components.to_numpy()
        if (not np.isfinite(ids).all() or not np.equal(ids, np.floor(ids)).all()
                or set(ids) != set(range(1, len(variances[group])+1))
                or len(ids) != len(set(ids))):
            raise ValueError(f'{group}: summary must cover each retained PC exactly once.')
        selected[group] = sorted(table.loc[
            np.isfinite(table.pearson_score) & (table.pearson_score >= sync_threshold),
            'components'].astype(int))
    if len(common) < 3:
        raise ValueError('Spatial correlations require at least three common voxels.')
    common = np.sort(common)
    nodes, maps, variance = [], [], []
    for group in sorted(groups):
        weights = np.load(root / group / 'weights.npy', mmap_mode='r', allow_pickle=False)
        if weights.shape != (len(metadata[group]), len(variances[group])):
            raise ValueError(f'{group}: weights and PCA metadata disagree.')
        indices = metadata[group].get_indexer(common)
        for pc in selected[group]:
            vector = np.array(weights[indices, pc-1], dtype=np.float64)
            scale = np.max(np.abs(vector))
            vector -= vector.mean()
            norm = np.linalg.norm(vector)
            valid = np.isfinite(norm) and norm > np.finfo(float).eps * len(vector) * scale
            maps.append(vector/norm if valid else np.full(len(vector), np.nan))
            nodes.append((group, pc))
            value = float(variances[group][pc-1])
            if not np.isfinite(value) or value < 0:
                raise ValueError(f'{group}: invalid explained-variance ratio.')
            variance.append(value)
        del weights

    clusters = {i: [i] for i in range(len(nodes))}
    owners = {i: {nodes[i][0]} for i in clusters}
    similarities, queue = {}, []
    if maps:
        normalized = np.stack(maps)
        similarity = np.clip(np.abs(normalized @ normalized.T), 0, 1)
        for i in clusters:
            for j in range(i+1, len(nodes)):
                score = similarity[i, j]
                if owners[i].isdisjoint(owners[j]) and np.isfinite(score) and score >= spatial_threshold:
                    similarities[i, j] = float(score)
                    heapq.heappush(queue, (-float(score), i, j))
        del normalized, similarity
    next_id = len(nodes)
    while queue:
        _, a, b = heapq.heappop(queue)
        if a not in clusters or b not in clusters:
            continue
        members = sorted(clusters.pop(a) + clusters.pop(b))
        group_set = owners.pop(a) | owners.pop(b)
        # Complete linkage: every previous cross-pair must qualify. The new
        # cluster similarity is the smaller of the two previous similarities.
        for other in clusters:
            sa = similarities.get(tuple(sorted((a, other))))
            sb = similarities.get(tuple(sorted((b, other))))
            if sa is not None and sb is not None and group_set.isdisjoint(owners[other]):
                score = min(sa, sb)
                similarities[other, next_id] = score
                heapq.heappush(queue, (-score, other, next_id))
        clusters[next_id], owners[next_id] = members, group_set
        next_id += 1
    ordered = sorted(clusters.values(), key=lambda members: (
        -sum(variance[i] for i in members), tuple(nodes[i] for i in members)))
    matrix = pd.DataFrame([{nodes[i][0]: nodes[i][1] for i in members}
                           for members in ordered], columns=groups).astype('Int64')
    # Keep at least two decimals without rounding distinct thresholds together.
    def label(value):
        whole, _, fraction = str(float(value)).partition('.')
        return whole + '.' + fraction.ljust(2, '0')
    stem = f'component_matches_sync-{label(sync_threshold)}_spatial-{label(spatial_threshold)}'
    matrix.to_csv(root / f'{stem}.csv', index=False)
    (root / f'{stem}.json').write_text(json.dumps({
        'sync_threshold': sync_threshold, 'spatial_threshold': spatial_threshold,
        'method': 'greedy constrained complete linkage; absolute spatial Pearson r',
        'component_indexing': 'one-based; empty CSV entries indicate absent groups',
        'common_voxel_count': len(common),
        'row_summed_explained_variance_ratio': [sum(variance[i] for i in row) for row in ordered],
    }, indent=2) + '\n')
    print(f'Saved {len(matrix)} matched sets (including singletons) to {stem}.csv.', flush=True)
    return matrix


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, default=Path(__file__).resolve().parent / 'out/vs5_fMRI_final')
    parser.add_argument('--groups', nargs='+', choices=PAIRING_IDS, default=list(PAIRING_IDS))
    parser.add_argument('--sync-threshold', type=float, default=0.7)
    parser.add_argument('--spatial-threshold', type=float, default=0.7)
    args = parser.parse_args(argv)
    if len(set(args.groups)) != len(args.groups):
        parser.error('Duplicate groups.')
    for value in (args.sync_threshold, args.spatial_threshold):
        if not np.isfinite(value) or not 0 <= value <= 1:
            parser.error('Thresholds must be finite and in [0, 1].')
    summarize_correlations(args.output, args.groups)
    # Enable spatial matching after inspecting the correlation summaries:
    # match_components(args.output, args.groups, args.sync_threshold, args.spatial_threshold)


if __name__ == '__main__':
    main()
