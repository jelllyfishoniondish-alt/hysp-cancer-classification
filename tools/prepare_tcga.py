"""Prepare the TCGA gene-expression dataset for HYSP.

Steps
1. Match expression samples to labels (via the mRNA_coding aliquot ID in `cases`).
2. Use `cancer_type` (19 classes, incl. Normal) as the main target.
3. log2(x + 1) transform.
4. Split by patient into train / val / test (~70 / 15 / 15), stratified by class.
5. Gene filtering on the training set only: drop near-silent genes, keep the
   top-N most variable genes.
6. Z-score standardisation with training-set mean / std.
7. Save in the HYSP format (.npy data + .pkl (sample_names, labels)) plus metadata.
8. Sanity checks.

Usage (from the HYSP folder):
    python tools/prepare_tcga.py
"""
import argparse
import pickle
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq
from sklearn.model_selection import StratifiedGroupKFold


def parse_args():
    p = argparse.ArgumentParser(description='Prepare TCGA expression data for HYSP')
    p.add_argument('--expr', default='data/cancer/mRNA_coding.omics.parquet')
    p.add_argument('--labels', default='data/cancer/label.parquet')
    p.add_argument('--out', default='data/cancer/processed')
    p.add_argument('--n_genes', type=int, default=5000)
    p.add_argument('--min_expr', type=float, default=1.0,
                   help='log2(x+1) value under which a gene counts as "not expressed"')
    p.add_argument('--max_silent_frac', type=float, default=0.9,
                   help='drop genes not expressed in more than this fraction of train samples')
    p.add_argument('--seed', type=int, default=42)
    return p.parse_args()


def mrna_coding_id(cases):
    parts = cases.split('|')
    return dict(zip(parts[0::2], parts[1::2])).get('mRNA_coding')


def load_and_match(expr_path, label_path):
    print('[1] Loading data...')
    table = pq.read_table(expr_path)
    case_ids = table.column('caseID').to_pylist()
    genes = [c for c in table.column_names if c != 'caseID']
    X = table.drop(['caseID']).to_pandas().to_numpy(dtype=np.float32)
    del table
    print(f'    expression: {X.shape[0]} samples x {X.shape[1]} genes')

    labels = pd.read_parquet(label_path)
    labels['caseID'] = labels['cases'].map(mrna_coding_id)
    labels = labels.drop_duplicates('caseID').set_index('caseID')

    missing = [c for c in case_ids if c not in labels.index]
    if missing:
        raise ValueError(f'{len(missing)} expression samples have no label, e.g. {missing[:3]}')
    meta = labels.loc[case_ids].reset_index()
    print(f'    matched {len(meta)} / {len(case_ids)} samples to labels')
    return X, genes, meta


def split_by_patient(y, groups, seed):
    """~70/15/15 split with no patient shared between splits, stratified by class."""
    idx = np.arange(len(y))

    # test: 1 fold out of 7 (~14.3%)
    sgkf = StratifiedGroupKFold(n_splits=7, shuffle=True, random_state=seed)
    rest, test = next(sgkf.split(idx, y, groups))

    # val: 1 fold out of 6 of the rest (~14.3% of total)
    sgkf = StratifiedGroupKFold(n_splits=6, shuffle=True, random_state=seed)
    tr, va = next(sgkf.split(rest, y[rest], groups[rest]))
    return rest[tr], rest[va], test


def main():
    args = parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    X, genes, meta = load_and_match(args.expr, args.labels)

    # [2] target
    classes = sorted(meta['cancer_type'].unique())
    class_to_idx = {c: i for i, c in enumerate(classes)}
    y = meta['cancer_type'].map(class_to_idx).to_numpy()
    print(f'[2] Target: cancer_type, {len(classes)} classes')

    # [3] log transform (in place to save memory)
    print('[3] log2(x + 1) transform...')
    np.log2(X + 1, out=X)

    # [4] patient-level split
    print('[4] Splitting by patient...')
    groups = meta['patient'].to_numpy()
    tr, va, te = split_by_patient(y, groups, args.seed)
    split = np.empty(len(y), dtype=object)
    split[tr], split[va], split[te] = 'train', 'val', 'test'
    meta['split'] = split
    meta['label'] = y
    for name, ix in [('train', tr), ('val', va), ('test', te)]:
        print(f'    {name:5s}: {len(ix):5d} samples ({len(ix) / len(y):.1%}), '
              f'{len(set(groups[ix]))} patients')

    # [5] gene filtering on train only
    print('[5] Selecting genes (train set only)...')
    Xtr = X[tr]
    silent_frac = (Xtr < args.min_expr).mean(axis=0)
    keep = silent_frac <= args.max_silent_frac
    print(f'    dropped {(~keep).sum()} near-silent genes, {keep.sum()} remain')
    var = Xtr.var(axis=0)
    var[~keep] = -1
    n_genes = min(args.n_genes, int(keep.sum()))
    sel = np.sort(np.argsort(var)[::-1][:n_genes])
    print(f'    kept top {n_genes} most variable genes')
    X = X[:, sel]
    genes = [genes[i] for i in sel]
    del Xtr

    # [6] standardisation with train stats
    print('[6] Standardising with train mean / std...')
    mean = X[tr].mean(axis=0)
    std = X[tr].std(axis=0)
    std = np.where(std < 1e-6, 1.0, std).astype(np.float32)
    X = ((X - mean) / std).astype(np.float32)

    # [7] save
    print(f'[7] Saving to {out}/ ...')
    case_ids = meta['caseID'].to_numpy()
    for name, ix in [('train', tr), ('val', va), ('test', te)]:
        np.save(out / f'{name}_data.npy', X[ix])
        with open(out / f'{name}_label.pkl', 'wb') as f:
            pickle.dump((list(case_ids[ix]), [int(v) for v in y[ix]]), f)

    meta_cols = ['caseID', 'sampleID', 'patient', 'split', 'label', 'cancer_type', 'sample_type',
                 'subtype', 'survival', 'vital_status', 'surv_class']
    meta[meta_cols].to_csv(out / 'metadata.csv', index=False)
    (out / 'genes.txt').write_text('\n'.join(genes) + '\n')
    (out / 'classes.txt').write_text('\n'.join(f'{i}\t{c}' for i, c in enumerate(classes)) + '\n')
    np.savez(out / 'preprocess_stats.npz', mean=mean, std=std, genes=np.array(genes),
             n_genes=n_genes, min_expr=args.min_expr, max_silent_frac=args.max_silent_frac,
             seed=args.seed)

    # [8] sanity checks
    print('[8] Sanity checks...')
    p_tr, p_va, p_te = set(groups[tr]), set(groups[va]), set(groups[te])
    assert not (p_tr & p_va) and not (p_tr & p_te) and not (p_va & p_te), 'patient leakage!'
    assert np.isfinite(X).all(), 'NaN / inf in data'
    assert len(tr) + len(va) + len(te) == len(y)
    print('    no patient shared between splits: OK')
    print('    no NaN / inf: OK')
    print(f'    train data mean {X[tr].mean():.3f}, std {X[tr].std():.3f} (expected ~0, ~1)')

    counts = pd.crosstab(meta['cancer_type'], meta['split'])[['train', 'val', 'test']]
    counts.loc['TOTAL'] = counts.sum()
    print('\n    Samples per class and split:')
    print(counts.to_string())
    print('\nDone.')


if __name__ == '__main__':
    main()
