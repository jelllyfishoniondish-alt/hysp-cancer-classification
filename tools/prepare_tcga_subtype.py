"""Build the TCGA *subtype* task from the data prepared by tools/prepare_tcga.py.

One global classifier over the molecular subtypes of all cancers (e.g. BRCA.LumA, KIRC.1, GI.CIN).
The rows, genes, z-scoring and patient split are those of the cancer_type task, so that the same
pre-trained HYSP encoder (pre-trained on the train split without labels) is evaluated on both tasks.
No new split: re-splitting would put samples seen during pre-training in the test set.

Kept samples: tumours whose subtype is known, i.e. not
  - Normal tissue (no subtype),
  - cancers without subtype labels (OV, CESC, SARC: subtype empty for every sample),
  - unknown subtypes '<CANCER>.NA' and '<CANCER>.-'.
Kept classes: at least --min_total samples overall AND at least --min_eval samples in val and in test
(the split was stratified on cancer_type, not on subtype, so a few subtypes are nearly absent
from val/test and could not be measured).

Usage:
    python tools/prepare_tcga_subtype.py      # -> data/cancer/processed_subtype/
"""
import argparse
import pickle
from pathlib import Path

import numpy as np
import pandas as pd


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument('--src', default='data/cancer/processed')
    p.add_argument('--out', default='data/cancer/processed_subtype')
    p.add_argument('--min_total', type=int, default=20)
    p.add_argument('--min_eval', type=int, default=3)
    return p.parse_args()


def main():
    args = parse_args()
    src, out = Path(args.src), Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    meta = pd.read_csv(src / 'metadata.csv')

    st = meta['subtype'].fillna('')
    ok = (meta['cancer_type'] != 'Normal') & (st != '') & ~st.str.endswith('.NA') & ~st.str.endswith('.-')
    print(f'[1] tumours with a known subtype: {ok.sum()} / {len(meta)}')
    print('    cancers without any subtype:',
          sorted(set(meta.cancer_type[meta.cancer_type != 'Normal']) - set(meta.cancer_type[ok])))

    sub = meta[ok]
    counts = pd.crosstab(sub['subtype'], sub['split'])
    total = counts.sum(axis=1)
    keep_cls = counts.index[(total >= args.min_total) & (counts['val'] >= args.min_eval)
                            & (counts['test'] >= args.min_eval)]
    dropped = counts.drop(index=keep_cls)
    print(f'[2] classes kept: {len(keep_cls)} / {len(counts)} ; dropped (train/val/test):')
    for name, r in dropped.iterrows():
        print(f'      {name:28s} {r["train"]:4d} {r["val"]:4d} {r["test"]:4d}')

    classes = sorted(keep_cls)
    cls_idx = {c: i for i, c in enumerate(classes)}
    meta['subtype_label'] = meta['subtype'].map(cls_idx).where(ok, np.nan)
    kept = meta[meta['subtype_label'].notna()]

    print('[3] writing', out)
    for split in ('train', 'val', 'test'):
        X = np.load(src / f'{split}_data.npy', mmap_mode='r')
        with open(src / f'{split}_label.pkl', 'rb') as f:
            names, _ = pickle.load(f)
        pos = {n: i for i, n in enumerate(names)}
        rows = kept[kept['split'] == split]
        idx = np.array([pos[c] for c in rows['caseID']])
        Xs = np.asarray(X[idx], dtype=np.float32)
        ys = rows['subtype_label'].astype(int).tolist()
        assert np.isfinite(Xs).all()
        np.save(out / f'{split}_data.npy', Xs)
        with open(out / f'{split}_label.pkl', 'wb') as f:
            pickle.dump((rows['caseID'].tolist(), ys), f)
        print(f'    {split:5s}: {len(ys)} samples, {len(set(ys))} classes')

    # checks: no patient shared between splits, every class present in every split
    pats = {s: set(kept.patient[kept.split == s]) for s in ('train', 'val', 'test')}
    assert not (pats['train'] & pats['val'] or pats['train'] & pats['test'] or pats['val'] & pats['test'])
    assert (pd.crosstab(kept['subtype_label'], kept['split']) > 0).all().all()

    (out / 'classes.txt').write_text(''.join(f'{i}\t{c}\n' for i, c in enumerate(classes)))
    kept.drop(columns='label').rename(columns={'subtype_label': 'label'}).to_csv(out / 'metadata.csv', index=False)
    for f in ('genes.txt', 'preprocess_stats.npz'):
        if (src / f).exists():
            (out / f).write_bytes((src / f).read_bytes())
    print('[4] done: classes.txt, metadata.csv, genes.txt, preprocess_stats.npz')


if __name__ == '__main__':
    main()
