"""Logistic-regression baseline on the prepared TCGA data.

Same protocol as main_eval.py: train on (a fraction of) the train split, choose the
hyper-parameter C on the validation split, evaluate once on the test split.
The label subsets are the ones used by the HYSP feeder (`stratified_subset`, same seeds).

Usage (from the HYSP folder, after tools/prepare_tcga.py):
    python tools/tcga_baseline.py                                   # all labels, C = 1, detailed report
    python tools/tcga_baseline.py --label_fraction 0.01 --subset_seed 1 \
        --C 0.01 0.1 1 10 --out results/tcga/baselines/logreg_1pct_seed1.json
"""
import argparse
import json
import pickle
import sys
from collections import Counter
from pathlib import Path

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, f1_score

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.feeder.tcga_feeder import stratified_subset  # noqa: E402


def load(data_dir, split):
    X = np.load(data_dir / f'{split}_data.npy')
    with open(data_dir / f'{split}_label.pkl', 'rb') as f:
        _, y = pickle.load(f)
    return X, np.array(y)


def scores(y, pred):
    return accuracy_score(y, pred), f1_score(y, pred, average='macro')


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--data', default='data/cancer/processed')
    p.add_argument('--C', type=float, nargs='+', default=[1.0],
                   help='one or several values; the best one on the validation split is kept')
    p.add_argument('--label_fraction', type=float, default=None, help='e.g. 0.1 or 0.01 ; default: all')
    p.add_argument('--subset_seed', type=int, default=0)
    p.add_argument('--out', default=None, help='write the results to this JSON file')
    p.add_argument('--report', action='store_true', help='per-class report and confusions on the test set')
    args = p.parse_args()
    data_dir = Path(args.data)

    classes = [line.split('\t')[1] for line in (data_dir / 'classes.txt').read_text().splitlines()]
    Xtr, ytr = load(data_dir, 'train')
    Xva, yva = load(data_dir, 'val')
    Xte, yte = load(data_dir, 'test')
    if args.label_fraction is not None and args.label_fraction < 1:
        keep = stratified_subset(ytr, args.label_fraction, args.subset_seed)
        Xtr, ytr = Xtr[keep], ytr[keep]

    print(f'Logistic regression on {Xtr.shape[0]} samples x {Xtr.shape[1]} genes '
          f'(label_fraction={args.label_fraction}, seed={args.subset_seed})')
    best = None
    for C in args.C:
        clf = LogisticRegression(C=C, max_iter=2000)
        clf.fit(Xtr, ytr)
        va_acc, va_f1 = scores(yva, clf.predict(Xva))
        print(f'  C={C:<8g} val accuracy {va_acc:.4f}   macro-F1 {va_f1:.4f}')
        if best is None or va_acc > best[1]:
            best = (C, va_acc, va_f1, clf)
    C, va_acc, va_f1, clf = best

    pred = clf.predict(Xte)
    te_acc, te_f1 = scores(yte, pred)
    print(f'  best C={C:g} -> test accuracy {te_acc:.4f}   macro-F1 {te_f1:.4f}')

    if args.out:
        res = {'method': 'logreg', 'label_fraction': args.label_fraction, 'subset_seed': args.subset_seed,
               'train_samples': int(len(ytr)), 'C': C,
               'best_val_top1_acc': round(va_acc * 100, 2), 'val_macro_f1': round(va_f1, 4),
               'test_top1_acc': round(te_acc * 100, 2), 'test_macro_f1': round(te_f1, 4),
               'test_samples': int(len(yte))}
        Path(args.out).parent.mkdir(parents=True, exist_ok=True)
        Path(args.out).write_text(json.dumps(res, indent=2))
        print(f'  saved to {args.out}')

    if args.report or args.label_fraction is None and len(args.C) == 1 and not args.out:
        print('\nPer-class results on the test set:')
        print(classification_report(yte, pred, labels=range(len(classes)), target_names=classes,
                                    digits=3, zero_division=0))
        cm = confusion_matrix(yte, pred, labels=range(len(classes)))
        np.fill_diagonal(cm, 0)
        pairs = Counter({(classes[i], classes[j]): cm[i, j]
                         for i in range(len(classes)) for j in range(len(classes)) if cm[i, j] > 0})
        print('Most frequent confusions on the test set (true -> predicted : count):')
        for (t, pr), n in pairs.most_common(10):
            print(f'  {t:10s} -> {pr:10s} : {n}')


if __name__ == '__main__':
    main()
