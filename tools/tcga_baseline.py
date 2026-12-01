"""Quick sanity-check baseline on the prepared TCGA data: logistic regression.

Usage (from the HYSP folder, after tools/prepare_tcga.py):
    python tools/tcga_baseline.py
"""
import argparse
import pickle
from collections import Counter
from pathlib import Path

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, f1_score


def load(data_dir, split):
    X = np.load(data_dir / f'{split}_data.npy')
    with open(data_dir / f'{split}_label.pkl', 'rb') as f:
        _, y = pickle.load(f)
    return X, np.array(y)


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--data', default='data/cancer/processed')
    p.add_argument('--C', type=float, default=1.0)
    args = p.parse_args()
    data_dir = Path(args.data)

    classes = [line.split('\t')[1] for line in (data_dir / 'classes.txt').read_text().splitlines()]
    Xtr, ytr = load(data_dir, 'train')
    Xva, yva = load(data_dir, 'val')
    Xte, yte = load(data_dir, 'test')

    print(f'Training logistic regression on {Xtr.shape[0]} samples x {Xtr.shape[1]} genes...')
    clf = LogisticRegression(C=args.C, max_iter=2000)
    clf.fit(Xtr, ytr)

    for name, X, y in [('train', Xtr, ytr), ('val', Xva, yva), ('test', Xte, yte)]:
        pred = clf.predict(X)
        print(f'  {name:5s}: accuracy {accuracy_score(y, pred):.4f}   '
              f'macro-F1 {f1_score(y, pred, average="macro"):.4f}')

    pred = clf.predict(Xte)
    print('\nPer-class results on the test set:')
    print(classification_report(yte, pred, target_names=classes, digits=3))

    cm = confusion_matrix(yte, pred)
    np.fill_diagonal(cm, 0)
    pairs = Counter({(classes[i], classes[j]): cm[i, j]
                     for i in range(len(classes)) for j in range(len(classes)) if cm[i, j] > 0})
    print('Most frequent confusions on the test set (true -> predicted : count):')
    for (t, pr), n in pairs.most_common(10):
        print(f'  {t:10s} -> {pr:10s} : {n}')


if __name__ == '__main__':
    main()
