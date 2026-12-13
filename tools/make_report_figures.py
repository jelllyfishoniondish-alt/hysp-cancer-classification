"""Figures du rapport (parties C et D), style homogène, à partir des fichiers existants.

  fig_pretrain.png     courbes de pré-entraînement (metrics.csv des 4 modèles)
  fig_1pct.png         résultats à 1 % d'étiquettes, par tirage (results/*.csv)
  fig_incertitude.png  ROC rayon / softmax et distribution de u (checkpoints + logits de la sonde)
  fig_tsne.png         t-SNE des représentations de test (PCA 50 pour les gènes, perplexité 30,
                       init. PCA, graine 0 : mêmes paramètres que tools/analyze_tcga.py)

Usage : python tools/make_report_figures.py [--skip_tsne]
"""
import os
os.environ.setdefault('OMP_NUM_THREADS', '1')
import argparse  # noqa: E402
import sys  # noqa: E402
from pathlib import Path  # noqa: E402

import matplotlib  # noqa: E402
matplotlib.use('Agg')
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from scipy.special import softmax  # noqa: E402
from sklearn.decomposition import PCA  # noqa: E402
from sklearn.manifold import TSNE  # noqa: E402
from sklearn.metrics import roc_curve, roc_auc_score  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from analyze_report_cd import load_model, features, load_split, radius, ROOT, DATA  # noqa: E402

OUT = Path('results/figures/report')
COL = {'hysp': '#4c3c9c', 'euclid': '#2e8b57', 'nofix': '#d55e00', 'hysp_scale01': '#b8860b',
       'mlp': '#7f7f7f', 'logreg': '#000000'}
LAB = {'hysp': r'HYSP ($\alpha=0{,}05$)', 'euclid': 'Euclid', 'nofix': 'Nofix (sans correction)',
       'hysp_scale01': r'HYSP ($\alpha=0{,}1$)'}
plt.rcParams.update({'font.size': 9, 'axes.titlesize': 9.5, 'legend.fontsize': 8,
                     'axes.spines.top': False, 'axes.spines.right': False})


def fr(x, _=None):
    return f'{x:g}'.replace('.', ',')


def fig_pretrain():
    curves = {}
    for m in ('hysp', 'hysp_scale01', 'euclid', 'nofix'):
        df = pd.read_csv(ROOT / m / 'pretrain' / 'logs' / 'version_0' / 'metrics.csv')
        curves[m] = df[df['train/loss'].notna()].groupby('epoch').first()
    fig, axes = plt.subplots(2, 2, figsize=(7.2, 5.0))
    panels = [('train/norm_x', r'(a) Norme $\|\mathbf{q}\|$ avant $\exp_0$', None),
              ('train/loss_hyp', '(b) Perte de Poincaré (échelle log.)', 'log'),
              ('train/boundary_frac', r'(c) Part des points au bord ($1-r<10^{-4}$)', None),
              ('train/radius_std', r'(d) Écart-type des rayons $r$', None)]
    for ax, (col, title, scale) in zip(axes.flat, panels):
        ax.axvspan(50, 99, color='0.92', lw=0)
        for m, d in curves.items():
            if col not in d or (col == 'train/loss_hyp' and m == 'euclid'):
                continue
            y = d[col]
            if col == 'train/loss_hyp':
                y = y[d.index >= 50]
            ax.plot(y.index, y.values, color=COL[m], lw=1.3, label=LAB[m])
        if scale:
            ax.set_yscale(scale)
        ax.set_title(title, loc='left')
        ax.set_xlim(0, 200)
        ax.axvline(88, color=COL['nofix'], lw=0.6, ls=':')
        ax.yaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(fr))
    for ax in axes[1]:
        ax.set_xlabel('époque')
    axes[0, 0].text(53, 50, 'transition\ncosinus → Poincaré', fontsize=7, color='0.35', va='top')
    h, lab = axes[0, 0].get_legend_handles_labels()
    fig.legend(h, lab, loc='lower center', ncol=4, frameon=False, bbox_to_anchor=(0.5, -0.01))
    fig.tight_layout(rect=(0, 0.05, 1, 1))
    fig.savefig(OUT / 'fig_pretrain.png', dpi=220)
    plt.close(fig)


def fig_1pct():
    methods = [('hysp_semi', 'HYSP affiné', 'hysp'), ('hysp_linear', 'HYSP gelé', 'hysp'),
               ('euclid_semi', 'Euclid affiné', 'euclid'), ('euclid_linear', 'Euclid gelé', 'euclid'),
               ('nofix_semi', 'Nofix affiné', 'nofix'),
               ('mlp_supervised_scratch', 'MLP de zéro', 'mlp'), ('logreg', 'Régr. logistique', 'logreg')]
    fig, axes = plt.subplots(1, 4, figsize=(7.2, 2.7), sharey=True)
    for j, (pre, title) in enumerate((('tcga', 'Types de cancer'), ('tcga-subtype', 'Sous-types'))):
        df = pd.concat([pd.read_csv(f'results/{pre}_improvements_2026-12-07.csv'),
                        pd.read_csv(f'results/{pre}_baselines_2026-12-03.csv'),
                        pd.read_csv(f'results/{pre}_main_2026-12-05.csv')])
        df = df[df.label_pct == 1.0].drop_duplicates(['method', 'subset_seed'])
        for i, (metric, mlab) in enumerate((('test_top1', 'exactitude (%)'), ('test_macro_f1', 'F1 macro (×100)'))):
            ax = axes[2 * j + i]
            for y, (m, lab, c) in enumerate(methods):
                v = df[df.method == m].sort_values('subset_seed')[metric].to_numpy()
                v = v * (100 if metric == 'test_macro_f1' else 1)
                ax.scatter(v, [y] * len(v), color=COL[c], s=14, zorder=3,
                           marker='o' if 'gelé' not in lab else 's', facecolor='none' if 'gelé' in lab else COL[c])
                ax.plot([v.mean()] * 2, [y - 0.3, y + 0.3], color=COL[c], lw=1.6)
            ax.set_title(f'{title}\n{mlab}', fontsize=8.5)
            ax.xaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(fr))
            ax.grid(axis='x', color='0.9', lw=0.6)
    axes[0].set_yticks(range(len(methods)))
    axes[0].set_yticklabels([m[1] for m in methods])
    axes[0].invert_yaxis()
    fig.tight_layout()
    fig.savefig(OUT / 'fig_1pct.png', dpi=220)
    plt.close(fig)


def fig_incertitude(feats):
    fig, axes = plt.subplots(1, 3, figsize=(7.2, 2.5))
    for ax, task, title in zip(axes[:2], ('cancer_type', 'subtype'), ('(a) Types de cancer', '(b) Sous-types')):
        for m in ('hysp', 'euclid'):
            d = ROOT / m / task / 'linear'
            logits, y = np.load(d / 'test_logits.npy'), np.load(d / 'test_targets.npy')
            err = (logits.argmax(1) != y).astype(int)
            u = 1 - radius(feats[m][task]['k_test'], 0.05)
            su = 1 - softmax(logits, axis=1).max(1)
            for s, ls, name in ((u, '-', 'rayon'), (su, '--', 'softmax')):
                fpr, tpr, _ = roc_curve(err, s)
                a = roc_auc_score(err, s)
                ax.plot(fpr, tpr, color=COL[m], ls=ls, lw=1.2,
                        label=f"{'HYSP' if m == 'hysp' else 'Euclid'}, {name} ({fr(round(a, 2))})")
        ax.plot([0, 1], [0, 1], color='0.6', lw=0.7, ls=':')
        ax.set_title(title, loc='left')
        ax.set_xlabel('taux de faux positifs')
        ax.legend(fontsize=6.3, frameon=False, loc='lower right')
        ax.xaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(fr))
        ax.yaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(fr))
    axes[0].set_ylabel('taux de vrais positifs')
    ax = axes[2]
    d = ROOT / 'hysp' / 'subtype' / 'linear'
    logits, y = np.load(d / 'test_logits.npy'), np.load(d / 'test_targets.npy')
    err = (logits.argmax(1) != y)
    u = 1 - radius(feats['hysp']['subtype']['k_test'], 0.05)
    bins = np.linspace(u.min(), u.max(), 25)
    ax.hist(u[~err], bins=bins, density=True, alpha=0.55, color=COL['hysp'], label=f'bien classés ({(~err).sum()})')
    ax.hist(u[err], bins=bins, density=True, alpha=0.55, color=COL['nofix'], label=f'mal classés ({err.sum()})')
    ax.set_title('(c) HYSP, sous-types', loc='left')
    ax.set_xlabel('incertitude $u = 1-r$')
    ax.set_ylabel('densité')
    ax.legend(fontsize=6.5, frameon=False)
    ax.xaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(fr))
    fig.tight_layout()
    fig.savefig(OUT / 'fig_incertitude.png', dpi=220)
    plt.close(fig)


def fig_tsne(feats):
    X, _, y = load_split('cancer_type', 'test')
    names = [line.split('\t')[1].replace('TCGA-', '') for line in
             (DATA['cancer_type'] / 'classes.txt').read_text().splitlines()]
    panels = {'(a) gènes (ACP 50)': PCA(50, random_state=0).fit_transform(X)}
    for m, t in (('hysp', '(b) encodeur HYSP'), ('euclid', '(c) encodeur Euclid'), ('nofix', '(d) encodeur Nofix')):
        panels[t] = feats[m]['cancer_type']['h_test']
    cmap = plt.get_cmap('tab20')
    fig, axes = plt.subplots(1, 4, figsize=(7.2, 2.4))
    for ax, (t, Z) in zip(axes, panels.items()):
        e = TSNE(2, random_state=0, init='pca', perplexity=30).fit_transform(Z)
        for c in range(len(names)):
            s = y == c
            col = 'black' if names[c] == 'Normal' else cmap(c % 20)
            ax.scatter(e[s, 0], e[s, 1], s=1.2, color=col, label=names[c], rasterized=True)
        ax.set_title(t, fontsize=8.5)
        ax.set_xticks([])
        ax.set_yticks([])
        for sp in ax.spines.values():
            sp.set_visible(True)
            sp.set_color('0.7')
    h, lab = axes[0].get_legend_handles_labels()
    fig.legend(h, lab, loc='lower center', ncol=10, frameon=False, markerscale=4, fontsize=6.5,
               handletextpad=0.1, columnspacing=0.8, bbox_to_anchor=(0.5, -0.02))
    fig.tight_layout(rect=(0, 0.14, 1, 1))
    fig.savefig(OUT / 'fig_tsne.png', dpi=220)
    plt.close(fig)


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--skip_tsne', action='store_true')
    a = p.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    fig_pretrain()
    fig_1pct()
    feats = {}
    for m in ('hysp', 'euclid', 'nofix'):
        model, _ = load_model(m)
        feats[m] = {}
        for task in ('cancer_type', 'subtype'):
            Xte, _, _ = load_split(task, 'test')
            h, k = features(model, Xte)
            feats[m][task] = {'h_test': h, 'k_test': k}
    fig_incertitude(feats)
    if not a.skip_tsne:
        fig_tsne(feats)
    print('figures ->', OUT)


if __name__ == '__main__':
    main()
