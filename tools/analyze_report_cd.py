"""Analyses complémentaires pour le rapport (parties C et D), sans réentraînement.

Utilise uniquement les checkpoints et fichiers de résultats existants :
  1. différences appariées à 1 % d'étiquettes (mêmes sous-ensembles d'étiquettes, graines 0-2) ;
  2. incertitude : AUROC / AUPRC (rayon vs softmax), AUROC intra-classe, invariance de l'AUROC
     au facteur alpha, corrélation entre incertitude moyenne et hétérogénéité de la classe ;
  3. hiérarchie type de cancer -> sous-type (test sous-types, métriques de rang, sans échelle) ;
  4. qualité de représentation : k-NN et silhouette (encodeurs gelés vs gènes bruts) ;
  5. mécanisme « self-paced » : corrélation entre la norme du gradient par échantillon
     (perte de Poincaré, par rapport à q) et le rayon de la cible.

Usage :
    python tools/analyze_report_cd.py --date 2026-12-10
Sorties : results/tcga_report_analyses_<date>.json et .md, results/figures/report/*.png
"""
import os
os.environ.setdefault('OMP_NUM_THREADS', '1')  # macOS : torch + scikit-learn (voir analyze_tcga.py)
import argparse  # noqa: E402
import json  # noqa: E402
import pickle  # noqa: E402
import sys  # noqa: E402
from pathlib import Path  # noqa: E402

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import torch  # noqa: E402
import yaml  # noqa: E402
from scipy.special import softmax  # noqa: E402
from scipy.stats import spearmanr  # noqa: E402
from sklearn.metrics import (average_precision_score, roc_auc_score, roc_curve,  # noqa: E402
                             silhouette_score)
from sklearn.neighbors import KNeighborsClassifier  # noqa: E402
from sklearn.metrics.pairwise import euclidean_distances  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.net.hysp import HYSP  # noqa: E402
from src.net.utils.hyperbolic import HyperMapper, rescale_before_expmap  # noqa: E402
from src.net.utils.tools import load_weights  # noqa: E402
from src.feeder.tcga_feeder import TCGAFeeder_double  # noqa: E402
import geoopt.manifolds.stereographic.math as gmath  # noqa: E402

ROOT = Path('checkpoints/hysp/tcga')
DATA = {'cancer_type': Path('data/cancer/processed'), 'subtype': Path('data/cancer/processed_subtype')}
MODELS = ['hysp', 'euclid', 'nofix']
ALPHA = 0.05


def load_split(task, split):
    X = np.load(DATA[task] / f'{split}_data.npy')
    names, y = pickle.load(open(DATA[task] / f'{split}_label.pkl', 'rb'))
    return X, np.asarray(names), np.asarray(y)


def load_model(m, epoch=200):
    cfg = yaml.safe_load(open(ROOT / 'grid_configs' / f'pretrain_{m}.yaml'))
    model = HYSP(**cfg['model_args'], hyper=cfg.get('hyper', True))
    load_weights(model, str(ROOT / m / 'pretrain' / f'epoch-{epoch}.ckpt'))
    return model, cfg


@torch.no_grad()
def features(model, X):
    """Encoder output h (used by the classifiers) and target output k (used for the radius)."""
    model.eval()
    H, Kt = [], []
    for i in range(0, len(X), 512):
        x = torch.from_numpy(np.asarray(X[i:i + 512], dtype=np.float32))
        H.append(model.online_encoder(x).numpy())
        Kt.append(model.target_projector(model.target_encoder(x)).double().numpy())
    return np.concatenate(H), np.concatenate(Kt)


def radius(k, scale):
    mapper = HyperMapper(c=1.)
    return mapper.expmap(rescale_before_expmap(torch.from_numpy(k), None, scale)).norm(dim=-1).numpy()


# ---------------------------------------------------------------- 1. paired differences
def paired(date):
    out = {}
    for task, pre in (('cancer_type', 'tcga'), ('subtype', 'tcga-subtype')):
        imp = pd.read_csv(f'results/{pre}_improvements_2026-12-07.csv')
        base = pd.read_csv(f'results/{pre}_baselines_2026-12-03.csv')
        main = pd.read_csv(f'results/{pre}_main_2026-12-05.csv')
        df = pd.concat([imp, base, main[main.method.str.startswith('nofix')]], ignore_index=True)
        df = df[df.label_pct == 1.0].drop_duplicates(['method', 'subset_seed'])
        piv_a = df.pivot(index='subset_seed', columns='method', values='test_top1')
        piv_f = df.pivot(index='subset_seed', columns='method', values='test_macro_f1')
        piv_v = df.pivot(index='subset_seed', columns='method', values='val_top1')
        n = df.groupby('method').train_samples.first().to_dict()
        pairs = [('hysp_semi', 'euclid_semi'), ('hysp_linear', 'euclid_linear'),
                 ('hysp_semi', 'logreg'), ('hysp_semi', 'mlp_supervised_scratch'),
                 ('euclid_semi', 'logreg'), ('hysp_semi', 'nofix_semi'),
                 ('hysp_scarf06_semi', 'hysp_semi'), ('hysp_scale01_semi', 'hysp_semi'),
                 ('hysp_noscarf_semi', 'hysp_semi'), ('hysp_auglight_semi', 'hysp_semi'),
                 ('hysp_linear', 'hysp_semi')]
        rows = []
        for a, b in pairs:
            da = (piv_a[a] - piv_a[b]).round(2)
            dfm = (100 * (piv_f[a] - piv_f[b])).round(2)
            rows.append({'A': a, 'B': b, 'acc_diff_per_seed': da.tolist(), 'acc_diff_mean': round(da.mean(), 2),
                         'f1_diff_per_seed_x100': dfm.tolist(), 'f1_diff_mean_x100': round(dfm.mean(), 2),
                         'n_seeds_A_better_acc': int((da > 0).sum())})
        out[task] = {'labelled_samples': n, 'per_seed_acc': piv_a.round(2).to_dict(),
                     'per_seed_f1': piv_f.round(4).to_dict(), 'per_seed_val': piv_v.round(2).to_dict(),
                     'pairs': rows}
    return out


# ---------------------------------------------------------------- 2. uncertainty
def uncertainty(feats, fig_dir):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    res, curves = [], {}
    Xtr, _, ytr = load_split('cancer_type', 'train')
    ct_names = [line.split('\t')[1] for line in (DATA['cancer_type'] / 'classes.txt').read_text().splitlines()]
    for m in MODELS:
        for task in ('cancer_type', 'subtype'):
            d = ROOT / m / task / 'linear'
            logits, y = np.load(d / 'test_logits.npy'), np.load(d / 'test_targets.npy')
            k = feats[m][task]['k_test']
            scale = None if m == 'nofix' else ALPHA
            u = 1 - radius(k, scale)
            err = (logits.argmax(1) != y).astype(int)
            soft_u = 1 - softmax(logits, axis=1).max(1)
            knorm_u = -np.linalg.norm(k, axis=1)   # same ranking as u for any alpha > 0 (before saturation)
            # within-class AUROC (classes with >= 3 errors and >= 3 correct)
            wc = []
            for c in np.unique(y):
                s = y == c
                if err[s].sum() >= 3 and (1 - err[s]).sum() >= 3:
                    wc.append(roc_auc_score(err[s], u[s]))
            r = {'model': m, 'task': task, 'n': int(len(y)), 'errors': int(err.sum()),
                 'acc_from_logits': round(100 * (1 - err.mean()), 2),
                 'u_mean_correct': float(u[err == 0].mean()), 'u_mean_error': float(u[err == 1].mean()),
                 'auroc_u': float(roc_auc_score(err, u)), 'auroc_softmax': float(roc_auc_score(err, soft_u)),
                 'auroc_minus_knorm': float(roc_auc_score(err, knorm_u)),
                 'auprc_u': float(average_precision_score(err, u)),
                 'auprc_softmax': float(average_precision_score(err, soft_u)),
                 'auprc_chance': float(err.mean()),
                 'within_class_auroc_u_mean': float(np.mean(wc)) if wc else None,
                 'within_class_n_classes': len(wc),
                 'n_unique_u': int(len(np.unique(np.round(u, 12))))}
            res.append(r)
            curves[(m, task)] = (err, u, soft_u)

    # class heterogeneity (gene space, train split) vs mean u per class (test, cancer_type)
    het = {}
    for c in np.unique(ytr):
        Z = Xtr[ytr == c]
        het[ct_names[c]] = float(np.linalg.norm(Z - Z.mean(0), axis=1).mean())
    _, _, yte = load_split('cancer_type', 'test')
    corr = {}
    for m in ('hysp', 'euclid'):
        u = 1 - radius(feats[m]['cancer_type']['k_test'], ALPHA)
        mu = {ct_names[c]: float(u[yte == c].mean()) for c in np.unique(yte)}
        keys = sorted(mu)
        rho, p = spearmanr([het[k] for k in keys], [mu[k] for k in keys])
        corr[m] = {'spearman_rho': float(rho), 'p_value': float(p), 'n_classes': len(keys),
                   'mean_u_per_class': mu}
    corr['heterogeneity_per_class'] = het

    # figures: ROC curves and u distributions (HYSP vs Euclid)
    plt.rcParams.update({'font.size': 9})
    fig, axes = plt.subplots(1, 2, figsize=(7.2, 3.2), sharey=True)
    colors = {'hysp': '#4c3c9c', 'euclid': '#2e8b57'}
    for ax, task, title in zip(axes, ('cancer_type', 'subtype'), ('Types de cancer', 'Sous-types')):
        for m in ('hysp', 'euclid'):
            err, u, su = curves[(m, task)]
            fpr, tpr, _ = roc_curve(err, u)
            ax.plot(fpr, tpr, color=colors[m], label=f'{m.upper() if m == "hysp" else "Euclid"} — rayon')
            fpr, tpr, _ = roc_curve(err, su)
            ax.plot(fpr, tpr, color=colors[m], ls='--', label=f'{m.upper() if m == "hysp" else "Euclid"} — softmax')
        ax.plot([0, 1], [0, 1], color='0.6', lw=0.8, ls=':')
        ax.set_title(title)
        ax.set_xlabel('Taux de faux positifs')
    axes[0].set_ylabel('Taux de vrais positifs')
    axes[1].legend(loc='lower right', fontsize=7.5, frameon=False)
    fig.tight_layout()
    fig.savefig(fig_dir / 'roc_incertitude.png', dpi=200)
    plt.close(fig)

    fig, axes = plt.subplots(1, 2, figsize=(7.2, 2.8))
    for ax, task, title in zip(axes, ('cancer_type', 'subtype'), ('Types de cancer', 'Sous-types')):
        err, u, _ = curves[('hysp', task)]
        bins = np.linspace(u.min(), u.max(), 30)
        ax.hist(u[err == 0], bins=bins, density=True, alpha=0.6, color='#4c3c9c', label='bien classés')
        ax.hist(u[err == 1], bins=bins, density=True, alpha=0.6, color='#d55e00', label='mal classés')
        ax.set_title(f'HYSP — {title}')
        ax.set_xlabel('incertitude $u = 1 - r$')
    axes[0].set_ylabel('densité')
    axes[0].legend(frameon=False, fontsize=8)
    fig.tight_layout()
    fig.savefig(fig_dir / 'distribution_incertitude.png', dpi=200)
    plt.close(fig)
    return res, corr


# ---------------------------------------------------------------- 3. hierarchy
def hierarchy(feats):
    Xte, names, ysub = load_split('subtype', 'test')
    meta = pd.read_csv(DATA['subtype'] / 'metadata.csv').set_index('caseID')
    ct = meta.loc[names, 'cancer_type'].to_numpy()
    same_sub = (ysub[:, None] == ysub[None, :])
    same_ct = (ct[:, None] == ct[None, :])
    A = same_sub & same_ct
    B = same_ct & ~same_sub
    C = ~same_ct
    np.fill_diagonal(A, False)

    def metrics(D):
        p_ab, p_bc, ra, rb = [], [], [], []
        for i in range(len(D)):
            a, b, c = D[i, A[i]], D[i, B[i]], D[i, C[i]]
            if len(a) and len(b):
                # P(d_A < d_B) via ranks (Mann-Whitney)
                p_ab.append(roc_auc_score(np.r_[np.ones(len(b)), np.zeros(len(a))], np.r_[b, a]))
            if len(b) and len(c):
                p_bc.append(roc_auc_score(np.r_[np.ones(len(c)), np.zeros(len(b))], np.r_[c, b]))
            if len(a) and len(b) and len(c):
                ra.append(a.mean() / c.mean())
                rb.append(b.mean() / c.mean())
        return {'P(d_same_subtype < d_same_cancer)': float(np.mean(p_ab)),
                'P(d_same_cancer < d_other_cancer)': float(np.mean(p_bc)),
                'mean d_A / d_C': float(np.mean(ra)), 'mean d_B / d_C': float(np.mean(rb)),
                'n_anchors_AB': len(p_ab)}

    out = {'n_test': int(len(ysub)), 'genes (euclidien, 5000 gènes)': metrics(euclidean_distances(Xte))}
    for m in MODELS:
        h = feats[m]['subtype']['h_test']
        out[f'{m}: encodeur h (euclidien)'] = metrics(euclidean_distances(h))
        if m != 'nofix':
            kk = torch.from_numpy(feats[m]['subtype']['k_test'])
            P = HyperMapper(c=1.).expmap(rescale_before_expmap(kk, None, ALPHA))
            D = gmath.dist(P[:, None, :], P[None, :, :], k=torch.tensor(-1., dtype=torch.float64)).numpy()
            out[f'{m}: cible exp0(0,05 k) (Poincaré)'] = metrics(D)
    return out


# ---------------------------------------------------------------- 4. representation quality
def representation(feats):
    out = {}
    for task in ('cancer_type', 'subtype'):
        Xtr, _, ytr = load_split(task, 'train')
        Xte, _, yte = load_split(task, 'test')
        spaces = {'gènes': (Xtr, Xte)}
        for m in MODELS:
            spaces[m] = (feats[m][task]['h_train'], feats[m][task]['h_test'])
        rows = {}
        for s, (a, b) in spaces.items():
            knn = KNeighborsClassifier(n_neighbors=10).fit(a, ytr)
            rows[s] = {'knn10_acc_test': round(100 * float((knn.predict(b) == yte).mean()), 2),
                       'silhouette_test': round(float(silhouette_score(b, yte)), 4)}
        out[task] = rows
    return out


# ---------------------------------------------------------------- 5. self-paced mechanism
def self_paced():
    cfg_path = 'config/cancer/pretext/pretext_tcga.yaml'
    cfg = yaml.safe_load(open(cfg_path))
    feeder = TCGAFeeder_double(**cfg['train_feeder_args'])
    torch.manual_seed(0)
    idx = torch.randperm(len(feeder))[:512].tolist()
    x1 = torch.stack([feeder[i][0][0] for i in idx])
    x2 = torch.stack([feeder[i][0][1] for i in idx])
    out = {}
    for m, scale in (('hysp', ALPHA), ('hysp_scale01', 0.1)):
        for ep in (100, 200):
            model, _ = load_model(m, ep)
            model.train()
            torch.manual_seed(0)
            q = model.online_predictor(model.online_projector(model.online_encoder(x1)))
            q.retain_grad()
            with torch.no_grad():
                k = model.target_projector(model.target_encoder(x2))
            _, lh = model.loss.compute(q, k, 1.)
            lh.sum().backward()
            g = q.grad.double().norm(dim=-1).numpy()
            rk = radius(k.double().numpy(), scale)
            dist = lh.detach().double().numpy()
            rho_r, _ = spearmanr(g, rk)
            rho_d, _ = spearmanr(g, dist)
            out[f'{m}_ep{ep}'] = {'spearman(|grad_q|, r_target)': float(rho_r),
                                  'spearman(|grad_q|, distance)': float(rho_d),
                                  'r_target_mean': float(rk.mean()), 'r_target_std': float(rk.std())}
    return out


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--date', default='2026-12-10')
    args = p.parse_args()
    fig_dir = Path('results/figures/report')
    fig_dir.mkdir(parents=True, exist_ok=True)

    feats = {}
    for m in MODELS:
        model, _ = load_model(m)
        feats[m] = {}
        for task in ('cancer_type', 'subtype'):
            Xtr, _, _ = load_split(task, 'train')
            Xte, _, _ = load_split(task, 'test')
            htr, _ = features(model, Xtr)
            hte, kte = features(model, Xte)
            feats[m][task] = {'h_train': htr, 'h_test': hte, 'k_test': kte}
        print('features', m)

    out = {'paired_1pct': paired(args.date)}
    print('paired done')
    out['uncertainty'], out['class_heterogeneity'] = uncertainty(feats, fig_dir)
    print('uncertainty done')
    out['hierarchy_subtype_test'] = hierarchy(feats)
    print('hierarchy done')
    out['representation'] = representation(feats)
    print('representation done')
    out['self_paced'] = self_paced()
    Path(f'results/tcga_report_analyses_{args.date}.json').write_text(json.dumps(out, indent=1, ensure_ascii=False))

    # short markdown summary
    L = [f'# Analyses complémentaires ({args.date})', '', '## Incertitude (sonde linéaire, test)', '',
         '| Modèle | Tâche | erreurs / n | AUROC u | AUROC softmax | AUPRC u | AUPRC softmax | AUPRC hasard | AUROC intra-classe u (nb classes) |',
         '|---|---|---|---|---|---|---|---|---|']
    for r in out['uncertainty']:
        wc = '—' if r['within_class_auroc_u_mean'] is None else f"{r['within_class_auroc_u_mean']:.3f} ({r['within_class_n_classes']})"
        L.append(f"| {r['model']} | {r['task']} | {r['errors']} / {r['n']} | {r['auroc_u']:.3f} | {r['auroc_softmax']:.3f} | "
                 f"{r['auprc_u']:.3f} | {r['auprc_softmax']:.3f} | {r['auprc_chance']:.3f} | {wc} |")
    L += ['', '## Hétérogénéité des classes vs incertitude moyenne (types de cancer)', '']
    for m in ('hysp', 'euclid'):
        c = out['class_heterogeneity'][m]
        L.append(f"- {m} : rho de Spearman = {c['spearman_rho']:.3f} (p = {c['p_value']:.3f}, {c['n_classes']} classes)")
    L += ['', '## Hiérarchie type -> sous-type (test sous-types)', '',
          '| Espace | P(d sous-type < d même cancer) | P(d même cancer < d autre cancer) | d_A/d_C | d_B/d_C |', '|---|---|---|---|---|']
    for k, v in out['hierarchy_subtype_test'].items():
        if isinstance(v, dict):
            L.append(f"| {k} | {v['P(d_same_subtype < d_same_cancer)']:.3f} | {v['P(d_same_cancer < d_other_cancer)']:.3f} | "
                     f"{v['mean d_A / d_C']:.3f} | {v['mean d_B / d_C']:.3f} |")
    L += ['', '## Qualité de représentation (encodeur gelé, test)', '', '| Tâche | Espace | k-NN (k=10) % | silhouette |', '|---|---|---|---|']
    for task, rows in out['representation'].items():
        for s, v in rows.items():
            L.append(f"| {task} | {s} | {v['knn10_acc_test']} | {v['silhouette_test']} |")
    L += ['', '## Mécanisme self-paced (lot de 512, perte de Poincaré)', '']
    for k, v in out['self_paced'].items():
        L.append(f"- {k} : " + ', '.join(f'{a} = {b:.3f}' for a, b in v.items()))
    L += ['', '## Différences appariées à 1 % (test, points de pourcentage)', '']
    for task, d in out['paired_1pct'].items():
        L.append(f'### {task}')
        for r in d['pairs']:
            L.append(f"- {r['A']} − {r['B']} : exactitude {r['acc_diff_per_seed']} (moy. {r['acc_diff_mean']}), "
                     f"F1×100 {r['f1_diff_per_seed_x100']} (moy. {r['f1_diff_mean_x100']}), A meilleur sur {r['n_seeds_A_better_acc']}/3")
    Path(f'results/tcga_report_analyses_{args.date}.md').write_text('\n'.join(L) + '\n')
    print('\n'.join(L))


if __name__ == '__main__':
    main()
