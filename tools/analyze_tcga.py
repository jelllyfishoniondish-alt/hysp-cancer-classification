"""Phase 5 analyses of the pre-trained TCGA encoders: uncertainty (radius) and t-SNE.

Uncertainty (HYSP idea): a sample's embedding is mapped into the Poincaré ball; its radius
r = |expmap0(scale * z)| is the model's confidence, uncertainty u = 1 - r (no labels involved).
Here z = target branch output (target_projector(target_encoder(x))), test split, no augmentation.
We check whether u says something useful:
  - u per class (cancer_type) and Normal vs tumour;
  - do the samples misclassified by the linear probe have a higher u?  AUROC of u for
    detecting errors (0.5 = no information), next to the softmax baseline 1 - max(p).
The euclid and nofix models are controls (same computation, but their training did not use
the radius; nofix: every point on the border, u constant).

t-SNE of the encoder features (test split), coloured by cancer type, for each model and for the
raw genes (PCA 50 -> t-SNE).

Usage (after tools/run_tcga_grid.py):
    python tools/analyze_tcga.py --out results --date 2026-12-05
"""
import os
# macOS: torch and scikit-learn each load their own OpenMP; with several threads t-SNE crashed
# (segmentation fault, exit 139). One thread avoids it (must be set before the imports).
os.environ.setdefault('OMP_NUM_THREADS', '1')

import argparse  # noqa: E402
import pickle  # noqa: E402
import sys  # noqa: E402
from pathlib import Path  # noqa: E402

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import torch  # noqa: E402
import yaml  # noqa: E402
from scipy.special import softmax  # noqa: E402
from sklearn.decomposition import PCA  # noqa: E402
from sklearn.manifold import TSNE  # noqa: E402
from sklearn.metrics import roc_auc_score  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.net.hysp import HYSP  # noqa: E402
from src.net.utils.hyperbolic import HyperMapper, rescale_before_expmap  # noqa: E402
from src.net.utils.tools import load_weights  # noqa: E402

ROOT = Path('checkpoints/hysp/tcga')
TASK_DATA = {'cancer_type': Path('data/cancer/processed'), 'subtype': Path('data/cancer/processed_subtype')}


def classes(d):
    return [line.split('\t')[1] for line in (d / 'classes.txt').read_text().splitlines()]


@torch.no_grad()
def embed(model_dir, X, pretext_cfg):
    """Encoder features and radius of the target embedding for every row of X."""
    cfg = yaml.safe_load(open(pretext_cfg))
    model = HYSP(**cfg['model_args'], hyper=cfg.get('hyper', True))
    load_weights(model, str(model_dir / 'pretrain' / f"epoch-{cfg['num_epoch']}.ckpt"))
    model.eval()
    feats, radius = [], []
    mapper = HyperMapper(c=cfg['model_args'].get('hyper_c', 1.))
    scale = cfg['model_args'].get('hyper_scale')
    # nofix / euclid were trained without the factor: use the same 0.05 for euclid so that the
    # control is comparable, and none for nofix (its own setting = saturated)
    if model_dir.name == 'euclid':
        scale = 0.05
    for i in range(0, len(X), 512):
        x = torch.from_numpy(np.asarray(X[i:i + 512], dtype=np.float32))
        h = model.online_encoder(x)
        k = model.target_projector(model.target_encoder(x))
        r = mapper.expmap(rescale_before_expmap(k, None, scale)).norm(dim=-1)
        feats.append(h.numpy())
        radius.append(r.numpy())
    return np.concatenate(feats), np.concatenate(radius)


def error_auroc(u, logits, y):
    pred = logits.argmax(1)
    err = (pred != y).astype(int)
    soft_u = 1 - softmax(logits, axis=1).max(1)
    res = {'errors': int(err.sum()), 'n': int(len(y)),
           'u_correct': float(u[err == 0].mean()), 'u_wrong': float(u[err == 1].mean()) if err.any() else np.nan}
    res['auroc_radius'] = roc_auc_score(err, u) if 0 < err.sum() < len(err) else np.nan
    res['auroc_softmax'] = roc_auc_score(err, soft_u) if 0 < err.sum() < len(err) else np.nan
    return res


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--models', nargs='+', default=['hysp', 'euclid', 'nofix'])
    p.add_argument('--out', default='results')
    p.add_argument('--date', required=True)
    p.add_argument('--tsne_seed', type=int, default=0)
    args = p.parse_args()
    out, fig_dir = Path(args.out), Path(args.out) / 'figures'
    fig_dir.mkdir(parents=True, exist_ok=True)

    X = np.load(TASK_DATA['cancer_type'] / 'test_data.npy')
    with open(TASK_DATA['cancer_type'] / 'test_label.pkl', 'rb') as fh:
        names, y_ct = pickle.load(fh)
    y_ct = np.asarray(y_ct)
    ct_names = classes(TASK_DATA['cancer_type'])

    # subtype test rows are a subset of the cancer_type test rows (same sample names)
    with open(TASK_DATA['subtype'] / 'test_label.pkl', 'rb') as fh:
        sub_names, _ = pickle.load(fh)
    pos = {n: i for i, n in enumerate(names)}
    sub_rows = np.array([pos[n] for n in sub_names])

    feats, rows, per_class = {}, [], []
    for m in args.models:
        if not (ROOT / m / 'pretrain').exists():
            print(f'skip {m}: not pre-trained')
            continue
        pretext = ROOT / 'grid_configs' / f'pretrain_{m}.yaml'
        f, r = embed(ROOT / m, X, pretext)
        u = 1 - r
        feats[m] = f
        print(f'{m}: radius mean {r.mean():.4f}  std {r.std():.4f}  min {r.min():.4f}  max {r.max():.4f}')
        for task, sel in (('cancer_type', slice(None)), ('subtype', sub_rows)):
            d = ROOT / m / task / 'linear'
            if not (d / 'test_logits.npy').exists():
                continue
            res = error_auroc(u[sel], np.load(d / 'test_logits.npy'), np.load(d / 'test_targets.npy'))
            rows.append(dict(model=m, task=task, radius_std=float(r[sel].std()), **res))
        df = pd.DataFrame({'u': u, 'cls': [ct_names[i] for i in y_ct]})
        per_class.append(df.groupby('cls').u.mean().rename(m))

    tab = pd.DataFrame(rows)
    tab.to_csv(out / f'tcga_uncertainty_{args.date}.csv', index=False)
    lines = ['| Modèle | Tâche | σ rayon | erreurs / n | u (correct) | u (erreur) | AUROC u | AUROC softmax |',
             '|---|---|---|---|---|---|---|---|']
    for _, t in tab.iterrows():
        lines.append(f'| {t.model} | {t.task} | {t.radius_std:.4f} | {t.errors} / {t.n} | {t.u_correct:.4f} | '
                     f'{t.u_wrong:.4f} | {t.auroc_radius:.3f} | {t.auroc_softmax:.3f} |')
    (out / f'tcga_uncertainty_{args.date}.md').write_text('\n'.join(lines) + '\n')
    print('\n'.join(lines))

    # uncertainty per class (HYSP)
    if per_class:
        pc = pd.concat(per_class, axis=1)
        pc.to_csv(out / f'tcga_uncertainty_by_class_{args.date}.csv')
        if 'hysp' in pc:
            s = pc['hysp'].sort_values()
            fig, ax = plt.subplots(figsize=(7, 5))
            colors = ['#D85A30' if c == 'Normal' else '#534AB7' for c in s.index]
            ax.barh([c.replace('TCGA-', '') for c in s.index], s.values, color=colors)
            ax.set_xlabel('incertitude moyenne u = 1 − rayon (test)')
            ax.set_title('HYSP : incertitude par type de cancer')
            fig.tight_layout()
            fig.savefig(fig_dir / f'tcga_uncertainty_by_class_{args.date}.png', dpi=150)
            plt.close(fig)

    # t-SNE: raw genes + each model
    panels = {'gènes (PCA 50)': PCA(50, random_state=0).fit_transform(X)}
    panels.update({f'encodeur {m}': f for m, f in feats.items()})
    fig, axes = plt.subplots(1, len(panels), figsize=(5 * len(panels), 5))
    cmap = plt.get_cmap('tab20')
    for ax, (title, Z) in zip(np.atleast_1d(axes), panels.items()):
        emb = TSNE(2, random_state=args.tsne_seed, init='pca', perplexity=30).fit_transform(Z)
        for i, c in enumerate(ct_names):
            mask = y_ct == i
            ax.scatter(emb[mask, 0], emb[mask, 1], s=4, color='black' if c == 'Normal' else cmap(i % 20),
                       label=c.replace('TCGA-', ''))
        ax.set_title(title)
        ax.set_xticks([])
        ax.set_yticks([])
    np.atleast_1d(axes)[-1].legend(markerscale=3, fontsize=7, loc='center left', bbox_to_anchor=(1, 0.5))
    fig.suptitle('t-SNE du test (couleur = type de cancer ; noir = Normal)')
    fig.tight_layout()
    fig.savefig(fig_dir / f'tcga_tsne_{args.date}.png', dpi=130)
    plt.close(fig)
    print(f'written to {out} and {fig_dir}')


if __name__ == '__main__':
    main()
