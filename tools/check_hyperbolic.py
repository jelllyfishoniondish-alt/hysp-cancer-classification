"""Diagnostic de la saturation de la boule de Poincaré (HYSP sur TCGA).

Sur un lot d'entraînement, avec la perte 100 % hyperbolique (lambda_hyper = 1), affiche :
  - la norme euclidienne des sorties du prédicteur (q) et de la cible (k) avant expmap0 ;
  - 1 - rayon après expmap0 (≈ 1e-5 = collé au bord de la boule) ;
  - l'écart-type des rayons (≈ 0 = plus aucun signal « self-paced ») ;
  - la distance de Poincaré moyenne et la norme du gradient de l'encodeur (0 = plus d'apprentissage).

Usage :
  python tools/check_hyperbolic.py -c config/cancer/pretext/pretext_tcga.yaml \
      [--ckpt checkpoints/.../epoch-200.ckpt] [--clip_r 1.0] [--scale 0.1] [--no_fix]
Sans --ckpt : modèle à l'initialisation. --clip_r/--scale remplacent les valeurs du YAML ;
--no_fix force le comportement d'origine (aucune correction).
"""
import argparse
import sys
from pathlib import Path

import numpy as np
import torch
import yaml

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.feeder.tcga_feeder import TCGAFeeder_double  # noqa: E402
from src.net.hysp import HYSP  # noqa: E402
from src.net.utils.hyperbolic import rescale_before_expmap  # noqa: E402
from src.net.utils.tools import load_weights  # noqa: E402


def parse_args():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('-c', '--config', required=True)
    p.add_argument('--ckpt', default=None, help='checkpoint Lightning de pré-entraînement')
    p.add_argument('--clip_r', type=float, default=None)
    p.add_argument('--scale', type=float, default=None)
    p.add_argument('--no_fix', action='store_true', help='ignorer clip/scale (HYSP d\'origine)')
    p.add_argument('--batch', type=int, default=256)
    p.add_argument('--seed', type=int, default=0)
    return p.parse_args()


def describe(name, t):
    t = t.detach().double()
    return f"{name:<24} moy {t.mean():.4g}  min {t.min():.4g}  max {t.max():.4g}  std {t.std():.3g}"


def main():
    args = parse_args()
    torch.manual_seed(args.seed)
    with open(args.config) as f:
        cfg = yaml.safe_load(f)

    model_args = dict(cfg['model_args'])
    if args.no_fix:
        model_args['hyper_clip_r'], model_args['hyper_scale'] = None, None
    if args.clip_r is not None:
        model_args['hyper_clip_r'] = args.clip_r
    if args.scale is not None:
        model_args['hyper_scale'] = args.scale
    clip_r, scale = model_args.get('hyper_clip_r'), model_args.get('hyper_scale')

    model = HYSP(**model_args, hyper=True)
    if args.ckpt:
        load_weights(model, args.ckpt)
    model.train()

    feeder = TCGAFeeder_double(**cfg['train_feeder_args'])
    idx = torch.randperm(len(feeder))[:args.batch].tolist()
    x1 = torch.stack([feeder[i][0][0] for i in idx])
    x2 = torch.stack([feeder[i][0][1] for i in idx])

    loss, q, k, _, loss_hyp = model(x1, x2, lambda_hyper=1.)
    loss.mean().backward()
    grad = torch.sqrt(sum((p.grad.double() ** 2).sum() for p in model.online_encoder.parameters()
                          if p.grad is not None))

    mapper = model.loss.mapper
    q_h = mapper.expmap(rescale_before_expmap(q, clip_r, scale))
    k_h = mapper.expmap(rescale_before_expmap(k, clip_r, scale))
    r_q, r_k = q_h.norm(dim=-1), k_h.norm(dim=-1)

    print(f"\nCorrection : clip_r={clip_r}  scale={scale}  ({'checkpoint ' + args.ckpt if args.ckpt else 'initialisation'})")
    print(describe('|q| avant expmap', q.norm(dim=-1)))
    print(describe('|k| avant expmap', k.norm(dim=-1)))
    print(describe('1 - rayon(q)', 1 - r_q))
    print(describe('1 - rayon(k)', 1 - r_k))
    print(f"{'part au bord (<1e-4)':<24} {float((1 - r_q < 1e-4).double().mean()):.1%}")
    print(describe('distance de Poincaré', loss_hyp))
    print(f"{'|grad encodeur|':<24} {float(grad):.4g}")
    # corrélation incertitude (1 - rayon) vs distance : utile pour le self-paced
    if r_q.std() > 0 and loss_hyp.std() > 0:
        corr = np.corrcoef((1 - r_q).detach().numpy(), loss_hyp.detach().double().numpy())[0, 1]
        print(f"{'corr(1-rayon, dist)':<24} {corr:.3f}")


if __name__ == '__main__':
    main()
