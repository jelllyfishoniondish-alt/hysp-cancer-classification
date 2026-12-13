"""Audit numérique de la saturation hyperbolique (rapport, partie C.4).

Ne réentraîne rien : utilise les checkpoints de pré-entraînement existants.

1. Constantes du code (geoopt 0.5.1) :
   - `project` borne la norme à 1 - 1e-5 (float64) ;
   - `artanh` borne son argument à 1 - 1e-7  =>  distance maximale 2 artanh(1 - 1e-7) = ln(2e7 - 1).
2. Deux points sur le bord (rayon 1 - 1e-5) séparés d'un angle theta : à partir de quel angle
   l'argument de artanh est-il écrêté (gradient exactement nul) ?
3. Pour chaque checkpoint (initialisation, epoch 50 / 100 / 150 / 200), sur un lot fixe :
   normes de q et k, part des paires dont l'argument de artanh est écrêté, perte de Poincaré,
   gradient de la perte par rapport à q décomposé en composantes radiale / tangentielle,
   norme du gradient de l'encodeur. Même calcul pour la perte cosinus (curriculum, lambda = 0).
4. Norme de q à l'initialisation pour 5 graines, comparée à sqrt(1024 / 6).

Usage :
    python tools/audit_saturation.py --out results/tcga_saturation_audit_2026-12-10
"""
import argparse
import json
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
import geoopt.manifolds.stereographic.math as gmath  # noqa: E402

ROOT = Path('checkpoints/hysp/tcga')
CFG = 'config/cancer/pretext/pretext_tcga.yaml'
K = torch.tensor(-1.0, dtype=torch.float64)
ATANH_BOUND = 1 - 1e-7


def border_angle_table():
    """Distance between two border points as a function of their angle."""
    rho = 1 - 1e-5
    rows = []
    for theta in [1e-7, 1e-6, 1e-5, 3e-5, 1e-4, 1e-3, 1e-2, 0.1, 0.5, 1.0]:
        x = torch.tensor([rho, 0.0], dtype=torch.float64)
        y = torch.tensor([rho * np.cos(theta), rho * np.sin(theta)], dtype=torch.float64)
        arg = gmath.mobius_add(-x, y, k=K).norm().item()
        d = gmath.dist(x, y, k=K).item()
        rows.append({'theta_rad': theta, 'artanh_arg': arg, 'clamped': arg > ATANH_BOUND, 'dist': d})
    return rows


def batch(seed, n=256):
    cfg = yaml.safe_load(open(CFG))
    feeder = TCGAFeeder_double(**cfg['train_feeder_args'])
    torch.manual_seed(seed)
    idx = torch.randperm(len(feeder))[:n].tolist()
    x1 = torch.stack([feeder[i][0][0] for i in idx])
    x2 = torch.stack([feeder[i][0][1] for i in idx])
    return x1, x2


def build(scale, ckpt=None, seed=0):
    cfg = yaml.safe_load(open(CFG))
    args = dict(cfg['model_args'])
    args['hyper_scale'] = scale
    torch.manual_seed(seed)
    model = HYSP(**args, hyper=True)
    if ckpt is not None:
        load_weights(model, str(ckpt))
    model.train()   # BN with batch statistics, as during pre-training
    return model


def measure(model, x1, x2, scale, lam):
    """Gradient of the (lambda-weighted) loss w.r.t. q, split into radial / tangential parts."""
    model.zero_grad()
    torch.manual_seed(0)  # same dropout mask for every checkpoint
    h = model.online_encoder(x1)
    q = model.online_predictor(model.online_projector(h))
    q.retain_grad()
    with torch.no_grad():
        k = model.target_projector(model.target_encoder(x2))
    loss_euc, loss_hyp = model.loss.compute(q, k, lam)
    loss = ((1 - lam) * loss_euc + lam * loss_hyp).mean()
    loss.backward()
    g = q.grad.double()
    qd = q.detach().double()
    u = qd / qd.norm(dim=-1, keepdim=True)
    g_rad = (g * u).sum(-1).abs()
    g_tan = (g - (g * u).sum(-1, keepdim=True) * u).norm(dim=-1)
    enc_grad = torch.sqrt(sum((p.grad.double() ** 2).sum() for p in model.online_encoder.parameters()
                              if p.grad is not None)).item()
    with torch.no_grad():
        xh = model.loss.mapper.expmap(rescale_before_expmap(qd, None, scale))
        yh = model.loss.mapper.expmap(rescale_before_expmap(k.double(), None, scale))
        arg = gmath.mobius_add(-xh, yh, k=K).norm(dim=-1)
        r = xh.norm(dim=-1)
    return {
        'q_norm_mean': qd.norm(dim=-1).mean().item(), 'q_norm_min': qd.norm(dim=-1).min().item(),
        'k_norm_mean': k.double().norm(dim=-1).mean().item(),
        'one_minus_r_median': (1 - r).median().item(),
        'frac_border_1e-4': (1 - r < 1e-4).double().mean().item(),
        'frac_artanh_clamped': (arg > ATANH_BOUND).double().mean().item(),
        'loss_hyp_mean': loss_hyp.double().mean().item(), 'loss_euc_mean': loss_euc.double().mean().item(),
        'grad_q_radial_mean': g_rad.mean().item(), 'grad_q_tangential_mean': g_tan.mean().item(),
        'grad_encoder_norm': enc_grad,
    }


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--out', default='results/tcga_saturation_audit_2026-12-10')
    args = p.parse_args()

    out = {'atanh_bound': ATANH_BOUND, 'dist_max': 2 * float(np.arctanh(ATANH_BOUND)),
           'project_maxnorm_float64': 1 - 1e-5, 'border_angle': border_angle_table()}

    # norm of q at initialisation (5 seeds)
    x1, x2 = batch(0)
    norms = []
    for s in range(5):
        m = build(None, seed=s)
        with torch.no_grad():
            q = m.online_predictor(m.online_projector(m.online_encoder(x1)))
            k = m.target_projector(m.target_encoder(x2))
        norms.append([q.norm(dim=-1).mean().item(), k.norm(dim=-1).mean().item()])
    out['init_norms'] = {'q_mean_per_seed': [n[0] for n in norms], 'k_mean_per_seed': [n[1] for n in norms],
                         'theory_sqrt_1024_over_6': float(np.sqrt(1024 / 6))}

    rows = []
    settings = [('nofix', None), ('hysp', 0.05), ('hysp_scale01', 0.1)]
    for name, scale in settings:
        for ep in [0, 50, 100, 150, 200]:
            ckpt = None if ep == 0 else ROOT / name / 'pretrain' / f'epoch-{ep}.ckpt'
            for lam in [0.0, 1.0]:
                m = build(scale, ckpt, seed=0)
                r = measure(m, x1, x2, scale, lam)
                rows.append({'model': name, 'scale': scale, 'epoch': ep, 'lambda_hyper': lam, **r})
                print(f"{name:<13} ep{ep:>3} lam={lam:.0f}  |q|={r['q_norm_mean']:7.2f} (min {r['q_norm_min']:6.2f})"
                      f"  clamp={r['frac_artanh_clamped']:.2f}  Lhyp={r['loss_hyp_mean']:7.3f}"
                      f"  g_rad={r['grad_q_radial_mean']:.2e}  g_tan={r['grad_q_tangential_mean']:.2e}"
                      f"  |g_enc|={r['grad_encoder_norm']:.3e}")
    out['checkpoints'] = rows

    Path(args.out + '.json').write_text(json.dumps(out, indent=1))
    import pandas as pd
    pd.DataFrame(rows).to_csv(args.out + '.csv', index=False)
    print('dist_max =', out['dist_max'])
    for r in out['border_angle']:
        print(r)
    print(out['init_norms'])


if __name__ == '__main__':
    main()
