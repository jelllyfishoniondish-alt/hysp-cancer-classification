"""Run the TCGA experiment grid (phase 5): pre-training, then evaluations on both tasks.

Models (pre-trained on the train split, no labels):
    hysp    config/cancer/pretext/pretext_tcga.yaml (hyperbolic, hyper_scale 0.05)
    euclid  same, hyper: false (cosine loss only = BYOL-like, no Poincaré ball)
    nofix   same as hysp but hyper_scale: null (original HYSP, saturated ball)
Evaluations (config/cancer/eval/eval_tcga[_subtype].yaml), for each model and task:
    linear     frozen encoder, 100 % of the labels
    semi10     encoder fine-tuned with 10 % of the labels (seed 0)
    semi1_sK   encoder fine-tuned with 1 % of the labels (seeds 0, 1, 2)
    finetune   encoder fine-tuned with 100 % of the labels (protocol supervised + pre-trained weights)
    lin10, lin1_sK  frozen encoder with 10 % / 1 % of the labels (phase 6)
    (nofix: linear and semi1 only ; phase-6 variants hysp_*: linear, lin1, semi1)
Phase-6 models (one change each w.r.t. hysp): hysp_auglight, hysp_noscarf, hysp_scarf06 (augmentations),
hysp_scale01 (hyper_scale 0.1)
Derived configs go to <root>/grid_configs/, logs next to them. Finished runs are skipped
(epoch-<N>.ckpt for pre-training, test_results.json for evaluations): safe to re-run.

Usage:
    python tools/run_tcga_grid.py --stage pretrain --accelerator cpu --jobs 3
    python tools/run_tcga_grid.py --stage eval --accelerator cpu --jobs 3
    python tools/run_tcga_grid.py --stage all --dry_run          # list what would run
"""
import argparse
import copy
import os
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import yaml

ROOT = Path('checkpoints/hysp/tcga')
PRETEXT = 'config/cancer/pretext/pretext_tcga.yaml'
TASKS = {'cancer_type': 'config/cancer/eval/eval_tcga.yaml',
         'subtype': 'config/cancer/eval/eval_tcga_subtype.yaml'}
def _aug(scarf, mask, noise):
    a = {'scarf_prob': scarf, 'mask_prob': mask, 'noise_std': noise}
    return {'train_feeder_args': dict(a), 'val_feeder_args': dict(a)}


MODELS = {'hysp': {}, 'euclid': {'hyper': False}, 'nofix': {'model_args': {'hyper_scale': None}},
          # phase 6 (improvements), each differs from hysp in one setting only
          'hysp_auglight': _aug(0.1, 0.1, 0.05),     # milder augmentations (default 0.2 / 0.2 / 0.1)
          'hysp_noscarf': _aug(0.0, 0.2, 0.1),       # no SCARF (values from other, often other-cancer, samples)
          'hysp_scarf06': _aug(0.6, 0.0, 0.0),       # SCARF only, corruption rate 0.6
          'hysp_scale01': {'model_args': {'hyper_scale': 0.1}}}   # points further from the centre
PROTOCOLS = {'linear': ('linear', None, 0), 'semi10': ('semi', 0.1, 0),
             # frozen encoder with few labels (phase 6)
             'lin10': ('linear', 0.1, 0),
             'lin1_s0': ('linear', 0.01, 0), 'lin1_s1': ('linear', 0.01, 1), 'lin1_s2': ('linear', 0.01, 2),
             'semi1_s0': ('semi', 0.01, 0), 'semi1_s1': ('semi', 0.01, 1), 'semi1_s2': ('semi', 0.01, 2),
             'finetune': ('supervised', None, 0)}
_SEMI1, _LIN1 = ['semi1_s0', 'semi1_s1', 'semi1_s2'], ['lin1_s0', 'lin1_s1', 'lin1_s2']
REDUCED = {'nofix': ['linear'] + _SEMI1,
           **{m: ['linear'] + _LIN1 + _SEMI1 for m in MODELS if m.startswith('hysp_')}}


def run_name(protocol, fraction, seed):
    """Same folder name as main_eval.py."""
    name = protocol
    if fraction is not None:
        name += f"_{float(fraction) * 100:g}pct_seed{seed}"
    return name


def update(d, u):
    for k, v in u.items():
        if isinstance(v, dict):
            update(d.setdefault(k, {}), v)
        else:
            d[k] = v
    return d


def jobs_pretrain(args):
    base = yaml.safe_load(open(PRETEXT))
    out = []
    for m in args.models:
        cfg = update(copy.deepcopy(base), MODELS[m])
        cfg.update(work_dir=str(ROOT / m / 'pretrain'), accelerator=args.accelerator,
                   num_workers=args.num_workers, detect_anomaly=False)
        done = Path(cfg['work_dir']) / f"epoch-{cfg['num_epoch']}.ckpt"
        out.append((f'pretrain_{m}', 'main_pretrain.py', cfg, done))
    return out


def jobs_eval(args):
    out = []
    for m in args.models:
        weights = ROOT / m / 'pretrain' / f"epoch-{yaml.safe_load(open(PRETEXT))['num_epoch']}.ckpt"
        for task in args.tasks:
            base = yaml.safe_load(open(TASKS[task]))
            for pname in REDUCED.get(m, PROTOCOLS):
                if args.protocols and pname not in args.protocols:
                    continue
                protocol, frac, seed = PROTOCOLS[pname]
                cfg = copy.deepcopy(base)
                cfg.update(work_dir=str(ROOT / m / task), weights=str(weights), protocol=protocol,
                           accelerator=args.accelerator, num_workers=0, detect_anomaly=False)
                cfg['train_feeder_args'].update(label_fraction=frac, subset_seed=seed)
                done = ROOT / m / task / run_name(protocol, frac, seed) / 'test_results.json'
                out.append((f'eval_{m}_{task}_{pname}', 'main_eval.py', cfg, done))
    return out


def launch(job, args):
    name, script, cfg, done = job
    if done.exists():
        return f'{name}: already done'
    cfg_dir = ROOT / 'grid_configs'
    cfg_dir.mkdir(parents=True, exist_ok=True)
    cfg_path, log_path = cfg_dir / f'{name}.yaml', cfg_dir / f'{name}.log'
    yaml.safe_dump(cfg, open(cfg_path, 'w'), sort_keys=False)
    if args.dry_run:
        return f'{name}: would run {script} -c {cfg_path}'
    env = dict(os.environ, OMP_NUM_THREADS=str(args.threads), PYTHONWARNINGS='ignore')
    with open(log_path, 'w') as log:
        code = subprocess.call([sys.executable, script, '-c', str(cfg_path)], stdout=log,
                               stderr=subprocess.STDOUT, env=env)
    status = 'ok' if code == 0 and done.exists() else f'FAILED (exit {code}, see {log_path})'
    print(f'{name}: {status}', flush=True)
    return f'{name}: {status}'


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--stage', choices=['pretrain', 'eval', 'all'], required=True)
    p.add_argument('--models', nargs='+', default=list(MODELS), choices=list(MODELS))
    p.add_argument('--tasks', nargs='+', default=list(TASKS), choices=list(TASKS))
    p.add_argument('--protocols', nargs='+', default=None, choices=list(PROTOCOLS),
                   help='only these evaluations (default: all planned for each model)')
    p.add_argument('--accelerator', default='gpu', choices=['gpu', 'cpu'])
    p.add_argument('--jobs', type=int, default=1, help='runs in parallel')
    p.add_argument('--threads', type=int, default=3, help='CPU threads per run')
    p.add_argument('--num_workers', type=int, default=2, help='data-loading workers (pre-training)')
    p.add_argument('--dry_run', action='store_true')
    args = p.parse_args()

    stages = ['pretrain', 'eval'] if args.stage == 'all' else [args.stage]
    for stage in stages:
        jobs = jobs_pretrain(args) if stage == 'pretrain' else jobs_eval(args)
        print(f'== {stage}: {len(jobs)} runs, {args.jobs} in parallel', flush=True)
        with ThreadPoolExecutor(args.jobs) as ex:
            results = list(ex.map(lambda j: launch(j, args), jobs))
        if args.dry_run or any('FAILED' in r for r in results):
            print('\n'.join(results))
        if any('FAILED' in r for r in results):
            sys.exit(1)


if __name__ == '__main__':
    main()
