"""Collect the test results of TCGA runs into one table (CSV + Markdown).

Reads every `test_results.json` written by main_eval.py and every JSON written by
tools/tcga_baseline.py under the given folders, then writes one row per run and a
summary (mean ± std over the label-subset seeds) per method and label fraction.

Usage:
    python tools/collect_results.py checkpoints/baselines checkpoints/hysp/tcga/supervised_scratch \
        --out results/tcga_baselines_2026-12-03
    -> results/tcga_baselines_2026-12-03.csv (all runs) and .md (summary)
Name a method explicitly with  path=name , e.g.  checkpoints/hysp/tcga/pretrain=hysp_linear
"""
import argparse
import json
from pathlib import Path

import pandas as pd


def method_name(path, res, explicit):
    """Baselines: explicit name or 'method' field. Pre-trained runs: <explicit or hysp>_<protocol>
    (protocol 'supervised' with pre-trained weights = full fine-tuning -> 'finetune')."""
    if res.get('method'):
        return explicit or res['method']
    weights = str(res.get('pretrained_weights', 'None'))
    proto = res.get('protocol', '?')
    if weights in ('None', ''):
        return explicit or f"mlp_{proto}_scratch"
    return f"{explicit or 'hysp'}_{'finetune' if proto == 'supervised' else proto}"


def main():
    p = argparse.ArgumentParser()
    p.add_argument('dirs', nargs='+', help='folders to search (optionally folder=method_name)')
    p.add_argument('--out', required=True, help='output path without extension')
    args = p.parse_args()

    rows = []
    for spec in args.dirs:
        folder, _, explicit = spec.partition('=')
        for f in sorted(Path(folder).rglob('*.json')):
            res = json.loads(f.read_text())
            if 'test_top1_acc' not in res:
                continue
            frac = res.get('label_fraction')
            rows.append({'method': method_name(f, res, explicit),
                         'label_pct': 100.0 if frac in (None, 'None') else float(frac) * 100,
                         'subset_seed': res.get('subset_seed', 0),
                         'train_samples': res.get('train_samples'),
                         'val_top1': (round(float(res['best_val_top1_acc']), 2)
                                     if res.get('best_val_top1_acc') is not None else None),
                         'test_top1': res['test_top1_acc'],
                         'test_macro_f1': res['test_macro_f1'],
                         'source': str(f)})
    if not rows:
        raise SystemExit('no result found')

    df = pd.DataFrame(rows).sort_values(['method', 'label_pct', 'subset_seed'], ascending=[True, False, True])
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(out.with_suffix('.csv'), index=False)

    g = df.groupby(['method', 'label_pct'], sort=False)
    summary = g.agg(runs=('test_top1', 'size'), train_samples=('train_samples', 'first'),
                    val_mean=('val_top1', 'mean'),
                    acc_mean=('test_top1', 'mean'), acc_std=('test_top1', 'std'),
                    f1_mean=('test_macro_f1', 'mean'), f1_std=('test_macro_f1', 'std')).reset_index()

    def fmt(m, s, d):
        return f"{m:.{d}f}" if pd.isna(s) else f"{m:.{d}f} ± {s:.{d}f}"

    # val = best validation accuracy (used to choose between variants) ; test = reported once
    lines = ['| Méthode | % étiquettes | échantillons | exécutions | accuracy val (%) | accuracy test (%) | F1 macro test |',
             '|---|---|---|---|---|---|---|']
    for _, r in summary.iterrows():
        val = '—' if pd.isna(r.val_mean) else f'{r.val_mean:.2f}'
        lines.append(f"| {r.method} | {r.label_pct:g} | {r.train_samples} | {r.runs} | {val} | "
                     f"{fmt(r.acc_mean, r.acc_std, 2)} | {fmt(r.f1_mean, r.f1_std, 4)} |")
    out.with_suffix('.md').write_text('\n'.join(lines) + '\n')
    print(df.drop(columns='source').to_string(index=False))
    print()
    print('\n'.join(lines))
    print(f"\nWritten {out.with_suffix('.csv')} and {out.with_suffix('.md')}")


if __name__ == '__main__':
    main()
