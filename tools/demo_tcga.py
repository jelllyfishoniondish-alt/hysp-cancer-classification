"""Demo for the defence: evaluate a saved TCGA model on the held-out test set, without any training.

Loads a finished linear-probe checkpoint (frozen HYSP encoder + trained linear classifier), predicts the
test split once on CPU, prints accuracy / top-5 / macro-F1 and a few example predictions, and compares
with the test_results.json saved next to the checkpoint when main_eval.py produced it.

    python tools/demo_tcga.py
    python tools/demo_tcga.py --ckpt <path/to/linear/epoch=...ckpt> --examples 10
"""
import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
from torchmetrics import Accuracy, F1Score

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.feeder.tcga_feeder import TCGAFeeder_single  # noqa: E402
from src.net.hysp import HYSP  # noqa: E402

DEFAULT_CKPT = 'checkpoints/hysp/tcga/hysp/cancer_type/linear/epoch=74-top1_acc=95.39.ckpt'


def main():
    p = argparse.ArgumentParser(description='Test-only demo on the TCGA held-out test set')
    p.add_argument('--ckpt', default=DEFAULT_CKPT, help='linear-probe checkpoint written by main_eval.py')
    p.add_argument('--examples', type=int, default=8, help='number of example predictions to print')
    p.add_argument('--errors', type=int, default=2, help='number of misclassified test samples to print')
    args = p.parse_args()

    t0 = time.time()
    ckpt_path = Path(args.ckpt)
    # Lightning checkpoints store the config as an argparse.Namespace -> weights_only=False
    ckpt = torch.load(ckpt_path, map_location='cpu', weights_only=False)
    cfg = ckpt['hyper_parameters']['cfg']

    # 1. rebuild the model (MLP encoder + linear classifier) and load the trained weights
    model = HYSP(**vars(cfg.model_args), hyper=cfg.hyper)
    state = {k.removeprefix('model.'): v for k, v in ckpt['state_dict'].items()}
    model.load_state_dict(state, strict=True)
    model.eval()
    n_params = sum(p.numel() for p in model.parameters())
    print(f'Checkpoint : {ckpt_path}')
    print(f'Model      : HYSP encoder ({cfg.model_args.encoder.upper()}) + linear classifier, '
          f'{n_params / 1e6:.1f} M parameters, {cfg.model_args.num_classes} classes')

    # 2. held-out test split (never used for training or for choosing the epoch)
    test_args = vars(cfg.final_test_feeder_args)
    feeder = TCGAFeeder_single(**test_args)
    data = torch.stack([torch.as_tensor(feeder[i][0]) for i in range(len(feeder))]).float()
    target = torch.as_tensor(np.array([feeder[i][1] for i in range(len(feeder))])).long()
    print(f'Test set   : {len(target)} samples x {data.shape[1]} genes ({test_args["data_path"]})')

    # 3. prediction, no gradient, no training
    with torch.no_grad():
        logits = torch.cat([model(data[i:i + 512]) for i in range(0, len(data), 512)]).float()

    n_classes = cfg.model_args.num_classes
    top1 = (logits.argmax(1) == target).float().mean().item() * 100
    top5 = Accuracy(task='multiclass', num_classes=n_classes, top_k=min(5, n_classes))(logits, target).item() * 100
    f1 = F1Score(task='multiclass', num_classes=n_classes, average='macro')(logits, target).item()
    n_err = int((logits.argmax(1) != target).sum())

    print('\n----- Results on the test set -----')
    print(f'Accuracy (top-1) : {top1:.2f} %   ({len(target) - n_err} correct, {n_err} errors)')
    print(f'Top-5 accuracy   : {top5:.2f} %')
    print(f'Macro-F1         : {f1:.4f}')

    saved = ckpt_path.parent / 'test_results.json'
    if saved.exists():
        ref = json.loads(saved.read_text())
        same = round(top1, 2) == ref.get('test_top1_acc')
        print(f'Saved result     : {ref.get("test_top1_acc")} % (main_eval.py)  ->  '
              f'{"identical" if same else "DIFFERENT"}')

    # 4. a few example predictions, spread over the test set
    classes_file = Path(test_args['data_path']).parent / 'classes.txt'
    names = dict(line.split('\t') for line in classes_file.read_text().splitlines()) if classes_file.exists() else {}
    sample_ids = getattr(feeder, 'sample_name', None)
    if args.examples > 0:
        print('\n----- Example predictions -----')
        pred = logits.argmax(1)
        for i in np.linspace(0, len(target) - 1, args.examples).astype(int):
            sid = sample_ids[i] if sample_ids is not None else f'#{i}'
            true_c = names.get(str(int(target[i])), str(int(target[i])))
            pred_c = names.get(str(int(pred[i])), str(int(pred[i])))
            mark = 'OK   ' if pred[i] == target[i] else 'WRONG'
            print(f'{mark} {sid:<18} true: {true_c:<11} predicted: {pred_c}')
    if args.errors > 0 and n_err > 0:
        print(f'\n----- First {min(args.errors, n_err)} of the {n_err} errors -----')
        pred = logits.argmax(1)
        for i in torch.nonzero(pred != target).flatten()[:args.errors].tolist():
            sid = sample_ids[i] if sample_ids is not None else f'#{i}'
            true_c = names.get(str(int(target[i])), str(int(target[i])))
            pred_c = names.get(str(int(pred[i])), str(int(pred[i])))
            print(f'WRONG {sid:<18} true: {true_c:<11} predicted: {pred_c}')

    print(f'\nModel loaded and test set predicted in {time.time() - t0:.1f} s (CPU, no training).')


if __name__ == '__main__':
    main()
