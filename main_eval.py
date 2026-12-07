import json
import multiprocessing as mp
from pathlib import Path

import numpy as np
import pytorch_lightning as pl
from pytorch_lightning.callbacks import ModelCheckpoint
from pytorch_lightning.loggers import CSVLogger, WandbLogger
from torch.utils.data import DataLoader

from src.feeder.ntu_feeder import Feeder_single
from src.feeder.tcga_feeder import TCGAFeeder_single
from tools import load_config
from src.eval_learners import EvalLearner

pl.seed_everything(123)


if __name__ == '__main__':

    cfg = load_config(name='Linear Evaluation')

    if isinstance(cfg.num_workers, int):
        num_workers = cfg.num_workers
    else:
        num_workers = mp.cpu_count()

    # train data loading
    partial_sample = True if cfg.protocol == 'semi' else False
    is_tcga = getattr(cfg, 'dataset', 'skeleton') == 'tcga'

    # output folder: <work_dir>/<protocol>, plus the label fraction and its seed for TCGA
    run_name = cfg.protocol
    if is_tcga:
        train_args = vars(cfg.train_feeder_args)
        if partial_sample and train_args.get('label_fraction') is None:
            train_args['label_fraction'] = 0.1      # same 10% as the original semi protocol
        if train_args.get('label_fraction') is not None:
            run_name += f"_{float(train_args['label_fraction']) * 100:g}pct_seed{train_args.get('subset_seed', 0)}"
    cfg.work_dir = Path(cfg.work_dir).joinpath(run_name)
    try:
        print(f"Creating directory {str(cfg.work_dir)}...")
        cfg.work_dir.mkdir(parents=True)
    except FileExistsError:
        print(f"Directory {str(cfg.work_dir)} already exists")

    num_devices = len(cfg.device) if isinstance(cfg.device, list) else int(cfg.device)

    # initialize data feeder
    if is_tcga:
        train_feeder = TCGAFeeder_single(**train_args)
        test_feeder = TCGAFeeder_single(**vars(cfg.test_feeder_args))
    else:
        train_feeder = Feeder_single(cfg.train_feeder_args.data_path,
                                     cfg.train_feeder_args.label_path,
                                     cfg.train_feeder_args.shear_amplitude,
                                     cfg.train_feeder_args.temperal_padding_ratio,
                                     partial_sample=partial_sample)
        test_feeder = Feeder_single(cfg.test_feeder_args.data_path,
                                    cfg.test_feeder_args.label_path,
                                    cfg.test_feeder_args.shear_amplitude,
                                    cfg.test_feeder_args.temperal_padding_ratio)

    # create dataloaders

    # with few labels (e.g. 1% = 69 samples) a batch of 256 + drop_last would give 0 training steps
    train_batch_size = min(cfg.batch_size, len(train_feeder))
    if train_batch_size < cfg.batch_size:
        print(f"Only {len(train_feeder)} training samples: batch size reduced to {train_batch_size}")

    train_loader = DataLoader(
        dataset=train_feeder,
        batch_size=train_batch_size,
        shuffle=True,
        pin_memory=True,    # set True when memory is abundant
        num_workers=num_workers,
        persistent_workers=num_workers > 0,
        drop_last=True)

    test_loader = DataLoader(
        dataset=test_feeder,
        batch_size=cfg.test_batch_size,
        shuffle=False,
        pin_memory=True,    # set True when memory is abundant
        num_workers=num_workers,
        persistent_workers=num_workers > 0,
        drop_last=False)

    # init wandb logger
    wandb_logger = None
    if cfg.wandb.enable:
        import wandb
        if not hasattr(cfg.wandb, 'id'):
            cfg.wandb.id = wandb.util.generate_id()
        wandb_logger = WandbLogger(project=cfg.wandb.project, group=cfg.wandb.group,
                                   name=cfg.wandb.name, id=cfg.wandb.id, entity=cfg.wandb.entity,
                                   save_dir=cfg.wandb.save_dir)

    # init self-supervised learner
    learner = EvalLearner(cfg)

    if wandb_logger is not None:
        wandb_logger.watch(learner, log_freq=10)

    checkpoint_callback = ModelCheckpoint(dirpath=str(cfg.work_dir), save_top_k=1,
                                          verbose=True, monitor='top1_acc', mode='max',
                                          filename='{epoch}-{top1_acc:.2f}')

    # init trainer (accelerator: gpu | cpu ; DDP only with several devices)
    multi_device = num_devices > 1
    trainer = pl.Trainer(
        accelerator=getattr(cfg, 'accelerator', 'gpu'),
        devices=cfg.device,
        max_epochs=cfg.num_epoch,
        accumulate_grad_batches=num_devices,
        sync_batchnorm=multi_device,
        strategy="ddp_find_unused_parameters_false" if multi_device else "auto",
        num_nodes=1,
        # without wandb, metrics go to <work_dir>/logs/version_*/metrics.csv
        logger=wandb_logger if wandb_logger is not None else CSVLogger(save_dir=str(cfg.work_dir), name='logs'),
        callbacks=[checkpoint_callback],
        check_val_every_n_epoch=cfg.eval_interval,
        precision=cfg.precision,
        detect_anomaly=getattr(cfg, 'detect_anomaly', True)    # False: faster, but no NaN tracing
    )

    # start training (the best epoch is chosen on test_loader = the validation split for TCGA)
    trainer.fit(learner, train_loader, test_loader)

    # final evaluation of the best checkpoint on the held-out test split, used only once
    final_args = getattr(cfg, 'final_test_feeder_args', None)
    if is_tcga and final_args is not None:
        final_loader = DataLoader(dataset=TCGAFeeder_single(**vars(final_args)),
                                  batch_size=cfg.test_batch_size, shuffle=False, num_workers=0)
        best = checkpoint_callback.best_model_path
        trainer.test(learner, dataloaders=final_loader, ckpt_path=best if best else None)

        results = dict(learner.test_results,
                       protocol=cfg.protocol,
                       label_fraction=train_args.get('label_fraction'),
                       subset_seed=train_args.get('subset_seed', 0),
                       train_samples=len(train_feeder),
                       pretrained_weights=str(cfg.weights),
                       best_checkpoint=best,
                       best_val_top1_acc=(float(checkpoint_callback.best_model_score)
                                          if checkpoint_callback.best_model_score is not None else None))
        with open(cfg.work_dir / 'test_results.json', 'w') as f:
            json.dump(results, f, indent=2)
        pred, target = learner.test_outputs
        np.save(cfg.work_dir / 'test_logits.npy', pred)
        np.save(cfg.work_dir / 'test_targets.npy', target)
        print(f"Test results saved to {cfg.work_dir / 'test_results.json'}")
