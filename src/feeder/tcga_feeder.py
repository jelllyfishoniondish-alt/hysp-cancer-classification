"""Feeders for the TCGA gene-expression data (tabular, one row = one sample).

Expects the files written by `tools/prepare_tcga.py`:
    {split}_data.npy   (N, n_genes) float32, already log-transformed and z-scored
    {split}_label.pkl  (sample_names, labels)

Same interface as the skeleton feeders in `ntu_feeder.py`:
    TCGAFeeder_single[i] -> (x, label)          used by main_eval.py
    TCGAFeeder_double[i] -> ([x1, x2], label)   used by main_pretrain.py (two augmented views)

Augmentations (applied in this order, each one disabled when its parameter is 0):
    scarf_prob  replace each gene, with this probability, by the value of the same gene
                in another random sample (SCARF, Bahri et al. 2022)
    mask_prob   set each gene, with this probability, to 0 (= the training mean after z-scoring)
    noise_std   add Gaussian noise with this standard deviation
Random numbers come from torch so that each DataLoader worker gets a different stream.
"""
import pickle

import numpy as np
import torch


def stratified_subset(labels, fraction, seed=0):
    """Indices of a class-stratified random subset (at least one sample per class)."""
    rng = np.random.RandomState(seed)
    idx = []
    for c in np.unique(labels):
        idx_c = np.flatnonzero(labels == c)
        k = max(1, int(round(fraction * len(idx_c))))
        idx.append(rng.choice(idx_c, k, replace=False))
    return np.sort(np.concatenate(idx))


class TCGAFeeder(torch.utils.data.Dataset):
    """Base feeder: loads the data, optionally keeps only a fraction of the labelled samples."""

    def __init__(self, data_path, label_path, augment=True, noise_std=0.1, mask_prob=0.2,
                 scarf_prob=0.2, label_fraction=None, subset_seed=0, mmap=False, **kwargs):
        self.data = np.load(data_path, mmap_mode='r' if mmap else None)
        with open(label_path, 'rb') as f:
            sample_name, label = pickle.load(f)
        self.sample_name = np.asarray(sample_name)
        self.label = np.asarray(label, dtype=np.int64)

        # semi-supervised protocol: keep only a fraction of the labelled training samples
        if label_fraction in ('None', 'none', ''):
            label_fraction = None
        if label_fraction is not None and float(label_fraction) < 1:
            label_fraction = float(label_fraction)
            keep = stratified_subset(self.label, label_fraction, subset_seed)
            self.data = np.asarray(self.data[keep])
            self.label = self.label[keep]
            self.sample_name = self.sample_name[keep]
            print(f'Using {len(keep)} samples ({label_fraction:.0%} per class) from {data_path}')

        self.augment = augment
        self.noise_std = noise_std
        self.mask_prob = mask_prob
        self.scarf_prob = scarf_prob

    def __len__(self):
        return len(self.label)

    def _row(self, index):
        return torch.from_numpy(np.array(self.data[index], dtype=np.float32))

    def _aug(self, x):
        x = x.clone()
        n_genes = x.shape[0]

        if self.scarf_prob > 0:
            cols = torch.nonzero(torch.rand(n_genes) < self.scarf_prob).squeeze(1)
            if len(cols) > 0:
                rows = torch.randint(len(self.data), (len(cols),))
                x[cols] = torch.from_numpy(
                    np.asarray(self.data[rows.numpy(), cols.numpy()], dtype=np.float32))

        if self.mask_prob > 0:
            x[torch.rand(n_genes) < self.mask_prob] = 0.

        if self.noise_std > 0:
            x = x + self.noise_std * torch.randn(n_genes)

        return x

    def __getitem__(self, index):
        raise NotImplementedError


class TCGAFeeder_single(TCGAFeeder):
    """One (optionally augmented) view + label: for linear / semi / supervised evaluation."""

    def __getitem__(self, index):
        x = self._row(index)
        if self.augment:
            x = self._aug(x)
        return x, self.label[index]


class TCGAFeeder_double(TCGAFeeder):
    """Two independently augmented views of the same sample: for self-supervised pre-training."""

    def __getitem__(self, index):
        x = self._row(index)
        if not self.augment:
            return [x, x.clone()], self.label[index]
        return [self._aug(x), self._aug(x)], self.label[index]
