"""
Run ONCE before the defense (not during the demo).

Picks a fixed, reproducible subset of the NTU-60 xview test set and saves it
as a small .npz file, so the notebook never has to open the ~1 GB file.

Usage:
    python prepare_demo_subset.py \
        --data  data/action_dataset/ntu60_frame50/xview/val_position.npy \
        --label data/action_dataset/ntu60_frame50/xview/val_label.pkl \
        --n 500 --seed 0 --out demo_subset_xview_500.npz
"""
import argparse
import pickle

import numpy as np


def load_labels(path):
    if path.endswith(".npy"):
        return np.load(path).reshape(-1).astype(np.int64)
    with open(path, "rb") as f:
        obj = pickle.load(f)
    # HYSP / AimCLR format: (sample_names, labels)
    if isinstance(obj, (tuple, list)) and len(obj) == 2 and not np.isscalar(obj[0]):
        obj = obj[1]
    return np.asarray(obj, dtype=np.int64).reshape(-1)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--data", required=True)
    p.add_argument("--label", required=True)
    p.add_argument("--n", type=int, default=500)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--out", default="demo_subset_xview_500.npz")
    a = p.parse_args()

    data = np.load(a.data, mmap_mode="r")          # (N, 3, 50, 25, 2), not loaded in RAM
    labels = load_labels(a.label)
    assert len(data) == len(labels), f"{len(data)} samples vs {len(labels)} labels"

    rng = np.random.default_rng(a.seed)
    idx = np.sort(rng.choice(len(data), size=a.n, replace=False))

    np.savez_compressed(
        a.out,
        data=np.asarray(data[idx], dtype=np.float32),
        label=labels[idx],
        index=idx,                     # positions in the full test set
        n_total=len(data),
        seed=a.seed,
    )
    print(f"Saved {a.n}/{len(data)} samples (seed={a.seed}) -> {a.out}")
    print("Classes present in subset:", len(np.unique(labels[idx])), "/ 60")


if __name__ == "__main__":
    main()
