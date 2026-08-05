"""
Reference implementation for how the corr-norms-v-data_wikitext103.BPE8192_*.pt
files in this directory were produced.

For a fixed token distance `dist`, draws one random sample of `p_max` token
index pairs (right, left = right - dist) from the corpus, then walks a
nested sequence of prefix sizes P (each a prefix of the same draw, so the
counts can be accumulated incrementally instead of resampling from scratch).
At each checkpoint it forms the empirical mean-centered co-occurrence matrix

    corr = joint_counts / P - outer(right_marginal / P, left_marginal / P)

and records its operator norm (top singular value) and Frobenius norm.

Usage:
    python compute_correlation_norms.py \
        --dataset $SCRATCH/wikitext103/wikitext103.BPE8192.train.npy \
        --dist 1 --out_dir .
"""
import argparse
import random
import time
from pathlib import Path

import numpy as np
import torch


def p_sweep(p_max):
    """2^15, 2^16, ..., up to the largest power of two below p_max, then p_max itself."""
    ps = [2 ** e for e in range(15, 28) if 2 ** e < p_max]
    ps.append(p_max)
    return ps


def run(dataset_path, dist, max_dist, vocab_size, p_max, base_seed, out_path):
    corpus = np.load(dataset_path).astype(np.int64)
    corpus_len = len(corpus)
    assert dist < max_dist, f"dist must be smaller than max_dist={max_dist}!"

    random.seed(base_seed + dist)
    samples = random.sample(range(max_dist - 1, corpus_len), p_max)
    samples = np.array(samples, dtype=np.int64)

    right_full = corpus[samples]
    left_full = corpus[samples - dist]

    ps = p_sweep(p_max)

    cov_buf = np.zeros((vocab_size, vocab_size), dtype=np.int64)
    right_sum = np.zeros(vocab_size, dtype=np.int64)
    left_sum = np.zeros(vocab_size, dtype=np.int64)

    prev_idx = 0
    data_list, onorm_list, fnorm_list = [], [], []

    for P in ps:
        r_slice = right_full[prev_idx:P]
        l_slice = left_full[prev_idx:P]
        np.add.at(cov_buf, (r_slice, l_slice), 1)
        np.add.at(right_sum, r_slice, 1)
        np.add.at(left_sum, l_slice, 1)
        prev_idx = P

        corr = cov_buf / P - np.outer(right_sum / P, left_sum / P)

        t0 = time.time()
        S = np.linalg.svd(corr, compute_uv=False)  # values only: cheaper than full U/S/V
        print(f"  P={P}: SVD took {time.time()-t0:.1f}s")

        onorm = float(S.max())
        fnorm = float(np.sqrt((S ** 2).sum()))
        print(f"  P={P}: op_norm={onorm:.6g} fro_norm={fnorm:.6g}")

        data_list.append(P)
        onorm_list.append(onorm)
        fnorm_list.append(fnorm)

    out_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"data": data_list, "op": onorm_list, "fro": fnorm_list}, out_path)
    print(f"Saved {out_path}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", type=str, required=True)
    ap.add_argument("--dist", type=int, required=True)
    ap.add_argument("--max_dist", type=int, default=257)
    ap.add_argument("--vocab_size", type=int, default=8192)
    ap.add_argument("--p_max", type=int, default=int(1.5e8))
    ap.add_argument("--base_seed", type=int, default=123456)
    ap.add_argument("--out_dir", type=str, required=True)
    ap.add_argument("--dataset_name", type=str, default="wikitext103.BPE8192")
    args = ap.parse_args()

    out_path = Path(args.out_dir) / (
        f"corr-norms-v-data_{args.dataset_name}_nmax{args.max_dist}_n{args.dist}.pt"
    )

    run(
        args.dataset,
        args.dist,
        args.max_dist,
        args.vocab_size,
        args.p_max,
        args.base_seed,
        out_path,
    )
