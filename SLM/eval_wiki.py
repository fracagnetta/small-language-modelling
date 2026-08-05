"""
Evaluate a wikitext checkpoint and save its per-position n-gram loss curve as
`ln_{step}.npy` inside the checkpoint's run directory — the file consumed by
`quick_save_learning_curves.ipynb` to build the paper's wikitext learning-curve
`.pt` files.

Trimmed/parametrized version of the original `SLM/eval_wiki.py`, which hardcoded
one (run_name, step, architecture) triple at a time and required manually
commenting/uncommenting blocks to switch checkpoints. Here the architecture
(depth, embedding dim, n_heads), block size T, and rope flag are all parsed
directly out of `run_name` instead, since the naming convention already encodes
them (e.g. "..._d16_demb1728_nh16_..._T_512__rope").

The 8 (run_name, step) pairs below are the checkpoints that actually produced
`learning-curve_wikitext.BPE8192_T512_d12_rope.pt` (confirmed via the executed
output in quick_save_learning_curves.ipynb, which prints
Ps=[2**20, ..., 2**27] for exactly this list) — i.e. likely what was used for
the paper's non-llama wikitext n-gram loss curve. Not re-validated against the
actual checkpoint files on scratch (no need for that here); pass one via
--run_name/--step to evaluate it.
"""
import argparse
import re
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch
import torch.nn as nn

sys.path.append("SLM")
import init as slm_init
import measures

V = 8_192
TOKENS_PATH = "/scratch/users/aravento/wikitext103/wikitext103.BPE8192.valid_and_test.npy"
B = 64

# The 8 checkpoints behind learning-curve_wikitext.BPE8192_T512_d12_rope.pt
LIKELY_USED_RUNS = [
    ("wiki__lr_1e-2__ep_12__wd_0.1__bs_4__n_train_1_048_576__n_test_128_000__d12_demb768_nh12_ffwd4_seed1235_minlr_0__T_512__rope", 6_144),
    ("wiki__lr_1e-2__ep_12__wd_0.1__bs_4__n_train_2_097_152__n_test_128_000__d12_demb768_nh12_ffwd4_seed1234_minlr_0__T_512__rope", 12_288),
    ("wiki__lr_3e-3__ep_16__wd_0.1__bs_4__n_train_4_194_304__n_test_128_000__d12_demb768_nh12_ffwd4_seed1234_minlr_0__T_512__rope", 32_768),
    ("wiki__lr_3e-3__ep_12__wd_0.03__bs_4__n_train_8_388_608__n_test_128_000__d12_demb768_nh12_ffwd4_seed1234_minlr_0__T_512__rope", 49_152),
    ("wiki__lr_3e-3__ep_12__wd_0.1__bs_4__n_train_16_777_216__n_test_128_000__d12_demb768_nh12_ffwd4_seed1234_minlr_0__T_512__rope", 98_304),
    ("wiki__lr_3e-3__ep_8__wd_0.03__bs_4__n_train_33_554_432__n_test_128_000__d16_demb1728_nh16_ffwd4_seed1234_minlr_0__T_512__rope", 131_072),
    ("wiki__lr_3e-3__ep_8__wd_0.03__bs_4__n_train_67_108_864__n_test_128_000__d16_demb1728_nh16_ffwd4_seed1234_minlr_0__T_512__rope", 262_144),
    ("wiki__lr_1e-3__ep_14__wd_0.03__bs_8__n_train_134_217_728__n_test_128_000__d12_demb768_nh12_ffwd4_seed1234_minlr_0__T_512__rope", 458_752),
]


def cfg_from_run_name(run_name):
    depth = int(re.search(r"_d(\d+)_demb", run_name).group(1))
    d_embedding = int(re.search(r"_demb(\d+)_nh", run_name).group(1))
    n_heads = int(re.search(r"_nh(\d+)_ffwd", run_name).group(1))
    T_match = re.search(r"_T_(\d+)", run_name)
    T = int(T_match.group(1)) if T_match else 512
    rope = run_name.endswith("__rope")

    cfg = SimpleNamespace(
        vocab_size=V,
        block_size=T,
        d_embedding=d_embedding,
        n_heads=n_heads,
        ffwd_size=4,
        depth=depth,
        dropout=False,
        device="cpu",
        rope=rope,
    )
    return cfg, T


def run(run_name, step, ckpt_dir):
    cfg, T = cfg_from_run_name(run_name)
    ckpt_path = ckpt_dir / run_name / f"t{step}.pt"

    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    model = slm_init.init_model(cfg, seed=1234)  # seed shouldn't matter
    try:
        model.load_state_dict(ckpt["model"], strict=True)
    except KeyError:
        model.load_state_dict(ckpt["best"]["model"], strict=True)
    model.to("cuda").eval()

    valid_corpus = np.load(TOKENS_PATH).astype("long")
    print("number of validation tokens:", len(valid_corpus))
    val_loader = slm_init.MyTextDataLoader(B, T, torch.tensor(valid_corpus))
    print("wasted tokens:", len(valid_corpus) - val_loader.n_batches * B * T)

    criterion = nn.CrossEntropyLoss(reduction="mean")
    ngram_loss = measures.loss_by_token(model, criterion, val_loader, T, val_loader.n_batches, "cuda")

    print(ngram_loss.shape)
    out_path = ckpt_dir / run_name / f"ln_{step}.npy"
    np.save(out_path, ngram_loss.cpu().numpy())
    print(f"Saved {out_path}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--run_name", type=str, required=True, help="checkpoint run directory name")
    ap.add_argument("--step", type=int, required=True)
    ap.add_argument("--ckpt_dir", type=str, default="/scratch/users/aravento/SLM/ts_runs_wiki")
    args = ap.parse_args()

    run(args.run_name, args.step, Path(args.ckpt_dir))
