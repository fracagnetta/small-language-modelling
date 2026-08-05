from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
"""
This script does a fair bit of hard-coding. See TODO blocks below.
"""
from torch.utils.data import DataLoader
from tqdm import tqdm
from transformers import AutoModelForCausalLM, AutoTokenizer, default_data_collator

from train_hf import BlockDataset

# TODO: specify run ID and step for checkpoint
# run_name = "P_2**20__lr_0.003__wd_10.0__epochs_28__large__seed1235__camera_ready"
# step = 670
# run_name = "P_2**21__lr_0.003__wd_10.0__epochs_28__large__seed1235__camera_ready"
# step = 1_530
# run_name = "P_2**22__lr_0.003__wd_3.0__epochs_28__large__seed1235__camera_ready"
# step = 2_810
# run_name = "P_2**23__lr_0.003__wd_3.0__epochs_28__large__seed1235__camera_ready"
# step = 5_630
# run_name = "P_2**24__lr_0.001__wd_3.0__epochs_24__large__seed1235__camera_ready"
# step = 5_630
# run_name = "P_2**25__lr_0.001__wd_3.0__epochs_8__large__seed1235__camera_ready"
# step = 5_120
# run_name = "P_2**26__lr_0.001__wd_3.0__epochs_8__large__seed1235__camera_ready"
# step = 12_240
# run_name = "P_2**27__lr_0.001__wd_3.0__epochs_8__large__seed1235__camera_ready"
# step = 24_480
run_name = "P_2**28__lr_0.001__wd_3.0__epochs_8__large__seed1235__camera_ready"
step = 49_040

# TODO: specify the `T` that was used to train the model
T = 512

# NOTE: `batch_size` is for forward passes performed for evaluation
batch_size = 8
# NOTE: `n_blocks` is a bit hacky, but specifies how many blocks of size `T` we want to go through in our dataset.
# For TinyStories eval this is a reasonable choice
n_blocks = 10_000

# TODO: specify these two directories
#   * `ckpt_dir` is expected to contain <run_name>/checkpoint-<step> with a HuggingFace checkpoint.
#      n-gram lossses will be saved to this dir
#   * `dataset_dir` is expected to contain tinystories/tinystories.BPE8192.valid.npy
ckpt_dir = "<fill in>"
dataset_dir = "<fill in>"

eval_dataset = dataset_dir / "tinystories" / "tinystories.BPE8192.valid.npy"

# ---- load model (checkpoint dir or HF repo id)
ckpt_dir = ckpt_dir / run_name / f"checkpoint-{step}"
device = "cuda"
model = AutoModelForCausalLM.from_pretrained(ckpt_dir)
model.to(device)
model.eval()

# If you need a tokenizer for decoding/inspection (not required for loss):
# tok = AutoTokenizer.from_pretrained(ckpt_dir, use_fast=False)
eos_id = 1
print(f"EOS: {eos_id}")

# ---- dataset + dataloader ----
# your BlockDataset returns dict(input_ids, labels), both [block_size]
ds = BlockDataset(eval_dataset, block_size=T, data_seed=None, n_blocks=n_blocks)

dl = DataLoader(
    ds,
    batch_size=batch_size,
    shuffle=False,
    collate_fn=default_data_collator,  # fine (will stack tensors)
    num_workers=0,
    pin_memory=(device == "cuda"),
)


# ---- iterate and compute per-token loss ----
all_token_losses = []  # list of tensors [B, T-1] per batch (or stream them)
all_valid_masks = []  # list of tensors [B, T-1] per batch (or stream them)

with torch.no_grad():
    for batch in tqdm(dl):
        input_ids = batch["input_ids"].to(device)  # [B, T]
        labels = batch["labels"].to(device)  # [B, T]
        attention_mask = torch.ones_like(input_ids)  # [B, T] (since fixed blocks)

        out = model(input_ids=input_ids, attention_mask=attention_mask)
        logits = out.logits  # [B, T, V]

        # Shift for causal LM token-level loss
        shift_logits = logits[:, :-1, :].contiguous()  # [B, T-1, V]
        shift_labels = labels[:, 1:].contiguous()  # [B, T-1]

        # Per-token cross-entropy (no reduction)
        # Result: [B, T-1]
        token_loss = F.cross_entropy(
            shift_logits.view(-1, shift_logits.size(-1)),
            shift_labels.view(-1),
            reduction="none",
        ).view(shift_labels.size())

        eos_before = (input_ids == eos_id).cumsum(dim=1)
        valid = (eos_before[:, :-1] == 0)
        all_valid_masks.append(valid.detach().cpu())

        all_token_losses.append(token_loss.detach().cpu())

# Concatenate to [N_examples, T-1]
token_losses = torch.cat(all_token_losses, dim=0)
print(token_losses.shape)
np.save(ckpt_dir / "ln.npy", token_losses.cpu().numpy())

valid_masks = torch.cat(all_valid_masks, dim=0)
print(valid_masks.shape)
np.save(ckpt_dir / "ln_masks.npy", valid_masks.cpu().numpy())
