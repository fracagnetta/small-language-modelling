import argparse
import math
import os
import random
from pathlib import Path

import datasets
import numpy as np
import torch
from torch.utils.data import Dataset
from transformers import (
    AutoModelForCausalLM,
    AutoConfig,
    Trainer,
    TrainingArguments,
    default_data_collator,
)


class BlockDataset(Dataset):
    def __init__(self, npy_path: str, block_size: int, data_seed: int | None = None, n_blocks: int | None = None):
        # FIXME: user should ideally make the total blocks divisible by batch size
        corpus = np.load(npy_path, mmap_mode="r")
        print("number of training tokens:", len(corpus))

        n_tokens_requested = block_size * n_blocks
        assert len(corpus) >= n_tokens_requested
        print(f"Total tokens: {len(corpus)}, using: {n_tokens_requested}")

        if data_seed is not None:
            random.seed(data_seed)
            init_index = random.randint(0, len(corpus) - n_tokens_requested)
        else:
            init_index = 0

        self.tokens = corpus[init_index : init_index + n_tokens_requested]

        self.block_size = block_size
        self.total_blocks = len(self.tokens) // block_size
        self.n_blocks = (
            self.total_blocks if n_blocks is None else min(n_blocks, self.total_blocks)
        )

    def __len__(self):
        return self.n_blocks

    def __getitem__(self, idx):
        start_idx = idx * self.block_size
        x = np.asarray(self.tokens[start_idx : start_idx + self.block_size], dtype=np.int64)
        # For HF CausalLM loss: labels == input_ids (model shifts internally)
        return {"input_ids": torch.from_numpy(x), "labels": torch.from_numpy(x)}


def create_model(vocab_size, spec):
    """In general it seems good to round up vocab_size to multiple of 8 or 64"""
    config = AutoConfig.from_pretrained("meta-llama/Llama-3.2-1B")
    model = AutoModelForCausalLM.from_pretrained("meta-llama/Llama-3.2-1B")
    print(
        "Original number of parameters: {:.1f}M".format(
            sum(p.numel() for p in model.parameters()) / 1e6
        )
    )
    print(config)

    def get_model_size(modified_config):
        model = AutoModelForCausalLM.from_config(
            modified_config,
        )
        print(
            "Number of parameters: {:.1f}M".format(
                sum(p.numel() for p in model.parameters()) / 1e6
            )
        )
        return sum(p.numel() for p in model.parameters())

    # NOTE: these are options for model sizes, doing roughly proportional scaling
    # from a llama-3.2 1B model
    if spec == "small":
        config.hidden_size = 512
        config.intermediate_size = 1_792
        config.num_hidden_layers = 6
        config.num_attention_heads = 8
        config.num_key_value_heads = 8
    elif spec == "medium":
        config.hidden_size = 768
        config.intermediate_size = 2_688
        config.num_hidden_layers = 12
        config.num_attention_heads = 12
        config.num_key_value_heads = 12
    elif spec == "large":
        config.hidden_size = 1_024
        config.intermediate_size = 3_584
        config.num_hidden_layers = 16
        config.num_attention_heads = 16
        config.num_key_value_heads = 8
    elif spec == "xlarge":
        config.hidden_size = 2_048
        config.intermediate_size = 7_168
        config.num_hidden_layers = 16
        config.num_attention_heads = 16
        config.num_key_value_heads = 8
    else:
        raise ValueError("spec not supported")

    # config.head_dim = config.hidden_size // config.num_attention_heads
    print("head dim", config.head_dim, "expected:", config.hidden_size // config.num_attention_heads)
    config.vocab_size = vocab_size

    p = get_model_size(config)
    print((p - config.vocab_size * config.hidden_size) / 1e6)

    modified_config = config
    model = AutoModelForCausalLM.from_config(
        modified_config,
        # attn_implementation="flash_attention_2",
    )
    print(
        "Number of parameters: {:.1f}M".format(
            sum(p.numel() for p in model.parameters()) / 1e6
        )
    )

    # Resize embeddings (and lm_head for CausalLM models)
    # FIXME: crucial here that the same tokenizer is used
    model.resize_token_embeddings(config.vocab_size)

    # Ensure tying is enabled + re-tie (safe even if already tied)
    model.config.tie_word_embeddings = True
    model.tie_weights()
    w_in = model.get_input_embeddings().weight
    w_out = model.get_output_embeddings().weight
    assert w_in.data_ptr() == w_out.data_ptr(), "weights not tied"
    # model.config.tie_word_embeddings = False
    # w_in = model.get_input_embeddings().weight
    # w_out = model.get_output_embeddings().weight
    # assert w_in.data_ptr() != w_out.data_ptr(), "weights are tied"

    print("-" * 80)
    print(f"Updated config:\n{model.config}")
    print("-" * 80)
    return model


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument(
        "--train_dataset",
        type=str,
    )
    p.add_argument(
        "--val_dataset",
        type=str,
    )
    # NOTE: could also make the datasets fixed and not do indexing here
    p.add_argument(
        "--train_tokens",
        type=int,
    )
    p.add_argument(
        "--val_tokens",
        type=int,
    )
    p.add_argument(
        "--block_size",
        type=int,
        default=1_024,
    )
    p.add_argument(
        "--vocab_size",
        type=int,
        default=50_304,
    )
    p.add_argument(
        "--lr",
        type=float,
    )
    p.add_argument(
        "--weight_decay",
        type=float,
    )
    p.add_argument(
        "--n_epochs",
        type=int,
    )
    p.add_argument(
        "--batch_size",
        type=int,
    )
    p.add_argument(
        "--per_device_train_batch_size",
        type=int,
    )
    p.add_argument(
        "--spec",
        type=str,
    )
    p.add_argument(
        "--per_device_val_batch_size",
        type=int,
    )
    p.add_argument(
        "--eval_steps",
        type=int,
    )
    p.add_argument(
        "--output_dir",
        type=str,
    )
    p.add_argument(
        "--save_steps",
        type=int,
        default=500,
    )
    p.add_argument(
        "--logging_steps",
        type=int,
        default=50,
    )
    p.add_argument(
        "--global_seed",
        type=int,
    )
    return p.parse_args()


def main():
    args = parse_args()
    # set_seed(args.seed)
    os.environ["WANDB_PROJECT"] = "tinystories_hf"

    np.random.seed(args.global_seed)
    torch.manual_seed(args.global_seed)
    torch.cuda.manual_seed_all(args.global_seed)  # safe even if you’re on CPU

    # Instantiate datasets
    n_train_blocks = args.train_tokens // args.block_size
    n_val_blocks = args.val_tokens // args.block_size
    train_ds = BlockDataset(
        args.train_dataset, args.block_size, data_seed=1234, n_blocks=n_train_blocks
    )
    val_ds = BlockDataset(args.val_dataset, args.block_size, n_blocks=n_val_blocks)
    model = create_model(args.vocab_size, args.spec)

    # world_size = int(os.environ.get("WORLD_SIZE", "1"))
    # rank = int(os.environ.get("RANK", "0"))
    # print(f"Reporting from rank {rank}")

    world_size = 8
    assert args.batch_size % (args.per_device_train_batch_size * world_size) == 0
    gradient_accumulation_steps = args.batch_size // (
        args.per_device_train_batch_size * world_size
    )
    print(
        f"bs_per_dev={args.per_device_train_batch_size}, grad_acc={gradient_accumulation_steps}, W={world_size}"
    )

    if args.train_tokens < 5e8:
        run_name = f"P_2**{int(np.log2(args.train_tokens))}__lr_{args.lr}__wd_{args.weight_decay}__epochs_{args.n_epochs}__{args.spec}__seed{args.global_seed}__camera_ready"
    else:
        run_name = f"P_{args.train_tokens}__lr_{args.lr}__wd_{args.weight_decay}__epochs_{args.n_epochs}__{args.spec}__seed{args.global_seed}_camera_ready"
    out_dir = Path(args.output_dir) / run_name
    out_dir.mkdir(parents=True, exist_ok=True)

    # Gradient norm clipping
    targs = TrainingArguments(
        output_dir=out_dir,
        overwrite_output_dir=True,
        adam_beta1=0.9,
        adam_beta2=0.95,
        learning_rate=args.lr,
        weight_decay=args.weight_decay,
        lr_scheduler_type="cosine",
        warmup_ratio=0.01,  # 1% of steps
        num_train_epochs=args.n_epochs,
        # max_steps=args.max_steps,
        per_device_train_batch_size=args.per_device_train_batch_size,
        per_device_eval_batch_size=args.per_device_val_batch_size,
        gradient_accumulation_steps=gradient_accumulation_steps,
        dataloader_num_workers=8,
        dataloader_pin_memory=False,
        max_steps=-1,
        eval_strategy="steps",
        eval_steps=args.eval_steps,
        logging_steps=args.logging_steps,
        report_to="wandb",
        run_name=run_name,

        # Before
        save_steps=args.save_steps,
        # save_total_limit=None,

        # Only save best
        metric_for_best_model="eval_loss",
        greater_is_better=False,
        save_total_limit=1,
        load_best_model_at_end=True,

        project="tinystories_hf",

        bf16=True,
        fp16=False,
        torch_compile=True,
        dataloader_drop_last=True,
        # label_names=["labels"],
        remove_unused_columns=False,
        max_grad_norm=1.0,
    )

    trainer = Trainer(
        model=model,
        args=targs,
        train_dataset=train_ds,
        eval_dataset=val_ds,
        data_collator=default_data_collator,
    )

    trainer.train(resume_from_checkpoint=False)

    if val_ds is not None:
        metrics = trainer.evaluate()
        if "eval_loss" in metrics:
            metrics["eval_ppl"] = math.exp(metrics["eval_loss"])
        print(metrics)

    trainer.save_model(args.output_dir)


if __name__ == "__main__":
    main()
