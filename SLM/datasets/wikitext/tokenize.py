import re
from datasets import load_dataset

title_re = re.compile(r"^= [^=].* =$")
section_re = re.compile(r"^==+ [^=].* ==+$")


def wikitext_articles(split, variant="wikitext-103-raw-v1", keep_section_headers=True):
    ds = load_dataset("wikitext", variant, split=split)

    docs = []
    cur = []

    for line in ds["text"]:
        line = line.strip()
        if not line:
            continue

        # new article boundary
        if title_re.match(line):
            if cur:
                docs.append("\n".join(cur))
                cur = []
            # keep the title (optionally strip "= ")
            cur.append(line)  # or: cur.append(line.strip("=").strip())
            continue

        # section header
        if section_re.match(line):
            if keep_section_headers:
                cur.append(line)  # or stripped version
            continue

        cur.append(line)

    if cur:
        docs.append("\n".join(cur))

    return docs


train_docs = wikitext_articles("train")
valid_docs = wikitext_articles("validation")
test_docs = wikitext_articles("test")

print(len(train_docs), len(valid_docs), len(test_docs))
print("First doc:\n", train_docs[0][:500])

#################################################################
# Train tokenizer
#################################################################

from tokenizers import Tokenizer
from tokenizers.models import BPE
from tokenizers.trainers import BpeTrainer
from tokenizers.pre_tokenizers import Whitespace

target_vocab_size = 8192

tokenizer = Tokenizer(BPE(unk_token="[UNK]"))
trainer = BpeTrainer(vocab_size=target_vocab_size, special_tokens=["[UNK]", "<eos>"])

tokenizer.pre_tokenizer = Whitespace()

# train on train+valid (your previous pattern)
iterator = train_docs + valid_docs
tokenizer.train_from_iterator(iterator, trainer=trainer)

# convenience ids
EOS = tokenizer.token_to_id("<eos>")
print("EOS id:", EOS)

#################################################################
# Tokenize dataset
#################################################################

import numpy as np


def tokenize_docs_to_npy(
    docs, tokenizer, out_path_tokens, out_path_offsets=None, dtype=np.uint32
):
    EOS = tokenizer.token_to_id("<eos>")

    all_tokens = []
    doc_offsets = [0]  # optional

    for doc in docs:
        ids = tokenizer.encode(doc).ids
        if len(ids) == 0:
            continue
        all_tokens.extend(ids)
        all_tokens.append(EOS)
        doc_offsets.append(len(all_tokens))

    arr = np.array(all_tokens, dtype=dtype)
    np.save(out_path_tokens, arr)

    if out_path_offsets is not None:
        np.save(out_path_offsets, np.array(doc_offsets, dtype=np.int64))

    print("Saved", out_path_tokens, "tokens:", arr.shape, "docs:", len(doc_offsets) - 1)

from pathlib import Path
# TODO: specify output dir for dataset
out_dir = "<specify>"
out_dir = out_dir / "wikitext103"

tokenizer_path = out_dir / "wikitext103.BPE8192.tokenizer.json"
tokenizer.save(str(tokenizer_path))

train_tokens_path = out_dir / f"wikitext103.BPE{target_vocab_size}.train.npy"
tokenize_docs_to_npy(
    train_docs,
    tokenizer,
    train_tokens_path, 
    out_dir / f"wikitext103.BPE{target_vocab_size}.train.doc_offsets.npy",
)

valid_tokens_path = out_dir / f"wikitext103.BPE{target_vocab_size}.valid.npy"
tokenize_docs_to_npy(
    valid_docs,
    tokenizer,
    valid_tokens_path,
    out_dir / f"wikitext103.BPE{target_vocab_size}.valid.doc_offsets.npy",
)

valid_plus_test_tokens_path = out_dir / f"wikitext103.BPE{target_vocab_size}.valid_and_test.npy"
tokenize_docs_to_npy(
    valid_docs + test_docs,
    tokenizer,
    valid_plus_test_tokens_path,
    out_dir / f"wikitext103.BPE{target_vocab_size}.valid_and_test.doc_offsets.npy",
)
# tokenize_docs_to_npy(
#     test_docs,
#     tokenizer,
#     out_dir / f"wikitext103.BPE{target_vocab_size}.test.npy",
#     out_dir / f"wikitext103.BPE{target_vocab_size}.test.doc_offsets.npy",
# )

import json

def save_meta_json(meta_path, *, vocab_size, eos_token_id, unk_token_id, tokenizer_file, train_tokens_npy, valid_tokens_npy):
    train_size = int(np.load(train_tokens_npy, mmap_mode="r").shape[0])
    valid_size = int(np.load(valid_tokens_npy, mmap_mode="r").shape[0])

    meta = {
        "vocab_size": int(vocab_size),
        "eos_token_id": int(eos_token_id),
        "unk_token_id": int(unk_token_id),
        "tokenizer_file": str(tokenizer_file),
        "train_size": train_size,
        "valid_size": valid_size,
    }

    meta_path = Path(meta_path)
    meta_path.parent.mkdir(parents=True, exist_ok=True)
    with meta_path.open("w", encoding="utf-8") as f:
        json.dump(meta, f, indent=2)
        f.write("\n")

save_meta_json(
    out_dir / "wikitext103.BPE8192.meta.json",
    vocab_size=target_vocab_size,
    eos_token_id=tokenizer.token_to_id("<eos>"),
    unk_token_id=tokenizer.token_to_id("[UNK]"),
    tokenizer_file=tokenizer_path,
    train_tokens_npy=train_tokens_path,
    valid_tokens_npy=valid_tokens_path,
)
