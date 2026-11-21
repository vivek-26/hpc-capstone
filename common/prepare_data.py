"""Tokenize WikiText-103 with the Pythia tokenizer into a flat uint16 memmap.

Run once on the Mac (needs the ``dev`` dependency group), then upload the ``.bin`` file to the
Runpod global volume (``/workspace/data/``). ``setup.sh`` copies it to the pod's local disk.

    uv run python -m common.prepare_data --out data/wikitext103_pythia.bin

Model quality is irrelevant here, so ~50M tokens are plenty; the default
cap keeps the file at ~100 MB.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--out", default="data/wikitext103_pythia.bin")
    parser.add_argument("--tokenizer", default="EleutherAI/pythia-160m")
    parser.add_argument("--max-tokens", type=int, default=50_000_000)
    parser.add_argument("--dataset", default="Salesforce/wikitext")
    parser.add_argument("--subset", default="wikitext-103-raw-v1")
    args = parser.parse_args()

    from datasets import load_dataset
    from transformers import AutoTokenizer

    tok = AutoTokenizer.from_pretrained(args.tokenizer)
    eos = tok.eos_token_id
    assert tok.vocab_size < 2**16, "uint16 storage needs vocab < 65536"

    ds = load_dataset(args.dataset, args.subset, split="train")
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)

    buf: list[np.ndarray] = []
    total = 0
    batch = 2000
    for i in range(0, len(ds), batch):
        texts = [t for t in ds[i : i + batch]["text"] if t.strip()]
        if not texts:
            continue
        for ids in tok(texts, add_special_tokens=False)["input_ids"]:
            arr = np.asarray(ids + [eos], dtype=np.uint16)
            buf.append(arr)
            total += len(arr)
        print(f"\r{total / 1e6:7.1f}M tokens", end="", flush=True)
        if total >= args.max_tokens:
            break
    tokens = np.concatenate(buf)[: args.max_tokens]
    tokens.tofile(out)
    meta = {
        "dataset": f"{args.dataset}/{args.subset}",
        "tokenizer": args.tokenizer,
        "n_tokens": len(tokens),
        "dtype": "uint16",
        "eos_token_id": eos,
    }
    out.with_suffix(".json").write_text(json.dumps(meta, indent=2))
    print(f"\nwrote {out} ({len(tokens):,} tokens, {out.stat().st_size / 1e6:.0f} MB)")


if __name__ == "__main__":
    main()
