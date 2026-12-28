#!/usr/bin/env python3
"""Generate an original tiny LLaMA2.c-style FP32 checkpoint and tokenizer.

No downloads, corpora, pretrained or personal data. The toy model's zero
transformer projections and chosen embeddings make greedy continuation known.
"""
import argparse
from pathlib import Path
import struct

DIM, HIDDEN, LAYERS, HEADS, KV_HEADS, CONTEXT = 8, 12, 1, 4, 2, 32
VOCAB = 259
A, B = ord("A") + 3, ord("B") + 3


def create(root: Path, untied=False, *, untied_winner=ord("B")):
    if type(untied_winner) is not int or not 0 <= untied_winner <= 255:
        raise ValueError("untied_winner must be an exact byte value")
    root = Path(root)
    root.mkdir(parents=True, exist_ok=True)
    model, tokenizer = root / "toy-model.bin", root / "toy-tokenizer.bin"
    if model.exists() or model.is_symlink() or tokenizer.exists() or tokenizer.is_symlink():
        raise FileExistsError("toy fixture will not overwrite an existing file")

    kv_dim = DIM // HEADS * KV_HEADS
    # Header int32 and all float32 explicitly little-endian. Positive vocab
    # shares embedding weights; negative vocab includes full legacy RoPE tables
    # and a distinct classifier. No implicit machine-native struct padding.
    signed_vocab = -VOCAB if untied else VOCAB
    raw = bytearray(struct.pack("<7i", DIM, HIDDEN, LAYERS, HEADS, KV_HEADS,
                                signed_vocab, CONTEXT))
    def f32(values):
        values = list(values)
        raw.extend(struct.pack(f"<{len(values)}f", *values))
    embedding = [0.0] * (VOCAB * DIM)
    embedding[A * DIM] = 1.0
    embedding[B * DIM] = 0.5
    embedding[1 * DIM] = 0.25
    f32(embedding)
    f32([1.0] * DIM)             # attention norm
    f32([0.0] * (DIM * DIM))     # Q
    f32([0.0] * (kv_dim * DIM))  # K: fewer heads than Q
    f32([0.0] * (kv_dim * DIM))  # V
    f32([0.0] * (DIM * DIM))     # O
    f32([1.0] * DIM)             # FFN norm
    f32([0.0] * (HIDDEN * DIM))  # gate
    f32([0.0] * (DIM * HIDDEN))  # down
    f32([0.0] * (HIDDEN * DIM))  # up
    f32([1.0] * DIM)             # final norm
    if untied:
        # Actual complete optional legacy RoPE tables required for untied files.
        n = CONTEXT * (DIM // HEADS) // 2
        f32([1.0] * n)
        f32([0.0] * n)
        classifier = [0.0] * (VOCAB * DIM)
        classifier[A * DIM] = 0.25
        classifier[(untied_winner + 3) * DIM] = 2.0  # Force the chosen raw-byte token.
        f32(classifier)
    pieces = [b"<unk>", b"<s>", b"</s>"] + [
        f"<0x{i:02X}>".encode("ascii") for i in range(256)]
    tok = bytearray(struct.pack("<i", max(map(len, pieces))))
    for i, piece in enumerate(pieces):
        tok.extend(struct.pack("<fi", 0.0 if i < 3 else -10.0, len(piece)))
        tok.extend(piece)
    with model.open("xb") as f:
        f.write(raw)
    with tokenizer.open("xb") as f:
        f.write(tok)
    return model, tokenizer


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("output_dir", type=Path)
    p.add_argument("--untied", action="store_true")
    args = p.parse_args()
    model, tokenizer = create(args.output_dir, args.untied)
    print(model)
    print(tokenizer)
