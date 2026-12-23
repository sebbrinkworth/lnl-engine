#!/usr/bin/env python3
"""Build the optional 49K draft head that `lnl --draft-head` reads.

The drafter proposes tokens with the target's LM head. This tool makes a smaller
copy with the 49152 most likely tokens, which takes the NPU less time per round.
The target still scores its whole vocabulary, so the output does not change, and
`lnl` works without this file.

A token is kept if it is a control token, an ASCII byte, or occurs in a corpus.
The rest is filled up in the order of the vocabulary, which byte-pair merging has
already sorted by frequency. The corpus is the text of this repository, which adds
source code, and whatever `--corpus` names. Add a few MB of what you will ask for:
documents in your language, or your own code. Nothing is downloaded.

Best of all are answers of the model itself, which hold the words it will draft again.
`--outputs` takes them from the log of `lnl --suite --prompts FILE --json LOG`, FILE
having one message per line. On 24 messages about other topics, 69000 tokens of
answers to 72 messages made speculative decoding about 1 % faster.

Examples:
  build_freq_vocab.py --src weights/LFM3-VL-2B
  build_freq_vocab.py --src weights/LFM3-1.7B --out-prefix lfm3-1.7b
  build_freq_vocab.py --src weights/LFM3-VL-2B --corpus ~/notes --corpus book.txt
  build_freq_vocab.py --src weights/LFM3-VL-2B --outputs answers.jsonl
  build_freq_vocab.py --src weights/LFM3-VL-2B --dry-run    # only report coverage

Needs Python 3, numpy and gcc, and `tokenizer.json` next to the weights.

File format, little-endian: a 4096-byte header (see `write_head`), a u32 token id
per rank for the whole vocabulary, the rows of the first 49152 ranks as rotated
INT4, and an f32 scale per row.
"""
from __future__ import annotations

import argparse
import json
import os
import struct
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from lfm3_common import (
    BYTE_CHARS, HEADER_SIZE, KIND_FLAG_H64_SIGNED, KIND_KG_I4, WEIGHTS,
    SafetensorsReader, Tokenizer, dequant_codes_np, find_safetensors, h64_forward_c,
    h64_make_signs, h64_seed_for_tensor, quantize_rows_c, row_bytes,
)

REPO = Path(__file__).resolve().parents[2]
# Fixed places, so that weights, builds and other files in the clone never count.
REPO_TEXT = ("README.md", "docs", "crates", "tools")
TEXT_SUFFIXES = {
    ".c", ".cc", ".cpp", ".css", ".go", ".h", ".hpp", ".html", ".java", ".js", ".json", ".kt", ".md",
    ".py", ".rs", ".rst", ".sh", ".sql", ".swift", ".tex", ".toml", ".ts", ".tsx", ".txt", ".yaml", ".yml",
}
SKIP_DIRS = {"target", "node_modules", "__pycache__"}

ROWS = 49152  # 8192 for each of the NPU's six tiles
TILE_ROWS = 8192
MAGIC = b"DF2LMI4\x00"
EMBEDDINGS = ("model.language_model.embed_tokens.weight", "model.embed_tokens.weight")
CHUNK_ROWS = 2048


def text_files(path: Path) -> list[Path]:
    """`path` itself, or the text files below it, without hidden ones."""
    if path.is_file():
        return [path]
    if not path.is_dir():
        sys.exit(f"no corpus at {path}")
    files = []
    for folder, dirs, names in os.walk(path):
        dirs[:] = sorted(d for d in dirs if d not in SKIP_DIRS and not d.startswith("."))
        files += [Path(folder, n) for n in sorted(names)
                  if Path(n).suffix.lower() in TEXT_SUFFIXES and not n.startswith(".")]
    if not files:
        sys.exit(f"no text files in {path}")
    return files


def count_tokens(tok: Tokenizer, files: list[Path], vocab: int) -> tuple[np.ndarray, np.ndarray]:
    """Token counts of the first nine tenths of every file, and of the rest."""
    train, held_out = np.zeros(vocab, np.int64), np.zeros(vocab, np.int64)
    for path in files:
        ids = np.asarray(tok.encode(path.read_text(encoding="utf-8", errors="ignore")), np.int64)
        split = len(ids) - len(ids) // 10
        train += np.bincount(ids[:split], minlength=vocab)
        held_out += np.bincount(ids[split:], minlength=vocab)
    return train, held_out


def count_outputs(path: Path, vocab: int) -> tuple[np.ndarray, np.ndarray]:
    """As `count_tokens`, of every answer in a log of `lnl --suite`."""
    counts = np.zeros((2, vocab), np.int64)
    with open(path, encoding="utf-8") as f:
        cases = [c for c in map(json.loads, f) if c["type"] == "case"]
    # Both modes give the same tokens; count each answer once.
    answers = {c["case"]: c["tokens"] for c in cases}
    if not answers:
        sys.exit(f"no answers in {path}")
    for ids in answers.values():
        split = len(ids) - len(ids) // 10
        counts[0] += np.bincount(ids[:split], minlength=vocab)
        counts[1] += np.bincount(ids[split:], minlength=vocab)
    return counts[0], counts[1]


def rank_tokens(tok: Tokenizer, counts: np.ndarray) -> np.ndarray:
    """All token ids: control tokens and ASCII bytes, then by count, then by id."""
    pinned = np.zeros(len(counts), bool)
    pinned[list(tok.special.values())] = True
    pinned[[tok.vocab[BYTE_CHARS[b]] for b in range(128)]] = True
    return np.lexsort((np.arange(len(counts)), -counts, ~pinned)).astype("<u4")


def coverage(order: np.ndarray, counts: np.ndarray) -> float:
    return counts[order[:ROWS]].sum() / max(counts.sum(), 1)


def write_head(path: Path, reader: SafetensorsReader, tensor: str, order: np.ndarray) -> float:
    """Write the head and return the cosine between its rows and the original ones."""
    vocab, cols = reader.shape(tensor)
    stride = row_bytes(KIND_KG_I4, cols)
    seed = h64_seed_for_tensor("output.weight")
    order_off = HEADER_SIZE
    data_off = order_off + 4 * vocab
    scales_off = data_off + ROWS * stride
    header = bytearray(HEADER_SIZE)
    header[:8] = MAGIC
    struct.pack_into("<4IQ6I", header, 8, 1, HEADER_SIZE, ROWS, cols, seed, KIND_KG_I4,
                     KIND_KG_I4 | KIND_FLAG_H64_SIGNED, stride, TILE_ROWS, ROWS // TILE_ROWS, vocab)
    struct.pack_into("<6Q", header, 56, order_off, 4 * vocab, data_off, ROWS * stride, scales_off, 4 * ROWS)
    # Scales minimise the squared error; the order maps ranks to token ids.
    struct.pack_into("<4I", header, 104, 1, 0, 1, 0)

    signs = h64_make_signs(seed, cols)
    all_scales, dot, norm, norm_q = [], 0.0, 0.0, 0.0
    path.parent.mkdir(parents=True, exist_ok=True)
    partial = path.with_name(path.name + ".partial")
    with open(partial, "wb") as f:
        f.write(header)
        f.write(order.astype("<u4").tobytes())
        for start in range(0, ROWS, CHUNK_ROWS):
            rows = reader.take_rows_f32(tensor, order[start:start + CHUNK_ROWS])
            h64_forward_c(rows, signs)
            codes, scales = quantize_rows_c(rows, KIND_KG_I4, mse=True)
            f.write(codes.tobytes())
            all_scales.append(scales.astype("<f4"))
            # The rotation keeps angles, so they can be compared here.
            stored = dequant_codes_np(codes, scales, KIND_KG_I4, cols)
            dot += np.vdot(rows, stored).item()
            norm += np.vdot(rows, rows).item()
            norm_q += np.vdot(stored, stored).item()
        f.write(np.concatenate(all_scales).tobytes())
    os.replace(partial, path)
    return dot / (norm * norm_q) ** 0.5


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--src", help="target model: its directory or .safetensors file [weights/LFM3-VL-2B]")
    ap.add_argument("--tokenizer", type=Path, help="tokenizer.json [next to the weights]")
    ap.add_argument("--corpus", type=Path, action="append", default=[], metavar="PATH",
                    help="more text, a file or a directory; may be repeated")
    ap.add_argument("--outputs", type=Path, action="append", default=[], metavar="LOG",
                    help="answers in a --json log of lnl --suite; may be repeated")
    ap.add_argument("--out-dir", type=Path, default=WEIGHTS, help="[weights/ in the repository]")
    ap.add_argument("--out-prefix", help="file name prefix, e.g. lfm3-1.7b")
    ap.add_argument("--order-out", type=Path, metavar="FILE",
                    help="also write the order alone, one u32 token id per rank")
    ap.add_argument("--dry-run", action="store_true", help="report coverage and write nothing")
    args = ap.parse_args()

    src = find_safetensors(args.src, "LFM3-VL-2B")
    tokenizer = args.tokenizer or src.with_name("tokenizer.json")
    if not tokenizer.is_file():
        sys.exit(f"no tokenizer at {tokenizer}; download it or pass --tokenizer")
    reader = SafetensorsReader(src)
    tensor = next((t for t in EMBEDDINGS if t in reader.meta), None)
    if tensor is None:
        sys.exit(f"{src} is not an LFM3 target model; the drafter's own weights are not needed here")
    vocab = reader.shape(tensor)[0]

    start = time.time()
    tok = Tokenizer(tokenizer)
    repo = [f for name in REPO_TEXT for f in text_files(REPO / name)]
    train, held_out = count_tokens(tok, repo, vocab)
    sources = [("this repository", held_out)]
    for path in args.corpus:
        more, held_out = count_tokens(tok, text_files(path.expanduser()), vocab)
        train += more
        sources.append((str(path), held_out))
    for path in args.outputs:
        more, held_out = count_outputs(path.expanduser(), vocab)
        train += more
        sources.append((str(path), held_out))
    order = rank_tokens(tok, train)
    print(f"{train.sum()} tokens, {np.count_nonzero(train)} different ones, in {time.time() - start:.1f} s")
    if np.count_nonzero(train) > ROWS:
        print(f"the corpus has more different tokens than the head has rows; the {ROWS} most frequent are kept")
    print("share of the last tenth of each file that the head covers, and of its first tokens by id alone:")
    by_id = rank_tokens(tok, np.zeros_like(train))
    for name, counts in sources:
        print(f"  {name}: {coverage(order, counts):.2%}, {coverage(by_id, counts):.2%}")
    if args.dry_run:
        return

    if args.order_out:
        args.order_out.parent.mkdir(parents=True, exist_ok=True)
        order.tofile(args.order_out)
    prefix = f"{args.out_prefix}-" if args.out_prefix else ""
    out = args.out_dir / f"{prefix}dflash2_lmhead_49k_i4.bin"
    cos = write_head(out, reader, tensor, order)
    print(f"wrote {out}, {out.stat().st_size / 1e6:.1f} MB, cosine to the original rows {cos:.5f}")


if __name__ == "__main__":
    main()
