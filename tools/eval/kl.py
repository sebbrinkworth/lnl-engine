#!/usr/bin/env python3
"""Fidelity of a quantised model: teacher-forced KL divergence from its BF16 weights.

Every variant reads the same fixed text and predicts each next token. Three steps:

  lnl --model lfm3-1.7b --weights i8.nnpu --tokenizer tokenizer.json \\
      --score text.txt --positions 1024:2048 --logits i8.f16
  kl.py reference --src weights/LFM3-1.7B --tokens i8.f16.tokens --positions 1024:2048 --out bf16.f16
  kl.py compare --tokens i8.f16.tokens --positions 1024:2048 --ref bf16.f16 i8=i8.f16 i4all=i4all.f16

`--positions A:B` are the logits after the tokens A..B. `lnl` takes one token at a time through the code that serves
requests; `reference` computes in f32 on the CPU. Logits are stored as f16, [positions, vocab], and the tokens, which
`lnl` writes next to them, as u32. Reported over all positions: forward KL(reference || variant) in nats (mean,
median, p99, largest), how often both rank the same token first, |log p - log p_ref| of the text's next token (mean,
largest), and the mean negative log-likelihood of the text for both. A text the packs were not tuned on should be used.

Needs Python 3 and numpy; the reference takes about a minute per 4096 tokens and 2 GB, with a numpy that has a fast BLAS.
The wheels from PyPI do; some distributions link the reference BLAS, which takes over 20 times as long.
"""
import argparse
import json
import math
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "repack"))
from lfm3_common import SafetensorsReader, find_safetensors  # noqa: E402

VOCAB = 128_000
HEADS, KV_HEADS, HEAD_DIM, WINDOW = 16, 4, 128, 256


def rmsnorm(x, w):
    return x / np.sqrt(np.mean(x * x, -1, keepdims=True) + np.float32(1e-5)) * w


def sigmoid(x):
    return 1 / (1 + np.exp(-x))


def rope(x, theta, pairs):
    """Rotate the first `pairs` of the 64 pairs of `x` [tokens, heads, 128]; the halves of a pair are 64 apart."""
    angle = np.arange(len(x))[:, None] * theta ** (-np.arange(64) / 64) * (np.arange(64) < pairs)
    cos, sin = (f(angle).astype(np.float32)[:, None] for f in (np.cos, np.sin))
    a, b = x[..., :64], x[..., 64:]
    return np.concatenate([a * cos - b * sin, b * cos + a * sin], -1)


def attention(q, k, v, window):
    """Causal attention of one query head, in chunks of rows to bound the memory."""
    out = np.empty_like(q)
    for a in range(0, len(q), 512):
        b = min(a + 512, len(q))
        low = max(0, a - window + 1) if window else 0
        s = q[a:b] @ k[low:b].T / np.float32(math.sqrt(HEAD_DIM))
        row, key = np.arange(a, b)[:, None], np.arange(low, b)[None]
        s[(key > row) | (row - key >= window if window else False)] = -np.inf
        s = np.exp(s - s.max(-1, keepdims=True))
        out[a:b] = s / s.sum(-1, keepdims=True) @ v[low:b]
    return out


def reference(src, tokens, first):
    """Logits after the tokens `first..`, one chunk of rows at a time."""
    r = SafetensorsReader(find_safetensors(src, "."))
    prefix = next(k for k in r.meta if k.endswith("embed_tokens.weight"))[:-len("embed_tokens.weight")]
    w = lambda name: r.get_f32(prefix + name + ".weight")
    n = len(tokens)
    x = r.take_rows_f32(prefix + "embed_tokens.weight", tokens)
    for i in range(24):
        t, p = time.time(), f"layers.{i}."
        h = rmsnorm(x, w(p + "operator_norm"))
        if i % 2 == 0 and i > 0:
            a, full = p + "self_attn.", i % 4 == 2
            q = rmsnorm((h @ w(a + "q_proj").T).reshape(n, HEADS, HEAD_DIM), w(a + "q_norm"))
            k = rmsnorm((h @ w(a + "k_proj").T).reshape(n, KV_HEADS, HEAD_DIM), w(a + "k_norm"))
            v = (h @ w(a + "v_proj").T).reshape(n, KV_HEADS, HEAD_DIM)
            q, k = (rope(y, 1e6, 32) if full else rope(y, 1e4, 64) for y in (q, k))
            y = np.stack([attention(*(np.ascontiguousarray(z) for z in (q[:, j], k[:, j // 4], v[:, j // 4])), 0 if full else WINDOW)
                          for j in range(HEADS)], 1)
            y *= sigmoid(h @ w(a + "gate_proj").T)[..., None]
            y = y.reshape(n, -1) @ w(a + "o_proj").T
        else:
            b, c, g = np.split(h @ w(p + "conv.in_proj").T, 3, -1)
            g = np.concatenate([np.zeros((6, g.shape[1]), np.float32), b * g])
            kernel = w(p + "conv.conv")[:, 0]
            y = (c * sum(g[j:j + n] * kernel[:, j] for j in range(7))) @ w(p + "conv.out_proj").T
        x = x + rmsnorm(y, w(p + "post_operator_norm"))
        h = rmsnorm(x, w(p + "ffn_norm"))
        u = h @ w(p + "feed_forward.w1").T
        u = (u * sigmoid(u) * (h @ w(p + "feed_forward.w3").T)) @ w(p + "feed_forward.w2").T
        x = x + rmsnorm(u, w(p + "post_ffn_norm"))
        print(f"layer {i:2}: {time.time() - t:.1f} s", file=sys.stderr, flush=True)
    x, head = rmsnorm(x[first:], w("embedding_norm")), w("embed_tokens").T
    for i in range(0, len(x), 128):
        yield x[i:i + 128] @ head


def log_softmax(x):
    x = x.astype(np.float64)
    x -= x.max(-1, keepdims=True)
    return x - np.log(np.exp(x).sum(-1, keepdims=True))


def compare(ref, test, targets=None, chunk=32):
    kl, top1, dlp, lr, lt = [], [], [], [], []
    for i in range(0, len(ref), chunk):
        a, b = log_softmax(ref[i:i + chunk]), log_softmax(test[i:i + chunk])
        pa = np.exp(a)
        kl.append(np.where(pa > 0, pa * (a - b), 0).sum(-1))
        ia = a.argmax(-1)
        top1.append(ia == b.argmax(-1))
        t = ia if targets is None else targets[i:i + chunk]
        r = np.arange(len(a))
        lr.append(a[r, t]); lt.append(b[r, t])
    kl, top1, lr, lt = map(np.concatenate, (kl, top1, lr, lt))
    d = np.abs(lt - lr)
    return dict(n=len(kl), kl=kl.mean(), kl_p50=np.median(kl), kl_p99=np.percentile(kl, 99), kl_max=kl.max(),
                top1=top1.mean(), dlogp_mean=d.mean(), dlogp_max=d.max(), nll_ref=-lr.mean(), nll=-lt.mean())


HEAD = f"{'variant':24}{'n':>6}{'KL':>10}{'p50':>10}{'p99':>9}{'max':>8}{'top-1':>8}{'dlogp':>8}{'max':>7}{'NLL ref':>9}{'NLL':>8}"


def row(name, m):
    return (f"{name:24}{m['n']:6}{m['kl']:10.5f}{m['kl_p50']:10.6f}{m['kl_p99']:9.4f}{m['kl_max']:8.3f}{100 * m['top1']:7.2f}%"
            f"{m['dlogp_mean']:8.4f}{m['dlogp_max']:7.2f}{m['nll_ref']:9.4f}{m['nll']:8.4f}")


def positions(text):
    a, b = map(int, text.split(":"))
    return a, b


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)
    a = sub.add_parser("reference", help="logits of the BF16 weights")
    a.add_argument("--src", required=True, help="directory or file of the safetensors")
    a.add_argument("--out", required=True)
    b = sub.add_parser("compare", help="KL divergence and top-1 agreement")
    b.add_argument("--ref", required=True)
    b.add_argument("--json", help="also write the numbers here")
    b.add_argument("tests", nargs="+", metavar="NAME=FILE")
    for s in (a, b):
        s.add_argument("--tokens", required=True)
        s.add_argument("--positions", type=positions, required=True, metavar="A:B")
    a = p.parse_args()
    (first, end), tokens = a.positions, np.fromfile(a.tokens, np.uint32).astype(np.int64)
    if a.cmd == "reference":
        with open(a.out, "wb") as f:
            for rows in reference(a.src, tokens[:end], first):
                rows.astype(np.float16).tofile(f)
        return
    n = min(end, len(tokens) - 1) - first
    load = lambda f: np.memmap(f, np.float16, "r").reshape(-1, VOCAB)
    ref, out = load(a.ref), {}
    print(HEAD)
    for test in a.tests:
        name, file = test.split("=", 1)
        x = load(file)
        if min(len(x), len(ref)) < n:
            sys.exit(f"{file} or the reference has fewer than {n} positions")
        out[name] = compare(ref[:n], x[:n], tokens[first + 1:first + 1 + n])
        print(row(name, out[name]))
    if a.json:
        Path(a.json).write_text(json.dumps({k: {m: float(x) for m, x in v.items()} for k, v in out.items()}, indent=1))


if __name__ == "__main__":
    main()
