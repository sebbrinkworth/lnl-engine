#!/usr/bin/env python3
"""Repack LFM3-VL-2B, LFM3-1.7B and DFlash2 BF16 safetensors into `.nnpu` v1 packs.

Matches crates/npu4-core/src/nnpu_format.rs and kg.rs byte-for-byte:
  * 4096-byte header, 128-byte descriptors, 4096-byte aligned blobs
  * per-OC INT8 (KG_I8 / I8_EMBD), per-OC INT4 (KG_I4)
  * optional signed block-64 Walsh-Hadamard (H64s) + 21-step MSE-optimal INT4
  * F32 side tensors (norms, biases, depthwise convs, base kernels, codebooks)

Profiles:
  target:
    i8               all linear matrices per-OC INT8 (golden parity baseline)
    hybrid           target MLP w1+w3/w2 H64s+MSE I4; attn/conv/lm_head I8
    i4all            target text-body linears + lm_head H64s+MSE I4; vision/projector I8;
                     token_embd stays I8_EMBD
    hybrid-rescore   same as hybrid (MLP I4, attn/conv I8) except output.weight is also
                     H64s+MSE I4 for fast NPU screen; rescore top-64 against token_embd I8
    sweetspot        hybrid-rescore + promote top-4 MLP layers (L1,L3,L4,L5) back to I8
  drafter:
    dflash2-i8  all drafter linears I8 (incl. fc split / ctx_kv / kernel_proj)
    dflash2-i4  drafter MLP/qkv/o H64s+MSE I4; fc/ctx_kv/hidden_proj/kernel_proj I8

Examples:
  repack_lfm3_npu.py --profile sweetspot --src LFM3-VL-2B/model.safetensors
  repack_lfm3_npu.py --profile sweetspot --src LFM3-1.7B/model.safetensors \\
      --out-prefix lfm3-1.7b --text-only

Needs Python 3, numpy and gcc. Sources and outputs default to `weights/` in the
repository root, which git ignores.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from lfm3_common import (
    WEIGHTS, TensorDesc, NnpuReader, SafetensorsReader,
    KIND_F32, KIND_I8_EMBD, KIND_KG_I8, KIND_KG_I4, KIND_NAME,
    assign_offsets, encode_header, h64_seed_for_tensor, h64_make_signs,
    h64_forward_c, h64_inverse_c, quantize_rows_c, dequant_codes_np,
)

THREADS = int(os.environ.get("OMP_NUM_THREADS", "8"))


# ---------------------------------------------------------------------------
# Source recipes: how to produce rows of a logical tensor from safetensors
# ---------------------------------------------------------------------------
class Recipe:
    desc: TensorDesc
    kind: int
    mse: bool
    group: str
    source_desc: str

    def load_rows(self, reader: SafetensorsReader, r0: int, r1: int) -> np.ndarray:
        raise NotImplementedError


class RowConcatRecipe(Recipe):
    def __init__(self, desc, segments, kind, mse=False, group="", h64=False):
        self.desc = desc
        self.segments = segments  # list[(src_name, n_rows, src_row0=0)]
        self.kind = kind
        self.mse = mse
        self.group = group
        self.source_desc = "concat(" + ", ".join(s[0] for s in segments) + ")"

    def load_rows(self, reader, r0, r1):
        cols = self.desc.cols
        out = np.empty((r1 - r0, cols), dtype=np.float32)
        pos = 0
        for seg in self.segments:
            src = seg[0]
            nsrc = seg[1]
            src0 = seg[2] if len(seg) > 2 else 0
            seg_r0 = pos
            seg_r1 = pos + nsrc
            a = max(r0, seg_r0)
            b = min(r1, seg_r1)
            if a < b:
                out[a - r0:b - r0] = reader.get_rows_f32(src, src0 + (a - seg_r0), src0 + (b - seg_r0))
            pos = seg_r1
        assert pos == self.desc.rows
        return out


class ColSliceRecipe(Recipe):
    def __init__(self, desc, src_name, col0, col1, kind, mse=False, group=""):
        self.desc = desc
        self.src_name = src_name
        self.col0 = col0
        self.col1 = col1
        self.kind = kind
        self.mse = mse
        self.group = group
        self.source_desc = f"{src_name}[:, {col0}:{col1}]"

    def load_rows(self, reader, r0, r1):
        full = reader.get_rows_f32(self.src_name, r0, r1)
        return np.ascontiguousarray(full[:, self.col0:self.col1])


class FlatReshapeRecipe(Recipe):
    def __init__(self, desc, src_name, kind=KIND_F32, mse=False, group="f32"):
        self.desc = desc
        self.src_name = src_name
        self.kind = kind
        self.mse = mse
        self.group = group
        self.source_desc = src_name
        self._full = None

    def load_rows(self, reader, r0, r1):
        if self._full is None:
            arr = reader.get_f32(self.src_name)
            self._full = arr.reshape(self.desc.rows, self.desc.cols)
        return np.ascontiguousarray(self._full[r0:r1])


class RowPermuteRecipe(Recipe):
    """Optional frequency-ready lm_head row order: output row r reads source row order[r].
    Baseline packs use identity order and do not instantiate this recipe."""

    def __init__(self, desc, src_name, order, kind, mse=False, group="lm_head"):
        self.desc = desc
        self.src_name = src_name
        self.order = np.asarray(order, dtype=np.int64)
        assert self.order.shape == (desc.rows,)
        self.kind = kind
        self.mse = mse
        self.group = group
        self.source_desc = f"{src_name}[order]"

    def load_rows(self, reader, r0, r1):
        idx = self.order[r0:r1]
        # coalesce contiguous runs for large rows (identity order is one run)
        out = np.empty((r1 - r0, self.desc.cols), dtype=np.float32)
        j = 0
        while j < len(idx):
            k = j + 1
            while k < len(idx) and idx[k] == idx[k - 1] + 1:
                k += 1
            out[j:k] = reader.get_rows_f32(self.src_name, int(idx[j]), int(idx[k - 1]) + 1)
            j = k
        return out


# ---------------------------------------------------------------------------
# Target + drafter plans
# ---------------------------------------------------------------------------
def build_target_plan(reader: SafetensorsReader, profile: str, lmhead_order=None, text_only: bool = False) -> list[Recipe]:
    assert profile in ("i8", "hybrid", "i4all", "hybrid-rescore", "sweetspot")
    # Support both LFM3-VL-2B (`model.language_model.*`) and text-only LFM3-1.7B (`model.*`).
    keys = set(reader.meta.keys())
    if "model.language_model.embed_tokens.weight" in keys:
        LM = "model.language_model."
    elif "model.embed_tokens.weight" in keys:
        LM = "model."
    else:
        raise ValueError("could not find embed_tokens.weight under model.language_model. or model.")
    VT = "model.vision_tower."
    MM = "model.multi_modal_projector."
    has_vision = (not text_only) and ((VT + "patchifier.weight") in keys)
    recipes: list[Recipe] = []

    def add_f32(name: str, src: str, rows: int, cols: int, group: str):
        d = TensorDesc.new(name, KIND_F32, rows, cols)
        recipes.append(FlatReshapeRecipe(d, src, KIND_F32, group=group))

    def add_i8(name: str, src: str, rows: int, cols: int, group: str):
        d = TensorDesc.new(name, KIND_KG_I8, rows, cols)
        recipes.append(RowConcatRecipe(d, [(src, rows)], KIND_KG_I8, mse=False, group=group))

    # Vocabulary: token_embd always I8_EMBD; output.weight I8 or H64s+MSE I4
    d = TensorDesc.new("token_embd.weight", KIND_I8_EMBD, 128000, 2048)
    recipes.append(RowConcatRecipe(d, [(LM + "embed_tokens.weight", 128000)], KIND_I8_EMBD, group="embd"))
    add_f32("output_norm.weight", LM + "embedding_norm.weight", 1, 2048, "norms")

    if profile in ("i4all", "hybrid-rescore", "sweetspot"):
        d = TensorDesc.new("output.weight", KIND_KG_I4, 128000, 2048, h64_signed=True)
        if lmhead_order is not None:
            recipes.append(RowPermuteRecipe(d, LM + "embed_tokens.weight", lmhead_order,
                                            KIND_KG_I4, mse=True, group="lm_head"))
        else:
            recipes.append(RowConcatRecipe(d, [(LM + "embed_tokens.weight", 128000)], KIND_KG_I4,
                                           mse=True, group="lm_head"))
    else:
        d = TensorDesc.new("output.weight", KIND_KG_I8, 128000, 2048)
        if lmhead_order is not None:
            recipes.append(RowPermuteRecipe(d, LM + "embed_tokens.weight", lmhead_order,
                                            KIND_KG_I8, mse=False, group="lm_head"))
        else:
            recipes.append(RowConcatRecipe(d, [(LM + "embed_tokens.weight", 128000)], KIND_KG_I8,
                                           mse=False, group="lm_head"))

    layer_types = ["conv", "conv", "full_attention", "conv", "sliding_attention", "conv",
                   "full_attention", "conv", "sliding_attention", "conv", "full_attention", "conv",
                   "sliding_attention", "conv", "full_attention", "conv", "sliding_attention", "conv",
                   "full_attention", "conv", "sliding_attention", "conv", "full_attention", "conv"]
    for i, lt in enumerate(layer_types):
        p = LM + f"layers.{i}."
        lp = f"blk.{i}."
        add_f32(lp + "operator_norm.weight", p + "operator_norm.weight", 1, 2048, "norms")
        add_f32(lp + "post_operator_norm.weight", p + "post_operator_norm.weight", 1, 2048, "norms")
        add_f32(lp + "ffn_norm.weight", p + "ffn_norm.weight", 1, 2048, "norms")
        add_f32(lp + "post_ffn_norm.weight", p + "post_ffn_norm.weight", 1, 2048, "norms")
        if lt == "conv":
            add_f32(lp + "conv1d.weight", p + "conv.conv.weight", 2048, 7, "conv_w")
            for suffix, src_suffix, rows in [("ssm_in.weight", "conv.in_proj.weight", 6144),
                                              ("ssm_out.weight", "conv.out_proj.weight", 2048)]:
                nm = lp + suffix
                if profile == "i4all":
                    d = TensorDesc.new(nm, KIND_KG_I4, rows, 2048, h64_signed=True)
                    recipes.append(RowConcatRecipe(d, [(p + src_suffix, rows)], KIND_KG_I4,
                                                   mse=True, group="text_conv"))
                else:
                    add_i8(nm, p + src_suffix, rows, 2048, "text_conv")
        else:
            add_f32(lp + "attn_q_norm.weight", p + "self_attn.q_norm.weight", 1, 128, "norms")
            add_f32(lp + "attn_k_norm.weight", p + "self_attn.k_norm.weight", 1, 128, "norms")
            segs = [(p + "self_attn.q_proj.weight", 2048),
                    (p + "self_attn.k_proj.weight", 512),
                    (p + "self_attn.v_proj.weight", 512),
                    (p + "self_attn.gate_proj.weight", 16)]
            nm = lp + "attn_qkv"
            if profile == "i4all":
                d = TensorDesc.new(nm, KIND_KG_I4, 3088, 2048, h64_signed=True)
                recipes.append(RowConcatRecipe(d, segs, KIND_KG_I4, mse=True, group="text_attn"))
            else:
                d = TensorDesc.new(nm, KIND_KG_I8, 3088, 2048)
                recipes.append(RowConcatRecipe(d, segs, KIND_KG_I8, mse=False, group="text_attn"))
            nm = lp + "attn_output.weight"
            src = p + "self_attn.o_proj.weight"
            if profile == "i4all":
                d = TensorDesc.new(nm, KIND_KG_I4, 2048, 2048, h64_signed=True)
                recipes.append(RowConcatRecipe(d, [(src, 2048)], KIND_KG_I4, mse=True, group="text_attn"))
            else:
                add_i8(nm, src, 2048, 2048, "text_attn")
        # MLP: fused w1+w3 = concat rows [w1; w3]
        segs = [(p + "feed_forward.w1.weight", 7680), (p + "feed_forward.w3.weight", 7680)]
        nm = lp + "ffn_up_exps.weight"
        # sweetspot: promote the top-4 sensitive MLP layers (L1, L3, L4, L5)
        # back to I8, keep the other 20 MLP layers H64s+MSE I4.
        mlp_i4 = profile in ("hybrid", "i4all", "hybrid-rescore", "sweetspot")
        if profile == "sweetspot" and i in (1, 3, 4, 5):
            mlp_i4 = False
        if mlp_i4:
            d = TensorDesc.new(nm, KIND_KG_I4, 15360, 2048, h64_signed=True)
            recipes.append(RowConcatRecipe(d, segs, KIND_KG_I4, mse=True, group="text_mlp"))
            nm2 = lp + "ffn_down_exps.weight"
            d2 = TensorDesc.new(nm2, KIND_KG_I4, 2048, 7680, h64_signed=True)
            recipes.append(RowConcatRecipe(d2, [(p + "feed_forward.w2.weight", 2048)], KIND_KG_I4,
                                           mse=True, group="text_mlp"))
        else:
            d = TensorDesc.new(nm, KIND_KG_I8, 15360, 2048)
            recipes.append(RowConcatRecipe(d, segs, KIND_KG_I8, mse=False, group="text_mlp"))
            add_i8(lp + "ffn_down_exps.weight", p + "feed_forward.w2.weight", 2048, 7680, "text_mlp")

    if not has_vision:
        return recipes

    # Vision tower (always I8 in all target profiles)
    add_i8("vision.patchifier.weight", VT + "patchifier.weight", 1024, 1536, "vision")
    add_f32("vision.embedding_norm.weight", VT + "embedding_norm.weight", 1, 1024, "norms")
    vtypes = ["conv", "conv", "full_attention", "conv", "full_attention", "conv",
              "full_attention", "conv", "full_attention", "conv", "full_attention", "conv",
              "full_attention", "conv"]
    for j, vt in enumerate(vtypes):
        p = VT + f"layers.{j}."
        vp = f"vision.blk.{j}."
        add_f32(vp + "operator_norm.weight", p + "operator_norm.weight", 1, 1024, "norms")
        add_f32(vp + "ffn_norm.weight", p + "ffn_norm.weight", 1, 1024, "norms")
        if vt == "conv":
            add_i8(vp + "conv_in.weight", p + "conv.in_proj.weight", 3072, 1024, "vision")
            add_i8(vp + "conv_out.weight", p + "conv.out_proj.weight", 1024, 1024, "vision")
            add_f32(vp + "conv_spatial.weight", p + "conv.spatial_conv.weight", 1024, 9, "conv_w")
        else:
            segs = [(p + "self_attn.q_proj.weight", 1024),
                    (p + "self_attn.k_proj.weight", 512),
                    (p + "self_attn.v_proj.weight", 512)]
            d = TensorDesc.new(vp + "attn_qkv.weight", KIND_KG_I8, 2048, 1024)
            recipes.append(RowConcatRecipe(d, segs, KIND_KG_I8, mse=False, group="vision"))
            add_i8(vp + "attn_output.weight", p + "self_attn.out_proj.weight", 1024, 1024, "vision")
            add_f32(vp + "q_norm.weight", p + "self_attn.q_layernorm.weight", 1, 64, "norms")
            add_f32(vp + "k_norm.weight", p + "self_attn.k_layernorm.weight", 1, 64, "norms")
        segs = [(p + "feed_forward.w1.weight", 2560), (p + "feed_forward.w3.weight", 2560)]
        d = TensorDesc.new(vp + "ffn_up.weight", KIND_KG_I8, 5120, 1024)
        recipes.append(RowConcatRecipe(d, segs, KIND_KG_I8, mse=False, group="vision"))
        add_i8(vp + "ffn_down.weight", p + "feed_forward.w2.weight", 1024, 2560, "vision")

    # Projector (always I8 linears, F32 norm/bias)
    add_f32("projector.norm.weight", MM + "layer_norm.weight", 1, 1024, "norms")
    add_f32("projector.norm.bias", MM + "layer_norm.bias", 1, 1024, "norms")
    add_i8("projector.linear_1.weight", MM + "linear_1.weight", 4096, 4096, "projector")
    add_f32("projector.linear_1.bias", MM + "linear_1.bias", 1, 4096, "norms")
    add_i8("projector.linear_2.weight", MM + "linear_2.weight", 2048, 4096, "projector")
    add_f32("projector.linear_2.bias", MM + "linear_2.bias", 1, 2048, "norms")
    return recipes


def build_drafter_plan(reader: SafetensorsReader, profile: str) -> list[Recipe]:
    assert profile in ("dflash2-i8", "dflash2-i4")
    recipes: list[Recipe] = []
    i4_body = (profile == "dflash2-i4")

    # fc split columns into two K=5120 pieces (source fc [2048, 10240])
    for idx, (c0, c1) in enumerate(((0, 5120), (5120, 10240))):
        d = TensorDesc.new(f"fc_{idx}.weight", KIND_KG_I8, 2048, 5120)
        recipes.append(ColSliceRecipe(d, "fc.weight", c0, c1, KIND_KG_I8, group="drafter_fc"))
    d = TensorDesc.new("hidden_norm.weight", KIND_F32, 1, 2048)
    recipes.append(FlatReshapeRecipe(d, "hidden_norm.weight", group="norms"))
    d = TensorDesc.new("output_norm.weight", KIND_F32, 1, 2048)
    recipes.append(FlatReshapeRecipe(d, "norm.weight", group="norms"))

    # ctx_kv: per layer concat [k_proj; v_proj] -> 5 * 1024 rows
    segs = []
    for l in range(5):
        segs.append((f"layers.{l}.self_attn.k_proj.weight", 512))
        segs.append((f"layers.{l}.self_attn.v_proj.weight", 512))
    d = TensorDesc.new("ctx_kv.weight", KIND_KG_I8, 5120, 2048)
    recipes.append(RowConcatRecipe(d, segs, KIND_KG_I8, group="drafter_ctx"))

    d = TensorDesc.new("selector.hidden_projection.weight", KIND_KG_I8, 256, 2048)
    recipes.append(RowConcatRecipe(d, [("candidate_selector.hidden_projection.weight", 256)],
                                   KIND_KG_I8, group="drafter_sel"))
    for nm, src in (("selector.predecessor_codebook", "candidate_selector.predecessor_codebook"),
                    ("selector.successor_codebook", "candidate_selector.successor_codebook")):
        d = TensorDesc.new(nm, KIND_F32, 128000, 256)
        recipes.append(FlatReshapeRecipe(d, src, KIND_F32, group="drafter_codebook"))

    for l in range(5):
        p = f"layers.{l}."
        lp = f"blk.{l}."
        for nm, src, cols in [
            ("input_layernorm.weight", "input_layernorm.weight", 2048),
            ("post_attention_layernorm.weight", "post_attention_layernorm.weight", 2048),
            ("attn_q_norm.weight", "self_attn.q_layernorm.weight", 128),
            ("attn_k_norm.weight", "self_attn.k_layernorm.weight", 128),
        ]:
            d = TensorDesc.new(lp + nm, KIND_F32, 1, cols)
            recipes.append(FlatReshapeRecipe(d, p + src, group="norms"))
        # qkv [q 2048, k 512, v 512]
        segs = [(p + "self_attn.q_proj.weight", 2048),
                (p + "self_attn.k_proj.weight", 512),
                (p + "self_attn.v_proj.weight", 512)]
        if i4_body:
            d = TensorDesc.new(lp + "attn_qkv", KIND_KG_I4, 3072, 2048, h64_signed=True)
            recipes.append(RowConcatRecipe(d, segs, KIND_KG_I4, mse=True, group="drafter_attn"))
            d = TensorDesc.new(lp + "attn_output.weight", KIND_KG_I4, 2048, 2048, h64_signed=True)
            recipes.append(RowConcatRecipe(d, [(p + "self_attn.out_proj.weight", 2048)],
                                           KIND_KG_I4, mse=True, group="drafter_attn"))
        else:
            d = TensorDesc.new(lp + "attn_qkv", KIND_KG_I8, 3072, 2048)
            recipes.append(RowConcatRecipe(d, segs, KIND_KG_I8, group="drafter_attn"))
            d = TensorDesc.new(lp + "attn_output.weight", KIND_KG_I8, 2048, 2048)
            recipes.append(RowConcatRecipe(d, [(p + "self_attn.out_proj.weight", 2048)],
                                           KIND_KG_I8, group="drafter_attn"))
        d = TensorDesc.new(lp + "attn_kernel_proj.weight", KIND_KG_I8, 512, 2048)
        recipes.append(RowConcatRecipe(d, [(p + "attention_conv.kernel_projection.weight", 512)],
                                       KIND_KG_I8, group="drafter_kproj"))
        d = TensorDesc.new(lp + "attn_base_kernel", KIND_F32, 4, 2048)
        recipes.append(FlatReshapeRecipe(d, p + "attention_conv.base_kernel", group="f32"))

        segs = [(p + "mlp.w1.weight", 6144), (p + "mlp.w3.weight", 6144)]
        if i4_body:
            d = TensorDesc.new(lp + "ffn_up_exps.weight", KIND_KG_I4, 12288, 2048, h64_signed=True)
            recipes.append(RowConcatRecipe(d, segs, KIND_KG_I4, mse=True, group="drafter_mlp"))
            d = TensorDesc.new(lp + "ffn_down_exps.weight", KIND_KG_I4, 2048, 6144, h64_signed=True)
            recipes.append(RowConcatRecipe(d, [(p + "mlp.w2.weight", 2048)], KIND_KG_I4,
                                           mse=True, group="drafter_mlp"))
        else:
            d = TensorDesc.new(lp + "ffn_up_exps.weight", KIND_KG_I8, 12288, 2048)
            recipes.append(RowConcatRecipe(d, segs, KIND_KG_I8, group="drafter_mlp"))
            d = TensorDesc.new(lp + "ffn_down_exps.weight", KIND_KG_I8, 2048, 6144)
            recipes.append(RowConcatRecipe(d, [(p + "mlp.w2.weight", 2048)], KIND_KG_I8,
                                           group="drafter_mlp"))
        d = TensorDesc.new(lp + "mlp_kernel_proj.weight", KIND_KG_I8, 512, 2048)
        recipes.append(RowConcatRecipe(d, [(p + "mlp_conv.kernel_projection.weight", 512)],
                                       KIND_KG_I8, group="drafter_kproj"))
        d = TensorDesc.new(lp + "mlp_base_kernel", KIND_F32, 4, 2048)
        recipes.append(FlatReshapeRecipe(d, p + "mlp_conv.base_kernel", group="f32"))
    return recipes


# ---------------------------------------------------------------------------
# Writer with streaming quantization + accuracy stats
# ---------------------------------------------------------------------------
CHUNK_ELEMS = 8_000_000


def build_pack(reader: SafetensorsReader, recipes: list[Recipe], out_path: Path,
               stats_path: Path | None, verify: bool = True):
    t0 = time.time()
    descs = [r.desc for r in recipes]
    if len({d.name for d in descs}) != len(descs):
        raise ValueError("duplicate tensor names in plan")
    total = assign_offsets(descs)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    f = open(out_path, "wb")
    f.truncate(total)
    f.seek(0)
    f.write(encode_header(descs))
    f.flush()
    stats: list[dict[str, Any]] = []
    signs_cache: dict[tuple[str, int], np.ndarray] = {}

    for ri, rec in enumerate(recipes):
        d = rec.desc
        assert d.kind == rec.kind
        stride = d.row_stride()
        rows = d.rows
        cols = d.cols
        group = rec.group
        t1 = time.time()
        if d.kind == KIND_F32:
            # Small/medium float side tensor: write in chunks too (codebooks are 262 MB)
            chunk_rows = max(1, CHUNK_ELEMS // max(cols, 1))
            for r0 in range(0, rows, chunk_rows):
                r1 = min(rows, r0 + chunk_rows)
                chunk = np.ascontiguousarray(rec.load_rows(reader, r0, r1), dtype=np.float32)
                f.seek(d.data_off + r0 * stride)
                f.write(chunk.astype("<f4", copy=False).tobytes())
            stats.append({
                "name": d.name, "kind": KIND_NAME[d.kind], "shape": [rows, cols],
                "h64_signed": False, "group": group, "cos_sim": 1.0,
                "rel_l2": 0.0, "max_abs_err": 0.0, "max_abs": float(np.max(np.abs(rec.load_rows(reader, 0, min(rows, 64))))) if rows <= 64 else None,
                "source": rec.source_desc, "seconds": round(time.time() - t1, 2),
            })
            continue

        h64 = d.h64_signed
        signs = None
        if h64:
            key = (d.name, cols)
            if key not in signs_cache:
                signs_cache[key] = h64_make_signs(h64_seed_for_tensor(d.name), cols)
            signs = signs_cache[key]
        chunk_rows = max(1, CHUNK_ELEMS // max(cols, 1))
        # keep source-colslice reads bounded too
        dot = 0.0
        nsrc = 0.0
        ndeq = 0.0
        max_err = 0.0
        max_abs = 0.0
        sum_abs = 0.0
        count = 0
        for r0 in range(0, rows, chunk_rows):
            r1 = min(rows, r0 + chunk_rows)
            n = r1 - r0
            chunk = np.ascontiguousarray(rec.load_rows(reader, r0, r1), dtype=np.float32)
            orig = chunk.copy()
            if h64:
                h64_forward_c(chunk, signs)
            codes, scales = quantize_rows_c(chunk, d.kind, mse=rec.mse)
            deq = dequant_codes_np(codes, scales, d.kind, cols)
            if h64:
                deq = np.ascontiguousarray(deq, dtype=np.float32)
                h64_inverse_c(deq, signs)
            # stats
            o64 = orig.astype(np.float64)
            d64 = deq.astype(np.float64)
            dot += float(np.sum(o64 * d64))
            nsrc += float(np.sum(o64 * o64))
            ndeq += float(np.sum(d64 * d64))
            diff = np.abs(o64 - d64)
            max_err = max(max_err, float(np.max(diff)))
            max_abs = max(max_abs, float(np.max(np.abs(o64))))
            sum_abs += float(np.sum(diff))
            count += o64.size
            # write
            f.seek(d.data_off + r0 * stride)
            f.write(codes.tobytes())
            f.seek(d.scale_off + r0 * 4)
            f.write(scales.astype("<f4", copy=False).tobytes())
        cos = dot / math.sqrt(nsrc * ndeq) if nsrc > 0 and ndeq > 0 else 1.0
        rel_l2 = math.sqrt(max(0.0, (nsrc + ndeq - 2 * dot) / max(nsrc, 1e-300)))
        stats.append({
            "name": d.name, "kind": KIND_NAME[d.kind], "shape": [rows, cols],
            "h64_signed": h64, "h64_seed": hex(h64_seed_for_tensor(d.name)) if h64 else None,
            "group": group, "cos_sim": cos, "rel_l2": rel_l2,
            "mean_abs_err": sum_abs / max(count, 1), "max_abs_err": max_err,
            "max_abs_src": max_abs, "source": rec.source_desc,
            "seconds": round(time.time() - t1, 2),
        })
        del chunk, orig, codes, scales, deq, o64, d64, diff
    f.flush()
    f.close()

    # Group stats summary
    groups: dict[str, dict[str, Any]] = {}
    for s in stats:
        g = groups.setdefault(s["group"], {"tensors": 0, "params": 0, "min_cos": 1.0,
                                           "mean_cos_weighted": 0.0, "max_abs_err": 0.0,
                                           "worst": None})
        n = s["shape"][0] * s["shape"][1]
        g["tensors"] += 1
        g["params"] += n
        g["mean_cos_weighted"] += s["cos_sim"] * n
        if s["cos_sim"] < g["min_cos"]:
            g["min_cos"] = s["cos_sim"]
            g["worst"] = s["name"]
        g["max_abs_err"] = max(g["max_abs_err"], s["max_abs_err"])
    for g in groups.values():
        if g["params"] > 0:
            g["mean_cos_weighted"] /= g["params"]
        g["min_cos"] = round(g["min_cos"], 8)
        g["mean_cos_weighted"] = round(g["mean_cos_weighted"], 8)
        g["max_abs_err"] = float(g["max_abs_err"])

    result = {
        "out": str(out_path), "bytes": total, "tensors": len(descs),
        "profile_stats": groups, "tensor_stats": stats,
        "elapsed_s": round(time.time() - t0, 2),
    }
    if stats_path is not None:
        stats_path.write_text(json.dumps(result, indent=2) + "\n")

    # Verify on-disk header / layout / sampled tensors
    verify_info = verify_pack(out_path, recipes, reader, verify=verify)
    result["verify"] = verify_info
    if stats_path is not None:
        stats_path.write_text(json.dumps(result, indent=2) + "\n")
    return result


def verify_pack(path: Path, recipes: list[Recipe], reader: SafetensorsReader, verify: bool = True):
    t0 = time.time()
    rdr = NnpuReader(path)
    descs_plan = [r.desc for r in recipes]
    assert rdr.count == len(descs_plan), (rdr.count, len(descs_plan))
    # re-encode header and compare bytes
    hdr = encode_header(descs_plan)
    with open(path, 'rb') as hf:
        raw_hdr = hf.read(len(hdr))
    assert raw_hdr == hdr, "header byte mismatch"
    file_size = path.stat().st_size
    expect_size = assign_offsets([TensorDesc(**{k: getattr(d, k) for k in d.__dataclass_fields__}) for d in descs_plan])
    assert file_size == expect_size, (file_size, expect_size)
    aligned_ok = (rdr.data_start % 4096 == 0)
    for d in rdr.descs:
        # matches nnpu_format::assign_offsets: scale blobs are always 4096-aligned;
        # data blobs start at cur (aligned after the header or a 4096-multiple scale blob).
        if d.scale_len > 0 and d.scale_off % 4096 != 0:
            aligned_ok = False
        assert d.data_off >= rdr.data_start
        assert d.data_off + d.data_len <= file_size
        if d.scale_len > 0:
            assert d.scale_off + d.scale_len <= file_size
    assert aligned_ok, "unaligned scale/header offset"
    # sampled readback: first/mid/last up to 16 rows per tensor, reconstruct and compare to source
    sample_max = 0.0
    sample_checked = 0
    if verify:
        for rec in recipes:
            d = rdr.desc(rec.desc.name)
            rows = d.rows
            if d.kind == KIND_F32:
                # compare full small tensors, sampled rows for huge codebooks
                if rows * d.cols <= 4_000_000:
                    got = rdr.dequant_original_rows(d, 0, rows)
                    src = rec.load_rows(reader, 0, rows)
                    sample_max = max(sample_max, float(np.max(np.abs(got - src))))
                else:
                    for r0 in (0, rows // 2, rows - 4):
                        got = rdr.dequant_original_rows(d, r0, r0 + 4)
                        src = rec.load_rows(reader, r0, r0 + 4)
                        sample_max = max(sample_max, float(np.max(np.abs(got - src))))
                sample_checked += 1
                continue
            idxs = sorted(set([0, 1, rows // 2, rows - 2, rows - 1]))
            # contiguous groups of up to 8 rows
            for r0 in (0, max(0, rows // 2 - 4), max(0, rows - 8)):
                r1 = min(rows, r0 + 8)
                got = rdr.dequant_original_rows(d, r0, r1)
                src = rec.load_rows(reader, r0, r1)
                if d.h64_signed:
                    # quantized source differs; verify readback matches fresh quantize of these rows
                    orig_apply = src.copy()
                    chunk = src.copy()
                    signs = h64_make_signs(h64_seed_for_tensor(d.name), d.cols)
                    h64_forward_c(chunk, signs)
                    codes, scales = quantize_rows_c(chunk, d.kind, mse=rec.mse)
                    exp = dequant_codes_np(codes, scales, d.kind, d.cols)
                    exp = np.ascontiguousarray(exp, dtype=np.float32)
                    h64_inverse_c(exp, signs)
                    err = float(np.max(np.abs(got - exp)))
                else:
                    chunk = src.copy()
                    codes, scales = quantize_rows_c(chunk, d.kind, mse=rec.mse)
                    exp = dequant_codes_np(codes, scales, d.kind, d.cols)
                    err = float(np.max(np.abs(got - exp)))
                sample_max = max(sample_max, err)
                sample_checked += 1
    return {
        "ok": True, "tensor_count": rdr.count, "header_byte_match": True,
        "alignment_ok": aligned_ok, "file_size": file_size,
        "sampled_groups": sample_checked, "sample_max_abs_diff": sample_max,
        "verify_seconds": round(time.time() - t0, 2),
    }


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------
PROFILES_TARGET = {
    "i8": ("model.safetensors", "lfm3-vl-2b-i8.nnpu"),
    "hybrid": ("model.safetensors", "lfm3-vl-2b-hybrid-lmi8.nnpu"),
    "i4all": ("model.safetensors", "lfm3-vl-2b-i4all.nnpu"),
    "hybrid-rescore": ("model.safetensors", "lfm3-vl-2b-hybrid-rescore.nnpu"),
    "sweetspot": ("model.safetensors", "lfm3-vl-2b-sweetspot.nnpu"),
}
PROFILES_DRAFTER = {
    "dflash2-i8": ("dflash2.safetensors", "dflash2-i8.nnpu"),
    "dflash2-i4": ("dflash2.safetensors", "dflash2-i4.nnpu"),
}


def run_one(profile: str, out_dir: Path, verify: bool = True, lmhead_order=None,
            src_file: str | None = None, out_prefix: str | None = None, text_only: bool = False):
    freq_suffix = "-freq" if lmhead_order is not None else ""
    if profile in PROFILES_TARGET:
        src_name, out_name = PROFILES_TARGET[profile]
        if out_prefix:
            out_name = f"{out_prefix}-{profile}.nnpu"
        if lmhead_order is not None and out_name.endswith(".nnpu"):
            out_name = out_name[:-len(".nnpu")] + "-freq.nnpu"
        src_path = Path(src_file) if src_file else (WEIGHTS / src_name)
        reader = SafetensorsReader(src_path)
        t0 = time.time()
        recipes = build_target_plan(reader, profile, lmhead_order=lmhead_order, text_only=text_only)
        print(f"[{profile}] plan: {len(recipes)} tensors ({time.time()-t0:.1f}s)")
        out_path = out_dir / out_name
        stats_name = f"quant_stats_{out_prefix + '_' if out_prefix else ''}{profile}{freq_suffix}.json"
        stats_path = out_dir / stats_name
        res = build_pack(reader, recipes, out_path, stats_path, verify=verify)
    elif profile in PROFILES_DRAFTER:
        if lmhead_order is not None:
            raise ValueError("--lmhead-order-file only applies to target profiles (i8/hybrid/i4all)")
        src_name, out_name = PROFILES_DRAFTER[profile]
        if out_prefix:
            out_name = f"{out_prefix}-{profile}.nnpu"
        src_path = Path(src_file) if src_file else (WEIGHTS / src_name)
        reader = SafetensorsReader(src_path)
        t0 = time.time()
        recipes = build_drafter_plan(reader, profile)
        print(f"[{profile}] plan: {len(recipes)} tensors ({time.time()-t0:.1f}s)")
        out_path = out_dir / out_name
        stats_name = f"quant_stats_{out_prefix + '_' if out_prefix else ''}{profile}{freq_suffix}.json"
        stats_path = out_dir / stats_name
        res = build_pack(reader, recipes, out_path, stats_path, verify=verify)
    else:
        raise ValueError(f"unknown profile {profile}")
    print(json.dumps({
        "profile": profile, "out": str(out_path), "bytes": res["bytes"],
        "MB": round(res["bytes"] / 1e6, 2), "tensors": res["tensors"],
        "elapsed_s": res["elapsed_s"], "verify": res["verify"],
        "groups": res["profile_stats"],
    }, indent=2))
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--profile", choices=list(PROFILES_TARGET) + list(PROFILES_DRAFTER))
    ap.add_argument("--all", action="store_true")
    ap.add_argument("--out-dir", default=str(WEIGHTS))
    ap.add_argument("--no-verify", action="store_true")
    ap.add_argument("--vocab-sort", choices=["identity"], default="identity",
                    help="lm_head row order; baseline identity (token ids 0..127999)")
    ap.add_argument("--lmhead-order-file", default=None,
                    help="optional .npy or raw LE u32[128000] .bin (e.g. weights/lmhead_freq_order.bin) row permutation for frequency-sorted lm_head")
    ap.add_argument("--src", default=None,
                    help="optional explicit source .safetensors path (e.g. LFM3-1.7B/model.safetensors)")
    ap.add_argument("--out-prefix", default=None,
                    help="optional output filename prefix (e.g. lfm3-1.7b -> lfm3-1.7b-sweetspot.nnpu)")
    ap.add_argument("--text-only", action="store_true",
                    help="omit vision tower and projector tensors")
    args = ap.parse_args()
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    lmhead_order = None
    if args.lmhead_order_file:
        p = Path(args.lmhead_order_file)
        if p.suffix == ".npy" or p.read_bytes()[:6] == b"\x93NUMPY":
            arr = np.load(p)
            lmhead_order = np.asarray(arr, dtype=np.int64).reshape(-1)
        else:
            raw = p.read_bytes()
            assert len(raw) == 128000 * 4, (len(raw), "expected raw LE u32[128000]")
            lmhead_order = np.frombuffer(raw, dtype="<u4").astype(np.int64)
        assert lmhead_order.shape == (128000,), lmhead_order.shape
        assert np.array_equal(np.sort(lmhead_order), np.arange(128000, dtype=np.int64)), \
            "lmhead order file is not a permutation of 0..127999"
    if args.all:
        for p in ["i8", "hybrid", "i4all", "dflash2-i8", "dflash2-i4"]:
            run_one(p, out_dir, verify=not args.no_verify, lmhead_order=lmhead_order,
                    src_file=args.src, out_prefix=args.out_prefix, text_only=args.text_only)
    elif args.profile:
        run_one(args.profile, out_dir, verify=not args.no_verify, lmhead_order=lmhead_order,
                src_file=args.src, out_prefix=args.out_prefix, text_only=args.text_only)
    else:
        ap.error("need --profile or --all")


if __name__ == "__main__":
    main()
