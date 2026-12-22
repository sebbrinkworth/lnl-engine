#!/usr/bin/env python3
"""Shared helpers of the tools in this directory:
  * safetensors reader (BF16 -> FP32)
  * `.nnpu` v1 writer/reader, matching crates/npu4-core/src/nnpu_format.rs and kg.rs
  * signed block-64 Walsh-Hadamard transform (H64s) and per-tensor seeds
  * per-row INT8 / INT4 / MSE-INT4 quantization in C (lfm3_quant.c, built on first use)
  * byte-level BPE tokenizer for LFM3's `tokenizer.json`
"""
from __future__ import annotations

import ctypes
import json
import os
import re
import struct
import subprocess
import sys
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from typing import Any

import numpy as np

TOOLS = Path(__file__).resolve().parent
WEIGHTS = TOOLS.parent.parent / "weights"

# ---------------------------------------------------------------------------
# .nnpu v1 format constants (must match crates/npu4-core/src/nnpu_format.rs and kg.rs)
# ---------------------------------------------------------------------------
Nnpu_MAGIC = b"NNPU\x00\x00\x00\x01"
NNPU_VERSION = 1
HEADER_SIZE = 4096
DESC_SIZE = 128
TENSOR_ALIGN = 4096
NAME_MAX = 64
KIND_FLAG_H64_SIGNED = 0x8000_0000
H64_BLOCK = 64

KIND_F32 = 0
KIND_I8_EMBD = 1
KIND_KG_I8 = 2
KIND_KG_I4 = 3
KIND_NAME = {
    KIND_F32: "F32",
    KIND_I8_EMBD: "I8_EMBD",
    KIND_KG_I8: "KG_I8",
    KIND_KG_I4: "KG_I4",
}
NAME_KIND = {v: k for k, v in KIND_NAME.items()}


def align_up(v: int, a: int) -> int:
    return (v + a - 1) // a * a


def row_bytes(kind: int, cols: int) -> int:
    if kind == KIND_F32:
        return cols * 4
    if kind == KIND_I8_EMBD or kind == KIND_KG_I8:
        return align_up(cols, 16)
    if kind == KIND_KG_I4:
        return align_up((cols + 1) // 2, 16)
    raise ValueError(f"bad kind {kind}")


def scale_bytes(kind: int) -> int:
    return 0 if kind == KIND_F32 else 4


@dataclass
class TensorDesc:
    name: str
    kind: int
    rows: int
    cols: int
    n_experts: int = 1
    data_off: int = 0
    data_len: int = 0
    scale_off: int = 0
    scale_len: int = 0
    expert_data_stride: int = 0
    expert_scale_stride: int = 0
    h64_signed: bool = False

    @classmethod
    def new(cls, name: str, kind: int, rows: int, cols: int,
            n_experts: int = 1, h64_signed: bool = False) -> "TensorDesc":
        if not name or len(name.encode()) > NAME_MAX:
            raise ValueError(f"bad tensor name {name!r} (len {len(name)})")
        assert rows > 0 and cols > 0 and n_experts > 0
        rb = row_bytes(kind, cols)
        sb = scale_bytes(kind)
        per_exp_data = rows * rb
        per_exp_scale = rows * sb
        exp_data_stride = align_up(per_exp_data, 64)
        exp_scale_stride = 0 if sb == 0 else align_up(per_exp_scale, 64)
        if n_experts > 1:
            data_len = n_experts * exp_data_stride
            scale_len = 0 if sb == 0 else n_experts * exp_scale_stride
        else:
            data_len = per_exp_data
            scale_len = per_exp_scale
        return cls(
            name=name, kind=kind, rows=rows, cols=cols, n_experts=n_experts,
            data_off=0, data_len=data_len, scale_off=0, scale_len=scale_len,
            expert_data_stride=exp_data_stride,
            expert_scale_stride=exp_scale_stride, h64_signed=h64_signed,
        )

    def row_stride(self) -> int:
        return row_bytes(self.kind, self.cols)

    def encode(self) -> bytes:
        out = bytearray(DESC_SIZE)
        nb = self.name.encode()
        out[:nb.__len__()] = nb
        kind_word = self.kind | (KIND_FLAG_H64_SIGNED if self.h64_signed else 0)
        struct.pack_into("<I", out, 64, kind_word)
        struct.pack_into("<I", out, 68, self.rows)
        struct.pack_into("<I", out, 72, self.cols)
        struct.pack_into("<I", out, 76, self.n_experts)
        struct.pack_into("<Q", out, 80, self.data_off)
        struct.pack_into("<Q", out, 88, self.data_len)
        struct.pack_into("<Q", out, 96, self.scale_off)
        struct.pack_into("<Q", out, 104, self.scale_len)
        struct.pack_into("<Q", out, 112, self.expert_data_stride)
        struct.pack_into("<Q", out, 120, self.expert_scale_stride)
        return bytes(out)

    @classmethod
    def decode(cls, raw: bytes) -> "TensorDesc":
        if len(raw) != DESC_SIZE:
            raise ValueError("short descriptor")
        end = raw[:NAME_MAX].find(b"\x00")
        if end < 0:
            end = NAME_MAX
        name = raw[:end].decode("utf-8")
        kind_word = struct.unpack_from("<I", raw, 64)[0]
        h64 = bool(kind_word & KIND_FLAG_H64_SIGNED)
        kind = kind_word & ~KIND_FLAG_H64_SIGNED
        if kind not in KIND_NAME:
            raise ValueError(f"bad tensor kind {kind}")
        rows, cols, n_exp = struct.unpack_from("<III", raw, 68)
        data_off, data_len, scale_off, scale_len, eds, ess = struct.unpack_from(
            "<QQQQQQ", raw, 80)
        return cls(name, kind, rows, cols, n_exp, data_off, data_len,
                   scale_off, scale_len, eds, ess, h64)


def assign_offsets(descs: list[TensorDesc]) -> int:
    cur = align_up(HEADER_SIZE + len(descs) * DESC_SIZE, TENSOR_ALIGN)
    for d in descs:
        d.data_off = cur
        cur += d.data_len
        if d.scale_len > 0:
            d.scale_off = align_up(cur, TENSOR_ALIGN)
            cur = d.scale_off + d.scale_len
        else:
            d.scale_off = 0
    return cur


def encode_header(descs: list[TensorDesc]) -> bytes:
    out = bytearray(HEADER_SIZE + len(descs) * DESC_SIZE)
    out[0:8] = Nnpu_MAGIC
    struct.pack_into("<I", out, 8, NNPU_VERSION)
    struct.pack_into("<I", out, 12, HEADER_SIZE)
    struct.pack_into("<I", out, 16, len(descs))
    struct.pack_into("<I", out, 20, DESC_SIZE)
    data_start = align_up(len(out), TENSOR_ALIGN)
    struct.pack_into("<Q", out, 24, data_start)
    for i, d in enumerate(descs):
        off = HEADER_SIZE + i * DESC_SIZE
        out[off:off + DESC_SIZE] = d.encode()
    return bytes(out)


def create_nnpu_file(path: Path, descs: list[TensorDesc]) -> tuple[Any, int]:
    total = assign_offsets(descs)
    path.parent.mkdir(parents=True, exist_ok=True)
    f = open(path, "wb")
    f.truncate(total)
    f.seek(0)
    f.write(encode_header(descs))
    f.flush()
    return f, total


class NnpuReader:
    def __init__(self, path: str | Path):
        self.path = Path(path)
        self._f = open(self.path, "rb")
        self.len = self.path.stat().st_size
        hdr = self._f.read(HEADER_SIZE)
        if len(hdr) < HEADER_SIZE:
            raise ValueError("file too small")
        if hdr[0:8] != Nnpu_MAGIC:
            raise ValueError("bad nnpu magic")
        version, header_size, count, desc_size = struct.unpack_from("<IIII", hdr, 8)
        data_start = struct.unpack_from("<Q", hdr, 24)[0]
        if version != NNPU_VERSION or header_size != HEADER_SIZE or desc_size != DESC_SIZE:
            raise ValueError("bad nnpu header")
        if HEADER_SIZE + count * DESC_SIZE > self.len:
            raise ValueError("header beyond eof")
        self.header_raw = hdr
        self.version = version
        self.count = count
        self.data_start = data_start
        descs = []
        for i in range(count):
            self._f.seek(HEADER_SIZE + i * DESC_SIZE)
            raw = self._f.read(DESC_SIZE)
            d = TensorDesc.decode(raw)
            if (d.data_off + d.data_len > self.len or
                    (d.scale_len > 0 and d.scale_off + d.scale_len > self.len) or
                    d.data_off < data_start):
                raise ValueError(f"descriptor out of bounds: {d.name}")
            descs.append(d)
        self.descs = descs
        self.by_name = {d.name: d for d in descs}

    def __contains__(self, name: str) -> bool:
        return name in self.by_name

    def desc(self, name: str) -> TensorDesc:
        if name in self.by_name:
            return self.by_name[name]
        # Tolerate optional .weight suffix like NnpuFile::find
        if not name.endswith(".weight"):
            if name + ".weight" in self.by_name:
                return self.by_name[name + ".weight"]
        else:
            stripped = name[:-len(".weight")]
            if stripped in self.by_name:
                return self.by_name[stripped]
        raise KeyError(name)

    def read_data(self, desc: TensorDesc) -> bytes:
        self._f.seek(desc.data_off)
        b = self._f.read(desc.data_len)
        if len(b) != desc.data_len:
            raise IOError("short read data")
        return b

    def read_scales(self, desc: TensorDesc) -> np.ndarray:
        if desc.scale_len == 0:
            return np.empty(0, dtype=np.float32)
        self._f.seek(desc.scale_off)
        b = self._f.read(desc.scale_len)
        return np.frombuffer(b, dtype="<f4").copy()

    def read_desc_raw(self, desc: TensorDesc) -> bytes:
        self._f.seek(desc.data_off)
        return self._f.read(desc.data_len)

    def dequant_stored_rows(self, desc: TensorDesc, r0: int = 0, r1: int | None = None) -> np.ndarray:
        """Dequantize packed rows to float32 in *stored* (possibly H64-transformed) space."""
        if r1 is None:
            r1 = desc.rows
        assert 0 <= r0 < r1 <= desc.rows
        n = r1 - r0
        stride = desc.row_stride()
        self._f.seek(desc.data_off + r0 * stride)
        raw = self._f.read(n * stride)
        if desc.kind == KIND_F32:
            return np.frombuffer(raw, dtype="<f4").astype(np.float32, copy=True).reshape(n, desc.cols)
        self._f.seek(desc.scale_off + r0 * 4)
        scales = np.frombuffer(self._f.read(n * 4), dtype="<f4").astype(np.float32)
        if desc.kind in (KIND_I8_EMBD, KIND_KG_I8):
            arr = np.frombuffer(raw, dtype=np.int8).reshape(n, stride)[:, :desc.cols]
            return arr.astype(np.float32) * scales[:, None]
        if desc.kind == KIND_KG_I4:
            pairs = np.frombuffer(raw, dtype=np.uint8).reshape(n, stride)[:, : (desc.cols + 1) // 2]
            out = np.empty((n, desc.cols), dtype=np.int8)
            low = (pairs & 0x0F).astype(np.int8)
            high = ((pairs >> 4) & 0x0F).astype(np.int8)
            out[:, 0::2] = low[:, : (desc.cols + 1) // 2]
            if desc.cols > 1:
                out[:, 1::2] = high[:, : desc.cols // 2]
            out = ((out ^ 8) - 8).astype(np.float32)
            return out * scales[:, None]
        raise ValueError("bad kind")

    def dequant_original_rows(self, desc: TensorDesc, r0: int = 0, r1: int | None = None) -> np.ndarray:
        w = self.dequant_stored_rows(desc, r0, r1)
        if desc.h64_signed:
            signs = h64_make_signs(h64_seed_for_tensor(desc.name), desc.cols)
            w = h64_inverse_np(w, signs)
        return w

    def dequant_tensor(self, desc: TensorDesc) -> np.ndarray:
        return self.dequant_stored_rows(desc)


# ---------------------------------------------------------------------------
# H64s (convention of crates/npu4-core/src/nnpu_format.rs and crates/npu4-cpu/src/h64.rs)
# ---------------------------------------------------------------------------
MASK64 = (1 << 64) - 1
GAMMA64 = 0x9E3779B97F4A7C15


def splitmix64(x: int) -> int:
    x = (x + GAMMA64) & MASK64
    x = ((x ^ (x >> 30)) * 0xBF58476D1CE4E5B9) & MASK64
    x = ((x ^ (x >> 27)) * 0x94D049BB133111EB) & MASK64
    x ^= x >> 31
    return x & MASK64


def h64_make_signs(seed: int, n: int) -> np.ndarray:
    out = np.empty(n, dtype=np.float32)
    for j in range(n):
        h = splitmix64((seed + j * GAMMA64) & MASK64)
        out[j] = -1.0 if (h >> 63) else 1.0
    return out


def h64_seed_for_tensor(name: str) -> int:
    if name in ("output.weight", "output"):
        return 0x7777ABCD12345678
    layer = None
    if name.startswith("blk."):
        rest = name[4:]
        idx = rest.split(".", 1)[0]
        if idx.isdigit():
            layer = int(idx)
    if layer is not None:
        base = (0xA5A5A5A500000000 ^ (((layer + 1) * GAMMA64) & MASK64)) & MASK64
    else:
        base = 0xA5A5A5A500000000
    if (name.endswith("ssm_in.weight") or name.endswith("attn_qkv") or
            name.endswith("ffn_up_exps.weight") or name.endswith("ffn_up_shexp.weight")):
        role = 0x1111
    elif name.endswith("ssm_out.weight") or name.endswith("attn_output.weight"):
        role = 0x2222
    elif name.endswith("ffn_down_exps.weight"):
        role = 0x3333
    elif name.endswith("ffn_down_shexp.weight"):
        role = 0x4444
    else:
        role = 0
    return (base ^ role) & MASK64


def h64_signs_for_tensor(name: str, cols: int) -> np.ndarray:
    return h64_make_signs(h64_seed_for_tensor(name), cols)


def _fwht64_plain_last(x: np.ndarray) -> np.ndarray:
    """Plain FWHT64 / 8 over the last dimension (multiple of 64), float32."""
    assert x.shape[-1] % 64 == 0
    orig_shape = x.shape
    n = x.shape[-1]
    tmp = np.ascontiguousarray(x, dtype=np.float32).reshape(-1, n).copy()
    # operate per 64-block via view of shape (row, n//64, 64)
    v = tmp.reshape(-1, n // 64, 64)
    for length in (1, 2, 4, 8, 16, 32):
        vm = v.reshape(-1, n // 64, 64 // (2 * length), 2, length)
        a = vm[..., 0, :].copy()
        b = vm[..., 1, :].copy()
        vm[..., 0, :] = a + b
        vm[..., 1, :] = a - b
    tmp *= np.float32(0.125)
    return tmp.reshape(orig_shape)


def h64_forward_np(x: np.ndarray, signs: np.ndarray) -> np.ndarray:
    """H64s forward: per 64-block, (FWHT64(x * signs)) / 8. signs has length K."""
    x = np.asarray(x, dtype=np.float32)
    sg = np.asarray(signs, dtype=np.float32)
    return _fwht64_plain_last(x * sg)


def h64_inverse_np(x: np.ndarray, signs: np.ndarray) -> np.ndarray:
    """Inverse of h64_forward_np: signs * FWHT64(x) / 8."""
    x = np.asarray(x, dtype=np.float32)
    sg = np.asarray(signs, dtype=np.float32)
    return _fwht64_plain_last(x) * sg


# ---------------------------------------------------------------------------
# C quantization helper
# ---------------------------------------------------------------------------
_C_LIB = None


def c_lib():
    global _C_LIB
    if _C_LIB is not None:
        return _C_LIB
    c_path = TOOLS / "lfm3_quant.c"
    so_path = TOOLS / ".lfm3_quant.so"
    if not so_path.exists() or so_path.stat().st_mtime < c_path.stat().st_mtime:
        # Built aside, so that a second tool started meanwhile never loads half a file.
        tmp = so_path.with_name(f"{so_path.name}.{os.getpid()}.so")
        cmd = ["gcc", "-O3", "-fopenmp", "-ffp-contract=off", "-fPIC", "-shared",
               str(c_path), "-o", str(tmp), "-lm"]
        try:
            subprocess.run(cmd, check=True)
        except FileNotFoundError:
            sys.exit("gcc not found; it is needed once, to build lfm3_quant.c")
        except subprocess.CalledProcessError:
            tmp.unlink(missing_ok=True)
            sys.exit("gcc could not build lfm3_quant.c (it needs OpenMP, package libgomp)")
        os.replace(tmp, so_path)
    lib = ctypes.CDLL(str(so_path))
    pf = ctypes.POINTER(ctypes.c_float)
    pu8 = ctypes.POINTER(ctypes.c_uint8)
    lib.quant_i8_rows.argtypes = [pf, ctypes.c_int, ctypes.c_int, pu8, ctypes.c_int, pf]
    lib.quant_i4_default_rows.argtypes = [pf, ctypes.c_int, ctypes.c_int, pu8, ctypes.c_int, pf]
    lib.quant_i4_mse_rows.argtypes = [pf, ctypes.c_int, ctypes.c_int, pu8, ctypes.c_int, pf]
    lib.h64_forward_rows.argtypes = [pf, ctypes.c_int, ctypes.c_int, pf]
    lib.h64_inverse_rows.argtypes = [pf, ctypes.c_int, ctypes.c_int, pf]
    _C_LIB = lib
    return lib


def _as_f32_ptr(arr: np.ndarray):
    assert arr.dtype == np.float32 and arr.flags.c_contiguous
    return arr.ctypes.data_as(ctypes.POINTER(ctypes.c_float))


def h64_forward_c(w: np.ndarray, signs: np.ndarray) -> None:
    """In-place H64s forward on rows of w [rows, cols] (cols multiple of 64)."""
    assert w.dtype == np.float32 and w.flags.c_contiguous
    rows, cols = w.shape
    signs = np.ascontiguousarray(signs, dtype=np.float32)
    c_lib().h64_forward_rows(_as_f32_ptr(w), rows, cols, _as_f32_ptr(signs))


def h64_inverse_c(w: np.ndarray, signs: np.ndarray) -> None:
    assert w.dtype == np.float32 and w.flags.c_contiguous
    rows, cols = w.shape
    signs = np.ascontiguousarray(signs, dtype=np.float32)
    c_lib().h64_inverse_rows(_as_f32_ptr(w), rows, cols, _as_f32_ptr(signs))


def quantize_rows_c(w: np.ndarray, kind: int, mse: bool = False) -> tuple[np.ndarray, np.ndarray]:
    """Quantize [rows, cols] f32 matrix per output channel. Returns (codes [rows, stride], scales [rows])."""
    assert w.dtype == np.float32 and w.flags.c_contiguous
    rows, cols = w.shape
    stride = row_bytes(kind, cols)
    codes = np.zeros((rows, stride), dtype=np.uint8)
    scales = np.zeros(rows, dtype=np.float32)
    lib = c_lib()
    if kind in (KIND_KG_I8, KIND_I8_EMBD):
        lib.quant_i8_rows(_as_f32_ptr(w), rows, cols, codes.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)), stride, _as_f32_ptr(scales))
    elif kind == KIND_KG_I4:
        fn = lib.quant_i4_mse_rows if mse else lib.quant_i4_default_rows
        fn(_as_f32_ptr(w), rows, cols, codes.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)), stride, _as_f32_ptr(scales))
    else:
        raise ValueError("not a quant kind")
    return codes, scales


def dequant_codes_np(codes: np.ndarray, scales: np.ndarray, kind: int, cols: int) -> np.ndarray:
    rows = codes.shape[0]
    stride = codes.shape[1]
    if kind in (KIND_KG_I8, KIND_I8_EMBD):
        arr = codes.view(np.int8)[:, :cols].astype(np.float32)
        return arr * scales[:, None]
    if kind == KIND_KG_I4:
        pairs = codes[:, : (cols + 1) // 2]
        out = np.empty((rows, cols), dtype=np.int8)
        low = (pairs & 0x0F).astype(np.int8)
        high = ((pairs >> 4) & 0x0F).astype(np.int8)
        out[:, 0::2] = low[:, : (cols + 1) // 2]
        if cols > 1:
            out[:, 1::2] = high[:, : cols // 2]
        out = (out ^ 8) - 8
        return out.astype(np.float32) * scales[:, None]
    raise ValueError(kind)


# ---------------------------------------------------------------------------
# Safetensors reader (BF16/F16/F32)
# ---------------------------------------------------------------------------
def bf16_to_f32(u16: np.ndarray) -> np.ndarray:
    u32 = u16.astype(np.uint32) << 16
    return u32.view(np.float32)


def find_safetensors(src: str | None, default_dir: str) -> Path:
    """`--src` as a file, or as a downloaded model directory; else the default in `weights/`."""
    path = Path(src).expanduser() if src else WEIGHTS / default_dir
    if path.is_dir():
        path = path / "model.safetensors"
    if not path.is_file():
        sys.exit(f"no weights at {path}; download them or pass --src")
    return path


class SafetensorsReader:
    def __init__(self, path: str | Path):
        self.path = Path(path)
        self.size = self.path.stat().st_size
        self._f = open(self.path, "rb")
        (n,) = struct.unpack("<Q", self._f.read(8))
        self.header = json.loads(self._f.read(n).decode("utf-8"))
        self.data_start = 8 + n
        self.meta = {k: v for k, v in self.header.items() if k != "__metadata__"}
        self._mm = None

    def _mmap(self):
        if self._mm is None:
            import mmap
            self._mm = mmap.mmap(self._f.fileno(), 0, access=mmap.ACCESS_READ)
        return self._mm

    def info(self, name: str) -> dict:
        return self.meta[name]

    def shape(self, name: str) -> tuple[int, ...]:
        return tuple(self.meta[name]["shape"])

    def dtype(self, name: str) -> str:
        return self.meta[name]["dtype"]

    def raw_u16(self, name: str) -> np.ndarray:
        meta = self.meta[name]
        start = self.data_start + meta["data_offsets"][0]
        end = self.data_start + meta["data_offsets"][1]
        arr = np.frombuffer(self._mmap(), dtype="<u2", count=(end - start) // 2, offset=start)
        return arr.reshape(meta["shape"])

    def get_f32(self, name: str) -> np.ndarray:
        meta = self.meta[name]
        dt = meta["dtype"]
        start = self.data_start + meta["data_offsets"][0]
        end = self.data_start + meta["data_offsets"][1]
        buf = self._mmap()
        if dt == "BF16":
            arr = np.frombuffer(buf, dtype="<u2", count=(end - start) // 2, offset=start)
            return bf16_to_f32(arr.reshape(meta["shape"]))
        if dt == "F16":
            arr = np.frombuffer(buf, dtype="<f2", count=(end - start) // 2, offset=start)
            return arr.astype(np.float32).reshape(meta["shape"])
        if dt == "F32":
            arr = np.frombuffer(buf, dtype="<f4", count=(end - start) // 4, offset=start)
            return np.array(arr, dtype=np.float32).reshape(meta["shape"])
        raise ValueError(f"unsupported dtype {dt}")

    def get_rows_f32(self, name: str, r0: int, r1: int) -> np.ndarray:
        """Read rows [r0:r1] of a 2D tensor (or flatten trailing dims to cols) as f32."""
        meta = self.meta[name]
        shape = meta["shape"]
        rows = shape[0]
        cols = int(np.prod(shape[1:])) if len(shape) > 1 else 1
        nbytes_elem = 2 if meta["dtype"] in ("BF16", "F16") else 4
        off = self.data_start + meta["data_offsets"][0] + r0 * cols * nbytes_elem
        count = (r1 - r0) * cols * nbytes_elem
        raw = self._mmap()[off:off + count]
        if meta["dtype"] == "BF16":
            arr = bf16_to_f32(np.frombuffer(raw, dtype="<u2").reshape(r1 - r0, cols))
        elif meta["dtype"] == "F16":
            arr = np.frombuffer(raw, dtype="<f2").reshape(r1 - r0, cols).astype(np.float32)
        else:
            arr = np.frombuffer(raw, dtype="<f4").reshape(r1 - r0, cols).astype(np.float32, copy=True)
        return np.ascontiguousarray(arr)

    def take_rows_f32(self, name: str, rows: np.ndarray) -> np.ndarray:
        """Rows of a 2D tensor in any order as f32."""
        meta = self.meta[name]
        dtype = {"BF16": "<u2", "F16": "<f2", "F32": "<f4"}[meta["dtype"]]
        full = np.frombuffer(self._mmap(), dtype=dtype, count=int(np.prod(meta["shape"])),
                             offset=self.data_start + meta["data_offsets"][0])
        out = full.reshape(meta["shape"])[rows]
        out = bf16_to_f32(out) if meta["dtype"] == "BF16" else out.astype(np.float32)
        return np.ascontiguousarray(out)


# ---------------------------------------------------------------------------
# Tokenizer
# ---------------------------------------------------------------------------
def _byte_chars() -> list[str]:
    """The character that stands for each byte in a byte-level vocabulary."""
    plain = {*range(0x21, 0x7F), *range(0xA1, 0xAD), *range(0xAE, 0x100)}
    shifted = iter(range(256, 512))
    return [chr(b if b in plain else next(shifted)) for b in range(256)]


BYTE_CHARS = _byte_chars()

# The pattern in `tokenizer.json`, without \p{L} and \p{N}, which `re` lacks: a letter is a
# word character that is neither a digit nor `_`. Only rare numerals such as `²` differ.
_PIECES = re.compile(
    r"(?i:'s|'t|'re|'ve|'m|'ll|'d)|(?:[^\r\n\w]|_)?[^\W\d_]+|\d{1,3}| ?(?:[^\s\w]|_)+[\r\n]*"
    r"|\s*[\r\n]+|\s+(?!\S)|\s+")


class Tokenizer:
    def __init__(self, path: str | Path):
        with open(path, encoding="utf-8") as f:
            j = json.load(f)
        self.vocab: dict[str, int] = j["model"]["vocab"]
        merges = (m.split(" ", 1) if isinstance(m, str) else m for m in j["model"]["merges"])
        self.ranks = {tuple(m): i for i, m in enumerate(merges)}
        self.ignore_merges = bool(j["model"].get("ignore_merges", False))
        self.special = {t["content"]: t["id"] for t in j.get("added_tokens", [])}
        names = sorted(self.special, key=len, reverse=True)
        self._special_re = re.compile("(" + "|".join(map(re.escape, names)) + ")") if names else None
        self._word = lru_cache(maxsize=300_000)(self._bpe)

    def _bpe(self, word: str) -> tuple[int, ...]:
        if self.ignore_merges and word in self.vocab:
            return (self.vocab[word],)
        parts = list(word)
        while len(parts) > 1:
            rank, i = min((self.ranks.get(pair, len(self.ranks)), i) for i, pair in enumerate(zip(parts, parts[1:])))
            if rank == len(self.ranks):
                break
            parts[i:i + 2] = [parts[i] + parts[i + 1]]
        return tuple(self.vocab[p] for p in parts)

    def encode(self, text: str) -> list[int]:
        ids: list[int] = []
        for part in self._special_re.split(text) if self._special_re else [text]:
            if part in self.special:
                ids.append(self.special[part])
                continue
            for piece in _PIECES.findall(part):
                ids.extend(self._word("".join(BYTE_CHARS[b] for b in piece.encode("utf-8"))))
        return ids
