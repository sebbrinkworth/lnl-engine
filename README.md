# lnl-engine

A small Rust workspace for running language models on Intel Lunar Lake (Core Ultra 200V): matmuls on the NPU's
DPUs through `/dev/accel/accel0`, everything else on the CPU with AVX-VNNI-INT8.

- No OpenVINO, no Level Zero or other Intel user-mode driver, no SHAVE code, no firmware blobs.
- One external crate: `libc`.
- Weights stay in one packed copy, `.nnpu`, streamed by the DPUs. Nothing relies on swap.

It distils `lfm3-vl-npu` and `nemotron-npu` into reusable parts. LFM3-VL-2B (text) and LFM3-1.7B run today; see
[docs/ROADMAP.md](docs/ROADMAP.md) for what comes next and [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md) for how
it works.

## Status

| | |
|---|---|
| CPU reference backend, real weights | LFM3-VL-2B matches the float model: logits cosine 0.99996 (`i8`), 0.9970 (`sweetspot`), 16/16 greedy tokens |
| DFlash2 drafter, real weights | 16/16 tree nodes as in the float model; speculative output equals plain greedy output |
| NPU backend | **not yet run from this repository.** Its job blobs are byte-identical to those of `lfm3-vl-npu`, which does run |
| Speed | not measured here |

The first thing to do on hardware is `lnl --verify`, described below.

## Crates

```text
lnl-cli ──► model-lfm3 ──► npu4-backend ──► npu4-spec ──► npu4-cpu ──► npu4-core
   └──────► npu4-serve ────────┘
```

| crate | content |
|---|---|
| `npu4-core` | kernel and firmware ABI, buffer objects, DPU registers, weight tables, blob writer, CMX streaming planner, `.nnpu` files, power state |
| `npu4-cpu` | thread pool, INT8-KV attention, activations, norms, RoPE, Hadamard rotation, logit scans, sampling |
| `npu4-spec` | draft trees, DFlash2 tree selection, n-gram lookup, `SpecBandit` |
| `npu4-backend` | `LinearBackend`, `LayerBlockBackend`, `AttentionBackend`, `ModelRuntime`; NPU and CPU implementations |
| `npu4-serve` | OpenAI-compatible server, tool-call grammar, prefix caches in memory and on NVMe, `npu_top` view |
| `model-lfm3` | LFM3 runtime, DFlash2 drafter, tokenizer, chat template |
| `lnl-cli` | the `lnl` binary |

Model crates do not depend on the server, and `npu4-core` knows nothing about models.

## Build and test

```sh
cargo build --release
cargo test --release                     # needs no NPU and no weights
LNL_NO_VNNI=1 cargo test --release       # the same through the AVX2 kernels
```

Tests with real weights are ignored by default:

```sh
LNL_LFM3_PACK=lfm3-vl-2b-i8.nnpu LNL_LFM3_DRAFT=dflash2-i8.nnpu LNL_LFM3_GOLDEN=golden/ \
    cargo test --release -p model-lfm3 --test golden -- --ignored --nocapture
LNL_LFM3_TOKENIZER=tokenizer.json cargo test --release -p model-lfm3 --lib -- --ignored
cargo test --release -p npu4-cpu -- --ignored    # idle workers use no CPU; needs a quiet machine
```

No test opens `/dev/accel/accel0`.

## Run

Pack the weights once (Python 3, numpy, gcc):

```sh
python3 tools/repack/repack_lfm3_npu.py --profile sweetspot  --src LFM3-VL-2B/model.safetensors
python3 tools/repack/repack_lfm3_npu.py --profile dflash2-i8 --src LFM3-VL-2B/dflash2.safetensors
python3 tools/repack/repack_lfm3_npu.py --profile sweetspot  --src LFM3-1.7B/model.safetensors \
    --out-prefix lfm3-1.7b --text-only
```

Then:

```sh
M="--model lfm3-vl-2b --weights weights/lfm3-vl-2b-sweetspot.nnpu --draft weights/dflash2-i8.nnpu"
lnl $M --verify                                   # NPU against CPU, speculative against plain
lnl $M --bench
lnl $M --tokenizer tokenizer.json --prompt "Why is the sky blue?"
lnl $M --tokenizer tokenizer.json --serve --port 8080
lnl top                                           # live view of a running server
```

`--backend cpu` runs any of these without the NPU, at a few tokens per second. Each model has its own
`tokenizer.json`: the two files differ. The target and its drafter must be from the same model.

The server answers `/v1/chat/completions`, `/v1/models`, `/health` and `/metrics`. It is greedy unless a request
sets `temperature`, because only greedy decoding is speculative.

## Adding a model

1. Create `crates/model-<name>` depending on `npu4-backend`, `npu4-cpu` and `npu4-spec`.
2. Describe the architecture as a `ModelConfig` and the layers as a list of `Stage`s: one matmul plus the host work
   after it.
3. Load the stages with `LinearBackend::load_group` and run them. `model-lfm3/src/model.rs` shows the sequential,
   staggered and tree schedules.
4. Implement `ModelRuntime`, `TokenCodec` and `ChatFormatter`. Tree verification, drafting and image input have
   defaults for models without them.
5. Test on `HostLinear` with a tiny random model from `npu4_backend::testkit`: chunked, staggered and tree passes
   must agree with one token at a time.
6. Add the name to `lnl-cli/src/models.rs`.

## Environment

| variable | effect |
|---|---|
| `ZEOLITE_SPIN_US` | busy-wait on the completion fence before sleeping, default 1500 |
| `LNL_THREADS`, `LNL_PIN_PCORES`, `LNL_PIN_MAIN` | worker count and placement |
| `LNL_NO_VNNI=1` | use the AVX2 kernels |
| `LNL_DEPTH`, `LNL_CHUNK_HINT`, `LNL_BCAST_INPUT`, `LNL_INTERLEAVE_DMA`, `LNL_INPUT_WC` | streaming planner and input buffers |
| `LNL_THERMAL_C` | temperature above which the engine saves power |

## License

MIT, see [LICENSE](LICENSE). Model weights are not included and have their own licences.
