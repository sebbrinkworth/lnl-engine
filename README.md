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

Measured on a Lunar Lake laptop on 2026-12-22, greedy, DFlash2 with 15 tree nodes and the 49K draft head.
Output with speculation was token-identical to output without it in every case below.

| 8 prompts × 256 tokens | mean tok/s | pooled tok/s | median round |
|---|---:|---:|---:|
| `lfm3-vl-npu`, VL-2B `sweetspot`, `dflash2-i8` | 242–256 | 213–227 | 30.5–30.9 ms |
| this repository, same packs | 268–274 | 235–242 | 29.3–29.6 ms |
| this repository with the SHAVE plugin, same packs | 381–395 | 336–349 | 20.2–20.4 ms |

Ranges cover all repeats of the final code. The first two rows were interleaved with each other (2 and 2 runs), and
so were the last two (3 and 3). Pooled is all tokens over all time, with the drafter's prefill counted but not the
target's; with all prefill the last two rows give 235 and 334 tok/s. Without speculation the three give about 48, 49
and 69 tok/s. Peak memory is 565 MiB, and 671 MiB after 16K tokens.

- An earlier version seemed 3 % slower than `lfm3-vl-npu` per round and 4 % without speculation. It was not: one
  reading above 80 °C while loading switched it to long sleeps in fence waits for the whole run. The same binary with
  the switch forced off gave 48.6 instead of 44.4 tok/s without speculation. Two hot readings are needed now, and the
  state is left again.
- Rounds are now 1 ms shorter than in `lfm3-vl-npu`, mostly in the drafter.
- `lnl` needs 17 s to read 16K tokens and then 76–79 ms per round; the plugin brings that to 8.1–8.7 s and 26–29 ms.
- The speed depends on temperature, power state and other programs. Compare only runs that were interleaved.
- Against the float model, the CPU backend's logits have cosine 0.99996 (`i8`) and 0.9970 (`sweetspot`), with 16 of
  16 greedy tokens equal, for VL-2B.
- `lnl --verify` passes for VL-2B and 1.7B: cosines to the CPU backend are at least 0.9997. The NPU
  rounds differently, so 31 to 33 of 33 greedy tokens agree with the CPU.

The plugin, `lnl-shave`, is a separate repository. Its kernels need Intel's compiler, so none of it is in here.
See [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md) for the traits it implements.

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
lnl $M --tokenizer tokenizer.json --suite --json suite.jsonl      # 8 prompts x 256 tokens, checked against plain
lnl $M --tokenizer tokenizer.json --suite --corpus book.txt       # and 4K and 16K of real text
lnl $M --tokenizer tokenizer.json --trace prompt.txt --json t.jsonl   # tokens and time of every round
lnl $M --tokenizer tokenizer.json --prompt "Why is the sky blue?"
lnl $M --tokenizer tokenizer.json --serve --port 8080
lnl top                                           # live view of a running server
```

`--draft-head FILE` adds the reduced 49K draft head. `--json` appends to its file.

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
| `ZEOLITE_SPIN_US` | poll the completion fence so long before sleeping, default 4000 |
| `LNL_THREADS`, `LNL_PIN_PCORES`, `LNL_PIN_MAIN` | thread count, by default all P-cores and half of the E-cores, and placement |
| `LNL_UMWAIT` | how waiting threads rest between looks: 0 `pause`, 1 `umwait` in C0.1 (default), 2 in C0.2 |
| `LNL_NO_VNNI=1` | use the AVX2 kernels |
| `LNL_DEPTH`, `LNL_CHUNK_HINT`, `LNL_BCAST_INPUT`, `LNL_INTERLEAVE_DMA`, `LNL_INPUT_WC` | streaming planner and input buffers |
| `LNL_THERMAL_C` | temperature above which the engine saves power |

## License

MIT, see [LICENSE](LICENSE). Model weights are not included and have their own licences.
