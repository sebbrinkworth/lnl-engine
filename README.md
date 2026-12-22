# lnl-engine

A small Rust workspace for running language models on Intel Lunar Lake (Core Ultra 200V): matmuls on the NPU's
DPUs through `/dev/accel/accel0`, everything else on the CPU with AVX-VNNI-INT8.

- No OpenVINO, no Level Zero or other Intel user-mode driver, no SHAVE code, no firmware blobs.
- One external crate: `libc`.
- Weights stay in one packed copy, `.nnpu`, streamed by the DPUs. Nothing relies on swap.

LFM3-VL-2B (text only) and LFM3-1.7B run today, with DFlash2 speculative decoding. See
[docs/ARCHITECTURE.md](docs/ARCHITECTURE.md) for how it works and [docs/ROADMAP.md](docs/ROADMAP.md) for what is
missing.

## Quickstart

Run everything from the root of the clone.

### 1. Requirements

- A laptop with a Core Ultra 200V. Other NPU generations are not supported.
- x86-64 Linux with the `intel_vpu` driver and its firmware, which distributions ship in `linux-firmware`. Measured
  on kernel 7.3; older ones are untested.
- Rust 1.89 or newer, from [rustup.rs](https://rustup.rs).
- For packing: Python 3 with numpy, and gcc with OpenMP. No other BLAS or ML framework.
- About 7 GB of disk per model: 4.5 GB to download and 2 to 3 GB of packs.

The NPU must be there, and you must be allowed to use it:

```sh
ls -l /dev/accel/accel0
test -r /dev/accel/accel0 -a -w /dev/accel/accel0 && echo ok
```

If the file is missing, look at `sudo dmesg | grep -i vpu`. If `ok` is missing, join the group that owns the file,
usually `render`, and log in again:

```sh
sudo usermod -aG render "$USER"
```

### 2. Build

```sh
cargo build --release
target/release/lnl --help
```

### 3. Download and pack the weights

```sh
python3 -m venv .venv && . .venv/bin/activate
pip install numpy huggingface_hub
```

**LFM3-VL-2B.** The drafter is a repository of its own:

```sh
hf download LiquidAI/LFM3-VL-2B model.safetensors tokenizer.json --local-dir weights/LFM3-VL-2B
hf download LiquidAI/LFM3-VL-2B-DFlash2 model.safetensors --local-dir weights/LFM3-VL-2B-DFlash2

python3 tools/repack/repack_lfm3_npu.py --profile sweetspot  --src weights/LFM3-VL-2B
python3 tools/repack/repack_lfm3_npu.py --profile dflash2-i8 --src weights/LFM3-VL-2B-DFlash2
```

**LFM3-1.7B**, instead or as well:

```sh
hf download LiquidAI/LFM3-1.7B model.safetensors tokenizer.json --local-dir weights/LFM3-1.7B
hf download LiquidAI/LFM3-1.7B-DFlash2 model.safetensors --local-dir weights/LFM3-1.7B-DFlash2

python3 tools/repack/repack_lfm3_npu.py --profile sweetspot  --src weights/LFM3-1.7B         --out-prefix lfm3-1.7b
python3 tools/repack/repack_lfm3_npu.py --profile dflash2-i8 --src weights/LFM3-1.7B-DFlash2 --out-prefix lfm3-1.7b
```

A target takes about a minute to pack, a drafter some seconds. The packs land in `weights/`, which git ignores.

### 4. Run

```sh
M=(--model lfm3-vl-2b --weights weights/lfm3-vl-2b-sweetspot.nnpu --draft weights/dflash2-i8.nnpu
   --tokenizer weights/LFM3-VL-2B/tokenizer.json)

target/release/lnl "${M[@]}" --verify                             # NPU against CPU, speculative against plain
target/release/lnl "${M[@]}" --prompt "Why is the sky blue?"
target/release/lnl "${M[@]}" --serve --port 8080
```

For LFM3-1.7B, set `M` to this instead:

```sh
M=(--model lfm3-1.7b --weights weights/lfm3-1.7b-sweetspot.nnpu --draft weights/lfm3-1.7b-dflash2-i8.nnpu
   --tokenizer weights/LFM3-1.7B/tokenizer.json)
```

The target, its drafter and its tokenizer must be of the same model. `lnl` cannot tell if they are not.

## Packs

| `--profile` | content | size, VL-2B / 1.7B |
|---|---|---:|
| `sweetspot` | MLPs and LM head INT4, except four sensitive MLPs; the rest INT8. The default choice | 1.58 / 1.39 GB |
| `i4all` | all of the text model INT4: faster without speculation, less exact | 1.32 / 1.13 GB |
| `i8` | everything INT8: closest to the original, slowest | 2.19 / 2.00 GB |
| `dflash2-i8` | drafter, INT8 | 0.55 GB |
| `dflash2-i4` | drafter, INT4: rounds are 1 ms shorter | 0.43 GB |

Any target pack works with either drafter pack of its model. `--text-only` leaves out the vision tensors of VL-2B,
which `lnl` does not use yet. `repack_lfm3_npu.py --help` has the other options.

### Optional: the 49K draft head

Without `--draft-head`, the drafter uses the target's LM head with all 128,000 tokens. That works, but a head with
the 49,152 most likely tokens saves about 1 ms per round, or 4 % (measured in an earlier engine with the same packs).
The output is the same either way.

```sh
python3 tools/repack/build_freq_vocab.py --src weights/LFM3-VL-2B
python3 tools/repack/build_freq_vocab.py --src weights/LFM3-1.7B --out-prefix lfm3-1.7b
```

Then add `--draft-head weights/dflash2_lmhead_49k_i4.bin` or
`--draft-head weights/lfm3-1.7b-dflash2_lmhead_49k_i4.bin`.

The tokens are chosen from the text of this repository, so nothing is downloaded. `--corpus PATH`, a file or a
directory, adds your own text and may be repeated; that helps most for languages other than English. `--dry-run`
only reports how much of the text the head covers.

## Speed

This is what this repository does on its own, without any plugin. Core Ultra 9 288V on AC power, 2026-12-22, greedy,
trees of 16 nodes, 49K draft head, 8 prompts × 256 tokens, three runs each. Output with speculation was identical to
output without it in every run.

| packs | mean tok/s | pooled tok/s | without speculation | median round |
|---|---:|---:|---:|---:|
| VL-2B `sweetspot`, `dflash2-i8` | 271–274 | 238–242 | 49 | 29.3 ms |
| VL-2B `sweetspot`, `dflash2-i4` | 273–276 | 243–246 | 49 | 28.2 ms |
| VL-2B `i4all`, `dflash2-i4` | 267–268 | 238–240 | 56 | 25.8 ms |
| 1.7B `sweetspot`, `dflash2-i8` | 240–241 | 198 | 49 | 29.4 ms |

Mean is over the prompts, pooled is all tokens over all time. Both leave out the time to read the prompt.

- **Long prompts are slower.** With 4K tokens of real text, reading takes 2 s, a round 39–42 ms, and decoding runs at
  94–141 tok/s. With 16K it takes 17 s and 76–79 ms, and decoding runs at 46–81 tok/s, against 42–43 without
  speculation.
- **Text matters.** Speculation gains most on predictable text. With the packs of the first row, single prompts ran at
  145 tok/s (prose) to 413 (Python); with the last row at 98 to 455.
- **So does the machine.** Temperature, power state and other programs all change the speed. Compare only runs that
  were interleaved.
- The draft head of these runs was made from a somewhat larger corpus than the default one. The two share 98 % of
  their tokens and needed the same number of rounds, 166, for four of the prompts on the CPU backend. The default one
  has not been timed on the NPU.
- The process peaks at 565 MiB, and at 671 MiB after 16K tokens. The NPU's buffers with the packs come on top.
- Against the float model, the CPU backend's logits have cosine 0.99996 (`i8`) and 0.9970 (`sweetspot`), with 16 of
  16 greedy tokens equal, for VL-2B.
- `lnl --verify` passes for both models: cosines to the CPU backend are at least 0.9997. The NPU rounds differently,
  so 31 to 33 of 33 greedy tokens agree with the CPU.

**Not included: the SHAVE plugin.** A separate, unpublished plugin moves more of the work to the NPU's SHAVE cores and
reaches 381–395 tok/s mean with the first pair of packs. Its kernels are built with Intel's MoviTools, whose terms for
redistribution are not settled, so neither the plugin nor anything made with those tools is in here. The traits it
implements are, see [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md).

## Usage

With `M` from the quickstart:

```sh
L=(target/release/lnl "${M[@]}")
"${L[@]}" --bench                                  # synthetic prompts of 128, 1K and 4K tokens
"${L[@]}" --suite --json suite.jsonl               # the 8 prompts above, with and without speculation
"${L[@]}" --suite --corpus book.txt                # and tasks on the first 4K and 16K tokens of a text
"${L[@]}" --trace prompt.txt --json trace.jsonl    # tokens and time of every round of one answer
target/release/lnl top                             # live view of a running server
```

- `--json` appends to its file. `--corpus` needs a text of at least 16,384 tokens, about 80 KB of English.
- `--suite` fails if speculation changes a token, or if part of the process was swapped out.
- `--tree-nodes 0` turns speculation off. Without `--draft`, `--serve` and `--prompt` still speculate by looking up
  repetitions in the text so far.
- `--thinking off` answers without reasoning. With `--prompt`, reasoning goes to stderr and the answer to stdout.
- `--backend cpu` runs any of these without the NPU. It is the reference for tests and slower; leave out `--draft`
  there, because speculation does not pay off on the CPU.
- `--disk-cache default` keeps the state of long prompts in `~/.cache`.

`lnl --help` lists all options.

### Server

```sh
curl http://127.0.0.1:8080/v1/chat/completions -H 'Content-Type: application/json' \
    -d '{"messages": [{"role": "user", "content": "Hello!"}], "max_tokens": 200}'
```

It answers `/v1/chat/completions`, with streaming and tools, `/v1/models`, `/health` and `/metrics`. It is greedy
unless a request sets `temperature`, because only greedy decoding is speculative. It runs one request at a time, has
no authentication, and listens on `127.0.0.1` unless `--host` says otherwise. Browsers may call it only from the
origin given with `--cors`.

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

## Tests

```sh
cargo test --release                     # needs no NPU and no weights
LNL_NO_VNNI=1 cargo test --release       # the same through the AVX2 kernels
```

No test opens `/dev/accel/accel0`; `lnl --verify` checks the NPU. A few tests are ignored by default:

```sh
LNL_LFM3_TOKENIZER=$PWD/weights/LFM3-VL-2B/tokenizer.json cargo test --release -p model-lfm3 --lib -- --ignored
cargo test --release -p npu4-cpu -- --ignored    # idle workers use no CPU; needs a quiet machine
```

`crates/model-lfm3/tests/golden.rs` compares with activations recorded from the float model. The recordings are not
in this repository.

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

MIT, see [LICENSE](LICENSE). Model weights are not included. LFM3 and its drafters are under the LFM Open License
v1.0, which limits commercial use; read it on their Hugging Face pages.
