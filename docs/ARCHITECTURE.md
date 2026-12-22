# Architecture

## Layers

```text
 HTTP, tool grammar, prefix caches, HUD              npu4-serve
        │  ModelRuntime, TokenCodec, ChatFormatter
 model: stages, attention, state, drafter            model-lfm3
        │  LinearBackend, LayerBlockBackend?, AttentionBackend?
 DpuLinear │ HostLinear │ (SHAVE blocks, Vulkan)     npu4-backend, future crates
        │
 blobs, buffers, queue            host kernels, pool
 npu4-core                        npu4-cpu
```

Tensors cross the backend boundary as f16 rows in backend-owned memory. Host kernels write the next matmul's input
directly into it, including the Hadamard rotation of H64s weights, so there is no copy in between.

## Backend traits

### `LinearBackend` (required)

Single matmuls: `load_group` at start-up, then per run fill `input`, `submit`, `wait`, read `outputs`.

- Matmuls of equal `(k, n, quant)` may share buffers for the same rows and lane. Read one output before running the
  next matmul of that shape.
- Input memory may be write-combined: write it in order, never read it back.
- One run per lane may be in flight. Lane B exists for one bucket, for the staggered schedule.

`DpuLinear` compiles one blob per shape and points it at each layer's weights before the run. `HostLinear` computes
the same quantised products on the CPU. It defines the expected results in tests.

### `LayerBlockBackend` (optional)

Runs everything between two host synchronisation points as one job. A block is a list of `Stage`s:

```rust
pub struct Stage { pub linear: LinearSpec, pub post: PostOp }
pub enum PostOp { Swiglu, GatedConv { .. }, ResNorm { .. }, InputConv { .. }, OutputConvNorm { .. }, Host }
```

The model offers each block once at load time. A backend may decline a block (`None`) or a row count (`supports`),
and the model then runs those stages one at a time. For LFM3 the blocks are the spans between attention layers: 12
blocks instead of 96 jobs per pass. This repository has no NPU implementation of blocks: `lnl` runs every stage as a
job of its own.

The DFlash2 drafter uses the same interface: 6 blocks instead of 30 jobs. A block may round differently from single
stages, so draft trees only use row counts that take the same blocks as a single row.

`HostBlocks` implements the trait on the CPU and is the model for tests: output,
residual, convolution history and taps must agree with the stage-by-stage path.

### `AttentionBackend` (optional)

Attention over the older part of a long cache. The backend takes complete blocks of keys at the front, which never
change, while the CPU attends over the rest at the same time. `AttnSums` joins the parts: each has a largest score,
a sum of weights relative to it, and weighted values.

- The host INT8 cache stays authoritative. A device-side copy catches up in `submit` or ahead of time in `prepare`,
  and is stale after `invalidate`. `prepare_ahead` spreads the copies, and the building of jobs in `plan`, over the
  64 positions between the end of a block and its first use.
- `prefix_keys` decides how many keys the backend gets, from the row's position alone. A token decoded on its own
  and the same token in a draft tree therefore split their keys alike, which keeps them bit-identical.
- A backend must give a row the same result whatever other rows are in the call.

`HostAttention` is the reference for tests. Like blocks, NPU attention needs SHAVE code and is not in this repository;
`lnl` does all attention on the CPU.

A binary outside this workspace adds such accelerators by calling `lnl_cli::main_with` with a `Plugin`.

### `ModelRuntime`

`forward` commits tokens and returns the logits of the last one. `verify_tree` predicts after every node of a draft
tree without changing the sequence; `commit_tree` then appends the accepted path. `draft` proposes a tree.
`save_state` and `load_state` are what the prefix caches store.

A `Drafter` is a small model attached to the target. It is told every committed token with the target's residuals,
and uses the target's backend, embedding and LM head.

## The NPU path

**Streaming.** CMX (1.5 MB per tile, six tiles) cannot hold a layer's weights. The planner gives every tile a share
of the output channels and cuts it into chunks. Each tile has two chunk slots: one is loaded while the DPU works on
the other.

- `BCast`: one DMA writes the input to all tiles, instead of one DMA per tile.
- Two DMA engines: even tiles are fed by the first, odd tiles by the second. `Interleaved` orders each engine's
  queue chunk by chunk across its tiles rather than tile by tile.
- Weight DMAs may complete out of order (`DMA_OO`). Barriers carry the real dependencies.
- From 8 rows on, `spatial_w = 4` arranges rows as an image 4 wide.

**Invariants.** Breaking one of these gives wrong results, not errors:

- A weight table entry holds an address relative to the chunk that contains the row. Tables are per bucket, because
  chunking depends on the row count.
- `DynamicPlan` lists the DMA descriptors whose source changes per layer. Patching writes `src_word` only.
- The blob, its input and its output must stay mapped until the fence signals. Patch only idle blobs.
- Input buffers are write-combined (`BO_WC_DMA`). There is no explicit store fence: the locked instructions that end
  a pool region, and the submit call, drain the write-combining buffers. Code that fills an input on other threads
  has to synchronise with the submitting thread by at least an atomic read-modify-write.

**Waiting.** A fence wait polls for up to `ZEOLITE_SPIN_US` (4000 µs, longer than any job), then sleeps in the
kernel. Between looks the CPU rests in `umwait` where it has it. On battery, or after two hot temperature readings in
a row, polling shrinks to 30 µs until that is over.

**Failed jobs.** After a timeout the job may still run and use its buffers. The device is then marked as failed, and
every later call returns an error instead of patching memory under a running job.

## The CPU path

**Pool.** Threads claim tasks one by one from a word that also holds the region's number. The caller waits for
claimed tasks only, so a thread that loses its core between two tasks delays nobody; within a task it still does.
While a `DecodeSpinGuard` is alive, workers wait in `umwait` between regions. It is reference-counted, and with no
guard idle workers sleep without a timeout. By default two E-cores are left to the rest of the system: with all eight
threads the engine is slower whenever anything else runs.

**Caches.** They grow by copying, so a prompt reserves its room, and some for the answer, at once. They do not use
huge pages: a first touch can wait 10 ms for the kernel to compact memory.

**Attention.** Keys and values are INT8 with a scale per row and head. Queries are quantised to INT8 for
`vpdpbssd`. A row processed alone over at most 512 keys uses two INT8 terms per query, and one term otherwise.
So chunked and token-by-token passes agree only up to that rounding with AVX-VNNI-INT8. With `LNL_NO_VNNI=1` they
agree exactly.

**Head.** An I4 LM head picks 64 candidates, which are rescored with the I8 embedding. The covered probability mass
is computed in log space from raw and rescored values, and is never positive.

## Prefix caches in `npu4-serve`

A *slot* holds the state after a prompt in memory; the next prompt of the conversation replaces it. Two kinds stay:

- *shared*: a prefix of several prompts, such as a system prompt.
- *base*: a user turn in a chat whose template drops old reasoning. The tool calls that follow contain reasoning
  which the next user turn no longer has, so that turn can only continue from here. It replaces the slot in turn.
  Every answer marks its base as recently used, so that side requests evict other slots first.

A file is written only for a prompt at least 1024 tokens longer than its longest prefix on disk. File names carry a
128-bit hash of the tokens, and the file the tokens themselves: a hash collision is a miss.

**Tool calls.** The grammar and the output parser use the same rule. A text value ends at the first
`\n</parameter>`, whose newline may be the one that opens the value, and a call ends at the `</tool_call>` token, not
at that text. A value therefore cannot contain `\n</parameter>` or start with `</parameter>`; the grammar keeps
models from writing one.

## Schedules in `model-lfm3`

- *Sequential*: chunks of 64, then one padded pass in the smallest bucket that fits the rest.
- *Staggered*, from 512 tokens: two chunks half a stage apart, so that host work for one overlaps the matmul of the
  other.
- *Tree*: rows are nodes. Attention uses ancestor masks and convolutions an index table, so nothing has to be rolled
  back when drafts are rejected.

## Differences from earlier engines

This workspace took over the working parts of two engines for single models, one for LFM3-VL (unpublished) and
[nemotron-npu](https://github.com/sebbrinkworth/nemotron-npu). It behaves differently on purpose in these places:

| area | here | before |
|---|---|---|
| prefill remainder | one padded pass | separate passes of 32, 16, 8 and 1 |
| drafter context | INT8 only | f32 as well, used below 128 tokens and without VNNI |
| drafter `fc_0`, `fc_1` | two jobs queued back to back | one batched job |
| thread pool | idle workers never wake; panics reach the caller | periodic wake-ups; a panic could hang |
| `SpecBandit` | untried draft lengths scale with the measured decode time | fixed 30 ms guess, which kept a fast model from ever drafting |
| prefix cache key | includes image content | the same prompt with another image could hit |
| CORS | off unless `--cors` | open to every web page |
| images over HTTP | `data:` URLs only | |
| tool grammar | drafts are checked too; trie masks have no dead ends | |

`temperature` defaults to 0. `n > 1` is refused. `frequency_penalty`, `response_format` and a forced `tool_choice`
are ignored.

**Chat template.** Control tokens that appear in user, tool or system text, such as `<|im_end|>`, are broken up so
that they cannot end a turn. `<think>`, `<tool_call>`, `<tool_response>` and `<image>` typed by a user are not.
