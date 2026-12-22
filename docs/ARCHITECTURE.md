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
blocks instead of 96 jobs per pass.

The DFlash2 drafter uses the same interface: 6 blocks instead of 30 jobs. A block may round differently from single
stages, so draft trees only use row counts that take the same blocks as a single row.

`HostBlocks` implements the trait on the CPU and is the model for tests: output,
residual, convolution history and taps must agree with the stage-by-stage path.

### `AttentionBackend` (optional)

Attention over the older part of a long cache. The backend takes complete blocks of keys at the front, which never
change, while the CPU attends over the rest at the same time. `AttnSums` joins the parts: each has a largest score,
a sum of weights relative to it, and weighted values.

- The host INT8 cache stays authoritative. A device-side copy catches up in `submit` or ahead of time in `prepare`,
  and is stale after `invalidate`.
- `prefix_keys` decides how many keys the backend gets, from the row's position alone. A token decoded on its own
  and the same token in a draft tree therefore split their keys alike, which keeps them bit-identical.
- A backend must give a row the same result whatever other rows are in the call.

`HostAttention` is the reference for tests.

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

**Waiting.** A fence wait spins up to `ZEOLITE_SPIN_US` (1500 µs), then sleeps in the kernel. Most jobs are shorter
than a wake-up would cost. On battery or when hot, the spin shrinks to 30 µs.

## The CPU path

**Pool.** Workers enter a region by compare-and-swap; one that arrives late skips it instead of delaying the others.
While a `DecodeSpinGuard` is alive, workers spin between regions. It is reference-counted, and with no guard idle
workers sleep without a timeout. Rows of equal cost are split 10 to 6 between P and E cores.

**Attention.** Keys and values are INT8 with a scale per row and head. Queries are quantised to INT8 for
`vpdpbssd`. A row processed alone over at most 512 keys uses two INT8 terms per query, and one term otherwise.
So chunked and token-by-token passes agree only up to that rounding with AVX-VNNI-INT8. With `LNL_NO_VNNI=1` they
agree exactly.

**Head.** An I4 LM head picks 64 candidates, which are rescored with the I8 embedding. The covered probability mass
is computed in log space from raw and rescored values, and is never positive.

## Schedules in `model-lfm3`

- *Sequential*: chunks of 64, then one padded pass in the smallest bucket that fits the rest.
- *Staggered*, from 512 tokens: two chunks half a stage apart, so that host work for one overlaps the matmul of the
  other.
- *Tree*: rows are nodes. Attention uses ancestor masks and convolutions an index table, so nothing has to be rolled
  back when drafts are rejected.

## Differences from the source engines

Deliberate changes, so that a comparison with `lfm3-vl-npu` or `nemotron-npu` is not a surprise.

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
