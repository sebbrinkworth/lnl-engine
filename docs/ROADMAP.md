# Roadmap

## 1. LFM3 speed

This repository alone needs 28 to 29 ms per round. With the SHAVE plugin, which is not included (see 3.), a round
takes 19 to 21 ms (`sweetspot`, `dflash2-i4`, short context, cool machine), and this is where the time goes:

| part | ms |
|---|---:|
| target matmuls and SHAVE work | 12.5 |
| target attention on the CPU | 1.1 |
| LM head and its rescoring | 1.9 |
| drafter layers | 2.7 |
| draft head and tree selection | 0.9 |
| context projection | 0.6 |
| rest | 0.1 |

- **Target pass.** Limited by reading the weights from memory. Only smaller weights or fewer rounds help.
- **Norms, RoPE and attention gate on SHAVE.** Would remove at most about 1.8 ms, estimated. The short-context
  attention, tree masks and cache writes would have to move with them and stay bit-exact.
- **Attention at 16K.** 0.46 ms per layer and pass for 16 rows, near what DMA and DPU allow.
- **32 tree rows.** Rejected: 6.5 % more tokens per round for about 15 % longer rounds.

## 2. LFM3 gaps

- **Vision.** `ImageEncoder` and the image rows in prompts are in place. The vision tower, projector and image
  decoding are missing, so the server refuses images. The repack tool already packs the vision tensors.
- **Drafter context window.** There is no option to let the drafter attend to recent context only.

## 3. SHAVE plugin

Done, but unpublished. The terms for redistributing its kernels and runtime are not settled, so it stays outside of
this repository. Its rounding differs from the pure DPU path: text can differ between the two
builds at near ties, never between speculative and plain decoding within one build.

## 4. `model-nemotron`

Nemotron 3 30B-A3B: Mamba-2, MoE and attention without positions.

| part | state |
|---|---|
| attention, 32 query and 2 KV heads, no RoPE | covered by `AttnGeom` and `RopeSpec::NONE` |
| H64s I4 weights, rescoring, `SpecBandit`, tool grammar, NVMe cache | here |
| `relu²` experts, Mamba-2 scan | host kernels to port into `npu4-cpu`; `relu²` becomes a `PostOp` |
| fused MoE jobs, 6 experts + shared, variable rows | needs a grouped matmul next to `LinearBackend`: several weights, one job |
| 15.8 GB of weights with paging and active-layer buffers | the `.nnpu` reader pages; `DpuLinear` keeps everything resident |
| Mamba-2 state | rollback by snapshot, so chains only: `max_tree_nodes` stays 0 until `verify_tree` handles it |
| iGPU prefill through Vulkan | a second `LinearBackend`, chosen per chunk |

Start with the MoE job. It decides most of the speed and is the only part that needs a new interface.

## 5. `model-inkling`

Inkling-2-Mini 26.4B, a sparse MoE with the DSpark drafter.

- Uses the same grouped-expert interface as Nemotron.
- DSpark becomes a `Drafter`.
- Its packs come from GGUF in a different layout. Convert them to `.nnpu` instead of adding a second reader.

## 6. Later

- Sampling with speculation. `npu4-spec::accept` has the residual sampling; the engine drafts only when greedy.
- Batched requests. The server runs one request at a time.
- CI on a machine without an NPU: the default test suite is enough.
