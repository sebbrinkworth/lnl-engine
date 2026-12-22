# Roadmap

Speeds below come from the source engines' own reports. Nothing here has been measured with this repository.

## 1. First hardware run

1. `lnl --verify` for both models and the packs `i8`, `sweetspot` and `i4all`. It compares logits and greedy tokens
   with the CPU, and speculative with plain decoding, over all buckets and the staggered schedule.
2. Interleaved A/B against `lfm3-vl-npu` @ `a26b61b` with the same packs and prompts. Its report gives 208.7 tok/s
   pooled for `sweetspot` with DFlash2 and the 128K head, the configuration available here.
3. Check the two untested scheduling choices: padded prefill remainders, and two jobs for the drafter's `fc_0` and
   `fc_1`. If the second costs time, add a batched `submit` to `LinearBackend`.

## 2. LFM3 gaps

- **49K draft head.** Worth +4.3 % pooled on `sweetspot`. The dynamic tail, its merge into the candidates and the
  exact `cm` are in `npu4-spec`. Missing: a pack format for the reduced head, and its use in `dflash2.rs`.
- **Vision.** `ImageEncoder` and the image rows in prompts are in place. The tower, projector and image decoding of
  `lfm3-vl-npu` are not ported, so the server refuses images. The repack tool already packs the vision tensors.
- **Drafter context window.** The option to attend to recent context only was not ported.

## 3. `npu4-shave`

The SHAVE study (`npu-re-lab/shave-lfm3`) measured, on hardware:

| | separate jobs | fused |
|---|---:|---:|
| 24 layers without attention and head, `sweetspot`, 16 rows | 19.92 ms | 12.31 ms |
| the same with 6 full-attention layers at 16.5K context, 1.7B | 37.94 ms | 15.57 ms |

1. New crate `npu4-shave`, outside this workspace. Its kernels are compiled with Intel tools and it needs a runtime
   extracted from an Intel blob; the terms for redistributing either are not settled.
2. `chain.rs` becomes a `LayerBlockBackend` for 1 and 16 rows. Larger prefill buckets were not tried and probably do
   not fit CMX, so `supports` returns false for them.
3. `attn.rs` becomes an `AttentionBackend`: `accepts` and `accepts_tree` from 8 rows and about 2K context. It keeps
   values transposed on the device, so it needs its own copy of the cache.
4. Accept it only if greedy tokens equal the plain path. The study compared activations, not tokens.
5. The drafter is next: at 16.5K context its attention takes 19 ms of a 67 ms round.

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
