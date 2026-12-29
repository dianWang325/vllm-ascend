# dspark_markov_prepare

## Description

- **Function**: Computes one DSpark Markov transition-bias projection (`embed @ markov_w2.T`) on Cube cores and streams each sub-tile directly to paired Vector subcores to fuse biased-logit rounding, optional output scaling and soft capping, pre-temperature `logits_cache` writes, and hierarchical 8192/1024 probability-mass preparation without materializing a full-vocabulary `bias` tensor in global memory. Paired with `dspark_sample_from_prepared_mass` in `vllm_ascend/ops/triton/spec_decode/dspark_markov_sample.py` (Triton Stage 2) to complete token sampling, draft-column writeback, and next-step `markov_w1` embedding lookup.
- **Formula**:
    - For row $r$ and vocabulary index $v$, raw transition projection $b_{r,v} = \text{cast}\big(\text{cast}(\sum_k E_{r,k} W_{v,k}, \text{embed.dtype}) \cdot \text{bias\_scale}, \text{embed.dtype}\big)$.
    - Summed logit $s_{r,v} = \text{cast}(L_{r,v}, \text{fp32}) + \text{cast}(b_{r,v}, \text{fp32})$, rounded through `logits.dtype` when `logits.dtype == embed.dtype`.
    - Transformed pre-temperature logit $z_{r,v}$ applies optional `output_multiplier`, `soft_cap * (2 * sigmoid(2 * z / soft_cap) - 1)`, and optional `scatter_dtype` rounding, and is stored into `logits_cache[req_state_idx, cache_col, v]` when `req_state_idx >= 0`.
    - Effective logit $x_{r,v} = z_{r,v} / T_r$ when `apply_temperature=True` and $T_r \neq 0$, else $z_{r,v}$.
    - Per 8192-element coarse block $c$ and its eight 1024-element fine blocks $f \in [0, 8)$: `block_max[r, c] = M_{r,c} = max_{v in c} x_{r,v}`, `block_argmax[r, c] = min { v in c : x_{r,v} == M_{r,c} }`, `fine_mass[r, c, f] = sum_{v in (c,f)} exp(x_{r,v} - M_{r,c})` (0 when $T_r = 0$), and `block_mass[r, c] = sum_f fine_mass[r, c, f]`.
- **Algorithm flow**:
  1. `T.MixedKernel(num_cube_cores, sids=2)` distributes flattened `(m_tile, coarse_block)` tasks (`TILE_M = 16`, `COARSE_BLOCK_SIZE = 8192`) persistently across all Cube cores via `T.Persistent`.
  2. For each task, AIC loads `embed[m_base : m_base + 16, 0:rank]` into `x_l1` once, while each paired AIV subcore (`sid in {0, 1}`, owning `HALF_M = 8` rows) preloads its 8 rows' `req_state_idx`, `temperature`, and scalar `cache_col` into UB.
  3. An inner `T.Pipelined(..., num_stages=2, annotations={"enable_offset": True})` loop sweeps the 8192-column coarse block in `STEP_N` tiles (`256 / 128 / 64 / 32` chosen from `rank` so `x_l1` and 2-version `w_l1` fit within 512 KiB L1). Partial vocabulary tails use clamp-and-shift (`w_start = min(col_base, vocab_size - STEP_N)`) so every Cube DMA and `T.gemm` tile remains statically sized and in-bounds without extra weight padding.
  4. Cube results pass directly from `c_l0c` (`[16, STEP_N]`, FP32) to the two paired AIV UBs (`bias_ub`, `[8, STEP_N]` each, M-split) via hardware `T.dual_copy`, with no global-memory `bias` staging.
  5. Inside `T.SimtVF` (used because per-element predicates, `exp`, dynamic `req_state_idx` cache scatter, and three reductions `max`/`min`-index/`sum` do not auto-tensorize cleanly in pure SIMD without embedded C), each AIV computes $z_{r,v}$, writes `logits_cache`, reduces `(step_max, step_argmax, step_sum)`, and merges them online into the 8 fine-block slots in UB.
  6. After the coarse block's pipeline drains, a lightweight `T.SimtVF` epilogue rescales the 8 fine-block sums to the coarse-block maximum and writes `block_argmax`, `block_max`, `block_mass`, and `fine_mass`.
- **Supported products**: 950PR&950DT Products

## Parameters

> [!NOTE]
> All parameters are required at the PrimFunc boundary; optional model transforms are specialized in `DSparkMarkovPrepareCompileKey`.

| Parameter | Input/Output/Attribute | Description | Data type | Data format |
| --- | --- | --- | --- | --- |
| `embed` | Input | Padded Markov embedding view `[padded_embed_rows, rank]` (`padded_embed_rows >= align_up(num_rows, 16)`), contiguous inner dim | fp16 / bf16 | Strided ND |
| `w2` | Input | Unquantized `markov_w2` weight `[w2_rows, rank]` (`w2_rows >= vocab_size`) | fp16 / bf16 | Contiguous ND |
| `base_logits` | Input | Step view of backbone draft logits `[num_rows, vocab_size]`, `stride(-1) == 1` | fp16 / bf16 / fp32 | Strided ND |
| `idx_mapping` | Input | Request-state index per row `[num_rows]`; `< 0` marks inert padding rows | int32 / int64 | Strided ND |
| `temperature` | Input | Per-request temperature `[max_reqs]`; `0` selects greedy mode | fp32 | Contiguous ND |
| `logits_cache` | Input/Output | Pre-temperature biased draft-logits cache `[cache_reqs, cache_cols, cache_vocab]` | fp16 / bf16 / fp32 | Strided ND |
| `cache_col` | Input | 1-element tensor selecting the current speculative step column in `logits_cache` | int32 | Contiguous ND |
| `block_argmax` | Output | Per-(row, coarse_block) global vocabulary argmax `[num_rows, num_coarse_blocks]` | int64 | Contiguous ND |
| `block_max` | Output | Per-(row, coarse_block) maximum effective logit `[num_rows, num_coarse_blocks]` | fp32 | Contiguous ND |
| `block_mass` | Output | Per-(row, coarse_block) unnormalized probability mass `[num_rows, num_coarse_blocks]` | fp32 | Contiguous ND |
| `fine_mass` | Output | Per-(row, coarse_block, 8) 1024-element fine-block probability masses `[num_rows, num_coarse_blocks, 8]` | fp32 | Contiguous ND |

## Constraints

- Hardware & runtime: requires Ascend 950 (`HAS_TILELANG and is_950()`). Non-A5 hardware, quantized `markov_w2`, `vocab_size < 1024`, `rank > 2048`, `rank % 16 != 0`, `use_fp64=True`, or batches below `VLLM_ASCEND_DSPARK_CV_MIN_TOKENS` (default `1`; `<= 0` disables CV fusion) automatically fall back to the v2 native GEMM + Triton `dspark_markov_sample` path.
- Lossless Stage-2 cache reload requires `logits_cache.dtype == float32`, `scatter_dtype == logits_cache.dtype`, or `(output_multiplier == 1.0 and soft_cap is None and logits.dtype == embed.dtype == logits_cache.dtype)`. Otherwise `DSparkTileLangMarkovSampler` falls back to v2.
- On-chip memory: `STEP_N` scales inversely with `rank` (`256` for `rank <= 256`, `128` for `<= 512`, `64` for `<= 1024`, `32` for `<= 2048`), keeping `x_l1 + 2 * w_l1 <= 288 KiB` (< 512 KiB L1), `2 * c_l0c <= 32 KiB` L0C, and per-AIV UB (`2 * bias_ub` + metadata) `< 20 KiB` (< 216 KiB SIMT UB).
- Workspaces & ACL Graph: `block_argmax`, `block_max`, `block_mass`, and `fine_mass` are reserved once per worker via `current_workspace_manager().get_persistent_resource(...)` before memory profiling and ACL Graph capture. `num_rows` and tensor row strides are `T.dynamic`, so warmup compiles at most two keys (`int64` / `int32` `idx_mapping`) per model. An uncached key encountered during stream capture returns `False` and falls back to v2 without compiling inside capture.

## Origin and Differences

- **Origin**: Developed for `vllm-ascend` by fusing `DSparkMarkovHead.bias` (`vllm/model_executor/models/qwen3_dspark.py`) with Stage 1 (`_dspark_prepare_mass_kernel`) of `vllm_ascend/ops/triton/spec_decode/dspark_markov_sample.py`.
- **Differences**:
    - NPU adaptation for performance on 950PR&950DT Products: overlaps Cube `markov_w2` projection with Vector logit transformation, cache writes, and hierarchical mass reduction via `T.MixedKernel(..., sids=2)` and `T.dual_copy`, eliminating full-vocabulary `bias` HBM allocation and round-trip traffic.
    - Delegates Stage 2 to `dspark_sample_from_prepared_mass` (`READ_FROM_CACHE=True`) in `dspark_markov_sample.py` so stateless Philox RNG sequences, `out_tokens[:, i]` writeback, and `markov_w1` next-embedding lookup remain identical to the v2 path without coupling DSpark logic into generic `categorical_sample.py`.

## Test Cases

```bash
TORCH_DEVICE_BACKEND_AUTOLOAD=0 pytest -sv tests/ut/ops/tilelang/test_dspark_markov_prepare.py
pytest -sv tests/e2e/nightly/single_node/ops/tilelang/test_dspark_markov_prepare.py
```
