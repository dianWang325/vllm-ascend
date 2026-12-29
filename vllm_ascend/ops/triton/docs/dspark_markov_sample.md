# dspark_markov_sample

## Description

- **Function**: Performs per-step categorical draft sampling for DSpark speculative decoding without materializing a temporary full-vocabulary `logits + bias` tensor. Fuses Markov transition-bias addition, matching-dtype rounding, optional output scaling and soft capping, optional scatter-dtype rounding, pre-temperature `logits_cache` writes, `P - 1` RNG position keying, strided draft-token writeback, and `markov_w1` next-step embedding lookup, while sharing the device-side `@triton.jit` hierarchical selection primitives of `categorical_sample.py`. Also exposes `dspark_sample_from_prepared_mass` (`READ_FROM_CACHE=True`) as the Stage-2 consumer for Ascend 950 TileLang `dspark_markov_prepare`.
- **Formula**:
    - Both stages add the DSpark Markov `bias` to `logits` in FP32, rounding the sum back to `logits.dtype` when `logits.dtype == bias.dtype` and keeping FP32 for mixed dtypes.
    - When `dspark_step` specifies transforms, the summed logit is scaled by `output_multiplier`, passed through `soft_cap * (2 * sigmoid(2 * z / soft_cap) - 1)` when `soft_cap` is set, and rounded to `scatter_dtype` when an identity draft-to-target buffer is active, producing pre-temperature logit `z_i` (written to `logits_cache`).
    - Effective logit `x_i = z_i / temperature` when `apply_temperature=True` and `temperature != 0`, otherwise `x_i = z_i`.
    - Greedy mode (`temperature == 0`): `sample = argmax_i x_i`.
    - Random mode (`temperature != 0`): `P(sample=i) = exp(x_i) / sum_j exp(x_j)`, sampled via the shared 8192-coarse / 1024-fine / 128-sub-block hierarchical mass crossing primitives from `categorical_sample.py`.
    - With `dspark_step` present, the RNG draw uses `pos - 1` (plus `DRAFT_NOISE_SALT` and `spec_step_seed` when `logits_cache_col` is supplied), writes `sample` to `dspark_step.tokens`, and copies `markov_w1[sample]` into `dspark_step.next_embed` when non-`None`.
- **Algorithm flow** (processed row by row, independently):
  1. Split each vocabulary row into 8192-element coarse blocks and flatten `(token, coarse_block)` tasks across at most the available Vector Cores.
  2. `_dspark_prepare_mass_kernel` loads `logits` and `bias`, applies DSpark rounding and output transforms, optionally stores pre-temperature `z_i` into `logits_cache`, and calls shared `_reduce_coarse_block_mass` to emit `block_argmax`, `block_max`, `block_mass`, and `fine_mass` (skipped when Ascend 950 TileLang `dspark_markov_prepare` already produced these workspaces).
  3. `_dspark_sample_kernel` distributes token rows across Vector Cores, calls shared `_select_coarse_block` and `_select_fine_block` to locate the winning 1024-element fine block, reloads only that fine block (either via `_load_dspark_logits` or directly from `logits_cache` when `READ_FROM_CACHE=True`), and calls shared `_select_token_from_fine_logits`.
  4. Writes the sampled token id to the strided output view and, on non-final speculative steps, gathers `markov_w1[sampled_token]` into `next_embed`.
- **Supported modes**: Atlas A2, Atlas A3, and 950PR&950DT Products

## Parameters

> [!NOTE]
> `logits_cache`, `logits_cache_col`, and `dspark_step` are optional in `dspark_markov_sample`; `dspark_sample_from_prepared_mass` requires precomputed mass workspaces and `logits_cache`.

| Parameter | Input/Output/Attribute | Description | Data type | Data format |
| --- | --- | --- | --- | --- |
| `logits` | Input | Base draft logits `[num_tokens, vocab_size]` with contiguous vocabulary dimension | fp32 / fp16 / bf16 | Strided ND |
| `bias` | Input | DSpark Markov bias `[num_tokens, vocab_size]` with contiguous vocabulary dimension (`dspark_markov_sample` only) | fp32 / fp16 / bf16 | Strided ND |
| `expanded_idx_mapping` | Input | Request-state index per row `[num_tokens]`; `< 0` marks inert padding rows | int32 / int64 | Strided ND |
| `temperature` | Input | Per-request temperature `[max_num_reqs]`; `0` selects greedy mode | fp32 | Contiguous ND |
| `seed` | Input | Per-request stateless RNG seed `[max_num_reqs]` | int64 | Contiguous ND |
| `pos` | Input | Per-token RNG position `[num_tokens]`; shifted by `-1` when `dspark_step` supplies predicted position `P` | int32 / int64 | Strided ND |
| `apply_temperature` | Attribute | Whether non-zero-temperature rows divide pre-temperature logits by `temperature` | bool | scalar |
| `is_drafting` | Attribute | Whether to apply `DRAFT_NOISE_SALT` and step-seed mixing | bool | scalar |
| `logits_cache` | Input/Output | Optional draft-logits cache `[max_num_reqs, num_cols, cache_vocab_size]` storing pre-temperature `z_i` | fp32 / fp16 / bf16 | Strided ND |
| `logits_cache_col` | Input | Optional cache-column selector; 0-D scalar or `[num_tokens]` | int32 | scalar / ND |
| `use_fp64` | Attribute | Compatibility flag; must be `False` on NPU | bool | scalar |
| `dspark_step` | Input/Output | Optional `DSparkStep` carrying strided `tokens` output view, `markov_w1`, optional `next_embed`, and output transform parameters | DSparkStep | mixed |
| `sampled_token_ids` | Output | Sampled token ids `[num_tokens]` (`dspark_step.tokens` when provided) | int64 | Strided ND |

## Constraints

- `logits` and `bias` must have identical shape `[num_tokens, vocab_size]`, `vocab_size > 0`, and `stride(-1) == 1`; their row strides may differ (supporting strided step views `base_logits[:, i]`).
- `expanded_idx_mapping` and `pos` must have shape `[num_tokens]` and accept strided step columns (`idx_map[:, i]`, `sample_pos[:, i]`). Negative request indices never write `logits_cache`.
- `logits_cache`, when provided, must satisfy `logits_cache.size(-1) >= vocab_size`.
- `dspark_step.markov_w1` must have contiguous inner dimension `rank` and at least `vocab_size` rows.
- `use_fp64=True` is not supported and raises `NotImplementedError`.
- Introduces no device-to-host synchronization and is compatible with both eager execution and ACL Graph capture/replay.

## Origin and Differences

- **Origin**: Decoupled from `vllm_ascend/ops/triton/sample/categorical_sample.py` and upstream `DSparkSpeculator._sample_markov_chain` (`vllm/v1/worker/gpu/spec_decode/dspark/speculator.py`).
- **Differences**:
    - Isolates all DSpark-specific Markov bias fusion, output logit transforms, `READ_FROM_CACHE` reload, `P - 1` position offset, and `markov_w1 -> next_embed` writes under `ops/triton/spec_decode/` so `ops/triton/sample/categorical_sample.py` stays purely generic.
    - Reuses `@triton.jit` selection primitives (`_reduce_coarse_block_mass`, `_select_coarse_block`, `_select_fine_block`, `_select_token_from_fine_logits`) directly from `categorical_sample.py`, guaranteeing token-for-token parity (`rtol=0, atol=0`) with the generic `categorical_sample(logits + bias)` fallback under the same seed and positions.

## Test Cases

```bash
pytest -sv tests/e2e/nightly/single_node/ops/singlecard_ops/triton/test_dspark_markov_sample.py
```
