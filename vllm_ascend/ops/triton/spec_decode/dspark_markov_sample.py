# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Fused Triton Markov bias & next-embedding categorical sampler for DSpark speculative decoding.

Decouples DSpark's per-step Markov bias addition, optional logit scaling / soft-capping /
scatter-dtype rounding, pre-temperature draft-cache writes, `P - 1` RNG position offset,
and `markov_w1` next-step embedding lookup from the generic `categorical_sample` path,
while reusing the shared `@triton.jit` hierarchical selection primitives from
`vllm_ascend.ops.triton.sample.categorical_sample` so RNG streams, block hierarchy,
and edge-case fallbacks share a single source of truth.
"""

from typing import NamedTuple

import torch
from vllm.triton_utils import tl, triton

from vllm_ascend.ops.triton.sample.categorical_sample import (
    _COARSE_BLOCK_SIZE,
    _FINE_BLOCK_SIZE,
    _NUM_FINE_BLOCKS,
    _NUM_SUB_BLOCKS,
    _SUB_BLOCK_SIZE,
    _get_vectorcore_num,
    _reduce_coarse_block_mass,
    _select_coarse_block,
    _select_fine_block,
    _select_token_from_fine_logits,
)

_SCATTER_DTYPE_MAP = {
    torch.float16: tl.float16,
    torch.bfloat16: tl.bfloat16,
    torch.float32: tl.float32,
}


class DSparkStep(NamedTuple):
    """Views and output transform for one full-vocabulary DSpark Markov step."""

    tokens: torch.Tensor
    markov_w1: torch.Tensor
    next_embed: torch.Tensor | None
    output_multiplier: float = 1.0
    soft_cap: float | None = None
    scatter_dtype: torch.dtype | None = None


@triton.jit
def _load_dspark_logits(
    logits_ptr,
    logits_stride,
    bias_ptr,
    bias_stride,
    token_idx,
    offsets,
    mask,
    MULTIPLIER: tl.constexpr,
    SOFT_CAP: tl.constexpr,
    SCATTER_DTYPE: tl.constexpr,
):
    """Load base logits, fuse Markov bias with matching-dtype rounding, and apply output transforms."""
    logits = tl.load(logits_ptr + token_idx * logits_stride + offsets, mask=mask, other=float("-inf"))
    bias = tl.load(bias_ptr + token_idx * bias_stride + offsets, mask=mask, other=0.0)
    summed = logits.to(tl.float32) + bias.to(tl.float32)
    if logits.dtype == bias.dtype:
        summed = summed.to(logits.dtype)
    logits = summed.to(tl.float32)
    if MULTIPLIER != 1.0:
        logits = logits * MULTIPLIER
    if SOFT_CAP is not None:
        # Use the vector-friendly tanh identity from vLLM's Triton decode attention.
        logits = SOFT_CAP * (2.0 * tl.sigmoid(2.0 * (logits / SOFT_CAP)) - 1.0)
        logits = tl.where(mask, logits, float("-inf"))
    if SCATTER_DTYPE is not None:
        # Even an identity draft-to-target scatter rounds to its buffer dtype.
        logits = logits.to(SCATTER_DTYPE)
    return logits.to(tl.float32)


@triton.jit(
    do_not_specialize=[
        "block_argmax_stride",
        "block_max_stride",
        "block_mass_stride",
        "fine_mass_stride_0",
        "fine_mass_stride_1",
        "logits_cache_stride_0",
        "logits_cache_stride_1",
        "idx_stride",
        "logits_stride",
        "bias_stride",
        "num_tokens",
        "vocab_size",
        "num_blocks",
    ]
)
def _dspark_prepare_mass_kernel(
    block_argmax_ptr,
    block_argmax_stride,
    block_max_ptr,
    block_max_stride,
    block_mass_ptr,
    block_mass_stride,
    fine_mass_ptr,
    fine_mass_stride_0,
    fine_mass_stride_1,
    logits_cache_ptr,
    logits_cache_stride_0,
    logits_cache_stride_1,
    logits_cache_col_ptr,
    logits_ptr,
    logits_stride,
    bias_ptr,
    bias_stride,
    expanded_idx_mapping_ptr,
    idx_stride,
    temp_ptr,
    num_tokens,
    vocab_size,
    num_blocks,
    COARSE_BLOCK_SIZE: tl.constexpr,
    FINE_BLOCK_SIZE: tl.constexpr,
    NUM_FINE_BLOCKS: tl.constexpr,
    APPLY_TEMPERATURE: tl.constexpr,
    PER_TOKEN_COL: tl.constexpr,
    MULTIPLIER: tl.constexpr,
    SOFT_CAP: tl.constexpr,
    SCATTER_DTYPE: tl.constexpr,
):
    worker_id = tl.program_id(0).to(tl.int64)
    num_workers = tl.num_programs(0).to(tl.int64)
    num_tokens_i64 = num_tokens.to(tl.int64)
    num_blocks_i64 = num_blocks.to(tl.int64)
    total_tasks = num_tokens_i64 * num_blocks_i64
    tasks_per_worker = total_tasks // num_workers
    extra_tasks = total_tasks % num_workers
    task_start = worker_id * tasks_per_worker + tl.minimum(worker_id, extra_tasks)
    task_count = tasks_per_worker + (worker_id < extra_tasks)
    lanes = tl.arange(0, COARSE_BLOCK_SIZE)
    fine_block_ids = tl.arange(0, NUM_FINE_BLOCKS)

    for task_idx in tl.range(task_start, task_start + task_count):
        token_idx = task_idx // num_blocks_i64
        block_idx = task_idx - token_idx * num_blocks_i64
        req_state_idx = tl.load(expanded_idx_mapping_ptr + token_idx * idx_stride).to(tl.int64)
        is_valid_req = req_state_idx >= 0
        temp = tl.load(temp_ptr + req_state_idx, mask=is_valid_req, other=0.0).to(tl.float32)

        offsets = block_idx * COARSE_BLOCK_SIZE + lanes
        mask = offsets < vocab_size
        logits = _load_dspark_logits(
            logits_ptr,
            logits_stride,
            bias_ptr,
            bias_stride,
            token_idx,
            offsets,
            mask,
            MULTIPLIER=MULTIPLIER,
            SOFT_CAP=SOFT_CAP,
            SCATTER_DTYPE=SCATTER_DTYPE,
        )

        if logits_cache_ptr is not None:
            if logits_cache_col_ptr is not None:
                col = tl.load(logits_cache_col_ptr + token_idx) if PER_TOKEN_COL else tl.load(logits_cache_col_ptr)
            else:
                col = 0
            tl.store(
                logits_cache_ptr + req_state_idx * logits_cache_stride_0 + col * logits_cache_stride_1 + offsets,
                logits,
                mask=mask & is_valid_req,
            )

        block_max, block_argmax, fine_mass_values = _reduce_coarse_block_mass(
            logits,
            mask,
            temp,
            FINE_BLOCK_SIZE=FINE_BLOCK_SIZE,
            NUM_FINE_BLOCKS=NUM_FINE_BLOCKS,
            APPLY_TEMPERATURE=APPLY_TEMPERATURE,
        )
        block_mass = tl.sum(fine_mass_values, axis=0)

        tl.store(
            block_argmax_ptr + token_idx * block_argmax_stride + block_idx,
            block_idx * COARSE_BLOCK_SIZE + block_argmax,
        )
        tl.store(block_max_ptr + token_idx * block_max_stride + block_idx, block_max)
        tl.store(block_mass_ptr + token_idx * block_mass_stride + block_idx, block_mass)
        tl.store(
            fine_mass_ptr + token_idx * fine_mass_stride_0 + block_idx * fine_mass_stride_1 + fine_block_ids,
            fine_mass_values,
        )


@triton.jit(
    do_not_specialize=[
        "sampled_stride",
        "embed_stride",
        "idx_stride",
        "pos_stride",
        "block_argmax_stride",
        "block_max_stride",
        "block_mass_stride",
        "fine_mass_stride_0",
        "fine_mass_stride_1",
        "logits_cache_stride_0",
        "logits_cache_stride_1",
        "logits_stride",
        "bias_stride",
        "num_tokens",
        "vocab_size",
        "num_blocks",
    ]
)
def _dspark_sample_kernel(
    sampled_ptr,
    sampled_stride,
    markov_w1_ptr,
    next_embed_ptr,
    embed_stride,
    block_argmax_ptr,
    block_argmax_stride,
    block_max_ptr,
    block_max_stride,
    block_mass_ptr,
    block_mass_stride,
    fine_mass_ptr,
    fine_mass_stride_0,
    fine_mass_stride_1,
    logits_cache_ptr,
    logits_cache_stride_0,
    logits_cache_stride_1,
    logits_ptr,
    logits_stride,
    bias_ptr,
    bias_stride,
    expanded_idx_mapping_ptr,
    idx_stride,
    seeds_ptr,
    draft_step_ptr,
    pos_ptr,
    pos_stride,
    temp_ptr,
    num_tokens,
    vocab_size,
    num_blocks,
    COARSE_BLOCK_SIZE: tl.constexpr,
    FINE_BLOCK_SIZE: tl.constexpr,
    NUM_FINE_BLOCKS: tl.constexpr,
    NUM_SUB_BLOCKS: tl.constexpr,
    SUB_BLOCK_SIZE: tl.constexpr,
    PADDED_NUM_BLOCKS: tl.constexpr,
    APPLY_TEMPERATURE: tl.constexpr,
    IS_DRAFTING: tl.constexpr,
    PER_TOKEN_COL: tl.constexpr,
    MULTIPLIER: tl.constexpr,
    SOFT_CAP: tl.constexpr,
    SCATTER_DTYPE: tl.constexpr,
    RANK: tl.constexpr,
    POSITION_OFFSET: tl.constexpr,
    READ_FROM_CACHE: tl.constexpr = False,
):
    worker_id = tl.program_id(0).to(tl.int64)
    num_workers = tl.num_programs(0).to(tl.int64)
    num_tokens_i64 = num_tokens.to(tl.int64)
    tokens_per_worker = num_tokens_i64 // num_workers
    extra_tokens = num_tokens_i64 % num_workers
    token_start = worker_id * tokens_per_worker + tl.minimum(worker_id, extra_tokens)
    token_count = tokens_per_worker + (worker_id < extra_tokens)

    for token_idx in tl.range(token_start, token_start + token_count):
        req_state_idx = tl.load(expanded_idx_mapping_ptr + token_idx * idx_stride).to(tl.int64)
        is_valid_req = req_state_idx >= 0
        temp = tl.load(temp_ptr + req_state_idx, mask=is_valid_req, other=0.0).to(tl.float32)
        is_random = temp != 0.0

        block_ids = tl.arange(0, PADDED_NUM_BLOCKS)
        valid_block_mask = block_ids < num_blocks
        block_max = tl.load(
            block_max_ptr + token_idx * block_max_stride + block_ids,
            mask=valid_block_mask,
            other=float("-inf"),
        ).to(tl.float32)
        greedy_block = tl.argmax(block_max, axis=0)
        greedy_token = tl.load(block_argmax_ptr + token_idx * block_argmax_stride + greedy_block)

        stored_mass = tl.load(
            block_mass_ptr + token_idx * block_mass_stride + block_ids,
            mask=valid_block_mask & is_random,
            other=0.0,
        ).to(tl.float32)
        seed = tl.load(seeds_ptr + req_state_idx, mask=is_valid_req & is_random, other=0)
        position = tl.load(pos_ptr + token_idx * pos_stride).to(tl.int32) + POSITION_OFFSET
        selected_block, block_threshold, safe_global_max, has_total_mass = _select_coarse_block(
            block_max,
            stored_mass,
            block_ids,
            valid_block_mask,
            is_random,
            seed,
            position,
            draft_step_ptr,
            token_idx,
            NUM_BLOCKS=PADDED_NUM_BLOCKS,
            IS_DRAFTING=IS_DRAFTING,
            PER_TOKEN_COL=PER_TOKEN_COL,
        )

        fine_block_ids = tl.arange(0, NUM_FINE_BLOCKS)
        stored_fine_mass = tl.load(
            fine_mass_ptr + token_idx * fine_mass_stride_0 + selected_block * fine_mass_stride_1 + fine_block_ids,
            mask=is_random & has_total_mass,
            other=0.0,
        ).to(tl.float32)
        selected_block_max = tl.load(block_max_ptr + token_idx * block_max_stride + selected_block).to(tl.float32)
        selected_fine_block, token_threshold = _select_fine_block(
            stored_fine_mass,
            selected_block_max,
            safe_global_max,
            block_threshold,
            is_random,
            has_total_mass,
            NUM_FINE_BLOCKS=NUM_FINE_BLOCKS,
        )

        fine_offsets = tl.arange(0, FINE_BLOCK_SIZE)
        fine_base = selected_block * COARSE_BLOCK_SIZE + selected_fine_block * FINE_BLOCK_SIZE
        token_ids = fine_base + fine_offsets
        token_mask = token_ids < vocab_size
        active_token_mask = token_mask & is_random & has_total_mass
        if READ_FROM_CACHE:
            cache_col = 0
            if draft_step_ptr is not None:
                cache_col = tl.load(draft_step_ptr + token_idx) if PER_TOKEN_COL else tl.load(draft_step_ptr)
            safe_req_idx = tl.where(is_valid_req, req_state_idx, 0)
            logits = tl.load(
                logits_cache_ptr + safe_req_idx * logits_cache_stride_0 + cache_col * logits_cache_stride_1 + token_ids,
                mask=active_token_mask & is_valid_req,
                other=float("-inf"),
            ).to(tl.float32)
        else:
            logits = _load_dspark_logits(
                logits_ptr,
                logits_stride,
                bias_ptr,
                bias_stride,
                token_idx,
                token_ids,
                active_token_mask,
                MULTIPLIER=MULTIPLIER,
                SOFT_CAP=SOFT_CAP,
                SCATTER_DTYPE=SCATTER_DTYPE,
            )

        sampled_token = _select_token_from_fine_logits(
            logits,
            fine_base,
            fine_offsets,
            token_mask,
            active_token_mask,
            temp,
            is_random,
            has_total_mass,
            safe_global_max,
            token_threshold,
            greedy_token,
            vocab_size,
            NUM_SUB_BLOCKS=NUM_SUB_BLOCKS,
            SUB_BLOCK_SIZE=SUB_BLOCK_SIZE,
            APPLY_TEMPERATURE=APPLY_TEMPERATURE,
        )
        tl.store(sampled_ptr + token_idx * sampled_stride, sampled_token)
        if next_embed_ptr is not None:
            cols = tl.arange(0, triton.next_power_of_2(RANK))
            embed = tl.load(
                markov_w1_ptr + sampled_token.to(tl.int64) * RANK + cols,
                mask=(cols < RANK) & (sampled_token < vocab_size),
                other=0.0,
            )
            tl.store(next_embed_ptr + token_idx * embed_stride + cols, embed, mask=cols < RANK)


def dspark_markov_sample(
    logits: torch.Tensor,
    bias: torch.Tensor,
    expanded_idx_mapping: torch.Tensor,
    temperature: torch.Tensor,
    seed: torch.Tensor,
    pos: torch.Tensor,
    *,
    apply_temperature: bool = True,
    is_drafting: bool = True,
    logits_cache: torch.Tensor | None = None,
    logits_cache_col: torch.Tensor | None = None,
    use_fp64: bool = False,
    dspark_step: DSparkStep | None = None,
) -> torch.Tensor:
    """Two-stage Triton categorical sampling with fused DSpark Markov bias and next-step embedding write."""
    if use_fp64:
        raise NotImplementedError("FP64 categorical sampling is not supported on NPU.")

    if logits_cache_col is not None:
        logits_cache_col = logits_cache_col.contiguous()

    num_tokens, vocab_size = logits.shape
    assert bias.shape == logits.shape and bias.stride(-1) == 1
    bias_stride = bias.stride(0)
    if logits_cache is not None:
        assert logits_cache.size(-1) >= vocab_size, (
            f"draft logits cache vocab dim ({logits_cache.size(-1)}) is narrower "
            f"than the sampled logits ({vocab_size}). Cached logits would be truncated."
        )
    if num_tokens == 0:
        return (
            dspark_step.tokens if dspark_step is not None else torch.empty(0, dtype=torch.int64, device=logits.device)
        )

    num_blocks = triton.cdiv(vocab_size, _COARSE_BLOCK_SIZE)
    padded_num_blocks = triton.next_power_of_2(num_blocks)
    block_argmax_workspace = torch.empty(num_tokens, num_blocks, dtype=torch.int64, device=logits.device)
    block_max_workspace = torch.empty(num_tokens, num_blocks, dtype=torch.float32, device=logits.device)
    block_mass_workspace = torch.empty(num_tokens, num_blocks, dtype=torch.float32, device=logits.device)
    fine_mass = torch.empty(num_tokens, num_blocks, _NUM_FINE_BLOCKS, dtype=torch.float32, device=logits.device)

    if dspark_step is None:
        sampled = torch.empty(num_tokens, dtype=torch.int64, device=logits.device)
        markov_w1 = next_embed = soft_cap = scatter_tl_dtype = None
        multiplier = 1.0
    else:
        sampled, markov_w1, next_embed, multiplier, soft_cap, scatter_dtype = dspark_step
        scatter_tl_dtype = _SCATTER_DTYPE_MAP[scatter_dtype] if scatter_dtype is not None else None
    per_token_col = logits_cache_col is not None and logits_cache_col.dim() > 0

    vectorcore_num = _get_vectorcore_num()
    total_tasks = num_tokens * num_blocks
    num_workers = min(vectorcore_num, total_tasks)

    _dspark_prepare_mass_kernel[(num_workers,)](
        block_argmax_workspace,
        block_argmax_workspace.stride(0),
        block_max_workspace,
        block_max_workspace.stride(0),
        block_mass_workspace,
        block_mass_workspace.stride(0),
        fine_mass,
        fine_mass.stride(0),
        fine_mass.stride(1),
        logits_cache,
        logits_cache.stride(0) if logits_cache is not None else 0,
        logits_cache.stride(1) if logits_cache is not None else 0,
        logits_cache_col,
        logits,
        logits.stride(0),
        bias,
        bias_stride,
        expanded_idx_mapping,
        expanded_idx_mapping.stride(0),
        temperature,
        num_tokens,
        vocab_size,
        num_blocks,
        COARSE_BLOCK_SIZE=_COARSE_BLOCK_SIZE,
        FINE_BLOCK_SIZE=_FINE_BLOCK_SIZE,
        NUM_FINE_BLOCKS=_NUM_FINE_BLOCKS,
        APPLY_TEMPERATURE=apply_temperature,
        PER_TOKEN_COL=per_token_col,
        MULTIPLIER=multiplier,
        SOFT_CAP=soft_cap,
        SCATTER_DTYPE=scatter_tl_dtype,
    )

    sample_workers = min(vectorcore_num, num_tokens)
    _dspark_sample_kernel[(sample_workers,)](
        sampled,
        sampled.stride(0),
        markov_w1,
        next_embed,
        next_embed.stride(0) if next_embed is not None else 0,
        block_argmax_workspace,
        block_argmax_workspace.stride(0),
        block_max_workspace,
        block_max_workspace.stride(0),
        block_mass_workspace,
        block_mass_workspace.stride(0),
        fine_mass,
        fine_mass.stride(0),
        fine_mass.stride(1),
        None,
        0,
        0,
        logits,
        logits.stride(0),
        bias,
        bias_stride,
        expanded_idx_mapping,
        expanded_idx_mapping.stride(0),
        seed,
        logits_cache_col if logits_cache is not None else None,
        pos,
        pos.stride(0),
        temperature,
        num_tokens,
        vocab_size,
        num_blocks,
        COARSE_BLOCK_SIZE=_COARSE_BLOCK_SIZE,
        FINE_BLOCK_SIZE=_FINE_BLOCK_SIZE,
        NUM_FINE_BLOCKS=_NUM_FINE_BLOCKS,
        NUM_SUB_BLOCKS=_NUM_SUB_BLOCKS,
        SUB_BLOCK_SIZE=_SUB_BLOCK_SIZE,
        PADDED_NUM_BLOCKS=padded_num_blocks,
        APPLY_TEMPERATURE=apply_temperature,
        IS_DRAFTING=is_drafting,
        PER_TOKEN_COL=per_token_col,
        MULTIPLIER=multiplier,
        SOFT_CAP=soft_cap,
        SCATTER_DTYPE=scatter_tl_dtype,
        RANK=markov_w1.shape[1] if markov_w1 is not None else 0,
        # DSpark passes the predicted position P; its draw is keyed by P - 1.
        POSITION_OFFSET=-1 if dspark_step is not None else 0,
        READ_FROM_CACHE=False,
    )
    return sampled


def dspark_sample_from_prepared_mass(
    *,
    logits: torch.Tensor,
    block_argmax_workspace: torch.Tensor,
    block_max_workspace: torch.Tensor,
    block_mass_workspace: torch.Tensor,
    fine_mass: torch.Tensor,
    expanded_idx_mapping: torch.Tensor,
    temperature: torch.Tensor,
    seed: torch.Tensor,
    pos: torch.Tensor,
    apply_temperature: bool,
    is_drafting: bool,
    logits_cache: torch.Tensor,
    logits_cache_col: torch.Tensor | None,
    dspark_step: DSparkStep | None = None,
) -> torch.Tensor:
    """Run DSpark Stage-2 sampling from precomputed hierarchical mass workspaces and `logits_cache`."""
    if logits_cache_col is not None:
        logits_cache_col = logits_cache_col.contiguous()

    num_tokens, vocab_size = logits.shape
    if num_tokens == 0:
        return (
            dspark_step.tokens if dspark_step is not None else torch.empty(0, dtype=torch.int64, device=logits.device)
        )

    num_blocks = triton.cdiv(vocab_size, _COARSE_BLOCK_SIZE)
    padded_num_blocks = triton.next_power_of_2(num_blocks)
    if dspark_step is None:
        sampled = torch.empty(num_tokens, dtype=torch.int64, device=logits.device)
        markov_w1 = next_embed = None
    else:
        sampled, markov_w1, next_embed, _, _, _ = dspark_step
    per_token_col = logits_cache_col is not None and logits_cache_col.dim() > 0

    sample_workers = min(_get_vectorcore_num(), num_tokens)
    _dspark_sample_kernel[(sample_workers,)](
        sampled,
        sampled.stride(0),
        markov_w1,
        next_embed,
        next_embed.stride(0) if next_embed is not None else 0,
        block_argmax_workspace,
        block_argmax_workspace.stride(0),
        block_max_workspace,
        block_max_workspace.stride(0),
        block_mass_workspace,
        block_mass_workspace.stride(0),
        fine_mass,
        fine_mass.stride(0),
        fine_mass.stride(1),
        logits_cache,
        logits_cache.stride(0),
        logits_cache.stride(1),
        logits,
        logits.stride(0),
        None,
        0,
        expanded_idx_mapping,
        expanded_idx_mapping.stride(0),
        seed,
        logits_cache_col,
        pos,
        pos.stride(0),
        temperature,
        num_tokens,
        vocab_size,
        num_blocks,
        COARSE_BLOCK_SIZE=_COARSE_BLOCK_SIZE,
        FINE_BLOCK_SIZE=_FINE_BLOCK_SIZE,
        NUM_FINE_BLOCKS=_NUM_FINE_BLOCKS,
        NUM_SUB_BLOCKS=_NUM_SUB_BLOCKS,
        SUB_BLOCK_SIZE=_SUB_BLOCK_SIZE,
        PADDED_NUM_BLOCKS=padded_num_blocks,
        APPLY_TEMPERATURE=apply_temperature,
        IS_DRAFTING=is_drafting,
        PER_TOKEN_COL=per_token_col,
        MULTIPLIER=1.0,
        SOFT_CAP=None,
        SCATTER_DTYPE=None,
        RANK=markov_w1.shape[1] if markov_w1 is not None else 0,
        POSITION_OFFSET=-1 if dspark_step is not None else 0,
        READ_FROM_CACHE=True,
    )
    return sampled
