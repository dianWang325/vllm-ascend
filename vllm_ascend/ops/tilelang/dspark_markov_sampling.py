# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Ascend 950 TileLang Cube/Vector-pipelined DSpark Markov chain fused sampler.

Fuses the entire multi-step sequential DSpark Markov chain into a single
persistent `T.MixedKernel` launch across all Cube and Vector cores:
  1. Whole-batch `x_l1` residency (`M_CAP` in `{16, 32}`) with full-vocabulary
     N-sharding across all Cube cores (each Cube core streams its vocabulary
     slice of `markov_w2` once per step, with zero M-wave duplication).
  2. Double-buffered 2D burst DMA (`GM <-> UB`, `notalloc_clean` L2 hint) +
     native 64-lane `T.SimdVF` vector transforms (`bias_scale`, `logits + bias`
     rounding, `output_multiplier`, `soft_cap`, `scatter_dtype`, `logits_cache`
     writeback) and single-pass vectorized 4-round Philox-2x32 Gumbel-Max /
     greedy argmax (eliminating hierarchical mass workspaces and Triton Stage 2).
  3. 8x8 2-level tree cross-core synchronization + parallel per-row DMA argmax
     reduction + on-chip `w1 -> next_x_ub -> x_l1` (`T.dual_copy`) feedback
     across all Markov steps.
"""

# Evaluate PrimFunc annotations in factory scope so dynamic buffer extents
# remain available to TileLang; postponed annotations lose those local names.

import os
from dataclasses import dataclass
from typing import Any

import torch

from vllm_ascend.ops.tilelang import is_ascend_tilelang_available
from vllm_ascend.ops.tilelang.ascend_jit_warmup import AscendTileLangJitKernel

MIN_VOCAB_SIZE = 1024
TILE_M = 16
MAX_M_CAP = 32
MAX_SUPPORTED_RANK = 1024
SYNC_SLOTS = 96
CACHELINE_INTS = 128
ENV_DSPARK_CV_MIN_TOKENS = "VLLM_ASCEND_DSPARK_CV_MIN_TOKENS"
DEFAULT_DSPARK_CV_MIN_TOKENS = 1

_DTYPE_NAMES: dict[torch.dtype, str] = {
    torch.float16: "float16",
    torch.bfloat16: "bfloat16",
    torch.float32: "float32",
    torch.int32: "int32",
    torch.int64: "int64",
}

_PERSISTENT_PRELUDE = r"""
#include <tl_templates/ascend/dcache_bypass.h>

__aicore__ inline void dspark_aiv_tree_barrier(
    __gm__ int32_t* sync_gm,
    int32_t aiv_id,
    int32_t num_aiv) {
  asc_sync();
  int32_t my_slot = aiv_id * 128;
  int32_t target = tl::read_gm_bypass_dcache(sync_gm + my_slot) + 1;
  tl::write_gm_bypass_dcache(sync_gm + my_slot, target);
  if ((aiv_id & 7) == 0) {
    int32_t grp_end = aiv_id + 8;
    if (grp_end > num_aiv) {
      grp_end = num_aiv;
    }
    for (int32_t k = aiv_id + 1; k < grp_end; ++k) {
      while (tl::read_gm_bypass_dcache(sync_gm + k * 128) < target) {
      }
    }
    int32_t grp_id = aiv_id >> 3;
    if (aiv_id == 0) {
      int32_t num_grps = (num_aiv + 7) >> 3;
      for (int32_t g = 1; g < num_grps; ++g) {
        while (tl::read_gm_bypass_dcache(sync_gm + (64 + g) * 128) < target) {
        }
      }
      asc_sync();
      tl::write_gm_bypass_dcache(sync_gm + 80 * 128, target);
    } else {
      asc_sync();
      tl::write_gm_bypass_dcache(sync_gm + (64 + grp_id) * 128, target);
      while (tl::read_gm_bypass_dcache(sync_gm + 80 * 128) < target) {
      }
    }
  } else {
    while (tl::read_gm_bypass_dcache(sync_gm + 80 * 128) < target) {
    }
  }
  asc_sync();
}

template <typename OutT>
__aicore__ inline void dspark_aiv_reduce_and_broadcast(
    __gm__ int32_t* sync_gm,
    __gm__ float* partial_max,
    __gm__ int32_t* partial_idx,
    __gm__ int32_t* win_tok_gm,
    __gm__ OutT* out_tokens,
    int32_t out_stride_0,
    int32_t out_stride_1,
    __ubuf__ float* best_val_ub,
    __ubuf__ int32_t* best_idx_ub,
    __ubuf__ float* red_max_ub,
    __ubuf__ int32_t* red_idx_ub,
    __ubuf__ int32_t* win_tok_ub,
    int32_t active_rows,
    int32_t m_cap,
    int32_t step_idx,
    int32_t need_broadcast,
    int32_t bx,
    int32_t sid,
    int32_t num_aiv,
    int32_t partial_stride) {
  int32_t aiv_id = bx * 2 + sid;
  for (int32_t r = 0; r < active_rows; ++r) {
    tl::write_gm_bypass_dcache(partial_max + r * partial_stride + aiv_id, best_val_ub[r * 64]);
    tl::write_gm_bypass_dcache(partial_idx + r * partial_stride + aiv_id, best_idx_ub[r * 64]);
  }
  dspark_aiv_tree_barrier(sync_gm, aiv_id, num_aiv);

  int32_t row_bytes = partial_stride * 4;
  for (int32_t r = aiv_id; r < active_rows; r += num_aiv) {
    asc_sync_notify(PIPE_S, PIPE_MTE2, static_cast<event_t>(7));
    asc_sync_wait(PIPE_S, PIPE_MTE2, static_cast<event_t>(7));
    asc_copy_gm2ub_align(
        (__ubuf__ uint8_t*)red_max_ub,
        (__gm__ uint8_t*)(partial_max + r * partial_stride),
        1,
        row_bytes,
        0,
        0,
        0,
        static_cast<asc_load_l2_cache_mode>(0),
        row_bytes,
        row_bytes);
    asc_copy_gm2ub_align(
        (__ubuf__ uint8_t*)red_idx_ub,
        (__gm__ uint8_t*)(partial_idx + r * partial_stride),
        1,
        row_bytes,
        0,
        0,
        0,
        static_cast<asc_load_l2_cache_mode>(0),
        row_bytes,
        row_bytes);
    asc_sync_notify(PIPE_MTE2, PIPE_S, static_cast<event_t>(7));
    asc_sync_wait(PIPE_MTE2, PIPE_S, static_cast<event_t>(7));

    float best_v = red_max_ub[0];
    int32_t best_i = red_idx_ub[0];
    for (int32_t k = 1; k < num_aiv; ++k) {
      float v = red_max_ub[k];
      int32_t idx = red_idx_ub[k];
      if (v > best_v || (v == best_v && idx < best_i)) {
        best_v = v;
        best_i = idx;
      }
    }
    tl::write_gm_bypass_dcache(
        out_tokens + (int64_t)r * (int64_t)out_stride_0 + (int64_t)step_idx * (int64_t)out_stride_1,
        static_cast<OutT>(best_i));
    if (need_broadcast != 0) {
      tl::write_gm_bypass_dcache(win_tok_gm + r, best_i);
    }
  }

  if (need_broadcast != 0) {
    dspark_aiv_tree_barrier(sync_gm, aiv_id, num_aiv);
    int32_t win_bytes = m_cap * 4;
    asc_sync_notify(PIPE_S, PIPE_MTE2, static_cast<event_t>(7));
    asc_sync_wait(PIPE_S, PIPE_MTE2, static_cast<event_t>(7));
    asc_copy_gm2ub_align(
        (__ubuf__ uint8_t*)win_tok_ub,
        (__gm__ uint8_t*)win_tok_gm,
        1,
        win_bytes,
        0,
        0,
        0,
        static_cast<asc_load_l2_cache_mode>(0),
        win_bytes,
        win_bytes);
    asc_sync_notify(PIPE_MTE2, PIPE_S, static_cast<event_t>(7));
    asc_sync_wait(PIPE_MTE2, PIPE_S, static_cast<event_t>(7));
  }
}
"""


def get_dspark_cv_min_tokens() -> int:
    """Minimum active token rows required to dispatch the TileLang CV path.

    Set `VLLM_ASCEND_DSPARK_CV_MIN_TOKENS=0` (or negative) to disable the CV
    path and force fallback to the model bias GEMM + Triton sampling loop.
    """
    raw = os.environ.get(ENV_DSPARK_CV_MIN_TOKENS)
    if raw is None or raw.strip() == "":
        return DEFAULT_DSPARK_CV_MIN_TOKENS
    try:
        return int(raw)
    except ValueError as exc:
        raise ValueError(f"{ENV_DSPARK_CV_MIN_TOKENS} must be an integer, got {raw!r}.") from exc


def select_step_n(rank: int) -> int:
    """Choose a 128-aligned column tile so each AIV subcore owns 64 or 128 cols."""
    if rank <= 256:
        return 256
    return 128


def select_m_cap(rows: int, rank: int) -> int:
    """Select the fractal-aligned batch capacity (`16` or `32`) for one launch."""
    if rank % 32 != 0:
        # Odd multiples of 16 (e.g. rank=16, 48) use M-split (16, rank) UB->L1.
        return 32
    if rank > 512 or rows <= 16:
        return 16
    return 32


def max_chunk_rows(rank: int) -> int:
    """Maximum active rows handled per single persistent kernel launch."""
    if rank > 512 and rank % 32 == 0:
        return 16
    return MAX_M_CAP


def align_embed_rows(rows: int) -> int:
    """Pad embedding storage capacity to a full `TILE_M` boundary for Cube DMA."""
    return ((rows + TILE_M - 1) // TILE_M) * TILE_M


def _as_low_i32_1d(t: torch.Tensor) -> torch.Tensor:
    """Zero-copy view of a 1D `int32` or `int64` tensor's low 32-bit signed words."""
    if t.dtype == torch.int32:
        return t
    if t.stride(0) == 1:
        return t.view(torch.int32)[::2]
    base_i32 = torch.empty(0, dtype=torch.int32, device=t.device).set_(t.untyped_storage())
    return base_i32.as_strided((t.shape[0],), (t.stride(0) * 2,), t.storage_offset() * 2)


@dataclass(frozen=True)
class DSparkMarkovCompileKey:
    """Static layout and transform specialization key for the fused CV kernel."""

    vocab_size: int
    rank: int
    m_cap: int
    num_steps: int
    use_anchor_gather: bool
    save_embeds: bool
    embed_dtype: str
    logits_dtype: str
    cache_dtype: str
    idx_dtype: str
    out_dtype: str
    num_cube_cores: int
    bias_scale: float = 1.0
    output_multiplier: float = 1.0
    soft_cap: float | None = None
    scatter_dtype: str | None = None
    apply_temperature: bool = True


def _make_dspark_markov_kernel(key: DSparkMarkovCompileKey) -> Any:
    import tilelang.ascend.language as T
    from tvm import tirx

    vocab_size = key.vocab_size
    rank = key.rank
    m_cap = key.m_cap
    num_steps = key.num_steps
    use_anchor_gather = key.use_anchor_gather
    save_embeds = key.save_embeds
    embed_dtype = key.embed_dtype
    logits_dtype = key.logits_dtype
    cache_dtype = key.cache_dtype
    idx_dtype = key.idx_dtype
    out_dtype = key.out_dtype
    cube_cores = key.num_cube_cores
    num_aiv = cube_cores * 2
    partial_stride = ((num_aiv + 7) // 8) * 8

    step_n = select_step_n(rank)
    sub_n = step_n // 2
    two_vecs = sub_n == 128
    assert sub_n in (64, 128)
    assert 0 < rank <= MAX_SUPPORTED_RANK and rank % 16 == 0
    assert m_cap in (16, 32)

    num_n_tiles = (vocab_size + step_n - 1) // step_n
    tiles_per_core = max(1, (num_n_tiles + cube_cores - 1) // cube_cores)
    w_l1_versions = 2 if rank <= 768 else 1

    nsplit_x = (rank % 32) == 0
    nx_rows = m_cap if nsplit_x else (m_cap // 2)
    nx_cols = (rank // 2) if nsplit_x else rank
    nx_zero_vecs = (nx_rows * nx_cols) // 128

    round_sum_to_logits = (logits_dtype == embed_dtype) and (logits_dtype in ("float16", "bfloat16"))
    logits_is_f16 = logits_dtype in ("float16", "bfloat16")
    cache_is_f16 = cache_dtype in ("float16", "bfloat16")
    scatter_is_f16 = key.scatter_dtype in ("float16", "bfloat16")
    scatter_dtype = key.scatter_dtype
    has_bias_scale = key.bias_scale != 1.0
    bias_scale = float(key.bias_scale)
    has_multiplier = key.output_multiplier != 1.0
    output_multiplier = float(key.output_multiplier)
    has_soft_cap = key.soft_cap is not None
    soft_cap_val = float(key.soft_cap) if key.soft_cap is not None else 1.0
    apply_temperature = key.apply_temperature

    prev_len = T.dynamic("prev_len")
    prev_stride = T.dynamic("prev_stride")
    prev_idx_len = T.dynamic("prev_idx_len")
    prev_idx_stride = T.dynamic("prev_idx_stride")
    in_embed_rows = T.dynamic("in_embed_rows")
    in_embed_stride = T.dynamic("in_embed_stride")
    out_embed_rows = T.dynamic("out_embed_rows")
    out_embed_steps = T.dynamic("out_embed_steps")
    out_embed_stride_0 = T.dynamic("out_embed_stride_0")
    out_embed_stride_1 = T.dynamic("out_embed_stride_1")
    w1_rows = T.dynamic("w1_rows")
    w2_rows = T.dynamic("w2_rows")
    num_rows = T.dynamic("num_rows")
    logits_stride_0 = T.dynamic("logits_stride_0")
    logits_stride_1 = T.dynamic("logits_stride_1")
    idx_stride_0 = T.dynamic("idx_stride_0")
    idx_stride_1 = T.dynamic("idx_stride_1")
    pos_stride_0 = T.dynamic("pos_stride_0")
    pos_stride_1 = T.dynamic("pos_stride_1")
    out_stride_0 = T.dynamic("out_stride_0")
    out_stride_1 = T.dynamic("out_stride_1")
    max_reqs = T.dynamic("max_reqs")
    cache_reqs = T.dynamic("cache_reqs")
    cache_cols = T.dynamic("cache_cols")
    cache_vocab = T.dynamic("cache_vocab")
    cache_stride_0 = T.dynamic("cache_stride_0")
    cache_stride_1 = T.dynamic("cache_stride_1")

    @T.prim_func
    def dspark_markov_fused_chain(
        prev_i32: T.StridedTensor((prev_len,), (prev_stride,), "int32"),  # type: ignore[valid-type]
        prev_indices_i32: T.StridedTensor((prev_idx_len,), (prev_idx_stride,), "int32"),  # type: ignore[valid-type]
        has_prev_indices: T.int32,
        in_embed: T.StridedTensor((in_embed_rows, rank), (in_embed_stride, 1), embed_dtype),  # type: ignore[valid-type]
        out_embeds: T.StridedTensor(  # type: ignore[valid-type]
            (out_embed_rows, out_embed_steps, rank),
            (out_embed_stride_0, out_embed_stride_1, 1),
            embed_dtype,
        ),
        w1: T.Tensor((w1_rows, rank), embed_dtype),  # type: ignore[valid-type]
        w2: T.Tensor((w2_rows, rank), embed_dtype),  # type: ignore[valid-type]
        base_logits: T.StridedTensor(  # type: ignore[valid-type]
            (num_rows, num_steps, vocab_size),
            (logits_stride_0, logits_stride_1, 1),
            logits_dtype,
        ),
        idx_mapping: T.StridedTensor((num_rows, num_steps), (idx_stride_0, idx_stride_1), idx_dtype),  # type: ignore[valid-type]
        temperature: T.Tensor((max_reqs,), "float32"),  # type: ignore[valid-type]
        seeds: T.Tensor((max_reqs,), "int64"),  # type: ignore[valid-type]
        sample_pos: T.StridedTensor((num_rows, num_steps), (pos_stride_0, pos_stride_1), "int64"),  # type: ignore[valid-type]
        step_cols: T.Tensor((num_steps,), "int32"),  # type: ignore[valid-type]
        logits_cache: T.StridedTensor(  # type: ignore[valid-type]
            (cache_reqs, cache_cols, cache_vocab),
            (cache_stride_0, cache_stride_1, 1),
            cache_dtype,
        ),
        out_tokens: T.StridedTensor((num_rows, num_steps), (out_stride_0, out_stride_1), out_dtype),  # type: ignore[valid-type]
        partial_max: T.Tensor((MAX_M_CAP, partial_stride), "float32"),  # type: ignore[valid-type]
        partial_idx: T.Tensor((MAX_M_CAP, partial_stride), "int32"),  # type: ignore[valid-type]
        win_tok_gm: T.Tensor((MAX_M_CAP,), "int32"),  # type: ignore[valid-type]
        sync_flags: T.Tensor((SYNC_SLOTS * CACHELINE_INTS,), "int32"),  # type: ignore[valid-type]
    ) -> None:
        with T.MixedKernel(cube_cores, sids=2, prelude=_PERSISTENT_PRELUDE) as (bx, sid):
            x_l1 = T.alloc_l1((m_cap, rank), embed_dtype)
            w_l1 = T.alloc_l1((step_n, rank), embed_dtype)
            c_l0c = T.alloc_l0c((m_cap, step_n), "float32")

            bias_ub = T.alloc_shared((m_cap, sub_n), "float32")
            base_ub = T.alloc_shared((m_cap, sub_n), logits_dtype)
            cache_ub = T.alloc_shared((m_cap, sub_n), cache_dtype)

            best_val_ub = T.alloc_shared((m_cap, 64), "float32")
            best_idx_ub = T.alloc_shared((m_cap, 64), "int32")

            req_ub = T.alloc_shared((m_cap,), "int32")
            neg_temp_ub = T.alloc_shared((m_cap,), "float32")
            key_lo_ub = T.alloc_shared((m_cap,), "uint32")
            key_hi_ub = T.alloc_shared((m_cap,), "uint32")
            win_tok_ub = T.alloc_shared((m_cap,), "int32")
            red_max_ub = T.alloc_shared((partial_stride,), "float32")
            red_idx_ub = T.alloc_shared((partial_stride,), "int32")
            meta_ub = T.alloc_shared((4,), "int32")
            next_x_ub = T.alloc_shared((nx_rows, nx_cols), embed_dtype)

            T.annotate_buffer_versions(
                {
                    x_l1: 1,
                    w_l1: w_l1_versions,
                    c_l0c: 2,
                    bias_ub: 2,
                    base_ub: 2,
                    cache_ub: 2,
                    best_val_ub: 1,
                    best_idx_ub: 1,
                    req_ub: 1,
                    neg_temp_ub: 1,
                    key_lo_ub: 1,
                    key_hi_ub: 1,
                    win_tok_ub: 1,
                    red_max_ub: 1,
                    red_idx_ub: 1,
                    meta_ub: 1,
                    next_x_ub: 1,
                }
            )

            core_col_base = bx * (tiles_per_core * step_n)
            active_rows = T.min(num_rows, m_cap)

            with T.SimdVF():
                p16_init = T.simd.pset(16)
                zero_e = T.simd.vdup(T.Cast(embed_dtype, T.float32(0.0)), embed_dtype, p16_init)
                for idx_z in T.unroll(nx_zero_vecs, explicit=True):
                    r_z = (idx_z * 128) // nx_cols
                    c_z = (idx_z * 128) % nx_cols
                    T.simd.vsts(next_x_ub[r_z, c_z], zero_e, p16_init)

            if use_anchor_gather:
                if nsplit_x:
                    rank_base0 = sid * nx_cols
                    for r0 in T.serial(active_rows):
                        pos0 = T.if_then_else(has_prev_indices != 0, prev_indices_i32[r0], r0)
                        anc0 = prev_i32[pos0]
                        T.copy(w1[anc0, rank_base0 : rank_base0 + nx_cols], next_x_ub[r0, 0:nx_cols])
                    if save_embeds and bx == 0:
                        T.copy(
                            next_x_ub[0:active_rows, 0:nx_cols],
                            out_embeds[0:active_rows, 0, rank_base0 : rank_base0 + nx_cols],
                        )
                else:
                    row_base0 = sid * nx_rows
                    for r0 in T.serial(nx_rows):
                        g_r0 = row_base0 + r0
                        if g_r0 < active_rows:
                            pos0_m = T.if_then_else(has_prev_indices != 0, prev_indices_i32[g_r0], g_r0)
                            anc0_m = prev_i32[pos0_m]
                            T.copy(w1[anc0_m, 0:nx_cols], next_x_ub[r0, 0:nx_cols])
                            if save_embeds and bx == 0:
                                T.copy(next_x_ub[r0, 0:nx_cols], out_embeds[g_r0, 0, 0:nx_cols])
                T.dual_copy(next_x_ub, x_l1)
            else:
                T.copy(in_embed[0:m_cap, 0:rank], x_l1)

            for s in T.serial(num_steps):
                c_col = step_cols[s]
                contig_base = T.alloc_var(T.int32, 0)
                is_contig = T.alloc_var(T.int32, 1)
                any_rand = T.alloc_var(T.int32, 0)
                for r in T.serial(active_rows):
                    req = T.Cast("int32", idx_mapping[r, s])
                    req_ub[r] = req
                    if r == 0:
                        contig_base = req
                        if req < 0:
                            is_contig = 0
                    else:
                        if req != contig_base + r:
                            is_contig = 0
                    if req >= 0 and apply_temperature:
                        tv = temperature[req]
                        neg_temp_ub[r] = -tv
                        if tv != T.float32(0.0):
                            any_rand = 1
                        sd64 = T.Cast("uint64", seeds[req])
                        pos64 = T.Cast("uint64", sample_pos[r, s] - T.int64(1))
                        mixed = (
                            sd64
                            + (pos64 * T.uint64(0x9E3779B97F4A7C15))
                            + (T.Cast("uint64", c_col) * T.uint64(0xBF58476D1CE4E5B9))
                        )
                        mixed = (mixed ^ (mixed >> T.uint64(30))) * T.uint64(0xBF58476D1CE4E5B9)
                        mixed = (mixed ^ (mixed >> T.uint64(27))) * T.uint64(0x94D049BB133111EB)
                        mixed = mixed ^ (mixed >> T.uint64(31))
                        key_lo_ub[r] = T.Cast("uint32", mixed & T.uint64(0xFFFFFFFF))
                        key_hi_ub[r] = T.Cast("uint32", mixed >> T.uint64(32))
                    else:
                        neg_temp_ub[r] = T.float32(0.0)
                        key_lo_ub[r] = T.uint32(0)
                        key_hi_ub[r] = T.uint32(0)
                meta_ub[0] = T.if_then_else(is_contig == 1, contig_base, T.int32(-1))
                meta_ub[1] = any_rand

                with T.SimdVF():
                    full32 = T.simd.pset(32)
                    ninf_init = T.simd.vdup(-T.infinity("float32"), "float32", full32)
                    zero_iv = T.simd.vdup(T.int32(0), "int32", full32)
                    for r in T.serial(active_rows):
                        T.simd.vsts(best_val_ub[r, 0], ninf_init, full32)
                        T.simd.vsts(best_idx_ub[r, 0], zero_iv, full32)

                for tile in T.Pipelined(tiles_per_core, num_stages=2, annotations={"enable_offset": True}):
                    col_base = core_col_base + tile * step_n
                    sub_col_base = col_base + sid * sub_n

                    T.copy(w2[col_base : col_base + step_n, 0:rank], w_l1)
                    T.gemm(x_l1, w_l1, c_l0c, transpose_B=True, clear_accum=True)
                    T.dual_copy(c_l0c, bias_ub)

                    if sub_col_base < vocab_size:
                        T.copy(
                            base_logits[0:m_cap, s, sub_col_base : sub_col_base + sub_n],
                            base_ub,
                            l2_cache_ctrl="notalloc_clean",
                        )

                        with T.SimdVF():
                            full32 = T.simd.pset(32)
                            p16 = T.simd.pset(16)
                            ninf_v = T.simd.vdup(-T.infinity("float32"), "float32", full32)
                            one_f_v = T.simd.vdup(T.float32(1.0), "float32", full32)
                            cap_f_v = T.simd.vdup(T.float32(soft_cap_val), "float32", full32)
                            mult_v = T.simd.vdup(T.uint32(0xD256D193), "uint32", full32)
                            idx0_i = T.simd.vci(sub_col_base, "int32")
                            idx1_i = T.simd.vci(sub_col_base + 64, "int32")
                            mask0 = T.simd.vcmps(idx0_i, vocab_size, full32, "lt")
                            mask1 = T.simd.vcmps(idx1_i, vocab_size, full32, "lt")
                            idx0_u = T.reinterpret("uint32x64", idx0_i)

                            b0 = T.simd.alloc_var("float32")
                            b1 = T.simd.alloc_var("float32")
                            l0 = T.simd.alloc_var("float32")
                            l1 = T.simd.alloc_var("float32")
                            z0 = T.simd.alloc_var("float32")
                            z1 = T.simd.alloc_var("float32")
                            bv_next = T.simd.alloc_var("float32")
                            bi_next = T.simd.alloc_var("int32")

                            if meta_ub[1] == 0:
                                for r_g in T.serial(active_rows):
                                    b0 = T.simd.vcvt(
                                        T.simd.vcvt(T.simd.vld(bias_ub[r_g, 0]), embed_dtype, p16), "float32", p16
                                    )
                                    if has_bias_scale:
                                        b0 = T.simd.vcvt(
                                            T.simd.vcvt(
                                                T.simd.vmuls(b0, T.float32(bias_scale), full32), embed_dtype, p16
                                            ),
                                            "float32",
                                            p16,
                                        )
                                    if logits_is_f16:
                                        l0 = T.simd.vcvt(T.simd.vld(base_ub[r_g, 0], dist="UNPK_B16"), "float32", p16)
                                    else:
                                        l0 = T.simd.vld(base_ub[r_g, 0])
                                    z0 = T.simd.vadd(l0, b0, full32)
                                    if round_sum_to_logits:
                                        z0 = T.simd.vcvt(T.simd.vcvt(z0, logits_dtype, p16), "float32", p16)
                                    if has_multiplier:
                                        z0 = T.simd.vmuls(z0, T.float32(output_multiplier), full32)
                                    if has_soft_cap:
                                        e0_sc_g = T.simd.vexp(
                                            T.simd.vmuls(
                                                T.simd.vdiv(z0, cap_f_v, full32, precision="exact"),
                                                T.float32(-2.0),
                                                full32,
                                            ),
                                            full32,
                                        )
                                        sig0_g = T.simd.vdiv(
                                            one_f_v,
                                            T.simd.vadds(e0_sc_g, T.float32(1.0), full32),
                                            full32,
                                            precision="exact",
                                        )
                                        z0 = T.simd.vmuls(
                                            T.simd.vadds(
                                                T.simd.vmuls(sig0_g, T.float32(2.0), full32), T.float32(-1.0), full32
                                            ),
                                            T.float32(soft_cap_val),
                                            full32,
                                        )
                                    if scatter_is_f16:
                                        z0 = T.simd.vcvt(T.simd.vcvt(z0, scatter_dtype, p16), "float32", p16)
                                    if cache_is_f16:
                                        T.simd.vsts(
                                            cache_ub[r_g, 0], T.simd.vcvt(z0, cache_dtype, p16), full32, dist="PK_B32"
                                        )
                                    else:
                                        T.simd.vsts(cache_ub[r_g, 0], z0, full32)

                                    if two_vecs:
                                        b1 = T.simd.vcvt(
                                            T.simd.vcvt(T.simd.vld(bias_ub[r_g, 64]), embed_dtype, p16), "float32", p16
                                        )
                                        if has_bias_scale:
                                            b1 = T.simd.vcvt(
                                                T.simd.vcvt(
                                                    T.simd.vmuls(b1, T.float32(bias_scale), full32), embed_dtype, p16
                                                ),
                                                "float32",
                                                p16,
                                            )
                                        if logits_is_f16:
                                            l1 = T.simd.vcvt(
                                                T.simd.vld(base_ub[r_g, 64], dist="UNPK_B16"), "float32", p16
                                            )
                                        else:
                                            l1 = T.simd.vld(base_ub[r_g, 64])
                                        z1 = T.simd.vadd(l1, b1, full32)
                                        if round_sum_to_logits:
                                            z1 = T.simd.vcvt(T.simd.vcvt(z1, logits_dtype, p16), "float32", p16)
                                        if has_multiplier:
                                            z1 = T.simd.vmuls(z1, T.float32(output_multiplier), full32)
                                        if has_soft_cap:
                                            e1_sc_g = T.simd.vexp(
                                                T.simd.vmuls(
                                                    T.simd.vdiv(z1, cap_f_v, full32, precision="exact"),
                                                    T.float32(-2.0),
                                                    full32,
                                                ),
                                                full32,
                                            )
                                            sig1_g = T.simd.vdiv(
                                                one_f_v,
                                                T.simd.vadds(e1_sc_g, T.float32(1.0), full32),
                                                full32,
                                                precision="exact",
                                            )
                                            z1 = T.simd.vmuls(
                                                T.simd.vadds(
                                                    T.simd.vmuls(sig1_g, T.float32(2.0), full32),
                                                    T.float32(-1.0),
                                                    full32,
                                                ),
                                                T.float32(soft_cap_val),
                                                full32,
                                            )
                                        if scatter_is_f16:
                                            z1 = T.simd.vcvt(T.simd.vcvt(z1, scatter_dtype, p16), "float32", p16)
                                        if cache_is_f16:
                                            T.simd.vsts(
                                                cache_ub[r_g, 64],
                                                T.simd.vcvt(z1, cache_dtype, p16),
                                                full32,
                                                dist="PK_B32",
                                            )
                                        else:
                                            T.simd.vsts(cache_ub[r_g, 64], z1, full32)

                                    bv0_g = T.simd.vld(best_val_ub[r_g, 0])
                                    bi0_g = T.simd.vld(best_idx_ub[r_g, 0])
                                    sc0_f = T.simd.vsel(z0, ninf_v, mask0)
                                    gt0_f = T.simd.vcmp(sc0_f, bv0_g, full32, "gt")
                                    bv_next = T.simd.vsel(sc0_f, bv0_g, gt0_f)
                                    bi_next = T.simd.vsel(idx0_i, bi0_g, gt0_f)
                                    if two_vecs:
                                        sc1_f = T.simd.vsel(z1, ninf_v, mask1)
                                        gt1_f = T.simd.vcmp(sc1_f, bv_next, full32, "gt")
                                        bv_next = T.simd.vsel(sc1_f, bv_next, gt1_f)
                                        bi_next = T.simd.vsel(idx1_i, bi_next, gt1_f)
                                    T.simd.vsts(best_val_ub[r_g, 0], bv_next, full32)
                                    T.simd.vsts(best_idx_ub[r_g, 0], bi_next, full32)
                            else:
                                for r in T.serial(active_rows):
                                    b0 = T.simd.vcvt(
                                        T.simd.vcvt(T.simd.vld(bias_ub[r, 0]), embed_dtype, p16), "float32", p16
                                    )
                                    if has_bias_scale:
                                        b0 = T.simd.vcvt(
                                            T.simd.vcvt(
                                                T.simd.vmuls(b0, T.float32(bias_scale), full32), embed_dtype, p16
                                            ),
                                            "float32",
                                            p16,
                                        )
                                    if logits_is_f16:
                                        l0 = T.simd.vcvt(T.simd.vld(base_ub[r, 0], dist="UNPK_B16"), "float32", p16)
                                    else:
                                        l0 = T.simd.vld(base_ub[r, 0])
                                    z0 = T.simd.vadd(l0, b0, full32)
                                    if round_sum_to_logits:
                                        z0 = T.simd.vcvt(T.simd.vcvt(z0, logits_dtype, p16), "float32", p16)
                                    if has_multiplier:
                                        z0 = T.simd.vmuls(z0, T.float32(output_multiplier), full32)
                                    if has_soft_cap:
                                        e0_sc = T.simd.vexp(
                                            T.simd.vmuls(
                                                T.simd.vdiv(z0, cap_f_v, full32, precision="exact"),
                                                T.float32(-2.0),
                                                full32,
                                            ),
                                            full32,
                                        )
                                        sig0 = T.simd.vdiv(
                                            one_f_v,
                                            T.simd.vadds(e0_sc, T.float32(1.0), full32),
                                            full32,
                                            precision="exact",
                                        )
                                        z0 = T.simd.vmuls(
                                            T.simd.vadds(
                                                T.simd.vmuls(sig0, T.float32(2.0), full32), T.float32(-1.0), full32
                                            ),
                                            T.float32(soft_cap_val),
                                            full32,
                                        )
                                    if scatter_is_f16:
                                        z0 = T.simd.vcvt(T.simd.vcvt(z0, scatter_dtype, p16), "float32", p16)
                                    if cache_is_f16:
                                        T.simd.vsts(
                                            cache_ub[r, 0], T.simd.vcvt(z0, cache_dtype, p16), full32, dist="PK_B32"
                                        )
                                    else:
                                        T.simd.vsts(cache_ub[r, 0], z0, full32)

                                    if two_vecs:
                                        b1 = T.simd.vcvt(
                                            T.simd.vcvt(T.simd.vld(bias_ub[r, 64]), embed_dtype, p16), "float32", p16
                                        )
                                        if has_bias_scale:
                                            b1 = T.simd.vcvt(
                                                T.simd.vcvt(
                                                    T.simd.vmuls(b1, T.float32(bias_scale), full32), embed_dtype, p16
                                                ),
                                                "float32",
                                                p16,
                                            )
                                        if logits_is_f16:
                                            l1 = T.simd.vcvt(
                                                T.simd.vld(base_ub[r, 64], dist="UNPK_B16"), "float32", p16
                                            )
                                        else:
                                            l1 = T.simd.vld(base_ub[r, 64])
                                        z1 = T.simd.vadd(l1, b1, full32)
                                        if round_sum_to_logits:
                                            z1 = T.simd.vcvt(T.simd.vcvt(z1, logits_dtype, p16), "float32", p16)
                                        if has_multiplier:
                                            z1 = T.simd.vmuls(z1, T.float32(output_multiplier), full32)
                                        if has_soft_cap:
                                            e1_sc = T.simd.vexp(
                                                T.simd.vmuls(
                                                    T.simd.vdiv(z1, cap_f_v, full32, precision="exact"),
                                                    T.float32(-2.0),
                                                    full32,
                                                ),
                                                full32,
                                            )
                                            sig1 = T.simd.vdiv(
                                                one_f_v,
                                                T.simd.vadds(e1_sc, T.float32(1.0), full32),
                                                full32,
                                                precision="exact",
                                            )
                                            z1 = T.simd.vmuls(
                                                T.simd.vadds(
                                                    T.simd.vmuls(sig1, T.float32(2.0), full32), T.float32(-1.0), full32
                                                ),
                                                T.float32(soft_cap_val),
                                                full32,
                                            )
                                        if scatter_is_f16:
                                            z1 = T.simd.vcvt(T.simd.vcvt(z1, scatter_dtype, p16), "float32", p16)
                                        if cache_is_f16:
                                            T.simd.vsts(
                                                cache_ub[r, 64],
                                                T.simd.vcvt(z1, cache_dtype, p16),
                                                full32,
                                                dist="PK_B32",
                                            )
                                        else:
                                            T.simd.vsts(cache_ub[r, 64], z1, full32)

                                    neg_t = neg_temp_ub[r]
                                    bv0 = T.simd.vld(best_val_ub[r, 0])
                                    bi0 = T.simd.vld(best_idx_ub[r, 0])

                                    if neg_t != T.float32(0.0):
                                        c0 = T.simd.alloc_var("uint32")
                                        c1 = T.simd.alloc_var("uint32")
                                        kv = T.simd.alloc_var("uint32")
                                        c0 = idx0_u
                                        c1 = T.simd.vdup(key_lo_ub[r], "uint32", full32)
                                        kv = T.simd.vdup(key_hi_ub[r], "uint32", full32)
                                        for _rnd in T.unroll(4, explicit=True):
                                            lo, hi = T.simd.vmull(c0, mult_v, full32)
                                            c0 = T.simd.vxor(T.simd.vxor(hi, kv, full32), c1, full32)
                                            c1 = lo
                                            kv = T.simd.vadds(kv, T.uint32(0x9E3779B9), full32)

                                        u0_i = T.reinterpret("int32x64", T.simd.vshrs(c0, T.uint32(9), full32))
                                        u0 = T.simd.vmuls(
                                            T.simd.vadds(T.simd.vcvt(u0_i, "float32", full32), T.float32(0.5), full32),
                                            T.float32(1.0 / 8388608.0),
                                            full32,
                                        )
                                        lne0 = T.simd.vln(T.simd.vneg(T.simd.vln(u0, full32), full32), full32)
                                        sc0_r = T.simd.vsel(
                                            T.simd.vadd(z0, T.simd.vmuls(lne0, neg_t, full32), full32), ninf_v, mask0
                                        )
                                        gt0_r = T.simd.vcmp(sc0_r, bv0, full32, "gt")
                                        bv_next = T.simd.vsel(sc0_r, bv0, gt0_r)
                                        bi_next = T.simd.vsel(idx0_i, bi0, gt0_r)
                                        if two_vecs:
                                            u1_i = T.reinterpret("int32x64", T.simd.vshrs(c1, T.uint32(9), full32))
                                            u1 = T.simd.vmuls(
                                                T.simd.vadds(
                                                    T.simd.vcvt(u1_i, "float32", full32), T.float32(0.5), full32
                                                ),
                                                T.float32(1.0 / 8388608.0),
                                                full32,
                                            )
                                            lne1 = T.simd.vln(T.simd.vneg(T.simd.vln(u1, full32), full32), full32)
                                            sc1_r = T.simd.vsel(
                                                T.simd.vadd(z1, T.simd.vmuls(lne1, neg_t, full32), full32),
                                                ninf_v,
                                                mask1,
                                            )
                                            gt1_r = T.simd.vcmp(sc1_r, bv_next, full32, "gt")
                                            bv_next = T.simd.vsel(sc1_r, bv_next, gt1_r)
                                            bi_next = T.simd.vsel(idx1_i, bi_next, gt1_r)
                                        T.simd.vsts(best_val_ub[r, 0], bv_next, full32)
                                        T.simd.vsts(best_idx_ub[r, 0], bi_next, full32)
                                    else:
                                        sc0_g = T.simd.vsel(z0, ninf_v, mask0)
                                        gt0_g = T.simd.vcmp(sc0_g, bv0, full32, "gt")
                                        bv_next = T.simd.vsel(sc0_g, bv0, gt0_g)
                                        bi_next = T.simd.vsel(idx0_i, bi0, gt0_g)
                                        if two_vecs:
                                            sc1_g = T.simd.vsel(z1, ninf_v, mask1)
                                            gt1_g = T.simd.vcmp(sc1_g, bv_next, full32, "gt")
                                            bv_next = T.simd.vsel(sc1_g, bv_next, gt1_g)
                                            bi_next = T.simd.vsel(idx1_i, bi_next, gt1_g)
                                        T.simd.vsts(best_val_ub[r, 0], bv_next, full32)
                                        T.simd.vsts(best_idx_ub[r, 0], bi_next, full32)

                        cb = meta_ub[0]
                        if cb >= 0:
                            T.copy(
                                cache_ub[0:active_rows, 0:sub_n],
                                logits_cache[cb : cb + active_rows, c_col, sub_col_base : sub_col_base + sub_n],
                                l2_cache_ctrl="notalloc_clean",
                            )
                        else:
                            for r_st in T.serial(active_rows):
                                req_st = req_ub[r_st]
                                if req_st >= 0:
                                    T.copy(
                                        cache_ub[r_st, 0:sub_n],
                                        logits_cache[req_st, c_col, sub_col_base : sub_col_base + sub_n],
                                        l2_cache_ctrl="notalloc_clean",
                                    )

                with T.SimdVF():
                    full32 = T.simd.pset(32)
                    big_idx = T.simd.vdup(T.int32(0x7FFFFFFF), "int32", full32)
                    for r in T.serial(active_rows):
                        bv_f = T.simd.vld(best_val_ub[r, 0])
                        bi_f = T.simd.vld(best_idx_ub[r, 0])
                        rmax = T.simd.vcmax(bv_f, full32)
                        rmax_brc = T.simd.vdupv(rmax, full32)
                        eq_m = T.simd.vcmp(bv_f, rmax_brc, full32, "eq")
                        ridx = T.simd.vcmin(T.simd.vsel(bi_f, big_idx, eq_m), full32)
                        T.simd.vsts(best_val_ub[r, 0], rmax, full32)
                        T.simd.vsts(best_idx_ub[r, 0], ridx, full32)

                need_single_step_embed = (not use_anchor_gather) and (num_steps == 1) and save_embeds
                if need_single_step_embed:
                    need_bcast = T.int32(1)
                else:
                    need_bcast = T.if_then_else((s + 1) < num_steps, T.int32(1), T.int32(0))

                T.evaluate(
                    tirx.call_extern(
                        "void",
                        "dspark_aiv_reduce_and_broadcast",
                        T.access_ptr(sync_flags[0], "rw"),
                        T.access_ptr(partial_max[0, 0], "rw"),
                        T.access_ptr(partial_idx[0, 0], "rw"),
                        T.access_ptr(win_tok_gm[0], "rw"),
                        T.access_ptr(out_tokens[0, 0], "w"),
                        out_stride_0,
                        out_stride_1,
                        T.access_ptr(best_val_ub[0, 0], "r"),
                        T.access_ptr(best_idx_ub[0, 0], "r"),
                        T.access_ptr(red_max_ub[0], "w"),
                        T.access_ptr(red_idx_ub[0], "w"),
                        T.access_ptr(win_tok_ub[0], "w"),
                        active_rows,
                        m_cap,
                        s,
                        need_bcast,
                        bx,
                        sid,
                        num_aiv,
                        partial_stride,
                    )
                )

                if s + 1 < num_steps:
                    if nsplit_x:
                        rank_base = sid * nx_cols
                        for r_nx in T.serial(active_rows):
                            tok_id = win_tok_ub[r_nx]
                            T.copy(w1[tok_id, rank_base : rank_base + nx_cols], next_x_ub[r_nx, 0:nx_cols])
                        if save_embeds and bx == 0:
                            T.copy(
                                next_x_ub[0:active_rows, 0:nx_cols],
                                out_embeds[0:active_rows, s + 1, rank_base : rank_base + nx_cols],
                            )
                    else:
                        row_base = sid * nx_rows
                        for r_nx in T.serial(nx_rows):
                            g_r = row_base + r_nx
                            if g_r < active_rows:
                                tok_id_m = win_tok_ub[g_r]
                                T.copy(w1[tok_id_m, 0:nx_cols], next_x_ub[r_nx, 0:nx_cols])
                                if save_embeds and bx == 0:
                                    T.copy(next_x_ub[r_nx, 0:nx_cols], out_embeds[g_r, s + 1, 0:nx_cols])
                    T.dual_copy(next_x_ub, x_l1)
                else:
                    if need_single_step_embed and bx == 0:
                        if nsplit_x:
                            rank_base_last = sid * nx_cols
                            for r_last in T.serial(active_rows):
                                tok_last = win_tok_ub[r_last]
                                T.copy(
                                    w1[tok_last, rank_base_last : rank_base_last + nx_cols],
                                    next_x_ub[r_last, 0:nx_cols],
                                )
                            T.copy(
                                next_x_ub[0:active_rows, 0:nx_cols],
                                out_embeds[0:active_rows, 0, rank_base_last : rank_base_last + nx_cols],
                            )
                        else:
                            row_base_last = sid * nx_rows
                            for r_last in T.serial(nx_rows):
                                g_last = row_base_last + r_last
                                if g_last < active_rows:
                                    tok_last_m = win_tok_ub[g_last]
                                    T.copy(w1[tok_last_m, 0:nx_cols], next_x_ub[r_last, 0:nx_cols])
                                    T.copy(next_x_ub[r_last, 0:nx_cols], out_embeds[g_last, 0, 0:nx_cols])

    return dspark_markov_fused_chain


class DSparkMarkovKernel(AscendTileLangJitKernel[DSparkMarkovCompileKey]):
    """Per-device JIT wrapper for the DSpark TileLang Cube/Vector fused sampler."""

    def __init__(self, device: torch.device):
        super().__init__()
        self.device = device

    def get_warmup_keys(self, keys):
        return keys

    def warmup_inputs(self, compile_key):
        return {}

    def compile(self, key: DSparkMarkovCompileKey) -> None:
        if key in self._compiled_cache:
            return
        import tilelang

        with torch.npu.device(self.device):
            self._check_device()
            primitive = _make_dspark_markov_kernel(key)
            self._compiled_cache[key] = tilelang.compile(
                primitive,
                target="ascend",
                execution_backend="tvm_ffi",
            )

    def executor(self, key: DSparkMarkovCompileKey):
        self._check_device()
        # Never compile inside an active ACL Graph capture; let the caller fall back to Triton.
        if key not in self._compiled_cache and torch.npu.is_current_stream_capturing():
            return None
        return self._get_or_compile(key)


class DSparkTileLangMarkovSampler:
    """Persistent workspace & TileLang CV-pipelined launcher for one DSpark worker."""

    @classmethod
    def from_model(cls, model, spec, head, output_transform) -> "DSparkTileLangMarkovSampler | None":
        """Bind the model's replicated Markov projection during draft model loading."""
        if not is_ascend_tilelang_available() or get_dspark_cv_min_tokens() <= 0:
            return None

        w1 = head.markov_w1.weight
        rank = w1.shape[1]
        if (
            spec.vocab_size < MIN_VOCAB_SIZE
            or not 0 < rank <= MAX_SUPPORTED_RANK
            or rank % 16
            or w1.dtype not in (torch.float16, torch.bfloat16)
        ):
            return None

        projection = getattr(head, "markov_w2", None)
        w2 = getattr(projection, "weight", None)
        if (
            w2 is None
            or getattr(projection, "bias", None) is not None
            or w2.ndim != 2
            or w2.shape[0] < spec.vocab_size
            or w2.shape[1] != rank
            or not w2.is_contiguous()
            or w2.dtype != w1.dtype
            or w2.device != w1.device
        ):
            return None
        method = getattr(projection, "quant_method", None)
        if method is not None and type(method).__name__ != "UnquantizedEmbeddingMethod":
            return None

        # Mistral uses a separate processor for the Markov projection.
        processor = getattr(model, "markov_logits_processor", None)
        if processor is None:
            processor = getattr(model, "logits_processor", None)
        if (
            getattr(processor, "head_dtype", None) not in (None, w2.dtype)
            or getattr(processor, "soft_cap", None) is not None
        ):
            return None

        # The draft cache is allocated after load_draft_model returns.
        cache_dtype = spec.draft_logits_spec(spec.vllm_config)[0]
        sampler = cls(
            max_num_reqs=spec.max_num_reqs,
            vocab_size=spec.vocab_size,
            rank=rank,
            embed_dtype=w1.dtype,
            logits_dtype=w2.dtype,
            cache_dtype=cache_dtype,
            device=w1.device,
            num_steps=spec.num_speculative_steps,
            save_embeds=spec.use_confidence_head,
            bias_scale=float(getattr(processor, "scale", 1.0)),
            output_multiplier=output_transform[0],
            soft_cap=output_transform[1],
            scatter_dtype=spec._draft_scatter_buf.dtype if spec._draft_scatter_buf is not None else None,
        )
        sampler.register_warmup()
        return sampler

    def __init__(
        self,
        *,
        max_num_reqs: int,
        vocab_size: int,
        rank: int,
        embed_dtype: torch.dtype,
        logits_dtype: torch.dtype,
        cache_dtype: torch.dtype,
        device: torch.device,
        num_steps: int | None = None,
        save_embeds: bool = False,
        bias_scale: float = 1.0,
        output_multiplier: float = 1.0,
        soft_cap: float | None = None,
        scatter_dtype: torch.dtype | None = None,
        apply_temperature: bool = True,
    ):
        self.max_num_reqs = max_num_reqs
        self.vocab_size = vocab_size
        self.rank = rank
        self.embed_dtype = embed_dtype
        self.logits_dtype = logits_dtype
        self.cache_dtype = cache_dtype
        self.device = device
        self._chain_warmup_mode = num_steps is not None
        self.num_steps = int(num_steps) if num_steps is not None else 1
        self.save_embeds = bool(save_embeds)
        self.bias_scale = float(bias_scale)
        self.output_multiplier = float(output_multiplier)
        self.soft_cap = float(soft_cap) if soft_cap is not None else None
        self.scatter_dtype = scatter_dtype
        self.apply_temperature = apply_temperature
        self.cube_cores = int(torch.npu.get_device_properties(device).cube_core_num)
        self.partial_stride = ((self.cube_cores * 2 + 7) // 8) * 8
        self.kernel = DSparkMarkovKernel(device)
        # Allocate fixed 64 KiB persistent buffers directly on the sampler instance
        # during `load_draft_model` (prior to memory profiling and ACLGraph capture),
        # avoiding `WorkspaceManager` thread/lane restrictions during async model load.
        self._persistent_workspaces = self._allocate_workspaces()

    def compile_key(
        self,
        *,
        m_cap: int = 16,
        num_steps: int | None = None,
        use_anchor_gather: bool = False,
        save_embeds: bool | None = None,
        logits_dtype: torch.dtype | None = None,
        cache_dtype: torch.dtype | None = None,
        idx_dtype: torch.dtype = torch.int64,
        out_dtype: torch.dtype = torch.int64,
    ) -> DSparkMarkovCompileKey | None:
        l_dtype = logits_dtype or self.logits_dtype
        c_dtype = cache_dtype or self.cache_dtype
        steps = self.num_steps if num_steps is None else int(num_steps)
        s_embeds = self.save_embeds if save_embeds is None else bool(save_embeds)
        if (
            steps <= 0
            or self.rank <= 0
            or self.rank > MAX_SUPPORTED_RANK
            or self.rank % 16 != 0
            or l_dtype not in _DTYPE_NAMES
            or c_dtype not in _DTYPE_NAMES
            or self.embed_dtype not in (torch.float16, torch.bfloat16)
            or idx_dtype not in (torch.int32, torch.int64)
            or out_dtype not in (torch.int32, torch.int64)
            or (self.scatter_dtype is not None and self.scatter_dtype not in _DTYPE_NAMES)
        ):
            return None
        return DSparkMarkovCompileKey(
            vocab_size=self.vocab_size,
            rank=self.rank,
            m_cap=m_cap,
            num_steps=steps,
            use_anchor_gather=use_anchor_gather,
            save_embeds=s_embeds,
            embed_dtype=_DTYPE_NAMES[self.embed_dtype],
            logits_dtype=_DTYPE_NAMES[l_dtype],
            cache_dtype=_DTYPE_NAMES[c_dtype],
            idx_dtype=_DTYPE_NAMES[idx_dtype],
            out_dtype=_DTYPE_NAMES[out_dtype],
            num_cube_cores=self.cube_cores,
            bias_scale=self.bias_scale,
            output_multiplier=self.output_multiplier,
            soft_cap=self.soft_cap,
            scatter_dtype=_DTYPE_NAMES[self.scatter_dtype] if self.scatter_dtype is not None else None,
            apply_temperature=self.apply_temperature,
        )

    def _m_cap_buckets(self) -> tuple[int, ...]:
        low = select_m_cap(min(1, max(1, self.max_num_reqs)), self.rank)
        high = select_m_cap(max(1, self.max_num_reqs), self.rank)
        return (low,) if low == high else (low, high)

    def register_warmup(self) -> None:
        m_caps = self._m_cap_buckets()
        keys: list[DSparkMarkovCompileKey] = []
        if self._chain_warmup_mode:
            for m_cap in m_caps:
                key = self.compile_key(
                    m_cap=m_cap,
                    num_steps=self.num_steps,
                    use_anchor_gather=True,
                    save_embeds=self.save_embeds,
                    idx_dtype=torch.int64,
                    out_dtype=torch.int64,
                )
                if key is not None:
                    keys.append(key)
        else:
            for m_cap in m_caps:
                for s_emb in (False, True):
                    key = self.compile_key(
                        m_cap=m_cap,
                        num_steps=1,
                        use_anchor_gather=False,
                        save_embeds=s_emb,
                        idx_dtype=torch.int64,
                        out_dtype=torch.int64,
                    )
                    if key is not None:
                        keys.append(key)
        if keys:
            self.kernel.register_warmup(tuple(keys))

    def _allocate_workspaces(
        self,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        p_max = torch.empty((MAX_M_CAP, self.partial_stride), dtype=torch.float32, device=self.device)
        p_idx = torch.empty((MAX_M_CAP, self.partial_stride), dtype=torch.int32, device=self.device)
        win_tok = torch.empty((MAX_M_CAP,), dtype=torch.int32, device=self.device)
        sync_flags = torch.zeros((SYNC_SLOTS * CACHELINE_INTS,), dtype=torch.int32, device=self.device)
        dummy_i32 = torch.zeros((1,), dtype=torch.int32, device=self.device)
        return p_max, p_idx, win_tok, sync_flags, dummy_i32

    def _workspaces(self) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        return self._persistent_workspaces

    def cache_holds_exact_pre_temp_logits(
        self,
        logits_dtype: torch.dtype,
        cache_dtype: torch.dtype,
    ) -> bool:
        """Single-pass SIMD Gumbel-Max samples from exact in-register FP32 logits without reloading `logits_cache`."""
        del logits_dtype, cache_dtype
        return True

    def can_run_chain(
        self,
        *,
        prev: torch.Tensor,
        prev_indices: torch.Tensor | None,
        embed_storage: torch.Tensor,
        w1: torch.Tensor,
        w2: torch.Tensor,
        base_logits: torch.Tensor,
        idx_mapping: torch.Tensor,
        temperature: torch.Tensor,
        seeds: torch.Tensor,
        sample_pos: torch.Tensor,
        step_cols: torch.Tensor,
        logits_cache: torch.Tensor,
        out_tokens: torch.Tensor,
        save_embeds: bool,
    ) -> bool:
        min_tokens = get_dspark_cv_min_tokens()
        if base_logits.ndim != 3:
            return False
        rows, steps, vocab = base_logits.shape
        if min_tokens <= 0 or rows < min_tokens or rows <= 0 or rows > self.max_num_reqs or steps <= 0:
            return False
        if vocab != self.vocab_size or base_logits.stride(-1) != 1 or base_logits.device != self.device:
            return False
        if (
            prev.ndim != 1
            or prev.dtype not in (torch.int32, torch.int64)
            or prev.device != self.device
            or (prev_indices is None and prev.shape[0] < rows)
        ):
            return False
        if prev_indices is not None and (
            prev_indices.ndim != 1
            or prev_indices.shape[0] < rows
            or prev_indices.dtype not in (torch.int32, torch.int64)
            or prev_indices.device != self.device
        ):
            return False
        if (
            embed_storage.ndim != 3
            or embed_storage.shape[0] < rows
            or embed_storage.shape[2] != self.rank
            or embed_storage.stride(-1) != 1
            or embed_storage.dtype != self.embed_dtype
            or embed_storage.device != self.device
        ):
            return False
        if save_embeds and (embed_storage.shape[1] < steps or embed_storage.stride(1) <= 0):
            return False
        if (
            w1.ndim != 2
            or w1.shape[0] < self.vocab_size
            or w1.shape[1] != self.rank
            or not w1.is_contiguous()
            or w1.dtype != self.embed_dtype
            or w1.device != self.device
            or w2.ndim != 2
            or w2.shape[0] < self.vocab_size
            or w2.shape[1] != self.rank
            or not w2.is_contiguous()
            or w2.dtype != self.embed_dtype
            or w2.device != self.device
        ):
            return False
        if (
            idx_mapping.shape != (rows, steps)
            or idx_mapping.dtype not in (torch.int32, torch.int64)
            or idx_mapping.device != self.device
            or sample_pos.shape != (rows, steps)
            or sample_pos.dtype != torch.int64
            or sample_pos.device != self.device
            or not temperature.is_contiguous()
            or temperature.dtype != torch.float32
            or temperature.device != self.device
            or not seeds.is_contiguous()
            or seeds.dtype != torch.int64
            or seeds.device != self.device
            or step_cols.ndim != 1
            or step_cols.shape[0] < steps
            or not step_cols.is_contiguous()
            or step_cols.dtype != torch.int32
            or step_cols.device != self.device
        ):
            return False
        return not (
            logits_cache.ndim != 3
            or logits_cache.shape[-1] < self.vocab_size
            or logits_cache.stride(-1) != 1
            or logits_cache.device != self.device
            or out_tokens.shape != (rows, steps)
            or out_tokens.dtype not in (torch.int32, torch.int64)
            or out_tokens.device != self.device
        )

    def sample_chain(
        self,
        *,
        prev: torch.Tensor,
        prev_indices: torch.Tensor | None,
        embed_storage: torch.Tensor,
        w1: torch.Tensor,
        w2: torch.Tensor,
        base_logits: torch.Tensor,
        idx_mapping: torch.Tensor,
        temperature: torch.Tensor,
        seeds: torch.Tensor,
        sample_pos: torch.Tensor,
        step_cols: torch.Tensor,
        logits_cache: torch.Tensor,
        out_tokens: torch.Tensor,
        save_embeds: bool,
        use_fp64: bool = False,
    ) -> bool:
        """Run the entire multi-step DSpark Markov chain in a single fused launch."""
        if use_fp64 or not self.can_run_chain(
            prev=prev,
            prev_indices=prev_indices,
            embed_storage=embed_storage,
            w1=w1,
            w2=w2,
            base_logits=base_logits,
            idx_mapping=idx_mapping,
            temperature=temperature,
            seeds=seeds,
            sample_pos=sample_pos,
            step_cols=step_cols,
            logits_cache=logits_cache,
            out_tokens=out_tokens,
            save_embeds=save_embeds,
        ):
            return False

        rows, steps, _ = base_logits.shape
        chunk_cap = max_chunk_rows(self.rank)
        executors: list[tuple[int, int, Any]] = []
        for start in range(0, rows, chunk_cap):
            chunk_rows = min(chunk_cap, rows - start)
            m_cap = select_m_cap(chunk_rows, self.rank)
            key = self.compile_key(
                m_cap=m_cap,
                num_steps=steps,
                use_anchor_gather=True,
                save_embeds=save_embeds,
                logits_dtype=base_logits.dtype,
                cache_dtype=logits_cache.dtype,
                idx_dtype=idx_mapping.dtype,
                out_dtype=out_tokens.dtype,
            )
            if key is None:
                return False
            exe = self.kernel.executor(key)
            if exe is None:
                return False
            executors.append((start, chunk_rows, exe))

        p_max, p_idx, win_tok, sync_flags, dummy_i32 = self._workspaces()
        prev_i32 = _as_low_i32_1d(prev)
        prev_idx_all = _as_low_i32_1d(prev_indices) if prev_indices is not None else dummy_i32
        has_prev_idx = 1 if prev_indices is not None else 0
        cols_slice = step_cols[:steps]
        # Avoid zero stride on axis 1 when `embed_storage` uses `.expand(-1, steps, -1)` without confidence head.
        out_embeds_all = embed_storage if save_embeds else embed_storage[:, :1, :]
        in_embed_dummy = out_embeds_all[:, 0, :]

        for start, chunk_rows, exe in executors:
            end = start + chunk_rows
            chunk_prev = prev_i32 if prev_indices is not None else prev_i32[start:end]
            chunk_prev_idx = prev_idx_all[start:end] if prev_indices is not None else dummy_i32
            exe(
                chunk_prev,
                chunk_prev_idx,
                has_prev_idx,
                in_embed_dummy,
                out_embeds_all[start:end],
                w1,
                w2,
                base_logits[start:end],
                idx_mapping[start:end],
                temperature,
                seeds,
                sample_pos[start:end],
                cols_slice,
                logits_cache,
                out_tokens[start:end],
                p_max,
                p_idx,
                win_tok,
                sync_flags,
            )
        return True

    def can_run(
        self,
        *,
        embed_storage: torch.Tensor,
        w2: torch.Tensor,
        base_logits: torch.Tensor,
        idx_mapping: torch.Tensor,
        temperature: torch.Tensor,
        seeds: torch.Tensor,
        sample_pos: torch.Tensor,
        logits_cache: torch.Tensor,
        cache_col: torch.Tensor,
        tokens: torch.Tensor,
        w1: torch.Tensor | None = None,
        next_embed: torch.Tensor | None = None,
    ) -> bool:
        min_tokens = get_dspark_cv_min_tokens()
        rows = base_logits.shape[0] if base_logits.ndim == 2 else -1
        if min_tokens <= 0 or rows < min_tokens or rows <= 0 or rows > self.max_num_reqs:
            return False
        if (
            embed_storage.ndim != 2
            or embed_storage.shape[0] < align_embed_rows(rows)
            or embed_storage.shape[1] != self.rank
            or embed_storage.stride(-1) != 1
            or embed_storage.dtype != self.embed_dtype
            or embed_storage.device != self.device
        ):
            return False
        if (
            w2.ndim != 2
            or w2.shape[0] < self.vocab_size
            or w2.shape[1] != self.rank
            or not w2.is_contiguous()
            or w2.dtype != self.embed_dtype
            or w2.device != self.device
        ):
            return False
        if (
            base_logits.shape != (rows, self.vocab_size)
            or base_logits.stride(-1) != 1
            or base_logits.device != self.device
        ):
            return False
        if (
            idx_mapping.ndim != 1
            or idx_mapping.shape[0] != rows
            or idx_mapping.dtype not in (torch.int32, torch.int64)
            or idx_mapping.device != self.device
            or sample_pos.ndim != 1
            or sample_pos.shape[0] != rows
            or sample_pos.dtype != torch.int64
            or sample_pos.device != self.device
            or not temperature.is_contiguous()
            or temperature.dtype != torch.float32
            or temperature.device != self.device
            or not seeds.is_contiguous()
            or seeds.dtype != torch.int64
            or seeds.device != self.device
        ):
            return False
        if (
            logits_cache.ndim != 3
            or logits_cache.shape[-1] < self.vocab_size
            or logits_cache.stride(-1) != 1
            or logits_cache.device != self.device
            or cache_col.numel() != 1
            or cache_col.dtype != torch.int32
            or cache_col.device != self.device
        ):
            return False
        if (
            tokens.ndim != 1
            or tokens.shape[0] != rows
            or tokens.dtype not in (torch.int32, torch.int64)
            or tokens.device != self.device
        ):
            return False
        if next_embed is not None:
            if (
                w1 is None
                or w1.ndim != 2
                or w1.shape[0] < self.vocab_size
                or w1.shape[1] != self.rank
                or not w1.is_contiguous()
                or w1.dtype != self.embed_dtype
                or w1.device != self.device
                or next_embed.ndim != 2
                or next_embed.shape != (rows, self.rank)
                or next_embed.stride(-1) != 1
                or next_embed.dtype != self.embed_dtype
                or next_embed.device != self.device
            ):
                return False
        return True

    def prepare_and_sample(
        self,
        *,
        embed_storage: torch.Tensor,
        w2: torch.Tensor,
        base_logits: torch.Tensor,
        idx_mapping: torch.Tensor,
        temperature: torch.Tensor,
        seeds: torch.Tensor,
        sample_pos: torch.Tensor,
        logits_cache: torch.Tensor,
        cache_col: torch.Tensor,
        use_fp64: bool,
        tokens: torch.Tensor,
        w1: torch.Tensor | None = None,
        next_embed: torch.Tensor | None = None,
    ) -> bool:
        """Run single-step fused TileLang CV SIMD Gumbel-Max sampling (no Triton Stage 2)."""
        if use_fp64 or not self.can_run(
            embed_storage=embed_storage,
            w2=w2,
            base_logits=base_logits,
            idx_mapping=idx_mapping,
            temperature=temperature,
            seeds=seeds,
            sample_pos=sample_pos,
            logits_cache=logits_cache,
            cache_col=cache_col,
            tokens=tokens,
            w1=w1,
            next_embed=next_embed,
        ):
            return False

        rows = base_logits.shape[0]
        save_next = next_embed is not None
        w1_tensor = w1 if w1 is not None else w2

        chunk_cap = max_chunk_rows(self.rank)
        executors: list[tuple[int, int, int, Any]] = []
        for start in range(0, rows, chunk_cap):
            chunk_rows = min(chunk_cap, rows - start)
            m_cap = select_m_cap(chunk_rows, self.rank)
            key = self.compile_key(
                m_cap=m_cap,
                num_steps=1,
                use_anchor_gather=False,
                save_embeds=save_next,
                logits_dtype=base_logits.dtype,
                cache_dtype=logits_cache.dtype,
                idx_dtype=idx_mapping.dtype,
                out_dtype=tokens.dtype,
            )
            if key is None:
                return False
            exe = self.kernel.executor(key)
            if exe is None:
                return False
            executors.append((start, chunk_rows, m_cap, exe))

        p_max, p_idx, win_tok, sync_flags, dummy_i32 = self._workspaces()
        col_1d = cache_col.reshape(1)
        out_embeds_all = next_embed.unsqueeze(1) if save_next else embed_storage[:rows].unsqueeze(1)

        for start, chunk_rows, m_cap, exe in executors:
            end = start + chunk_rows
            padded_end = min(embed_storage.shape[0], start + align_embed_rows(chunk_rows))
            exe(
                dummy_i32,
                dummy_i32,
                0,
                embed_storage[start:padded_end],
                out_embeds_all[start:end],
                w1_tensor,
                w2,
                base_logits[start:end].unsqueeze(1),
                idx_mapping[start:end].unsqueeze(1),
                temperature,
                seeds,
                sample_pos[start:end].unsqueeze(1),
                col_1d,
                logits_cache,
                tokens[start:end].unsqueeze(1),
                p_max,
                p_idx,
                win_tok,
                sync_flags,
            )
        return True
