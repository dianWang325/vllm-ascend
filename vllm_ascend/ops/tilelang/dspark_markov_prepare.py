# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Ascend 950 TileLang Cube/Vector-pipelined DSpark Markov bias & mass preparation.

Fuses the per-step Markov bias projection (`embed @ markov_w2.T`) on Cube cores
with biased-logit rounding, optional output scaling/soft-capping, draft-cache
writes, and hierarchical 8K/1K probability-mass preparation on paired Vector
subcores via `T.dual_copy` L0C-to-UB streaming (no full-vocabulary `bias`
materialization in global memory).
"""

# Evaluate PrimFunc annotations in factory scope so dynamic buffer extents
# remain available to TileLang; postponed annotations lose those local names.

import os
from dataclasses import dataclass
from importlib.util import find_spec
from typing import Any

import torch
from vllm.v1.worker.workspace import current_workspace_manager

from vllm_ascend.device.device_config import is_950
from vllm_ascend.ops.tilelang import HAS_TILELANG
from vllm_ascend.ops.tilelang.ascend_jit_warmup import AscendTileLangJitKernel
from vllm_ascend.ops.triton.sample.categorical_sample import (
    _COARSE_BLOCK_SIZE as COARSE_BLOCK_SIZE,
)
from vllm_ascend.ops.triton.sample.categorical_sample import (
    _FINE_BLOCK_SIZE as FINE_BLOCK_SIZE,
)
from vllm_ascend.ops.triton.sample.categorical_sample import (
    _NUM_FINE_BLOCKS as NUM_FINE_BLOCKS,
)

TILE_M = 16
HALF_M = TILE_M // 2
MAX_SUPPORTED_RANK = 2048
ENV_DSPARK_CV_MIN_TOKENS = "VLLM_ASCEND_DSPARK_CV_MIN_TOKENS"
DEFAULT_DSPARK_CV_MIN_TOKENS = 1

_DTYPE_NAMES: dict[torch.dtype, str] = {
    torch.float16: "float16",
    torch.bfloat16: "bfloat16",
    torch.float32: "float32",
    torch.int32: "int32",
    torch.int64: "int64",
}


def get_dspark_cv_min_tokens() -> int:
    """Minimum active token rows required to dispatch the TileLang CV path.

    Set `VLLM_ASCEND_DSPARK_CV_MIN_TOKENS=0` (or negative) to disable the CV
    path and force fallback to the v2 native GEMM + Triton DSpark sampling loop.
    """
    raw = os.environ.get(ENV_DSPARK_CV_MIN_TOKENS)
    if raw is None or raw.strip() == "":
        return DEFAULT_DSPARK_CV_MIN_TOKENS
    try:
        return int(raw)
    except ValueError as exc:
        raise ValueError(f"{ENV_DSPARK_CV_MIN_TOKENS} must be an integer, got {raw!r}.") from exc


def select_step_n(rank: int) -> int:
    """Choose a 32-aligned column tile dividing 1024 so 2x W_l1 fits 512 KiB L1."""
    if rank <= 256:
        return 256
    if rank <= 512:
        return 128
    if rank <= 1024:
        return 64
    return 32


def align_embed_rows(rows: int) -> int:
    """Pad embedding storage capacity to a full `TILE_M` boundary for Cube DMA."""
    return ((rows + TILE_M - 1) // TILE_M) * TILE_M


def tilelang_dspark_cv_available() -> bool:
    """Return whether the runtime environment supports Ascend 950 TileLang."""
    return bool(HAS_TILELANG and is_950() and find_spec("tilelang.ascend") is not None)


@dataclass(frozen=True)
class DSparkMarkovPrepareCompileKey:
    """Static layout and transform specialization key for the CV prepare kernel.

    `num_rows` and row strides (`embed_stride`, `logits_stride`, `idx_stride`,
    `cache_stride_*`) are `T.dynamic` runtime inputs, so a single compiled
    executor covers all batch buckets and strided step views for one model.
    """

    vocab_size: int
    rank: int
    embed_dtype: str
    logits_dtype: str
    cache_dtype: str
    idx_dtype: str
    num_cube_cores: int
    bias_scale: float = 1.0
    output_multiplier: float = 1.0
    soft_cap: float | None = None
    scatter_dtype: str | None = None
    apply_temperature: bool = True


def _make_dspark_markov_prepare_kernel(key: DSparkMarkovPrepareCompileKey) -> Any:
    import tilelang.ascend.language as T

    vocab_size = key.vocab_size
    rank = key.rank
    step_n = select_step_n(rank)
    assert vocab_size >= FINE_BLOCK_SIZE and vocab_size >= step_n
    assert 0 < rank <= MAX_SUPPORTED_RANK and rank % 16 == 0
    assert FINE_BLOCK_SIZE % step_n == 0

    num_coarse_blocks = (vocab_size + COARSE_BLOCK_SIZE - 1) // COARSE_BLOCK_SIZE
    steps_per_fine = FINE_BLOCK_SIZE // step_n
    steps_per_coarse = COARSE_BLOCK_SIZE // step_n
    simt_threads = min(256, HALF_M * step_n)
    max_w_start = vocab_size - step_n
    round_sum_to_logits = key.logits_dtype == key.embed_dtype
    has_bias_scale = key.bias_scale != 1.0
    has_multiplier = key.output_multiplier != 1.0
    soft_cap = key.soft_cap
    scatter_dtype = key.scatter_dtype
    apply_temperature = key.apply_temperature

    num_rows = T.dynamic("num_rows")
    padded_embed_rows = T.dynamic("padded_embed_rows")
    embed_stride = T.dynamic("embed_stride")
    w2_rows = T.dynamic("w2_rows")
    logits_stride = T.dynamic("logits_stride")
    idx_stride = T.dynamic("idx_stride")
    max_reqs = T.dynamic("max_reqs")
    cache_reqs = T.dynamic("cache_reqs")
    cache_cols = T.dynamic("cache_cols")
    cache_vocab = T.dynamic("cache_vocab")
    cache_stride_0 = T.dynamic("cache_stride_0")
    cache_stride_1 = T.dynamic("cache_stride_1")

    num_m_tiles = T.ceildiv(num_rows, TILE_M)
    total_tasks = num_m_tiles * num_coarse_blocks

    @T.prim_func
    def dspark_markov_prepare(
        embed: T.StridedTensor((padded_embed_rows, rank), (embed_stride, 1), key.embed_dtype),  # type: ignore[valid-type]
        w2: T.Tensor((w2_rows, rank), key.embed_dtype),  # type: ignore[valid-type]
        base_logits: T.StridedTensor((num_rows, vocab_size), (logits_stride, 1), key.logits_dtype),  # type: ignore[valid-type]
        idx_mapping: T.StridedTensor((num_rows,), (idx_stride,), key.idx_dtype),  # type: ignore[valid-type]
        temperature: T.Tensor((max_reqs,), "float32"),  # type: ignore[valid-type]
        logits_cache: T.StridedTensor(  # type: ignore[valid-type]
            (cache_reqs, cache_cols, cache_vocab),
            (cache_stride_0, cache_stride_1, 1),
            key.cache_dtype,
        ),
        cache_col: T.Tensor((1,), "int32"),  # type: ignore[valid-type]
        block_argmax: T.Tensor((num_rows, num_coarse_blocks), "int64"),  # type: ignore[valid-type]
        block_max: T.Tensor((num_rows, num_coarse_blocks), "float32"),  # type: ignore[valid-type]
        block_mass: T.Tensor((num_rows, num_coarse_blocks), "float32"),  # type: ignore[valid-type]
        fine_mass: T.Tensor((num_rows, num_coarse_blocks, NUM_FINE_BLOCKS), "float32"),  # type: ignore[valid-type]
    ) -> None:
        with T.MixedKernel(key.num_cube_cores, sids=2) as (bx, sid):
            x_l1 = T.alloc_l1((TILE_M, rank), key.embed_dtype)
            w_l1 = T.alloc_l1((step_n, rank), key.embed_dtype)
            c_l0c = T.alloc_l0c((TILE_M, step_n), "float32")

            bias_ub = T.alloc_shared((HALF_M, step_n), "float32")
            req_ub = T.alloc_shared((HALF_M,), "int32")
            temp_ub = T.alloc_shared((HALF_M,), "float32")
            col_ub = T.alloc_shared((1,), "int32")
            fine_max_ub = T.alloc_shared((HALF_M, NUM_FINE_BLOCKS), "float32")
            fine_idx_ub = T.alloc_shared((HALF_M, NUM_FINE_BLOCKS), "float32")
            fine_sum_ub = T.alloc_shared((HALF_M, NUM_FINE_BLOCKS), "float32")

            T.annotate_buffer_versions(
                {
                    w_l1: 2,
                    c_l0c: 2,
                    bias_ub: 2,
                    req_ub: 1,
                    temp_ub: 1,
                    col_ub: 1,
                    fine_max_ub: 1,
                    fine_idx_ub: 1,
                    fine_sum_ub: 1,
                }
            )

            for task_id in T.Persistent([total_tasks], key.num_cube_cores, bx):
                m_tile = task_id // num_coarse_blocks
                coarse_idx = task_id % num_coarse_blocks
                m_base = m_tile * TILE_M
                sub_m_base = m_base + sid * HALF_M
                coarse_col_base = coarse_idx * COARSE_BLOCK_SIZE

                T.copy(embed[m_base : m_base + TILE_M, 0:rank], x_l1)

                with T.SimtVF(threads=32):
                    for r in T.Parallel(HALF_M):
                        if r == 0:
                            col_ub[0] = cache_col[0]
                        row = sub_m_base + r
                        if row < num_rows:
                            req = T.Cast("int32", idx_mapping[row])
                            req_ub[r] = req
                            temp_ub[r] = T.if_then_else(req >= 0, temperature[req], T.float32(0.0))
                        else:
                            req_ub[r] = T.int32(-1)
                            temp_ub[r] = T.float32(0.0)

                for step in T.Pipelined(
                    steps_per_coarse,
                    num_stages=2,
                    annotations={"enable_offset": True},
                ):
                    col_base = coarse_col_base + step * step_n
                    w_start = T.min(col_base, max_w_start)
                    shift = col_base - w_start

                    T.copy(w2[w_start : w_start + step_n, 0:rank], w_l1)
                    T.gemm(x_l1, w_l1, c_l0c, transpose_B=True, clear_accum=True)
                    T.dual_copy(c_l0c, bias_ub)

                    with T.SimtVF(threads=simt_threads):
                        x_frag = T.alloc_fragment((HALF_M, step_n), "float32")
                        for r, j in T.Parallel(HALF_M, step_n):
                            row = sub_m_base + r
                            vocab_col = col_base + j
                            ub_col = T.min(shift + j, step_n - 1)
                            raw_dot = bias_ub[r, ub_col]
                            if row < num_rows and vocab_col < vocab_size:
                                bias_val = T.Cast(key.embed_dtype, raw_dot)
                                if has_bias_scale:
                                    bias_val = T.Cast(
                                        key.embed_dtype,
                                        T.Cast("float32", bias_val) * T.float32(key.bias_scale),
                                    )
                                base_val = base_logits[row, vocab_col]
                                summed = T.Cast("float32", base_val) + T.Cast("float32", bias_val)
                                if round_sum_to_logits:
                                    summed = T.Cast("float32", T.Cast(key.logits_dtype, summed))
                                z = summed
                                if has_multiplier:
                                    z = z * T.float32(key.output_multiplier)
                                if soft_cap is not None:
                                    cap = T.float32(soft_cap)
                                    z = cap * (
                                        T.float32(2.0) / (T.float32(1.0) + T.exp(T.float32(-2.0) * (z / cap)))
                                        - T.float32(1.0)
                                    )
                                if scatter_dtype is not None:
                                    z = T.Cast("float32", T.Cast(scatter_dtype, z))
                                req = req_ub[r]
                                if req >= 0:
                                    logits_cache[req, col_ub[0], vocab_col] = T.Cast(key.cache_dtype, z)
                                t_val = temp_ub[r]
                                if apply_temperature:
                                    x_frag[r, j] = T.if_then_else(t_val != T.float32(0.0), z / t_val, z)
                                else:
                                    x_frag[r, j] = z
                            else:
                                x_frag[r, j] = -T.infinity("float32")

                        max_red = T.alloc_reducer((HALF_M,), "float32", op="max")
                        T.reducer_init(max_red)
                        for r, j in T.Parallel(HALF_M, step_n):
                            T.reducer_update(max_red[r], x_frag[r, j])
                        max_frag = T.alloc_fragment((HALF_M,), "float32")
                        T.finalize_reducer(max_red, max_frag)

                        idx_red = T.alloc_reducer((HALF_M,), "float32", op="min")
                        T.reducer_init(idx_red)
                        for r, j in T.Parallel(HALF_M, step_n):
                            cand = T.if_then_else(
                                x_frag[r, j] == max_frag[r],
                                T.Cast("float32", j),
                                T.float32(step_n),
                            )
                            T.reducer_update(idx_red[r], cand)
                        idx_frag = T.alloc_fragment((HALF_M,), "float32")
                        T.finalize_reducer(idx_red, idx_frag)

                        sum_red = T.alloc_reducer((HALF_M,), "float32", op="sum")
                        T.reducer_init(sum_red)
                        for r, j in T.Parallel(HALF_M, step_n):
                            row = sub_m_base + r
                            vocab_col = col_base + j
                            has_m = max_frag[r] > -T.infinity("float32")
                            safe_m = T.if_then_else(has_m, max_frag[r], T.float32(0.0))
                            w = T.if_then_else(
                                (row < num_rows)
                                and (vocab_col < vocab_size)
                                and (temp_ub[r] != T.float32(0.0))
                                and has_m,
                                T.exp(x_frag[r, j] - safe_m),
                                T.float32(0.0),
                            )
                            T.reducer_update(sum_red[r], w)
                        sum_frag = T.alloc_fragment((HALF_M,), "float32")
                        T.finalize_reducer(sum_red, sum_frag)

                        for r in T.Parallel(HALF_M):
                            f_idx = step // steps_per_fine
                            sub_idx = step % steps_per_fine
                            local_best = T.if_then_else(
                                idx_frag[r] < T.float32(step_n),
                                idx_frag[r],
                                T.float32(0.0),
                            )
                            cur_fine_offset = T.Cast("float32", sub_idx * step_n) + local_best
                            if sub_idx == 0:
                                fine_max_ub[r, f_idx] = max_frag[r]
                                fine_idx_ub[r, f_idx] = cur_fine_offset
                                fine_sum_ub[r, f_idx] = sum_frag[r]
                            else:
                                old_m = fine_max_ub[r, f_idx]
                                old_i = fine_idx_ub[r, f_idx]
                                old_s = fine_sum_ub[r, f_idx]
                                cur_m = max_frag[r]
                                new_m = T.max(old_m, cur_m)
                                new_i = T.if_then_else(cur_m > old_m, cur_fine_offset, old_i)
                                has_new = new_m > -T.infinity("float32")
                                safe_new = T.if_then_else(has_new, new_m, T.float32(0.0))
                                scaled_old = T.if_then_else(
                                    old_m > -T.infinity("float32"),
                                    old_s * T.exp(old_m - safe_new),
                                    T.float32(0.0),
                                )
                                scaled_cur = T.if_then_else(
                                    cur_m > -T.infinity("float32"),
                                    sum_frag[r] * T.exp(cur_m - safe_new),
                                    T.float32(0.0),
                                )
                                fine_max_ub[r, f_idx] = new_m
                                fine_idx_ub[r, f_idx] = new_i
                                fine_sum_ub[r, f_idx] = scaled_old + scaled_cur

                with T.SimtVF(threads=32):
                    for r in T.Parallel(HALF_M):
                        row = sub_m_base + r
                        if row < num_rows:
                            best_m = fine_max_ub[r, 0]
                            best_f = T.int32(0)
                            best_local = fine_idx_ub[r, 0]
                            for f in T.serial(NUM_FINE_BLOCKS):
                                fm = fine_max_ub[r, f]
                                if fm > best_m:
                                    best_m = fm
                                    best_f = f
                                    best_local = fine_idx_ub[r, f]
                            has_coarse_m = best_m > -T.infinity("float32")
                            safe_coarse_m = T.if_then_else(has_coarse_m, best_m, T.float32(0.0))
                            is_rand = temp_ub[r] != T.float32(0.0)
                            coarse_sum = T.float32(0.0)
                            for f in T.serial(NUM_FINE_BLOCKS):
                                fm = fine_max_ub[r, f]
                                fs = fine_sum_ub[r, f]
                                f_mass = T.if_then_else(
                                    is_rand and has_coarse_m and (fm > -T.infinity("float32")),
                                    fs * T.exp(fm - safe_coarse_m),
                                    T.float32(0.0),
                                )
                                fine_mass[row, coarse_idx, f] = f_mass
                                coarse_sum = coarse_sum + f_mass
                            global_argmax = (
                                T.Cast("int64", coarse_col_base)
                                + T.Cast("int64", best_f) * T.int64(FINE_BLOCK_SIZE)
                                + T.Cast("int64", best_local)
                            )
                            block_argmax[row, coarse_idx] = global_argmax
                            block_max[row, coarse_idx] = best_m
                            block_mass[row, coarse_idx] = coarse_sum

    return dspark_markov_prepare


class DSparkMarkovPrepareKernel(AscendTileLangJitKernel[DSparkMarkovPrepareCompileKey]):
    """Per-device JIT wrapper for the DSpark TileLang Cube/Vector prepare kernel."""

    def __init__(self, device: torch.device):
        super().__init__()
        self.device = device

    def get_warmup_keys(self, keys):
        return keys

    def warmup_inputs(self, compile_key):
        # PrimFunc compilation uses symbolic descriptors only, with no NPU allocation.
        return {}

    def compile(self, key: DSparkMarkovPrepareCompileKey) -> None:
        if key in self._compiled_cache:
            return
        import tilelang

        with torch.npu.device(self.device):
            self._check_device()
            primitive = _make_dspark_markov_prepare_kernel(key)
            self._compiled_cache[key] = tilelang.compile(
                primitive,
                target="ascend",
                execution_backend="tvm_ffi",
            )

    def executor(self, key: DSparkMarkovPrepareCompileKey):
        self._check_device()
        # Never compile inside an active ACL Graph capture; let the caller fall back to v2.
        if key not in self._compiled_cache and torch.npu.is_current_stream_capturing():
            return None
        return self._get_or_compile(key)


class DSparkTileLangMarkovSampler:
    """Persistent workspace & TileLang CV-pipelined launcher for one DSpark worker.

    Allocates the hierarchical mass workspaces through `current_workspace_manager()`
    during initialization so storage addresses stay fixed across ACL Graph capture
    and replay.
    """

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
        bias_scale: float = 1.0,
        output_multiplier: float = 1.0,
        soft_cap: float | None = None,
        scatter_dtype: torch.dtype | None = None,
        apply_temperature: bool = True,
    ):
        self.max_num_reqs = max_num_reqs
        self.vocab_size = vocab_size
        self.rank = rank
        self.num_coarse_blocks = (vocab_size + COARSE_BLOCK_SIZE - 1) // COARSE_BLOCK_SIZE
        self.embed_dtype = embed_dtype
        self.logits_dtype = logits_dtype
        self.cache_dtype = cache_dtype
        self.device = device
        self.bias_scale = float(bias_scale)
        self.output_multiplier = float(output_multiplier)
        self.soft_cap = float(soft_cap) if soft_cap is not None else None
        self.scatter_dtype = scatter_dtype
        self.apply_temperature = apply_temperature
        self.cube_cores = int(torch.npu.get_device_properties(device).cube_core_num)
        self.kernel = DSparkMarkovPrepareKernel(device)
        self._fallback_workspaces: tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor] | None = None
        # Reserve persistent workspace buffers prior to memory profiling / graph capture.
        self._workspaces()

    def compile_key(
        self,
        *,
        logits_dtype: torch.dtype | None = None,
        cache_dtype: torch.dtype | None = None,
        idx_dtype: torch.dtype = torch.int64,
    ) -> DSparkMarkovPrepareCompileKey | None:
        l_dtype = logits_dtype or self.logits_dtype
        c_dtype = cache_dtype or self.cache_dtype
        if (
            l_dtype not in _DTYPE_NAMES
            or c_dtype not in _DTYPE_NAMES
            or self.embed_dtype not in (torch.float16, torch.bfloat16)
            or idx_dtype not in (torch.int32, torch.int64)
            or (self.scatter_dtype is not None and self.scatter_dtype not in _DTYPE_NAMES)
        ):
            return None
        return DSparkMarkovPrepareCompileKey(
            vocab_size=self.vocab_size,
            rank=self.rank,
            embed_dtype=_DTYPE_NAMES[self.embed_dtype],
            logits_dtype=_DTYPE_NAMES[l_dtype],
            cache_dtype=_DTYPE_NAMES[c_dtype],
            idx_dtype=_DTYPE_NAMES[idx_dtype],
            num_cube_cores=self.cube_cores,
            bias_scale=self.bias_scale,
            output_multiplier=self.output_multiplier,
            soft_cap=self.soft_cap,
            scatter_dtype=_DTYPE_NAMES[self.scatter_dtype] if self.scatter_dtype is not None else None,
            apply_temperature=self.apply_temperature,
        )

    def register_warmup(self) -> None:
        keys = tuple(
            key
            for idx_dtype in (torch.int64, torch.int32)
            if (key := self.compile_key(idx_dtype=idx_dtype)) is not None
        )
        if keys:
            self.kernel.register_warmup(keys)

    def _allocate_workspaces(self) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        b_argmax = torch.empty(
            (self.max_num_reqs, self.num_coarse_blocks),
            dtype=torch.int64,
            device=self.device,
        )
        b_max = torch.empty(
            (self.max_num_reqs, self.num_coarse_blocks),
            dtype=torch.float32,
            device=self.device,
        )
        b_mass = torch.empty_like(b_max)
        f_mass = torch.empty(
            (self.max_num_reqs, self.num_coarse_blocks, NUM_FINE_BLOCKS),
            dtype=torch.float32,
            device=self.device,
        )
        return b_argmax, b_max, b_mass, f_mass

    def _workspaces(self) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        resource_key = (
            "ascend_dspark_tilelang_prepare_mass",
            self.device,
            self.max_num_reqs,
            self.num_coarse_blocks,
        )
        try:
            manager = current_workspace_manager()
        except AssertionError:
            if self._fallback_workspaces is None:
                self._fallback_workspaces = self._allocate_workspaces()
            return self._fallback_workspaces
        return manager.get_persistent_resource(resource_key, self._allocate_workspaces)

    def cache_holds_exact_pre_temp_logits(
        self,
        logits_dtype: torch.dtype,
        cache_dtype: torch.dtype,
    ) -> bool:
        """Whether Stage 2 can reload the winning 1K fine block from `logits_cache` losslessly."""
        if cache_dtype == torch.float32:
            return True
        if self.scatter_dtype is not None:
            return self.scatter_dtype == cache_dtype
        return (
            self.output_multiplier == 1.0 and self.soft_cap is None and logits_dtype == self.embed_dtype == cache_dtype
        )

    def can_run(
        self,
        *,
        embed_storage: torch.Tensor,
        w2: torch.Tensor,
        base_logits: torch.Tensor,
        idx_mapping: torch.Tensor,
        temperature: torch.Tensor,
        logits_cache: torch.Tensor,
        cache_col: torch.Tensor,
    ) -> bool:
        min_tokens = get_dspark_cv_min_tokens()
        rows = base_logits.shape[0]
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
            or idx_mapping.device != self.device
            or not temperature.is_contiguous()
            or temperature.dtype != torch.float32
            or temperature.device != self.device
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
        return self.cache_holds_exact_pre_temp_logits(base_logits.dtype, logits_cache.dtype)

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
        dspark_step: Any,
    ) -> bool:
        """Run TileLang CV Stage 1 + Triton DSpark Stage 2. Return False to fall back to v2."""
        if use_fp64 or not self.can_run(
            embed_storage=embed_storage,
            w2=w2,
            base_logits=base_logits,
            idx_mapping=idx_mapping,
            temperature=temperature,
            logits_cache=logits_cache,
            cache_col=cache_col,
        ):
            return False

        key = self.compile_key(
            logits_dtype=base_logits.dtype,
            cache_dtype=logits_cache.dtype,
            idx_dtype=idx_mapping.dtype,
        )
        if key is None:
            return False

        executor = self.kernel.executor(key)
        if executor is None:
            return False

        rows = base_logits.shape[0]
        padded_rows = align_embed_rows(rows)
        b_argmax_full, b_max_full, b_mass_full, f_mass_full = self._workspaces()
        b_argmax = b_argmax_full[:rows]
        b_max = b_max_full[:rows]
        b_mass = b_mass_full[:rows]
        f_mass = f_mass_full[:rows]
        col_1d = cache_col.reshape(1)

        executor(
            embed_storage[:padded_rows],
            w2,
            base_logits,
            idx_mapping,
            temperature,
            logits_cache,
            col_1d,
            b_argmax,
            b_max,
            b_mass,
            f_mass,
        )

        from vllm_ascend.ops.triton.spec_decode.dspark_markov_sample import dspark_sample_from_prepared_mass

        dspark_sample_from_prepared_mass(
            logits=base_logits,
            block_argmax_workspace=b_argmax,
            block_max_workspace=b_max,
            block_mass_workspace=b_mass,
            fine_mass=f_mass,
            expanded_idx_mapping=idx_mapping,
            temperature=temperature,
            seed=seeds,
            pos=sample_pos,
            apply_temperature=self.apply_temperature,
            is_drafting=True,
            logits_cache=logits_cache,
            logits_cache_col=cache_col,
            dspark_step=dspark_step,
        )
        return True
