# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""CPU unit tests for the Ascend 950 TileLang DSpark CV-pipelined prepare wrapper."""

from types import SimpleNamespace
from unittest.mock import MagicMock, Mock

import pytest
import torch
from vllm.v1.worker import workspace

from vllm_ascend.ops.tilelang import dspark_markov_prepare as prep


@pytest.fixture
def cpu_sampler(monkeypatch):
    monkeypatch.setattr(torch.accelerator, "empty_cache", lambda: None)
    monkeypatch.setattr(torch.npu, "get_device_properties", lambda _dev: SimpleNamespace(cube_core_num=24))
    monkeypatch.setattr(torch.npu, "current_device", lambda: 0)
    monkeypatch.setattr(torch.npu, "is_current_stream_capturing", lambda: False)
    workspace.reset_workspace_manager()
    workspace.init_workspace_manager(torch.device("cpu"))
    sampler = prep.DSparkTileLangMarkovSampler(
        max_num_reqs=12,
        vocab_size=2048 + 33,
        rank=64,
        embed_dtype=torch.bfloat16,
        logits_dtype=torch.bfloat16,
        cache_dtype=torch.bfloat16,
        device=torch.device("cpu"),
    )
    yield sampler
    workspace.reset_workspace_manager()


def _make_step_inputs(sampler: prep.DSparkTileLangMarkovSampler, rows: int = 4):
    padded = prep.align_embed_rows(sampler.max_num_reqs)
    embed_storage = torch.zeros(padded, 2, sampler.rank, dtype=torch.bfloat16)[:, 0]
    w2 = torch.zeros(sampler.vocab_size, sampler.rank, dtype=torch.bfloat16)
    base_logits = torch.zeros(rows, 2, sampler.vocab_size, dtype=torch.bfloat16)[:, 1]
    idx_mapping = torch.arange(rows, dtype=torch.int64).unsqueeze(1).repeat(1, 2)[:, 0]
    temperature = torch.full((sampler.max_num_reqs,), 0.8, dtype=torch.float32)
    seeds = torch.arange(sampler.max_num_reqs, dtype=torch.int64)
    sample_pos = torch.arange(rows * 2, dtype=torch.int64).view(rows, 2)[:, 1] + 5
    logits_cache = torch.zeros(sampler.max_num_reqs, 2, sampler.vocab_size, dtype=torch.bfloat16)
    cache_col = torch.tensor(1, dtype=torch.int32)
    dspark_step = SimpleNamespace(tokens=torch.empty(rows, dtype=torch.int64))
    return dict(
        embed_storage=embed_storage,
        w2=w2,
        base_logits=base_logits,
        idx_mapping=idx_mapping,
        temperature=temperature,
        seeds=seeds,
        sample_pos=sample_pos,
        logits_cache=logits_cache,
        cache_col=cache_col,
        use_fp64=False,
        dspark_step=dspark_step,
    )


def test_env_min_tokens_controls_dispatch_and_fallback(cpu_sampler, monkeypatch):
    inputs = _make_step_inputs(cpu_sampler, rows=4)
    executor = MagicMock()
    stage2 = MagicMock()
    monkeypatch.setattr(cpu_sampler.kernel, "executor", Mock(return_value=executor))
    monkeypatch.setattr(
        "vllm_ascend.ops.triton.spec_decode.dspark_markov_sample.dspark_sample_from_prepared_mass",
        stage2,
    )

    # Disabled via env=0 -> returns False so caller falls back to v2 native GEMM.
    monkeypatch.setenv(prep.ENV_DSPARK_CV_MIN_TOKENS, "0")
    assert not cpu_sampler.prepare_and_sample(**inputs)
    executor.assert_not_called()

    # Batch below configured threshold -> falls back cleanly.
    monkeypatch.setenv(prep.ENV_DSPARK_CV_MIN_TOKENS, "8")
    assert not cpu_sampler.prepare_and_sample(**inputs)
    executor.assert_not_called()

    # Batch meets threshold -> runs TileLang Stage 1 + Triton Stage 2.
    monkeypatch.setenv(prep.ENV_DSPARK_CV_MIN_TOKENS, "4")
    assert cpu_sampler.prepare_and_sample(**inputs)
    executor.assert_called_once()
    stage2.assert_called_once()


def test_single_compile_key_reused_across_batches_and_strides(cpu_sampler, monkeypatch):
    executor = MagicMock()
    cpu_sampler.kernel.executor = Mock(return_value=executor)
    monkeypatch.setattr(
        "vllm_ascend.ops.triton.spec_decode.dspark_markov_sample.dspark_sample_from_prepared_mass",
        MagicMock(),
    )
    for rows in (1, 5, 12):
        assert cpu_sampler.prepare_and_sample(**_make_step_inputs(cpu_sampler, rows=rows))

    keys = [call_args.args[0] for call_args in cpu_sampler.kernel.executor.call_args_list]
    assert len(keys) == 3
    assert keys[0] == keys[1] == keys[2]


def test_uncached_key_during_aclgraph_capture_falls_back_without_compiling(cpu_sampler, monkeypatch):
    monkeypatch.setattr(torch.npu, "is_current_stream_capturing", lambda: True)
    compile_spy = Mock(side_effect=AssertionError("Must not compile during capture"))
    monkeypatch.setattr(cpu_sampler.kernel, "compile", compile_spy)

    assert not cpu_sampler.prepare_and_sample(**_make_step_inputs(cpu_sampler, rows=4))
    compile_spy.assert_not_called()


def test_unrounded_fp32_transform_with_bf16_cache_falls_back(monkeypatch):
    monkeypatch.setattr(torch.accelerator, "empty_cache", lambda: None)
    monkeypatch.setattr(torch.npu, "get_device_properties", lambda _dev: SimpleNamespace(cube_core_num=24))
    workspace.reset_workspace_manager()
    workspace.init_workspace_manager(torch.device("cpu"))
    try:
        # Soft-cap without scatter_dtype produces FP32 pre-temp logits that a BF16 cache truncates.
        sampler = prep.DSparkTileLangMarkovSampler(
            max_num_reqs=8,
            vocab_size=2048,
            rank=64,
            embed_dtype=torch.bfloat16,
            logits_dtype=torch.bfloat16,
            cache_dtype=torch.bfloat16,
            device=torch.device("cpu"),
            output_multiplier=0.5,
            soft_cap=30.0,
            scatter_dtype=None,
        )
        assert not sampler.cache_holds_exact_pre_temp_logits(torch.bfloat16, torch.bfloat16)
        assert not sampler.prepare_and_sample(**_make_step_inputs(sampler, rows=4))
    finally:
        workspace.reset_workspace_manager()
