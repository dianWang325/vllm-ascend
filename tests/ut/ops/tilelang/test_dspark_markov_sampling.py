# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""CPU unit tests for the Ascend 950 TileLang DSpark fused SIMD Gumbel-Max sampler."""

from types import SimpleNamespace
from unittest.mock import MagicMock, Mock

import pytest
import torch
from vllm.v1.worker import workspace

from vllm_ascend.ops.tilelang import dspark_markov_sampling as prep


@pytest.fixture
def cpu_sampler(monkeypatch):
    monkeypatch.setattr(torch.accelerator, "empty_cache", lambda: None)
    monkeypatch.setattr(torch.npu, "get_device_properties", lambda _dev: SimpleNamespace(cube_core_num=32))
    monkeypatch.setattr(torch.npu, "current_device", lambda: 0)
    monkeypatch.setattr(torch.npu, "is_current_stream_capturing", lambda: False)
    workspace.reset_workspace_manager()
    workspace.init_workspace_manager(torch.device("cpu"))
    sampler = prep.DSparkTileLangMarkovSampler(
        max_num_reqs=32,
        vocab_size=2048 + 33,
        rank=64,
        embed_dtype=torch.bfloat16,
        logits_dtype=torch.bfloat16,
        cache_dtype=torch.bfloat16,
        device=torch.device("cpu"),
        num_steps=3,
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
        tokens=torch.empty(rows, dtype=torch.int64),
    )


def _make_chain_inputs(sampler: prep.DSparkTileLangMarkovSampler, rows: int = 4, steps: int = 3):
    padded = prep.align_embed_rows(sampler.max_num_reqs)
    prev = torch.arange(rows * 2, dtype=torch.int32)
    prev_indices = torch.arange(0, rows * 2, 2, dtype=torch.int64)
    embed_storage = torch.zeros(padded, 1, sampler.rank, dtype=torch.bfloat16).expand(-1, steps, -1)
    w1 = torch.zeros(sampler.vocab_size, sampler.rank, dtype=torch.bfloat16)
    w2 = torch.zeros(sampler.vocab_size, sampler.rank, dtype=torch.bfloat16)
    base_logits = torch.zeros(rows, steps, sampler.vocab_size, dtype=torch.bfloat16)
    idx_mapping = torch.arange(rows, dtype=torch.int64).unsqueeze(1).repeat(1, steps)
    temperature = torch.full((sampler.max_num_reqs,), 0.8, dtype=torch.float32)
    seeds = torch.arange(sampler.max_num_reqs, dtype=torch.int64)
    sample_pos = torch.arange(rows * steps, dtype=torch.int64).view(rows, steps) + 5
    step_cols = torch.arange(steps, dtype=torch.int32)
    logits_cache = torch.zeros(sampler.max_num_reqs, steps, sampler.vocab_size, dtype=torch.bfloat16)
    out_tokens = torch.empty(rows, steps, dtype=torch.int64)
    return dict(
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
        save_embeds=False,
        use_fp64=False,
    )


def test_env_min_tokens_controls_dispatch_and_fallback(cpu_sampler, monkeypatch):
    step_inputs = _make_step_inputs(cpu_sampler, rows=4)
    chain_inputs = _make_chain_inputs(cpu_sampler, rows=4)
    executor = MagicMock()
    triton_step = MagicMock()
    monkeypatch.setattr(cpu_sampler.kernel, "executor", Mock(return_value=executor))
    monkeypatch.setattr(
        "vllm_ascend.models.dspark_sampling.dspark_sample",
        triton_step,
    )

    # Disabled via env=0 -> returns False so caller falls back to the model bias GEMM.
    monkeypatch.setenv(prep.ENV_DSPARK_CV_MIN_TOKENS, "0")
    assert not cpu_sampler.prepare_and_sample(**step_inputs)
    assert not cpu_sampler.sample_chain(**chain_inputs)
    executor.assert_not_called()

    # Batch below configured threshold -> falls back cleanly.
    monkeypatch.setenv(prep.ENV_DSPARK_CV_MIN_TOKENS, "8")
    assert not cpu_sampler.prepare_and_sample(**step_inputs)
    assert not cpu_sampler.sample_chain(**chain_inputs)
    executor.assert_not_called()

    # The fused sampler never delegates to the Triton step.
    monkeypatch.setenv(prep.ENV_DSPARK_CV_MIN_TOKENS, "4")
    assert cpu_sampler.prepare_and_sample(**step_inputs)
    assert cpu_sampler.sample_chain(**chain_inputs)
    assert executor.call_count == 2
    triton_step.assert_not_called()


def test_bucketed_compile_keys_reused_across_batches_and_strides(cpu_sampler):
    executor = MagicMock()
    cpu_sampler.kernel.executor = Mock(return_value=executor)

    for rows in (1, 5, 12, 16):
        assert cpu_sampler.sample_chain(**_make_chain_inputs(cpu_sampler, rows=rows))
    keys_m16 = [call_args.args[0] for call_args in cpu_sampler.kernel.executor.call_args_list]
    assert len(keys_m16) == 4
    assert keys_m16[0] == keys_m16[1] == keys_m16[2] == keys_m16[3]
    assert keys_m16[0].m_cap == 16

    cpu_sampler.kernel.executor.reset_mock()
    for rows in (17, 24, 32):
        assert cpu_sampler.sample_chain(**_make_chain_inputs(cpu_sampler, rows=rows))
    keys_m32 = [call_args.args[0] for call_args in cpu_sampler.kernel.executor.call_args_list]
    assert len(keys_m32) == 3
    assert keys_m32[0] == keys_m32[1] == keys_m32[2]
    assert keys_m32[0].m_cap == 32


def test_uncached_key_during_aclgraph_capture_falls_back_without_compiling(cpu_sampler, monkeypatch):
    monkeypatch.setattr(torch.npu, "is_current_stream_capturing", lambda: True)
    compile_spy = Mock(side_effect=AssertionError("Must not compile during capture"))
    monkeypatch.setattr(cpu_sampler.kernel, "compile", compile_spy)

    assert not cpu_sampler.prepare_and_sample(**_make_step_inputs(cpu_sampler, rows=4))
    assert not cpu_sampler.sample_chain(**_make_chain_inputs(cpu_sampler, rows=4))
    compile_spy.assert_not_called()


def test_unrounded_fp32_transform_with_bf16_cache_supported_single_pass(monkeypatch):
    monkeypatch.setattr(torch.accelerator, "empty_cache", lambda: None)
    monkeypatch.setattr(torch.npu, "get_device_properties", lambda _dev: SimpleNamespace(cube_core_num=32))
    monkeypatch.setattr(torch.npu, "current_device", lambda: 0)
    monkeypatch.setattr(torch.npu, "is_current_stream_capturing", lambda: False)
    workspace.reset_workspace_manager()
    workspace.init_workspace_manager(torch.device("cpu"))
    try:
        # Single-pass SIMD Gumbel-Max samples directly from in-register FP32 logits without reloading BF16 cache.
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
        executor = MagicMock()
        sampler.kernel.executor = Mock(return_value=executor)
        assert sampler.cache_holds_exact_pre_temp_logits(torch.bfloat16, torch.bfloat16)
        assert sampler.prepare_and_sample(**_make_step_inputs(sampler, rows=4))
        executor.assert_called_once()
    finally:
        workspace.reset_workspace_manager()


@pytest.mark.parametrize("save_embeds", [False, True])
def test_model_hook_runs_chain_before_anchor_gather(cpu_sampler, monkeypatch, save_embeds):
    from vllm_ascend.models import dspark_sampling

    data = _make_chain_inputs(cpu_sampler)
    rows, steps, vocab = data["base_logits"].shape
    model = dspark_sampling.DSparkSamplingMixin()
    head = SimpleNamespace(
        markov_w1=SimpleNamespace(weight=data["w1"]),
        markov_w2=SimpleNamespace(weight=data["w2"]),
    )
    model.model = SimpleNamespace(markov_head=head)
    model._tilelang_sampler = cpu_sampler
    model._markov_embeds = data["embed_storage"].clone() if save_embeds else data["embed_storage"]
    model._output_transform = (1.0, None)
    model.markov_bias = Mock(return_value=data["base_logits"][:, 0])
    spec = SimpleNamespace(
        vocab_size=vocab,
        use_confidence_head=save_embeds,
        temperature=data["temperature"],
        seeds=data["seeds"],
        _step_cols=data["step_cols"],
        _draft_scatter_buf=None,
        draft_logits=SimpleNamespace(values=data["logits_cache"]),
    )
    executor = Mock()
    monkeypatch.setattr(cpu_sampler.kernel, "executor", Mock(return_value=executor))
    monkeypatch.delenv(prep.ENV_DSPARK_CV_MIN_TOKENS, raising=False)
    triton_step = Mock()
    monkeypatch.setattr(dspark_sampling, "dspark_sample", triton_step)
    gather = Mock(wraps=torch.index_select)
    monkeypatch.setattr(torch, "index_select", gather)

    def sample():
        return model.sample_markov_chain(
            spec,
            data["base_logits"],
            data["prev"],
            data["idx_mapping"],
            data["sample_pos"],
            data["out_tokens"],
            prev_indices=data["prev_indices"],
        )

    embeds = sample()
    assert embeds is not None and embeds.shape == (rows, steps, cpu_sampler.rank)
    assert embeds.data_ptr() == model._markov_embeds.data_ptr()
    executor.assert_called_once()
    gather.assert_not_called()
    model.markov_bias.assert_not_called()
    triton_step.assert_not_called()

    monkeypatch.setenv(prep.ENV_DSPARK_CV_MIN_TOKENS, str(rows + 1))
    assert sample() is not None
    executor.assert_called_once()
    gather.assert_called_once()
    assert model.markov_bias.call_count == triton_step.call_count == steps
    for i, call in enumerate(triton_step.call_args_list):
        assert call.args[8].data_ptr() == data["out_tokens"][:, i].data_ptr()
