# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Single-card Ascend 950 accuracy & ACLGraph replay tests for DSpark TileLang SIMD Gumbel-Max sampling."""

from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch
import torch_npu  # noqa: F401
from vllm.model_executor.warmup.jit_warmup import JitWarmupRegistry
from vllm.v1.worker.workspace import WorkspaceManager

from vllm_ascend.models.dspark_sampling import DSparkSamplingMixin
from vllm_ascend.ops.tilelang import is_ascend_tilelang_available
from vllm_ascend.ops.tilelang.dspark_markov_sampling import (
    ENV_DSPARK_CV_MIN_TOKENS,
    DSparkTileLangMarkovSampler,
    align_embed_rows,
)
from vllm_ascend.ops.triton.sample.dspark_sample import dspark_sample

pytestmark = pytest.mark.skipif(
    not is_ascend_tilelang_available(),
    reason="requires TileLang on Ascend 950",
)

DEVICE = "npu"


def _build_speculator(
    *,
    rows: int,
    steps: int,
    rank: int,
    vocab: int,
    with_transform: bool,
    greedy_only: bool = False,
):
    from vllm.model_executor.models.qwen3_dspark import DSparkMarkovHead

    from vllm_ascend.worker.v2.spec_decode.dspark.speculator import AscendDSparkSpeculator

    # Small integer weights keep Cube FP32 accumulation exact across GEMM tilings.
    w1 = torch.randint(-1, 2, (vocab, rank), device=DEVICE).bfloat16()
    w2 = torch.randint(-1, 2, (vocab, rank), device=DEVICE).bfloat16()
    head = DSparkMarkovHead.__new__(DSparkMarkovHead)
    torch.nn.Module.__init__(head)
    head.markov_w1 = torch.nn.Embedding.from_pretrained(w1)
    head.markov_w2 = SimpleNamespace(weight=w2, bias=None, quant_method=None)

    class DraftModel(DSparkSamplingMixin, SimpleNamespace):
        pass

    model = DraftModel(
        model=SimpleNamespace(markov_head=head),
        markov_bias=lambda embed: embed @ w2.T,
        compute_confidence=lambda _hidden, embed: embed[:, 0].float(),
        draft_id_to_target_id=None,
    )
    spec = AscendDSparkSpeculator.__new__(AscendDSparkSpeculator)
    spec.model = model
    spec.vllm_config = SimpleNamespace(model_config=SimpleNamespace(head_dtype=torch.bfloat16))
    spec.max_num_reqs, spec.num_speculative_steps, spec.vocab_size = rows + 3, steps, vocab
    spec.use_draft_logits = True
    spec.use_confidence_head = with_transform
    spec.use_fp64_gumbel = spec.use_acceptance_estimator = False
    spec.draft_watermarker = spec._draft_topk = spec._draft_scatter_buf = None
    spec._step_cols = torch.arange(steps, device=DEVICE, dtype=torch.int32)
    if greedy_only:
        spec.temperature = torch.zeros(spec.max_num_reqs, dtype=torch.float32, device=DEVICE)
    else:
        temps = [0.0, 0.7, 1.0, 1.3]
        spec.temperature = torch.tensor(
            [temps[i % len(temps)] for i in range(spec.max_num_reqs)],
            dtype=torch.float32,
            device=DEVICE,
        )
    spec.seeds = torch.arange(100, 100 + spec.max_num_reqs, dtype=torch.int64, device=DEVICE)
    base = (
        torch.randint(-4, 5, (rows, steps, vocab), device=DEVICE).bfloat16()
        if with_transform
        else (torch.randn(rows, steps, vocab, device=DEVICE) * 2.5).bfloat16()
    )
    spec.draft_logits = SimpleNamespace(
        values=torch.zeros(spec.max_num_reqs, steps, vocab, dtype=torch.bfloat16, device=DEVICE)
    )
    if with_transform:
        model.draft_id_to_target_id = torch.zeros(vocab, device=DEVICE, dtype=torch.long)
        model.output_logit_transform_params = lambda: (0.5, 4.0)
        model.apply_output_logit_transform = lambda x: 4.0 * torch.tanh(x.float() / 8.0)
        spec._draft_scatter_buf = torch.empty_like(base[:, 0])
    return spec, base


@pytest.mark.parametrize("rows", [1, 5, 17])
@pytest.mark.parametrize("with_transform", [False, True])
@torch.inference_mode()
def test_tilelang_cv_markov_chain_greedy_matches_triton_bit_exact(monkeypatch, rows, with_transform):
    """Greedy (temp=0) & inert-row multi-step fused Markov chain must be 100% bit-exact vs Triton."""
    import tilelang  # noqa: F401

    torch.npu.set_device(0)
    torch.manual_seed(17)
    steps, rank, vocab = 3, 64, 8192 + 113
    workspace = WorkspaceManager(torch.device("npu", 0))

    spec, base = _build_speculator(
        rows=rows,
        steps=steps,
        rank=rank,
        vocab=vocab,
        with_transform=with_transform,
        greedy_only=True,
    )
    registry = JitWarmupRegistry(None)
    with registry.activate():
        spec.model.init_markov_sampling(spec)
    assert spec.model._tilelang_sampler is not None
    bias = Mock(wraps=spec.model.markov_bias)
    monkeypatch.setattr(spec.model, "markov_bias", bias)
    registry.warmup()
    workspace.lock()

    mapping = torch.arange(rows, device=DEVICE, dtype=torch.int64)[:, None].repeat(1, steps)
    if rows > 1:
        mapping[-1] = -1
    positions = torch.arange(rows * steps, device=DEVICE, dtype=torch.int64).view(rows, steps) + 19
    prev = torch.randint(0, vocab, (2 * rows,), dtype=torch.int32, device=DEVICE)
    indices = torch.arange(0, 2 * rows, 2, device=DEVICE)

    monkeypatch.setenv(ENV_DSPARK_CV_MIN_TOKENS, "1")
    cv_tokens = torch.full((rows, steps), -1, dtype=torch.long, device=DEVICE)
    spec.draft_logits.values.zero_()
    cv_conf = spec._sample_markov_chain(base, base, prev, mapping, positions, cv_tokens, prev_indices=indices)
    bias.assert_not_called()
    cv_cache = spec.draft_logits.values.clone()

    monkeypatch.setenv(ENV_DSPARK_CV_MIN_TOKENS, "0")
    triton_tokens = torch.full((rows, steps), -1, dtype=torch.long, device=DEVICE)
    spec.draft_logits.values.zero_()
    triton_conf = spec._sample_markov_chain(base, base, prev, mapping, positions, triton_tokens, prev_indices=indices)
    assert bias.call_count == steps
    triton_cache = spec.draft_logits.values.clone()

    torch.testing.assert_close(cv_tokens, triton_tokens, rtol=0, atol=0)
    torch.testing.assert_close(cv_cache, triton_cache, rtol=0, atol=0)
    if with_transform:
        torch.testing.assert_close(cv_conf, triton_conf, rtol=0, atol=0)
    else:
        assert cv_conf is None and triton_conf is None


@pytest.mark.parametrize("rows", [5, 17])
@pytest.mark.parametrize("with_transform", [False, True])
@torch.inference_mode()
def test_tilelang_cv_markov_chain_mixed_temp_and_distribution(monkeypatch, rows, with_transform):
    """Check the first-step cache and all greedy and inactive rows against Triton at mixed temperatures."""
    import tilelang  # noqa: F401

    torch.npu.set_device(0)
    torch.manual_seed(29)
    steps, rank, vocab = 3, 64, 8192 + 113
    workspace = WorkspaceManager(torch.device("npu", 0))

    spec, base = _build_speculator(
        rows=rows,
        steps=steps,
        rank=rank,
        vocab=vocab,
        with_transform=with_transform,
        greedy_only=False,
    )
    registry = JitWarmupRegistry(None)
    with registry.activate():
        spec.model.init_markov_sampling(spec)
    assert spec.model._tilelang_sampler is not None
    bias = Mock(wraps=spec.model.markov_bias)
    monkeypatch.setattr(spec.model, "markov_bias", bias)
    registry.warmup()
    workspace.lock()

    mapping = torch.arange(rows, device=DEVICE, dtype=torch.int64)[:, None].repeat(1, steps)
    mapping[-1] = -1
    positions = torch.arange(rows * steps, device=DEVICE, dtype=torch.int64).view(rows, steps) + 19
    prev = torch.randint(0, vocab, (2 * rows,), dtype=torch.int64, device=DEVICE)
    indices = torch.arange(0, 2 * rows, 2, device=DEVICE)

    monkeypatch.setenv(ENV_DSPARK_CV_MIN_TOKENS, "1")
    cv_tokens = torch.full((rows, steps), -1, dtype=torch.long, device=DEVICE)
    spec.draft_logits.values.zero_()
    cv_conf = spec._sample_markov_chain(base, base, prev, mapping, positions, cv_tokens, prev_indices=indices)
    bias.assert_not_called()
    cv_cache = spec.draft_logits.values.clone()

    monkeypatch.setenv(ENV_DSPARK_CV_MIN_TOKENS, "0")
    triton_tokens = torch.full((rows, steps), -1, dtype=torch.long, device=DEVICE)
    spec.draft_logits.values.zero_()
    triton_conf = spec._sample_markov_chain(base, base, prev, mapping, positions, triton_tokens, prev_indices=indices)
    assert bias.call_count == steps
    triton_cache = spec.draft_logits.values.clone()

    # Step 0 draft_logits cache is 100% bit-exact across ALL rows (even T > 0) because step 0 shares anchors.
    torch.testing.assert_close(cv_cache[:, 0], triton_cache[:, 0], rtol=0, atol=0)
    if with_transform:
        torch.testing.assert_close(cv_conf[:, 0], triton_conf[:, 0], rtol=0, atol=0)

    # Greedy rows (r % 4 == 0) and inert row (r == rows - 1) are 100% bit-exact across all steps.
    for r in range(rows):
        req = int(mapping[r, 0].item())
        if req < 0:
            torch.testing.assert_close(cv_tokens[r], triton_tokens[r], rtol=0, atol=0)
        elif float(spec.temperature[req].item()) == 0.0:
            torch.testing.assert_close(cv_tokens[r], triton_tokens[r], rtol=0, atol=0)
            torch.testing.assert_close(cv_cache[req], triton_cache[req], rtol=0, atol=0)
        else:
            assert bool(((cv_tokens[r] >= 0) & (cv_tokens[r] < vocab)).all())


@torch.inference_mode()
def test_tilelang_cv_gumbel_max_softmax_distribution():
    """Empirical Gumbel-Max frequencies over 6,400 draws must match exact softmax probabilities."""
    torch.npu.set_device(0)
    rows, steps, rank, vocab = 32, 2, 64, 8192 + 113
    workspace = WorkspaceManager(torch.device("npu", 0))
    sampler = DSparkTileLangMarkovSampler(
        max_num_reqs=rows,
        vocab_size=vocab,
        rank=rank,
        embed_dtype=torch.bfloat16,
        logits_dtype=torch.bfloat16,
        cache_dtype=torch.bfloat16,
        device=torch.device("npu", 0),
        num_steps=steps,
    )
    registry = JitWarmupRegistry(None)
    with registry.activate():
        sampler.register_warmup()
    registry.warmup()
    workspace.lock()

    hot_ids = [13, 513, 2049, 6111, vocab - 3]
    hot_vals = [2.5, 2.0, 1.5, 1.0, 0.5]
    base = torch.full((rows, steps, vocab), -30.0, device=DEVICE, dtype=torch.bfloat16)
    for hid, hv in zip(hot_ids, hot_vals):
        base[:, 0, hid] = hv
    w_zero = torch.zeros(vocab, rank, device=DEVICE, dtype=torch.bfloat16)
    embeds = torch.zeros(rows, 1, rank, device=DEVICE, dtype=torch.bfloat16).expand(-1, steps, -1)
    prev = torch.zeros(rows, device=DEVICE, dtype=torch.int32)
    idx_map = torch.arange(rows, device=DEVICE, dtype=torch.int64)[:, None].repeat(1, steps)
    pos = torch.arange(rows * steps, device=DEVICE, dtype=torch.int64).view(rows, steps) + 11
    step_cols = torch.arange(steps, device=DEVICE, dtype=torch.int32)
    temp = torch.full((rows,), 0.9, device=DEVICE, dtype=torch.float32)
    cache = torch.zeros(rows, steps, vocab, device=DEVICE, dtype=torch.bfloat16)
    out = torch.zeros(rows, steps, device=DEVICE, dtype=torch.int64)

    counts = torch.zeros(len(hot_ids), dtype=torch.float64)
    for b in range(200):
        seeds = torch.arange(b * 100, b * 100 + rows, device=DEVICE, dtype=torch.int64)
        assert sampler.sample_chain(
            prev=prev,
            prev_indices=None,
            embed_storage=embeds,
            w1=w_zero,
            w2=w_zero,
            base_logits=base,
            idx_mapping=idx_map,
            temperature=temp,
            seeds=seeds,
            sample_pos=pos,
            step_cols=step_cols,
            logits_cache=cache,
            out_tokens=out,
            save_embeds=False,
        )
        s0 = out[:, 0].cpu()
        for idx, hid in enumerate(hot_ids):
            counts[idx] += float((s0 == hid).sum().item())

    emp_probs = counts / (200 * rows)
    exact_probs = torch.softmax(torch.tensor(hot_vals, dtype=torch.float64).bfloat16().double() / 0.9, dim=0)
    assert (emp_probs - exact_probs).abs().max().item() < 0.015


@torch.inference_mode()
def test_tilelang_cv_sampler_aclgraph_capture_and_replay(monkeypatch):
    """Warmed TileLang CV sampler (both single-step and multi-step chain) must capture and replay in NPUGraph."""
    import tilelang  # noqa: F401

    torch.npu.set_device(0)
    torch.manual_seed(23)
    rows, rank, vocab = 8, 64, 8192 + 33
    workspace = WorkspaceManager(torch.device("npu", 0))
    sampler = DSparkTileLangMarkovSampler(
        max_num_reqs=rows,
        vocab_size=vocab,
        rank=rank,
        embed_dtype=torch.bfloat16,
        logits_dtype=torch.bfloat16,
        cache_dtype=torch.bfloat16,
        device=torch.device("npu", 0),
    )
    spec, chain_base = _build_speculator(
        rows=rows,
        steps=3,
        rank=rank,
        vocab=vocab,
        with_transform=True,
        greedy_only=True,
    )
    registry = JitWarmupRegistry(None)
    with registry.activate():
        sampler.register_warmup()
    registry.warmup()

    registry_chain = JitWarmupRegistry(None)
    with registry_chain.activate():
        spec.model.init_markov_sampling(spec)
    assert spec.model._tilelang_sampler is not None
    registry_chain.warmup()
    bias = Mock(wraps=spec.model.markov_bias)
    monkeypatch.setattr(spec.model, "markov_bias", bias)
    workspace.lock()

    padded = align_embed_rows(rows)
    embed_storage = torch.randint(-1, 2, (padded, rank), device=DEVICE).bfloat16()
    w1 = torch.randint(-1, 2, (vocab, rank), device=DEVICE).bfloat16()
    w2 = torch.randint(-1, 2, (vocab, rank), device=DEVICE).bfloat16()
    base_logits = torch.randint(-3, 4, (rows, vocab), device=DEVICE).bfloat16()
    idx_map = torch.arange(rows, dtype=torch.int64, device=DEVICE)
    temp = torch.zeros(rows, dtype=torch.float32, device=DEVICE)
    seeds = torch.arange(rows, dtype=torch.int64, device=DEVICE)
    pos = torch.arange(rows, dtype=torch.int64, device=DEVICE) + 10
    cache = torch.zeros(rows, 1, vocab, dtype=torch.bfloat16, device=DEVICE)
    col = torch.tensor(0, dtype=torch.int32, device=DEVICE)
    out_tokens = torch.full((rows,), -1, dtype=torch.int64, device=DEVICE)
    next_embed = torch.zeros(rows, rank, dtype=torch.bfloat16, device=DEVICE)

    chain_map = torch.arange(rows, device=DEVICE, dtype=torch.int64)[:, None].repeat(1, 3)
    chain_pos = torch.arange(rows * 3, device=DEVICE, dtype=torch.int64).view(rows, 3) + 7
    chain_prev = torch.randint(0, vocab, (rows,), dtype=torch.int32, device=DEVICE)
    chain_out = torch.full((rows, 3), -1, dtype=torch.int64, device=DEVICE)

    monkeypatch.setenv(ENV_DSPARK_CV_MIN_TOKENS, "1")
    graph = torch.npu.NPUGraph()
    with torch.npu.graph(graph):
        ok = sampler.prepare_and_sample(
            embed_storage=embed_storage,
            w2=w2,
            base_logits=base_logits,
            idx_mapping=idx_map,
            temperature=temp,
            seeds=seeds,
            sample_pos=pos,
            logits_cache=cache,
            cache_col=col,
            use_fp64=False,
            tokens=out_tokens,
            w1=w1,
            next_embed=next_embed,
        )
        assert ok
        spec._sample_markov_chain(chain_base, chain_base, chain_prev, chain_map, chain_pos, chain_out)

    bias.assert_not_called()
    for scale in (1, -1):
        base_logits.mul_(scale)
        chain_base.mul_(scale)
        out_tokens.fill_(-1)
        chain_out.fill_(-1)
        cache.zero_()
        spec.draft_logits.values.zero_()
        graph.replay()
        torch.npu.synchronize()

        ref_cache = torch.zeros_like(cache)
        ref_out = torch.full_like(out_tokens, -1)
        ref_next = torch.zeros_like(next_embed)
        dspark_sample(
            base_logits,
            embed_storage[:rows] @ w2.T,
            idx_map,
            temp,
            seeds,
            pos,
            ref_cache,
            col,
            ref_out,
            w1,
            ref_next,
        )
        torch.testing.assert_close(out_tokens, ref_out, rtol=0, atol=0)
        torch.testing.assert_close(cache, ref_cache, rtol=0, atol=0)
        torch.testing.assert_close(next_embed, ref_next, rtol=0, atol=0)

        cv_chain_cache = spec.draft_logits.values.clone()
        monkeypatch.setenv(ENV_DSPARK_CV_MIN_TOKENS, "0")
        triton_chain_out = torch.full_like(chain_out, -1)
        spec.draft_logits.values.zero_()
        spec._sample_markov_chain(chain_base, chain_base, chain_prev, chain_map, chain_pos, triton_chain_out)
        torch.testing.assert_close(chain_out, triton_chain_out, rtol=0, atol=0)
        torch.testing.assert_close(cv_chain_cache, spec.draft_logits.values, rtol=0, atol=0)
        monkeypatch.setenv(ENV_DSPARK_CV_MIN_TOKENS, "1")
