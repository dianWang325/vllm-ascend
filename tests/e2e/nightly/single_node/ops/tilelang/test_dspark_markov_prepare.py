# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Single-card Ascend 950 accuracy & ACLGraph replay tests for DSpark TileLang CV sampling."""

from types import SimpleNamespace

import pytest
import torch
import torch_npu  # noqa: F401
from vllm.model_executor.warmup.jit_warmup import JitWarmupRegistry
from vllm.v1.worker.workspace import WorkspaceManager

from vllm_ascend.device.device_config import is_950
from vllm_ascend.ops.tilelang import HAS_TILELANG
from vllm_ascend.ops.tilelang.dspark_markov_prepare import (
    ENV_DSPARK_CV_MIN_TOKENS,
    DSparkTileLangMarkovSampler,
    align_embed_rows,
)
from vllm_ascend.ops.triton.sample.categorical_sample import categorical_sample

pytestmark = pytest.mark.skipif(
    not (HAS_TILELANG and is_950()),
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

    model = SimpleNamespace(
        model=SimpleNamespace(markov_head=head),
        markov_bias=lambda embed: embed @ w2.T,
        compute_confidence=lambda _hidden, embed: embed[:, 0].float(),
        draft_id_to_target_id=None,
    )
    spec = AscendDSparkSpeculator.__new__(AscendDSparkSpeculator)
    spec.model = model
    spec.max_num_reqs, spec.num_speculative_steps, spec.vocab_size = rows + 3, steps, vocab
    spec.use_draft_logits = True
    spec.use_confidence_head = with_transform
    spec.use_fp64_gumbel = spec.use_acceptance_estimator = False
    spec.draft_watermarker = spec._draft_topk = spec._draft_scatter_buf = None
    spec._step_cols = torch.arange(steps, device=DEVICE, dtype=torch.int32)
    temps = [0.0, 0.7, 1.0, 1.3]
    spec.temperature = torch.tensor(
        [temps[i % len(temps)] for i in range(spec.max_num_reqs)],
        dtype=torch.float32,
        device=DEVICE,
    )
    spec.seeds = torch.arange(100, 100 + spec.max_num_reqs, dtype=torch.int64, device=DEVICE)
    base = torch.randint(-4, 5, (rows, steps, vocab), device=DEVICE).bfloat16()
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
def test_tilelang_cv_markov_chain_matches_v2_fallback(monkeypatch, rows, with_transform):
    """TileLang CV Stage 1 + Triton Stage 2 must match the v2 native GEMM path."""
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
    )
    registry = JitWarmupRegistry(None)
    with registry.activate():
        spec._init_markov_sampling(spec.model)
    assert spec._tilelang_markov_sampler is not None
    registry.warmup()
    workspace.lock()

    mapping = torch.arange(rows, device=DEVICE, dtype=torch.int64)[:, None].repeat(1, steps)
    if rows > 1:
        # Exercise inert padding slot (-1) handling in both stages.
        mapping[-1] = -1
    positions = torch.arange(rows * steps, device=DEVICE, dtype=torch.int64).view(rows, steps) + 19
    prev = torch.randint(0, vocab, (2 * rows,), dtype=torch.int64, device=DEVICE)
    indices = torch.arange(0, 2 * rows, 2, device=DEVICE)

    # 1) Run with TileLang CV enabled.
    monkeypatch.setenv(ENV_DSPARK_CV_MIN_TOKENS, "1")
    cv_tokens = torch.full((rows, steps), -1, dtype=torch.long, device=DEVICE)
    spec.draft_logits.values.zero_()
    cv_conf = spec._sample_markov_chain(base, base, prev, mapping, positions, cv_tokens, prev_indices=indices)
    cv_cache = spec.draft_logits.values.clone()

    # 2) Run the exact same inputs through the v2 native-GEMM fallback.
    monkeypatch.setenv(ENV_DSPARK_CV_MIN_TOKENS, "0")
    v2_tokens = torch.full((rows, steps), -1, dtype=torch.long, device=DEVICE)
    spec.draft_logits.values.zero_()
    v2_conf = spec._sample_markov_chain(base, base, prev, mapping, positions, v2_tokens, prev_indices=indices)
    v2_cache = spec.draft_logits.values.clone()

    torch.testing.assert_close(cv_tokens, v2_tokens, rtol=0, atol=0)
    torch.testing.assert_close(cv_cache, v2_cache, rtol=0, atol=0)
    if with_transform:
        torch.testing.assert_close(cv_conf, v2_conf, rtol=0, atol=0)
    else:
        assert cv_conf is None and v2_conf is None


@torch.inference_mode()
def test_tilelang_cv_sampler_aclgraph_capture_and_replay():
    """Warmed TileLang CV sampler must capture and replay cleanly in an NPUGraph."""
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
    registry = JitWarmupRegistry(None)
    with registry.activate():
        sampler.register_warmup()
    registry.warmup()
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

    from vllm_ascend.ops.triton.sample.categorical_sample import DSparkStep

    step_desc = DSparkStep(out_tokens, w1, next_embed)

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
            dspark_step=step_desc,
        )
        assert ok

    for scale in (1, -1):
        base_logits.mul_(scale)
        out_tokens.fill_(-1)
        cache.zero_()
        graph.replay()
        torch.npu.synchronize()

        ref_cache = torch.zeros_like(cache)
        ref_out = torch.full_like(out_tokens, -1)
        ref_next = torch.zeros_like(next_embed)
        categorical_sample(
            base_logits,
            idx_map,
            temp,
            seeds,
            pos,
            apply_temperature=True,
            is_drafting=True,
            logits_cache=ref_cache,
            logits_cache_col=col,
            bias=embed_storage[:rows] @ w2.T,
            dspark_step=DSparkStep(ref_out, w1, ref_next),
        )
        torch.testing.assert_close(out_tokens, ref_out, rtol=0, atol=0)
        torch.testing.assert_close(cache, ref_cache, rtol=0, atol=0)
        torch.testing.assert_close(next_embed, ref_next, rtol=0, atol=0)
