# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Single-operator and multi-step accuracy tests for decoupled DSpark Markov sampling."""

import gc
from types import SimpleNamespace

import pytest
import torch
import torch_npu  # noqa: F401
from vllm.triton_utils import triton

from vllm_ascend.device.device_config import get_ascend_device_type
from vllm_ascend.device.hardware import AscendDeviceType
from vllm_ascend.ops.triton.sample.categorical_sample import (
    _COARSE_BLOCK_SIZE,
    _FINE_BLOCK_SIZE,
    _NUM_FINE_BLOCKS,
    _get_vectorcore_num,
    categorical_sample,
)
from vllm_ascend.ops.triton.spec_decode.dspark_markov_sample import (
    DSparkStep,
    _dspark_prepare_mass_kernel,
    dspark_markov_sample,
    dspark_sample_from_prepared_mass,
)
from vllm_ascend.ops.triton.triton_utils import init_device_properties_triton

DEVICE = "npu"
SUPPORTED_DTYPES = [torch.float32, torch.float16, torch.bfloat16]

pytestmark = pytest.mark.skipif(
    get_ascend_device_type() not in (AscendDeviceType.A2, AscendDeviceType.A3, AscendDeviceType.A5),
    reason="Requires Ascend A2/A3/A5",
)


@pytest.fixture(scope="module", autouse=True)
def _npu_env():
    init_device_properties_triton()
    yield
    torch.npu.synchronize()
    gc.collect()
    torch.npu.empty_cache()
    torch.npu.reset_peak_memory_stats()


def _seed_and_pos(num_tokens: int, num_reqs: int) -> tuple[torch.Tensor, torch.Tensor]:
    seed = torch.arange(num_reqs, dtype=torch.int64, device=DEVICE) * 104729 + 17
    pos = torch.arange(num_tokens, dtype=torch.int64, device=DEVICE) + 23
    return seed, pos


@pytest.mark.parametrize("dtype", SUPPORTED_DTYPES)
def test_dspark_markov_sample_matches_generic_categorical_sample(dtype):
    """Fused DSpark Markov bias sampling must match generic `categorical_sample(logits + bias)` bit-exact."""
    torch.manual_seed(6)
    num_tokens, vocab_size = 32, 8192 + 113
    logits = torch.randn(num_tokens, 3, vocab_size, dtype=dtype, device=DEVICE)[:, 1]
    bias = torch.randn(num_tokens, vocab_size, dtype=dtype, device=DEVICE)
    # Rounding to the input dtype makes the two coarse-block maxima tie.
    logits[0] = float("-inf")
    logits[0, 0] = logits[0, -1] = 1.0
    bias[0, 0] = 0.0
    bias[0, -1] = torch.finfo(dtype).eps / 4
    temperature = torch.full((num_tokens,), 0.8, device=DEVICE)
    temperature[0] = 0.0
    seed, pos = _seed_and_pos(num_tokens, num_tokens)
    idx_mapping = torch.arange(num_tokens, dtype=torch.int32, device=DEVICE)
    cache_col = torch.tensor(1, dtype=torch.int32, device=DEVICE)

    cache = torch.zeros(num_tokens, 2, vocab_size, dtype=dtype, device=DEVICE)
    expected_cache = torch.zeros_like(cache)
    expected = categorical_sample(
        logits + bias,
        idx_mapping,
        temperature,
        seed,
        pos,
        apply_temperature=True,
        is_drafting=True,
        logits_cache=expected_cache,
        logits_cache_col=cache_col,
    )
    sampled = dspark_markov_sample(
        logits,
        bias,
        idx_mapping,
        temperature,
        seed,
        pos,
        apply_temperature=True,
        is_drafting=True,
        logits_cache=cache,
        logits_cache_col=cache_col,
    )

    torch.testing.assert_close(sampled, expected, rtol=0, atol=0)
    torch.testing.assert_close(cache, expected_cache, rtol=0, atol=0)


def test_dspark_sample_from_prepared_mass_matches_full_sample():
    """Stage-2 `READ_FROM_CACHE` reload must match full two-stage `dspark_markov_sample`."""
    torch.manual_seed(11)
    num_tokens, rank, vocab_size = 16, 64, 8192 + 57
    logits = torch.randint(-4, 5, (num_tokens, vocab_size), device=DEVICE).bfloat16()
    bias = torch.randint(-2, 3, (num_tokens, vocab_size), device=DEVICE).bfloat16()
    w1 = torch.randint(-1, 2, (vocab_size, rank), device=DEVICE).bfloat16()
    temperature = torch.linspace(0.5, 1.5, num_tokens, device=DEVICE, dtype=torch.float32)
    temperature[0] = 0.0
    seed, pos = _seed_and_pos(num_tokens, num_tokens)
    idx_mapping = torch.arange(num_tokens, dtype=torch.int32, device=DEVICE)
    cache_col = torch.tensor(0, dtype=torch.int32, device=DEVICE)

    ref_cache = torch.zeros(num_tokens, 1, vocab_size, dtype=torch.bfloat16, device=DEVICE)
    ref_tokens = torch.full((num_tokens,), -1, dtype=torch.int64, device=DEVICE)
    ref_embed = torch.zeros(num_tokens, rank, dtype=torch.bfloat16, device=DEVICE)
    dspark_markov_sample(
        logits,
        bias,
        idx_mapping,
        temperature,
        seed,
        pos,
        apply_temperature=True,
        is_drafting=True,
        logits_cache=ref_cache,
        logits_cache_col=cache_col,
        dspark_step=DSparkStep(ref_tokens, w1, ref_embed),
    )

    num_blocks = triton.cdiv(vocab_size, _COARSE_BLOCK_SIZE)
    b_argmax = torch.empty(num_tokens, num_blocks, dtype=torch.int64, device=DEVICE)
    b_max = torch.empty(num_tokens, num_blocks, dtype=torch.float32, device=DEVICE)
    b_mass = torch.empty(num_tokens, num_blocks, dtype=torch.float32, device=DEVICE)
    f_mass = torch.empty(num_tokens, num_blocks, _NUM_FINE_BLOCKS, dtype=torch.float32, device=DEVICE)
    prep_cache = torch.zeros_like(ref_cache)
    num_workers = min(_get_vectorcore_num(), num_tokens * num_blocks)
    _dspark_prepare_mass_kernel[(num_workers,)](
        b_argmax,
        b_argmax.stride(0),
        b_max,
        b_max.stride(0),
        b_mass,
        b_mass.stride(0),
        f_mass,
        f_mass.stride(0),
        f_mass.stride(1),
        prep_cache,
        prep_cache.stride(0),
        prep_cache.stride(1),
        cache_col,
        logits,
        logits.stride(0),
        bias,
        bias.stride(0),
        idx_mapping,
        idx_mapping.stride(0),
        temperature,
        num_tokens,
        vocab_size,
        num_blocks,
        COARSE_BLOCK_SIZE=_COARSE_BLOCK_SIZE,
        FINE_BLOCK_SIZE=_FINE_BLOCK_SIZE,
        NUM_FINE_BLOCKS=_NUM_FINE_BLOCKS,
        APPLY_TEMPERATURE=True,
        PER_TOKEN_COL=False,
        MULTIPLIER=1.0,
        SOFT_CAP=None,
        SCATTER_DTYPE=None,
    )

    got_tokens = torch.full_like(ref_tokens, -1)
    got_embed = torch.zeros_like(ref_embed)
    dspark_sample_from_prepared_mass(
        logits=logits,
        block_argmax_workspace=b_argmax,
        block_max_workspace=b_max,
        block_mass_workspace=b_mass,
        fine_mass=f_mass,
        expanded_idx_mapping=idx_mapping,
        temperature=temperature,
        seed=seed,
        pos=pos,
        apply_temperature=True,
        is_drafting=True,
        logits_cache=prep_cache,
        logits_cache_col=cache_col,
        dspark_step=DSparkStep(got_tokens, w1, got_embed),
    )

    torch.testing.assert_close(got_tokens, ref_tokens, rtol=0, atol=0)
    torch.testing.assert_close(prep_cache, ref_cache, rtol=0, atol=0)
    torch.testing.assert_close(got_embed, ref_embed, rtol=0, atol=0)


@pytest.mark.parametrize("with_confidence", [False, True])
@torch.inference_mode()
def test_dspark_markov_chain_matches_unfused_steps(with_confidence):
    from vllm.model_executor.models.qwen3_dspark import DSparkMarkovHead

    from vllm_ascend.worker.v2.spec_decode.dspark.speculator import AscendDSparkSpeculator

    torch.manual_seed(7)
    rows, steps, rank, vocab = 4, 3, 48, 8192 + 17
    w1 = torch.randint(-1, 2, (vocab, rank), device=DEVICE).bfloat16()
    w2 = torch.randint(-1, 2, (rank, vocab), device=DEVICE).bfloat16()
    head = DSparkMarkovHead.__new__(DSparkMarkovHead)
    torch.nn.Module.__init__(head)
    head.markov_w1 = torch.nn.Embedding.from_pretrained(w1)
    model = SimpleNamespace(
        model=SimpleNamespace(markov_head=head),
        markov_bias=lambda embed: embed @ w2,
        compute_confidence=lambda _hidden, embed: embed[:, 0].float(),
        draft_id_to_target_id=None,
    )
    spec = AscendDSparkSpeculator.__new__(AscendDSparkSpeculator)
    spec.model = model
    spec.max_num_reqs, spec.num_speculative_steps, spec.vocab_size = rows + 2, steps, vocab
    spec.use_draft_logits = True
    spec.use_confidence_head = with_confidence
    spec.use_fp64_gumbel = spec.use_acceptance_estimator = False
    spec.draft_watermarker = spec._draft_topk = spec._draft_scatter_buf = None
    spec._step_cols = torch.arange(steps, device=DEVICE, dtype=torch.int32)
    spec.temperature = torch.tensor([0.0, 0.8, 1.0, 1.2], device=DEVICE)
    spec.seeds, _ = _seed_and_pos(rows, rows)
    base = torch.randint(-4, 5, (rows, steps, vocab), device=DEVICE).bfloat16()
    spec.draft_logits = SimpleNamespace(values=torch.empty_like(base))
    if with_confidence:
        model.draft_id_to_target_id = torch.zeros(vocab, device=DEVICE, dtype=torch.long)
        model.output_logit_transform_params = lambda: (0.5, 4.0)
        model.apply_output_logit_transform = lambda x: 4.0 * torch.tanh(x.float() / 8.0)
        spec._draft_scatter_buf = torch.empty_like(base[:, 0])
    spec._init_markov_sampling(model)
    mapping = torch.tensor([2, 0, 3, 1], device=DEVICE)[:, None].repeat(1, steps)
    positions = torch.arange(rows * steps, device=DEVICE).view(rows, steps) + 11
    prev = torch.arange(2 * rows, dtype=torch.int32, device=DEVICE)
    indices = torch.arange(0, 2 * rows, 2, device=DEVICE)
    tokens = torch.full((rows, steps), -1, dtype=torch.long, device=DEVICE)
    confidence = spec._sample_markov_chain(base, base, prev, mapping, positions, tokens, prev_indices=indices)

    expected_cache = torch.empty_like(base)
    expected_embeds = []
    last = prev[indices]
    for i in range(steps):
        embed = head.embed(last)
        expected_embeds.append(embed)
        logits = base[:, i] + model.markov_bias(embed)
        if with_confidence:
            logits = model.apply_output_logit_transform(logits).bfloat16()
        last = categorical_sample(
            logits,
            mapping[:, i].contiguous(),
            spec.temperature,
            spec.seeds,
            positions[:, i] - 1,
            apply_temperature=True,
            is_drafting=True,
            logits_cache=expected_cache,
            logits_cache_col=spec._step_cols[i],
        )
        torch.testing.assert_close(tokens[:, i], last, rtol=0, atol=0)
    torch.testing.assert_close(spec.draft_logits.values, expected_cache, rtol=0, atol=0)
    if with_confidence:
        torch.testing.assert_close(confidence, torch.stack(expected_embeds, dim=1)[:, :, 0].float())
    else:
        assert confidence is None
