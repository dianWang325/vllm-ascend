# DSpark persistent Markov sampling

## Description

On Ascend 950, `DSparkSamplingMixin.sample_markov_chain` calls
`DSparkTileLangMarkovSampler.sample_chain` before gathering anchors.
Each request chunk runs all draft steps in one mixed Cube/Vector kernel.
Cube projects Markov embeddings through the replicated output weight.
Vector applies the bias and output transform, writes pre-temperature
logits to the cache and selects a token by Gumbel-Max or greedy argmax.
The selected token supplies the next embedding on device.

## Parameters

| Input or output | Shape | Role |
| --- | --- | --- |
| `prev`, optional `prev_indices` | One-dimensional | Token IDs and optional anchor offsets |
| `w1`, `w2` | [vocabulary or padded vocabulary, rank] | Replicated embedding and projection weights |
| `base_logits` | [rows, steps, vocabulary] | Draft logits before the Markov bias |
| `idx_mapping`, `sample_pos` | [rows, steps] | Request indices and predicted positions |
| `temperature`, `seeds` | [requests] | Per-request temperature and random seed |
| `step_cols` | [steps] | Draft cache columns |
| `logits_cache` | [requests, steps, cache vocabulary] | Pre-temperature logits written for valid requests |
| `out_tokens` | [rows, steps] | Sampled token IDs |
| `embed_storage` | [rows, steps, rank] | Per-step inputs retained when confidence scoring is enabled |

## Constraints

The projection requires contiguous, unquantized FP16 or BF16 weights,
a rank divisible by 16 up to 1024, and a vocabulary of at least 1024.
The sampler registers its shape buckets during draft model loading and
keeps workspaces for the lifetime of the model. All chunks must have an
executable before any output is written. An uncached key during graph
capture makes the entire chain fall back to the Triton loop.

`VLLM_ASCEND_DSPARK_CV_MIN_TOKENS` defaults to 1 and applies to the
number of request rows. A nonpositive value disables the TileLang path.

## Origin and Differences

The Triton path performs a separate projection and categorical sample
per step. Persistent Gumbel-Max uses a different random draw sequence.
The upstream caller computes confidence from returned embeddings and
runs its original loop only if the model hook returns `None`.

## Test Cases

The CPU tests cover dispatch, shape buckets and capture fallback.
The Ascend 950 tests cover greedy token IDs, cache writes, confidence,
sampling frequencies and graph replay.

## Example

Run the single-card cases on Ascend 950 with TileLang installed.

```bash
pytest -sv tests/e2e/pull_request/ops/tilelang/test_dspark_markov_sampling.py
```
