---
license: apache-2.0
base_model: Qwen/Qwen4-35B-A3B-FP8
library_name: transformers
pipeline_tag: text-generation
language:
  - en
tags:
  - system-one
  - decision-making
  - classification
  - calibration
  - lora
  - peft
  - moe
  - fp8
  - qwen4
  - decidebench
model-index:
  - name: yev3-35b-a3b
    results:
      - task:
          type: text-classification
          name: Decision making (with worked examples)
        dataset:
          type: choyiny/decidebench
          name: DecideBench v2.0 test (450 items, with worked examples)
          split: test
          revision: v2.0
        metrics:
          - type: accuracy
            value: 90.7
            name: Accuracy
          - type: accuracy
            value: 82.7
            name: Pair accuracy
          - type: ece
            value: 0.040
            name: ECE (15 bins)
---

# yev3-35b-a3b

An open **System One** decision model on `Qwen/Qwen4-35B-A3B` (Apache-2.0). Qwen4-35B-A3B is a mixture-of-experts
model with about 35B parameters, of which about 3B are active per token. Give it a state, a question and 2–10 options,
and it returns a calibrated probability for each option from **one forward pass**. The probabilities are read from
the logits of the option letters A–J.

yev3 repeats [yev2](https://huggingface.co/choyiny/yev2-35b-a3b) exactly, with the same training rows, recipe and
hyper-parameters; only the base model changed.

The LoRA was trained on Qwen's FP8 release, `Qwen/Qwen4-35B-A3B-FP8`, because the bf16 base (113.6 GB) does not fit a
96 GB GPU for training. Every LoRA target is a bf16 layer, so the adapter is merged into those layers and the routed
experts stay in Qwen's block-wise FP8, byte for byte. The merged weights are at the repo root; the adapter is in
`adapter/`.

## Hardware

| Checkpoint | Weights | Fits on |
|---|---:|---|
| `yev3-35b-a3b` (FP8 experts, bf16 elsewhere) | 57 GB | one 80 GB GPU (H100, RTX PRO 6000) |

All 35B parameters must be in GPU memory; compute per token is that of a ~3B model. vLLM also keeps Qwen4's n-gram
embedding table in host memory (about 20 GB).

## How to serve

**vLLM (recommended).** Qwen4 MoE needs vLLM 0.36 or newer. At the time of writing that is a nightly build: the
`vllm/vllm-openai:qwen4` image, or `pip install -U vllm --extra-index-url https://wheels.vllm.ai/nightly`.

Start the engine, then put [`yev serve`](https://github.com/xyspacedev/yev) in front of it for the prompt format,
letter readout and calibration:

```bash
hf download choyiny/yev3-35b-a3b --local-dir yev3-35b-a3b

vllm serve ./yev3-35b-a3b --host 127.0.0.1 --port 8100 --served-model-name yev --dtype bfloat16 \
  --max-model-len 16385 --enable-prefix-caching --generation-config vllm \
  --logprobs-mode processed_logprobs --max-logprobs 26 --max-num-seqs 64 \
  --gpu-memory-utilization 0.85 --trust-remote-code

pip install torch tiktoken xgrammar 'yev[serve,train] @ git+https://github.com/xyspacedev/yev'
yev serve --backend vllm --model yev3-35b-a3b --calibration yev3-35b-a3b/calibration.json --model-name yev3-35b-a3b
```

- `--max-num-seqs 64` keeps the linear-attention layers' per-sequence state within memory, as for yev2.
- `--trust-remote-code` is needed because Qwen4's tokenizer is remote code. yev loads it with that flag automatically.
- The first start JIT-compiles FlashInfer kernels and can exceed vLLM's 600 s ready timeout. If it does, set
  `VLLM_ENGINE_READY_TIMEOUT_S=3600`.

**transformers (≥ 5.26):** run `yev serve --model yev3-35b-a3b --calibration yev3-35b-a3b/calibration.json` with no
sidecar, or run `python inference_example.py` for a self-contained script. `--adapter` loads the FP8 base plus the LoRA.

```bash
curl -s localhost:8000/v1/systemone -H 'content-type: application/json' -d '{
  "state": "I was charged twice. Please help.",
  "questions": {"billing": {"instructions": "Is this message about billing?", "type": "noul"}}}'
```

`yev serve` also exposes an OpenAI-compatible `/v1/chat/completions`.

## Benchmarks

| Benchmark | yev2-35b-a3b | **yev3-35b-a3b** |
|---|---:|---:|
| DecideBench v2.0 test (450), accuracy | 88.0 | **90.7** |
| DecideBench v2.0 test, pair accuracy | 78.2 | **82.7** |
| DecideBench v2.0 test, ECE | 0.058 | **0.040** |
| DecideBench v2.0 test, release-gating decisions (50) | 52 | **68** |
| DecideBench v1.0 test (400), accuracy | 97.75 | **98.0** |
| JevBench public (231), accuracy | **90.5** | 89.2 |
| DynaBench test (543), F1 | 75.9 | **76.5** |

DecideBench v2.0 test was never inspected or used for training or model selection. The 95% interval on yev3's
DecideBench v2 accuracy is 87.6–93.3.

On the DecideBench v2 leaderboard it places 8th among decision models, and 2nd among those that run on your own
hardware. Release-gating decisions, which every decision model there finds hard, rose from 52% to 68%, level with
Gemini Decision 1 and behind only Drex Max (74%).

On DecideBench v1, JevBench and DynaBench the two models are level; every difference is inside the noise. yev3 scores
98.0 on DecideBench v1 both with worked examples and zero-shot (pair accuracy 96.0). On DynaBench its precision is 90.3
and recall 66.3.

**Development set** (3,963 rows, held out from training):

| | yev2 | yev3 |
|---|---:|---:|
| Accuracy | 97.0 | 98.0 |
| Group accuracy | 93.4 | 96.9 |
| ECE | 0.017 | 0.017 |
| Same answer with options reordered | 98.9% | 98.3% |

## Speed and cost

DecideBench v2 on one NVIDIA RTX PRO 6000 Blackwell (96 GB), with a vLLM nightly (`vllm/vllm-openai:qwen4`,
`f247de7`) behind `yev serve`, 4 requests in flight.

| | p50 | p95 | Throughput | Cost per 1M decisions |
|---|---:|---:|---:|---:|
| yev3-35b-a3b | 0.43 s | 0.91 s | 8.2 req/s | $114 |
| yev2-35b-a3b (bf16, vLLM 0.31) | 0.38 s | 0.72 s | 9.7 req/s | $95 |

Cost is wall-clock GPU time at $3.36 per hour (AWS g7e.2xlarge on-demand) divided by decisions. DecideBench prompts
average about 3,300 tokens.

## Training

- **LoRA:** r 64, α 128, dropout 0.05, on the attention, linear-attention, shared-expert and hyper-connection
  projections (604 modules). The routed experts are frozen in FP8.
- **Run:** 1 epoch at learning rate 1e-4 on 80,730 rows (102.5M tokens), 3,997 steps, 19.2 h on one RTX PRO 6000.
  This is the same file as yev2 (sha256 `6caa8a15…`).
- **Calibration:** the per-type temperatures in `calibration.json` were fitted on 3,368 held-out rows.
- **Software:** Python 3.12, torch 2.14.1+cu130, transformers 5.27.1, peft 0.22.0, flash-linear-attention 0.6.1,
  causal-conv1d 1.7.0.
- **Code:** [`xyspacedev/yev`](https://github.com/xyspacedev/yev), config
  `configs/yev3/yev3-qwen4-35b-a3b-fp8.json`. The merge is `scripts/merge_lora_safetensors.py`.

## Licence

Weights: Apache-2.0. Training-data credits are in `NOTICE` and `ATTRIBUTION.json`. Recipe after Together's
["How to train your own Jev"](https://www.together.ai/blog/how-to-train-your-own-jev).
