# A Study of Prefix Sharing in LLM Serving
<b>Group members:</b> Omar Dajani, Alexander Taylor, Rayhaan Ahmed, Justin Lien

## Setup

This repo is vLLM (commit `94d545a1a18e20ea8763a6760194589b8a3c9065`) with some changes. We only use the v0 engine.

```
uv venv .venv --python 3.12
source .venv/bin/activate
uv pip install -r requirements-common.txt torch==2.5.1 "transformers>=4.45.2,<4.48" pytest pytest-asyncio
VLLM_TARGET_DEVICE=empty uv pip install --no-deps -e .
```

`VLLM_TARGET_DEVICE=empty` skips building the GPU kernels, we don't need them because the GPU is not used.

## Simulator (milestone 1)

With `VLLM_SIMULATOR=1`, vLLM does not run the model on a GPU. The scheduler, continuous batching and prefix caching still run as normal, but the output tokens are read from a trace file (`vllm/simulator.py`, `vllm/executor/simulator_executor.py`).

The trace is a json file with a list of requests:

```
[{"prompt_token_ids": [2, 100, 200], "output_token_ids": [11, 22, 33]}]
```

Start the online server:

```
VLLM_SIMULATOR=1 VLLM_SIMULATOR_TRACE=trace.json python -m vllm.entrypoints.openai.api_server \
    --model facebook/opt-125m --enable-prefix-caching
```

A prompt that is not in the trace gets 16 filler tokens back.

## Tests

```
VLLM_SIMULATOR=1 python -m pytest tests/simulator -v
```

The model is only used for its config and tokenizer, so the first run needs internet to download them.
