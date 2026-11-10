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

## Client simulator (milestone 2)

The client replays the ShareGPT conversations against the server. Download the dataset from https://huggingface.co/datasets/anon8231489123/ShareGPT_Vicuna_unfiltered and keep it outside this repo. Use `ShareGPT_V3_unfiltered_cleaned_split.json`.

First turn the dataset into a trace. This applies the Llama-3.2-1B-Instruct chat template and tokenizes the prompts (`unsloth/Llama-3.2-1B-Instruct` is a copy of the model that doesn't need access approval). It only converts the first 1000 conversations by default, use `--num-conversations` to change that.

```
python -m simulator_client.convert_sharegpt --input ShareGPT_V3_unfiltered_cleaned_split.json \
    --output sharegpt_trace.json --multi-turn
```

Without `--multi-turn` only the first turn of each conversation is used. Conversations that don't start with a human message are trimmed, and ones that don't alternate between human and gpt are skipped. A conversation stops when a prompt gets longer than `--max-prompt-len` (8192 tokens).

Start the server with that trace, then run the client in another terminal:

```
VLLM_SIMULATOR=1 VLLM_SIMULATOR_TRACE=sharegpt_trace.json python -m vllm.entrypoints.openai.api_server \
    --model unsloth/Llama-3.2-1B-Instruct --enable-prefix-caching --max-model-len 8192

python -m simulator_client.client --trace sharegpt_trace.json --output results.json --rate 5
```

`--rate` is how many conversations start per second. They start at random times (poisson process). A trace entry can also have a `send_time` in seconds, which is used instead. The next turn of a conversation is sent after the response to the previous one arrives. `results.json` has the send time, latency and token counts of every request.

## Tests

```
VLLM_SIMULATOR=1 python -m pytest tests/simulator tests/simulator_client -v
```

The model is only used for its config and tokenizer, so the first run needs internet to download them.
