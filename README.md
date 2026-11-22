# A Study of Prefix Sharing in LLM Serving
<b>Group members:</b> Omar Dajani, Alexander Taylor, Rayhaan Ahmed, Justin Lien

## Setup

This repo is vLLM (commit `94d545a1a18e20ea8763a6760194589b8a3c9065`) with some changes. We only use the v0 engine.

```
uv venv .venv --python 3.12
source .venv/bin/activate
uv pip install -r requirements-common.txt torch==2.5.1 "transformers>=4.45.2,<4.48" pytest pytest-asyncio matplotlib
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

## Prefix sharing stats (milestone 2, task 2)

Two more things make the replay realistic, because the simulator answers almost instantly:

- GPU time: each step of the simulator waits `VLLM_SIMULATOR_DECODE_MS`, plus `VLLM_SIMULATOR_PREFILL_MS_PER_TOKEN` for every prompt token that was not in the prefix cache. We use 10 ms and 0.05 ms, about Llama-3.2-1B on one A100. Both are 0 by default.
- User think time: `--think-time` in the client is the mean number of seconds a user waits before the next turn (exponential, default 0). We use 30 s.

With `VLLM_SIMULATOR_STATS=stats.jsonl` the server writes one line per prefill (how many prompt tokens were in the cache) and one line per full block that was used (hit or computed, with the time). A block is named by a hash of its tokens and all tokens before it, like vLLM does. The client sends `X-Request-Id: conv<id>-turn<turn>` so the stats can be matched to a conversation. The stats assume chunked prefill is off, which is the default here.

`simulator_client/run_experiment.sh` starts the server, runs the client and stops the server:

```
simulator_client/run_experiment.sh experiments/task2/rate5/single_turn --rate 5 --single-turn
simulator_client/run_experiment.sh experiments/task2/rate5/multi_turn --rate 5 --think-time 30

python -m simulator_client.analyze \
    --stats experiments/task2/rate5/single_turn/stats.jsonl experiments/task2/rate5/multi_turn/stats.jsonl \
    --labels single-turn multi-turn --output-dir experiments/task2/rate5/figures
```

We ran this with `--rate 5` and `--rate 1` (conversations per second), in `experiments/task2/rate5` and `experiments/task2/rate1`. `experiments/task2/figures` compares all four runs.

`--single-turn` only sends the first turn of each conversation, so the same multi-turn trace works for both. The analysis needs `matplotlib`. It writes `summary.json` and these figures:

- `hit_fraction_cdf.png`: fraction of each prompt found in the cache
- `hits_per_block.png`: how many times each block was hit
- `reuse_gap_cdf.png`: time between two uses of the same block
- `hit_fraction_by_turn.png`: cached fraction of the prompt for each turn

`summary.json` also has blocks that were computed again after being evicted, and whether hits came from the same conversation or another one.

### Changing the cache settings

The script passes `SERVER_ARGS` on to the server, so the cache size and block size can be changed without touching the code. Use the same client options as task 2 (`--rate 1 --think-time 30`) so the results can be compared.

```
# Cache size: number of KV cache blocks (the default is 8192)
SERVER_ARGS="--num-gpu-blocks-override 16384" \
    simulator_client/run_experiment.sh experiments/task3/blocks16k --rate 1 --think-time 30

# Block size: tokens per block (the default is 16)
SERVER_ARGS="--block-size 32 --num-gpu-blocks-override 4096" \
    simulator_client/run_experiment.sh experiments/task3/bs32 --rate 1 --think-time 30
```

With Llama-3.2-1B one token of KV cache is 32 KB, so 8192 blocks of 16 tokens is 4 GB. When changing the block size, change the number of blocks too if the total memory should stay the same, like 4096 blocks of 32 tokens above.

The other settings of the script are environment variables as well: `TRACE`, `MODEL`, `PORT`, `DECODE_MS` and `PREFILL_MS_PER_TOKEN`. To run several experiments at the same time, give each one its own `PORT`.

The eviction policy can't be changed this way, vLLM only has LRU (`vllm/core/evictor.py`).

## Tests

```
VLLM_SIMULATOR=1 python -m pytest tests/simulator tests/simulator_client -v
```

The model is only used for its config and tokenizer, so the first run needs internet to download them.

## Tune Cache Parameters & Added LFU Eviction Policy (Milestone 2, Task 3)

### Changing The Eviction Policy

The vLLM prefix cache has two eviction policies:

- LRU (Least Recently Used): evicts the cached block that was accessed least recently.
- LFU (Least Frequently Used): evicts the cached block with the lowest recorded reuse count. When multiple blocks have the same reuse count, the least recently accessed block is evicted first.

LRU is the default eviction policy.

An eviction policy can be selected by using the --eviction-policy server argument.

To run an experiment using LFU:
SERVER_ARGS="--eviction-policy lfu" \
    simulator_client/run_experiment.sh experiments/task3/lfu --rate 1 --think-time 30

To explicitly use LRU:
SERVER_ARGS="--eviction-policy lru" \
    simulator_client/run_experiment.sh experiments/task3/lru --rate 1 --think-time 30

If --eviction-policy is omitted, then LRU is used by default.

The eviction policy is implemented in vllm/core/evictor.py and passed through the engine configuration, scheduler, and prefix-caching block allocator.
