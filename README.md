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

The eviction policy is a server argument too, see [Changing the eviction policy](#changing-the-eviction-policy).

## Tests

```
VLLM_SIMULATOR=1 python -m pytest tests/simulator tests/simulator_client tests/core/test_evictor.py -v
```

The model is only used for its config and tokenizer, so the first run needs internet to download them.

## Eviction policies (milestone 2, task 3)

### Changing the eviction policy

vLLM only had LRU, we added LFU and FIFO (`vllm/core/evictor.py`). Choose one with `--eviction-policy` (`lru`, `lfu` or `fifo`, the default is `lru`):

- LRU (least recently used): evicts the block that was used the longest time ago.
- LFU (least frequently used): evicts the block with the fewest cache hits. A block's hit count goes back to 0 when it is evicted. Ties go to the least recently used block.
- FIFO (first in, first out): evicts the block that was added to the cache first, and ignores hits. A block is added when the request that computed it finishes.

When several blocks tie, all three evict the last block of a sequence first. Evicting the first one would make the rest of the sequence useless, because a prefix match stops at the first missing block.

```
SERVER_ARGS="--eviction-policy lfu --swap-space 0" \
    simulator_client/run_experiment.sh experiments/task3/lfu --rate 1 --think-time 30

SERVER_ARGS="--eviction-policy fifo --swap-space 0" \
    simulator_client/run_experiment.sh experiments/task3/fifo --rate 1 --think-time 30
```

`--swap-space 0` stops vLLM from reserving 4 GB of CPU memory for swapping, which we don't use. Without it, a few servers at the same time can run out of memory.

`experiments/task3/lru` and `experiments/task3/fifo` are older runs, not part of the sweep below. They used 16384 blocks, and the FIFO run used an older FIFO that evicted the first block of a sequence first.

### Running all of task 3

`simulator_client/sweep.py` runs every cache size, eviction policy and block size we compare, three at a time, into `experiments/task3/<name>`. A run whose `results.json` exists is skipped, so it can be stopped and started again.

```
python -m simulator_client.sweep --list
python -m simulator_client.sweep
python -m simulator_client.plot_sweep
```

The runs use the task 2 settings (`--rate 1 --think-time 30`, 10 ms per step, 0.05 ms per prompt token) with every time divided by `--time-scale` (4 by default), so a run takes about 7 minutes instead of 27. The cache only depends on the order of the requests, which stays the same. We checked this with 8192 blocks and LRU (`experiments/time_compression`): the token hit rate was 71.1% instead of 71.4%, the median reuse gap 19.2 s instead of 19.1 s (scaled back), and the latency 5% higher, because the server's own overhead is not scaled. So compare latencies only between runs with the same time scale. Each run's settings are in its `config.json`.

`plot_sweep.py` writes the figures and `sweep_summary.json` to `experiments/task3/figures`, with times scaled back to real seconds. `infinite_cache_hit_rate` is the hit rate if nothing was ever evicted (84% for this trace), the most any policy could get.

## Qwen-Bailian traces (milestone 3)

Milestone 3 uses the [Qwen-Bailian traces](https://github.com/alibaba-edu/qwen-bailian-usagetraces-anon): two hours of real requests to Qwen on Aliyun Bailian, one file per kind of workload:

| Name | Workload |
| --- | --- |
| `traceA` | chat for consumers (text, search, image) |
| `traceB` | API requests from businesses |
| `thinking` | reasoning, long outputs |
| `coder` | code generation |

The files are in Git LFS, download them outside this repo:

```
for f in qwen_traceA_blksz_16 qwen_traceB_blksz_16 qwen_thinking_blksz_16 qwen_coder_blksz_16; do
    curl -L -o $f.jsonl https://media.githubusercontent.com/media/alibaba-edu/qwen-bailian-usagetraces-anon/main/$f.jsonl
done
```

A request has a timestamp, its lengths, the request it continues (`parent_chat_id`) and one hash per 16 prompt tokens, but not the tokens. `simulator_client/convert_bailian.py` turns every hash into 16 made-up tokens, the same ones every time, so vLLM sees the same prefix sharing as with the real prompts. Keep the block size at 16 so the blocks line up. The tokens also depend on `--name`, because the hashes of each file start at 0.

```
python -m simulator_client.convert_bailian --input qwen_coder_blksz_16.jsonl \
    --output traces/coder.json --name coder --start 1800 --duration 1200 --sample 0.15
```

`simulator_client/make_bailian_traces.sh` downloads the four files to `traces/bailian_raw` and makes the four traces we use in `traces/` (minutes 30 to 50, about 5000 prompt tokens/s each).

`--start` and `--duration` pick a part of the two hours (in seconds), `--sample` keeps that fraction of the conversations, so the trace isn't too big or too busy for the simulator. Requests with a prompt longer than `--max-prompt-len` (32768) are left out.

Requests that continue each other are one conversation. The client sends each turn at its `send_time`, but not before the previous response arrived. `--time-scale` divides the send times, like the other times in the sweep. Some prompts are long, so start the server with `MAX_MODEL_LEN=32768`.

The outputs are made-up tokens too. That's fine: in these traces the next turn shares the full blocks of the previous prompt, never the blocks of the previous output.

We checked the conversion with 65536 blocks: the hit rate vLLM got (40.9% for traceA, 47.4% for traceB) is what an LRU cache of that size gets on the trace (40.8%, 47.4%).

### Task 1: the best eviction policy for each workload

Each workload with LRU, LFU and FIFO, 8192 blocks of 16 tokens. At that size every workload is far below the hit rate of an infinite cache, so the policy matters.

```
simulator_client/make_bailian_traces.sh
python -m simulator_client.sweep --experiment m3_task1 --trace-dir traces
python -m simulator_client.plot_workloads
```

The runs go to `experiments/m3_task1/<workload>_<policy>`, the figures to `experiments/m3_task1/figures`. Besides the hit rates, `plot_workloads.py` describes each workload from its LRU run: the time between two uses of a block, how many times blocks are used, and how many reuses come from the same conversation. These count every use of a block, hit or not, so they don't depend on the policy.

### Task 2: an eviction policy for the mixed workload

`simulator_client/make_mixed_trace.py` mixes the four Bailian traces and ShareGPT into `traces/mixed.json`, with the workload's name in every entry. The client puts it in the request id (`traceB-conv12-turn0`). ShareGPT's start times and think times are drawn once and written into the trace, so every run sends the same requests.

```
python -m simulator_client.make_mixed_trace --output traces/mixed.json \
    --sample 0.25 --sample-of thinking=0.5 --rate 0.4
python -m simulator_client.sweep --experiment m3_task2 --trace-dir traces
python -m simulator_client.plot_mixed --offline experiments/m3_task2/offline.json
```

That's about 4700 prompt tokens/s, like one workload in task 1. With twice that, the runs at 4x speed queued hundreds of requests: each engine step also takes about 7 ms of the server's own work, which `--time-scale` doesn't shorten, so at high load the server is slower than the simulated GPU. At this load nothing queues at 8192 blocks and more, and 2x speed gave the same hit rates (35.3% vs 35.0% with LRU and 16384 blocks). At 4096 blocks the running requests fill the cache and requests queue, so treat that size with care.

The new policy is `--eviction-policy wahc`, workload-aware hyperbolic caching (`WorkloadAwareHyperbolicEvictor` in `vllm/core/evictor.py`):

- A block that has been reused is worth `reuses / age`, as in hyperbolic caching (Blankstein et al., USENIX ATC 2017): a block used many times stays through a quiet spell, a block nobody uses any more slowly loses its value.
- A block not reused yet is worth `p / (age + H)`, from its workload: `p` is the share of the workload's new blocks that are ever used again, `H` its typical time between two uses of a block. New blocks of a workload whose blocks are rarely used again, or only after a long time, go first.
- `p` and `H` are learned while serving, from every use, also of blocks that were already evicted: a bounded history of content hashes remembers each block's uses.
- An eviction looks at 64 random evictable blocks and drops the one worth the least.

`VLLM_WORKLOAD_GROUPING` sets how the server tells the workload of a request (`vllm/core/workload.py`): `label` (default) reads it from the request id, `prefix` groups requests that start with the same 16 tokens, `none` puts all requests in one group.

`simulator_client/offline_cache.py` replays a trace against a model of the cache in seconds, which is how the policy was designed. It also has Belady (the best possible, using the future), plain hyperbolic caching and the earlier tries (`walfu`). It leaves out that running requests hold their blocks, so it gets higher hit rates than vLLM when the cache is small (29.6% vs 25.9% for wahc at 8192 blocks, 37.8% for both at 16384).
