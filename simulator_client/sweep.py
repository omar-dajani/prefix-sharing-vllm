"""Runs a set of experiments with run_experiment.sh, a few at a time.

    python -m simulator_client.sweep                 # run all that are missing
    python -m simulator_client.sweep --list          # show the runs
    python -m simulator_client.sweep --only cache2048_lru cache2048_lfu
    python -m simulator_client.sweep --experiment m3_task1 --trace-dir traces
    python -m simulator_client.sweep --experiment m3_task2 --trace-dir traces

m2_task3 (the default) compares cache sizes, eviction policies and block
sizes on the ShareGPT trace with the task 2 settings (1 conversation/s, 30 s
think time). m3_task1 compares the eviction policies on each Qwen-Bailian
workload, TRACE_DIR/<workload>.json, sent at the times in the trace.
m3_task2 compares them and the workload-aware policy (wahc) on the mix of all
workloads, TRACE_DIR/mixed.json (see make_mixed_trace.py).

Both use 10 ms per step and 0.05 ms per prompt token. All times are divided by
--time-scale so a run takes 1/k of the time. The order of the requests stays
the same (see the README). Each run writes OUTPUT_ROOT/NAME/config.json with
the settings it used, and is skipped if its results.json already exists.
"""
import argparse
import json
import os
import queue
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor

# Task 2 settings, before scaling
RATE = 1.0
THINK_TIME = 30.0
DECODE_MS = 10.0
PREFILL_MS_PER_TOKEN = 0.05


POLICIES = ("lru", "lfu", "fifo")
# The Qwen-Bailian workloads, see convert_bailian.py
WORKLOADS = ("traceA", "traceB", "thinking", "coder")


def make_m2_task3_runs():
    """name -> (block size, number of blocks, eviction policy)."""
    runs = {}
    for num_blocks in (2048, 4096, 8192):
        for policy in POLICIES:
            runs[f"cache{num_blocks}_{policy}"] = (16, num_blocks, policy)
    # With 16384 blocks LRU is within 1% of an infinite cache, so the policy
    # hardly matters there.
    runs["cache16384_lru"] = (16, 16384, "lru")
    # Same memory as 8192 blocks of 16 tokens
    runs["bs32_cache4096_lru"] = (32, 4096, "lru")
    runs["bs64_cache2048_lru"] = (64, 2048, "lru")
    return runs


def make_m3_task1_runs():
    """name -> (workload, eviction policy). 8192 blocks of 16 tokens: every
    workload is far from its infinite-cache hit rate there."""
    return {
        f"{workload}_{policy}": (workload, policy)
        for workload in WORKLOADS for policy in POLICIES
    }


def make_m3_task2_runs():
    """name -> (eviction policy, number of blocks, workload grouping).
    8192 blocks is the main size, LRU, LFU and wahc also run at half and
    double the size."""
    runs = {}
    for policy in POLICIES + ("wahc", ):
        runs[f"cache8192_{policy}"] = (policy, 8192, "label")
    runs["cache8192_wahc_prefix"] = ("wahc", 8192, "prefix")
    # Ablation: one group for every request, so no workload information
    runs["cache8192_wahc_none"] = ("wahc", 8192, "none")
    for num_blocks in (4096, 16384):
        for policy in ("lru", "lfu", "wahc"):
            runs[f"cache{num_blocks}_{policy}"] = (policy, num_blocks,
                                                   "label")
    return runs


RUNS = make_m2_task3_runs()
EXPERIMENTS = {
    "m2_task3": (RUNS, "experiments/task3"),
    "m3_task1": (make_m3_task1_runs(), "experiments/m3_task1"),
    "m3_task2": (make_m3_task2_runs(), "experiments/m3_task2"),
}


def run_config(name, time_scale, experiment="m2_task3"):
    times = {
        "time_scale": time_scale,
        "decode_ms": DECODE_MS / time_scale,
        "prefill_ms_per_token": PREFILL_MS_PER_TOKEN / time_scale,
    }
    if experiment == "m3_task2":
        policy, num_blocks, grouping = EXPERIMENTS[experiment][0][name]
        return {
            "name": name,
            "workload": "mixed",
            "block_size": 16,
            "num_gpu_blocks": num_blocks,
            "eviction_policy": policy,
            "workload_grouping": grouping,
            "max_model_len": 32768,
            **times,
        }
    if experiment == "m3_task1":
        workload, policy = EXPERIMENTS[experiment][0][name]
        return {
            "name": name,
            "workload": workload,
            "block_size": 16,
            "num_gpu_blocks": 8192,
            "eviction_policy": policy,
            "max_model_len": 32768,
            **times,
        }
    block_size, num_blocks, policy = RUNS[name]
    return {
        "name": name,
        "workload": "sharegpt",
        "block_size": block_size,
        "num_gpu_blocks": num_blocks,
        "eviction_policy": policy,
        "max_model_len": 8192,
        "rate": RATE * time_scale,
        "think_time": THINK_TIME / time_scale,
        **times,
    }


def client_args(config):
    if config["workload"] == "sharegpt":
        return [
            "--rate",
            str(config["rate"]), "--think-time",
            str(config["think_time"])
        ]
    # The trace has the send times
    return ["--time-scale", str(config["time_scale"])]


def trace_path(config, args):
    if config["workload"] == "sharegpt":
        return args.trace
    return os.path.join(args.trace_dir, f"{config['workload']}.json")


def run_one(name, args, ports):
    config = run_config(name, args.time_scale, args.experiment)
    config["trace"] = trace_path(config, args)
    output_dir = os.path.join(args.output_root, name)
    os.makedirs(output_dir, exist_ok=True)
    with open(os.path.join(output_dir, "config.json"), "w") as f:
        json.dump(config, f, indent=2)

    port = ports.get()
    env = dict(os.environ,
               TRACE=config["trace"],
               PORT=str(port),
               MAX_MODEL_LEN=str(config["max_model_len"]),
               VLLM_WORKLOAD_GROUPING=config.get("workload_grouping", "label"),
               DECODE_MS=str(config["decode_ms"]),
               PREFILL_MS_PER_TOKEN=str(config["prefill_ms_per_token"]),
               SERVER_ARGS=(f"--block-size {config['block_size']} "
                            f"--num-gpu-blocks-override "
                            f"{config['num_gpu_blocks']} "
                            f"--eviction-policy {config['eviction_policy']} "
                            f"--swap-space 0"))
    command = [
        os.path.join(os.path.dirname(__file__), "run_experiment.sh"),
        output_dir, *client_args(config)
    ]
    start = time.monotonic()
    print(f"start  {name} on port {port}", flush=True)
    try:
        with open(os.path.join(output_dir, "run.log"), "w") as log:
            subprocess.run(command, env=env, stdout=log, stderr=log)
    finally:
        ports.put(port)
    minutes = (time.monotonic() - start) / 60
    # The script can exit with an error while stopping the server, so the
    # results file is what tells if the run worked.
    ok = os.path.exists(os.path.join(output_dir, "results.json"))
    print(f"{'done' if ok else 'FAILED'} {name} in {minutes:.1f} min"
          f"{'' if ok else f', see {output_dir}/run.log'}", flush=True)
    return ok


def main():
    parser = argparse.ArgumentParser(
        description="Runs the cache size, eviction policy and block size "
        "experiments")
    parser.add_argument("--experiment", choices=sorted(EXPERIMENTS),
                        default="m2_task3")
    parser.add_argument("--output-root", default=None,
                        help="default: experiments/task3 for m2_task3, "
                        "experiments/m3_task1 for m3_task1")
    parser.add_argument("--trace", default="sharegpt_trace.json",
                        help="ShareGPT trace, for m2_task3")
    parser.add_argument("--trace-dir", default=".",
                        help="where the Bailian traces <workload>.json are, "
                        "for m3_task1")
    parser.add_argument("--time-scale", type=float, default=4.0,
                        help="divide all times by this (1 = real time)")
    parser.add_argument("--parallel", type=int, default=3,
                        help="runs at the same time")
    parser.add_argument("--base-port", type=int, default=8200)
    parser.add_argument("--only", nargs="+", help="only these runs")
    parser.add_argument("--list", action="store_true",
                        help="list the runs and exit")
    args = parser.parse_args()
    runs, default_root = EXPERIMENTS[args.experiment]
    args.output_root = args.output_root or default_root
    unknown = set(args.only or []) - set(runs)
    if unknown:
        parser.error(f"unknown runs: {' '.join(sorted(unknown))}")

    names = args.only or list(runs)
    done = {
        name
        for name in names if os.path.exists(
            os.path.join(args.output_root, name, "results.json"))
    }
    if args.list:
        for name in names:
            config = run_config(name, args.time_scale, args.experiment)
            print(f"{name:22s} {config['workload']:9s} block size "
                  f"{config['block_size']:3d}, {config['num_gpu_blocks']:5d} "
                  f"blocks, {config['eviction_policy']:4s}"
                  f"{'  (done)' if name in done else ''}")
        return

    todo = [name for name in names if name not in done]
    for name in sorted(done):
        print(f"skip   {name}, results.json exists")
    if not todo:
        return
    # One port per slot, so runs at the same time never share one
    ports = queue.Queue()
    for i in range(args.parallel):
        ports.put(args.base_port + i)
    with ThreadPoolExecutor(args.parallel) as pool:
        results = list(pool.map(lambda name: run_one(name, args, ports),
                                todo))
    failed = [name for name, ok in zip(todo, results) if not ok]
    if failed:
        print("failed:", " ".join(failed))
        sys.exit(1)


if __name__ == "__main__":
    main()
