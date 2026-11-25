"""Runs the task 3 experiments: cache size, eviction policy and block size.

    python -m simulator_client.sweep                 # run all that are missing
    python -m simulator_client.sweep --list          # show the runs
    python -m simulator_client.sweep --only cache2048_lru cache2048_lfu

Every run uses run_experiment.sh with the task 2 settings (1 conversation/s,
30 s think time, 10 ms per step, 0.05 ms per prompt token), all divided by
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


def make_runs():
    """name -> (block size, number of blocks, eviction policy)."""
    runs = {}
    for num_blocks in (2048, 4096, 8192):
        for policy in ("lru", "lfu", "fifo"):
            runs[f"cache{num_blocks}_{policy}"] = (16, num_blocks, policy)
    # With 16384 blocks LRU is within 1% of an infinite cache, so the policy
    # hardly matters there.
    runs["cache16384_lru"] = (16, 16384, "lru")
    # Same memory as 8192 blocks of 16 tokens
    runs["bs32_cache4096_lru"] = (32, 4096, "lru")
    runs["bs64_cache2048_lru"] = (64, 2048, "lru")
    return runs


RUNS = make_runs()


def run_config(name, time_scale):
    block_size, num_blocks, policy = RUNS[name]
    return {
        "name": name,
        "block_size": block_size,
        "num_gpu_blocks": num_blocks,
        "eviction_policy": policy,
        "time_scale": time_scale,
        "rate": RATE * time_scale,
        "think_time": THINK_TIME / time_scale,
        "decode_ms": DECODE_MS / time_scale,
        "prefill_ms_per_token": PREFILL_MS_PER_TOKEN / time_scale,
    }


def run_one(name, args, ports):
    config = run_config(name, args.time_scale)
    output_dir = os.path.join(args.output_root, name)
    os.makedirs(output_dir, exist_ok=True)
    with open(os.path.join(output_dir, "config.json"), "w") as f:
        json.dump(config, f, indent=2)

    port = ports.get()
    env = dict(os.environ,
               TRACE=args.trace,
               PORT=str(port),
               DECODE_MS=str(config["decode_ms"]),
               PREFILL_MS_PER_TOKEN=str(config["prefill_ms_per_token"]),
               SERVER_ARGS=(f"--block-size {config['block_size']} "
                            f"--num-gpu-blocks-override "
                            f"{config['num_gpu_blocks']} "
                            f"--eviction-policy {config['eviction_policy']} "
                            f"--swap-space 0"))
    command = [
        os.path.join(os.path.dirname(__file__), "run_experiment.sh"),
        output_dir, "--rate", str(config["rate"]), "--think-time",
        str(config["think_time"])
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
    parser.add_argument("--output-root", default="experiments/task3")
    parser.add_argument("--trace", default="sharegpt_trace.json")
    parser.add_argument("--time-scale", type=float, default=4.0,
                        help="divide all times by this (1 = real time)")
    parser.add_argument("--parallel", type=int, default=3,
                        help="runs at the same time")
    parser.add_argument("--base-port", type=int, default=8200)
    parser.add_argument("--only", nargs="+", choices=sorted(RUNS),
                        help="only these runs")
    parser.add_argument("--list", action="store_true",
                        help="list the runs and exit")
    args = parser.parse_args()

    names = args.only or list(RUNS)
    done = {
        name
        for name in names if os.path.exists(
            os.path.join(args.output_root, name, "results.json"))
    }
    if args.list:
        for name in names:
            block_size, num_blocks, policy = RUNS[name]
            print(f"{name:22s} block size {block_size:3d}, {num_blocks:5d} "
                  f"blocks, {policy:4s}{'  (done)' if name in done else ''}")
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
