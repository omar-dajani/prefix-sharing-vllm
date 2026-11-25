"""Plots the task 3 runs made by simulator_client.sweep.

    python -m simulator_client.plot_sweep

Reads every OUTPUT_ROOT/NAME/ that has config.json and stats.jsonl, and writes
to OUTPUT_ROOT/figures:
    sweep_summary.json            the numbers behind the figures, per run
    hit_rate_vs_cache_size.png    one line per eviction policy
    recomputed_vs_cache_size.png  blocks computed again after an eviction
    latency_vs_cache_size.png     mean request latency
    hit_rate_vs_block_size.png    same memory, different block sizes
    cache<N>/                     analyze.py's figures, policies compared at
                                  one cache size
Times are multiplied by each run's time_scale, so they are in real seconds.
"""
import argparse
import json
import os
from collections import defaultdict

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

from simulator_client.analyze import (COLORS, first_prefills,  # noqa: E402
                                      load_stats, plot, summarize)

POLICIES = ["lru", "lfu", "fifo"]
POLICY_COLORS = dict(zip(POLICIES, COLORS))
POLICY_MARKERS = {"lru": "o", "lfu": "s", "fifo": "^"}
INK = "#333333"
MUTED = "#888888"
# Llama-3.2-1B: one token of KV cache is 32 KB
KV_BYTES_PER_TOKEN = 32 * 1024


def scale_times(records, time_scale):
    for record in records:
        record["time"] *= time_scale


def infinite_cache_hit_rate(requests, blocks, block_size):
    """Token hit rate if nothing was ever evicted: a prompt hits every
    leading block that any earlier request already computed. vLLM always
    computes the last prompt token, so a full hit is one token short."""
    blocks_of = defaultdict(list)
    for block in blocks:
        blocks_of[block["request_id"]].append(block["block"])
    seen = set()
    num_cached = num_prompt = 0
    for request in sorted(first_prefills(requests), key=lambda r: r["time"]):
        request_blocks = blocks_of[request["request_id"]]
        num_hit = 0
        for block in request_blocks:
            if block not in seen:
                break
            num_hit += 1
        num_cached += min(num_hit * block_size,
                          request["num_prompt_tokens"] - 1)
        num_prompt += request["num_prompt_tokens"]
        seen.update(request_blocks)
    return num_cached / num_prompt


def mean_latency(results_path, time_scale):
    with open(results_path) as f:
        results = json.load(f)
    return float(np.mean([r["latency"] for r in results])) * time_scale


def load_runs(root):
    runs = {}
    for name in sorted(os.listdir(root)):
        run_dir = os.path.join(root, name)
        paths = {
            f: os.path.join(run_dir, f)
            for f in ("config.json", "stats.jsonl", "results.json")
        }
        if not all(os.path.exists(p) for p in paths.values()):
            continue
        with open(paths["config.json"]) as f:
            config = json.load(f)
        requests, blocks = load_stats(paths["stats.jsonl"])
        scale_times(requests, config["time_scale"])
        scale_times(blocks, config["time_scale"])
        summary = summarize(requests, blocks)
        summary["infinite_cache_hit_rate"] = infinite_cache_hit_rate(
            requests, blocks, config["block_size"])
        summary["mean_latency_s"] = mean_latency(paths["results.json"],
                                                 config["time_scale"])
        summary["cache_gb"] = (config["num_gpu_blocks"] *
                               config["block_size"] * KV_BYTES_PER_TOKEN /
                               2**30)
        runs[name] = {
            "config": config,
            "summary": summary,
            "requests": requests,
            "blocks": blocks
        }
        print(f"loaded {name}: hit rate {summary['token_hit_rate']:.3f}")
    return runs


def style(ax, title, xlabel, ylabel, legend=True):
    ax.set_title(title, loc="left", color=INK)
    ax.set_xlabel(xlabel, color=INK)
    ax.set_ylabel(ylabel, color=INK)
    ax.tick_params(colors=INK)
    ax.grid(color="#e5e5e5", linewidth=0.8)
    ax.set_axisbelow(True)
    ax.spines[["top", "right"]].set_visible(False)
    ax.spines[["left", "bottom"]].set_color(MUTED)
    if legend:
        ax.legend(frameon=False)


def cache_size_series(runs, key):
    """policy -> sorted [(num_blocks, value)] for the block size 16 runs."""
    series = defaultdict(list)
    for run in runs.values():
        config = run["config"]
        if config["block_size"] == 16:
            series[config["eviction_policy"]].append(
                (config["num_gpu_blocks"], run["summary"][key]))
    return {policy: sorted(points) for policy, points in series.items()}


def plot_vs_cache_size(runs, key, title, ylabel, path, percent=False,
                       upper_bound=None):
    series = cache_size_series(runs, key)
    all_sizes = sorted({n for points in series.values() for n, _ in points})
    fig, ax = plt.subplots(figsize=(6.5, 4))
    if upper_bound is not None:
        ax.axhline(upper_bound * (100 if percent else 1), color=MUTED,
                   linestyle="--", linewidth=1.5, label="infinite cache")
    for policy in POLICIES:
        if policy not in series:
            continue
        sizes, values = zip(*series[policy])
        values = [v * 100 for v in values] if percent else values
        ax.plot(sizes, values, color=POLICY_COLORS[policy], linewidth=2,
                marker=POLICY_MARKERS[policy], markersize=8,
                markeredgecolor="white", markeredgewidth=1.5,
                label=policy.upper())
        # Direct label at the end of each line
        ax.annotate(policy.upper(), (sizes[-1], values[-1]),
                    xytext=(8, 0), textcoords="offset points",
                    va="center", color=INK, fontsize=9)
    ax.set_xscale("log", base=2)
    ax.set_xticks(all_sizes)
    ax.set_xticklabels([
        f"{n}\n{n * 16 * KV_BYTES_PER_TOKEN / 2**30:g} GB" for n in all_sizes
    ])
    ax.set_xlim(all_sizes[0] / 1.3, all_sizes[-1] * 1.5)
    if percent:
        ax.set_ylim(0, 100)
    style(ax, title, "cache size (blocks of 16 tokens)", ylabel)
    fig.savefig(path, bbox_inches="tight", dpi=150)
    plt.close(fig)


def plot_vs_block_size(runs, path):
    points = sorted(
        (run["config"]["block_size"], run["summary"]["token_hit_rate"],
         run["summary"]["infinite_cache_hit_rate"])
        for run in runs.values() if run["config"]["eviction_policy"] == "lru"
        and abs(run["summary"]["cache_gb"] - 4) < 1e-9)
    if len(points) < 2:
        return
    sizes = [p[0] for p in points]
    x = np.arange(len(sizes))
    width = 0.36
    fig, ax = plt.subplots(figsize=(6, 4))
    actual = ax.bar(x - width / 2 - 0.01, [p[1] * 100 for p in points],
                    width, color=COLORS[0], label="LRU, 4 GB")
    bound = ax.bar(x + width / 2 + 0.01, [p[2] * 100 for p in points],
                   width, color="#c9c9c9", label="infinite cache")
    for bars in (actual, bound):
        ax.bar_label(bars, fmt="%.1f", padding=3, color=INK, fontsize=9)
    ax.set_xticks(x)
    ax.set_xticklabels([f"{s} tokens" for s in sizes])
    ax.set_ylim(0, 100)
    style(ax, "Token hit rate by block size (same memory)", "block size",
          "token hit rate (%)", legend=False)
    # Below the axis, the bars and their labels fill the plot
    ax.legend(frameon=False, loc="upper center", bbox_to_anchor=(0.5, -0.15),
              ncol=2)
    fig.savefig(path, bbox_inches="tight", dpi=150)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description="Plots the task 3 sweep")
    parser.add_argument("--root", default="experiments/task3")
    parser.add_argument("--output-dir", default=None,
                        help="default: ROOT/figures")
    args = parser.parse_args()
    output_dir = args.output_dir or os.path.join(args.root, "figures")
    os.makedirs(output_dir, exist_ok=True)

    runs = load_runs(args.root)
    reference = runs.get("cache8192_lru")
    upper_bound = (reference["summary"]["infinite_cache_hit_rate"]
                   if reference else None)

    plot_vs_cache_size(runs, "token_hit_rate",
                       "Token hit rate by cache size and eviction policy",
                       "token hit rate (%)",
                       os.path.join(output_dir, "hit_rate_vs_cache_size.png"),
                       percent=True, upper_bound=upper_bound)
    plot_vs_cache_size(
        runs, "num_recomputed_blocks",
        "Blocks computed again after being evicted", "blocks",
        os.path.join(output_dir, "recomputed_vs_cache_size.png"))
    plot_vs_cache_size(runs, "mean_latency_s", "Mean request latency",
                       "seconds",
                       os.path.join(output_dir, "latency_vs_cache_size.png"))
    plot_vs_block_size(runs,
                       os.path.join(output_dir, "hit_rate_vs_block_size.png"))

    # analyze.py's figures, comparing the policies at each cache size
    by_size = defaultdict(list)
    for run in runs.values():
        config = run["config"]
        if config["block_size"] == 16:
            by_size[config["num_gpu_blocks"]].append(run)
    for num_blocks, size_runs in sorted(by_size.items()):
        if len(size_runs) < 2:
            continue
        size_runs.sort(
            key=lambda r: POLICIES.index(r["config"]["eviction_policy"]))
        plot([(r["config"]["eviction_policy"].upper(), r["requests"],
               r["blocks"]) for r in size_runs],
             os.path.join(output_dir, f"cache{num_blocks}"))

    summary = {
        name: {
            **run["config"],
            **run["summary"]
        }
        for name, run in runs.items()
    }
    with open(os.path.join(output_dir, "sweep_summary.json"), "w") as f:
        json.dump(summary, f, indent=2)
    print(f"wrote figures to {output_dir}")


if __name__ == "__main__":
    main()
