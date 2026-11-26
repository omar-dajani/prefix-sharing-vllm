"""Plots milestone 3 task 2: the eviction policies on the mixed workload.

    python -m simulator_client.plot_mixed

Reads every ROOT/NAME/ made by `sweep --experiment m3_task2` and writes to
ROOT/figures:
    hit_rate_vs_cache_size.png   overall token hit rate of each policy
    hit_rate_by_workload.png     each workload's hit rate at --blocks blocks
    latency_by_workload.png      each workload's mean latency at --blocks
    mixed_summary.json           the numbers behind the figures
With --offline (a json from offline_cache.py --output), the figures also show
the infinite cache and Belady from it. Latencies are in real seconds.
"""
import argparse
import json
import os
from collections import defaultdict

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

from simulator_client.analyze import first_prefills, load_stats  # noqa: E402
from simulator_client.plot_sweep import INK, MUTED, style  # noqa: E402

WORKLOADS = ["sharegpt", "traceA", "traceB", "thinking", "coder"]
WORKLOAD_LABELS = {
    "sharegpt": "ShareGPT",
    "traceA": "chat (traceA)",
    "traceB": "API (traceB)",
    "thinking": "thinking",
    "coder": "coder",
}
# Baselines in the colors of the earlier figures, the new policy stands out
SERIES = {
    "lru": ("LRU", "#2a78d6", "o"),
    "lfu": ("LFU", "#eb6834", "s"),
    "fifo": ("FIFO", "#1baf7a", "^"),
    "wahc": ("WAHC (labels)", "#6b3fa0", "D"),
    "wahc_prefix": ("WAHC (no labels)", "#b493d6", "D"),
    "wahc_none": ("WAHC (one group)", "#8a8a8a", "v"),
}


def workload_of(request_id):
    """'cmpl-traceB-conv12-turn0-0' -> 'traceB'."""
    if request_id.startswith("cmpl-"):
        request_id = request_id[len("cmpl-"):]
    return request_id.split("-conv")[0]


def per_workload(requests, results, time_scale):
    """workload -> {"hit_rate", "requests", "mean_latency_s"}."""
    tokens = defaultdict(lambda: [0, 0])
    for r in first_prefills(requests):
        for key in (workload_of(r["request_id"]), "all"):
            tokens[key][0] += r["num_cached_tokens"]
            tokens[key][1] += r["num_prompt_tokens"]
    latencies = defaultdict(list)
    for r in results:
        if r["status"] == 200:
            latencies[r["workload"]].append(r["latency"] * time_scale)
            latencies["all"].append(r["latency"] * time_scale)
    return {
        key: {
            "hit_rate": cached / prompt,
            "prompt_tokens": prompt,
            "mean_latency_s": float(np.mean(latencies[key])),
        }
        for key, (cached, prompt) in tokens.items()
    }


def load_runs(root, trace_workloads):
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
        requests, _ = load_stats(paths["stats.jsonl"])
        with open(paths["results.json"]) as f:
            results = json.load(f)
        for r in results:
            r["workload"] = trace_workloads[r["conversation_id"]]
        series = config["eviction_policy"]
        if config.get("workload_grouping", "label") != "label":
            series += "_" + config["workload_grouping"]
        runs[name] = {
            "config": config,
            "series": series,
            "num_failed": sum(r["status"] != 200 for r in results),
            "num_preemptions": len(requests) - len(first_prefills(requests)),
            "workloads": per_workload(requests, results,
                                      config["time_scale"]),
        }
        print(f"loaded {name}: hit rate "
              f"{runs[name]['workloads']['all']['hit_rate']:.3f}")
    return runs


def plot_vs_cache_size(runs, offline, path):
    by_series = defaultdict(list)
    for run in runs.values():
        by_series[run["series"]].append(
            (run["config"]["num_gpu_blocks"],
             run["workloads"]["all"]["hit_rate"] * 100))
    sizes = sorted({n for points in by_series.values() for n, _ in points})
    fig, ax = plt.subplots(figsize=(6.5, 4))
    if offline:
        for key, label, dash in (("infinite", "infinite cache", "--"),
                                 ("belady", "Belady (offline)", ":")):
            points = [(n, offline[f"{key}@{n}"]["all"] * 100)
                      for n in sizes if f"{key}@{n}" in offline]
            if key == "infinite" and "infinite" in offline:
                ax.axhline(offline["infinite"]["all"] * 100, color=MUTED,
                           linestyle=dash, linewidth=1.5, label=label)
            elif points:
                xs, ys = zip(*points)
                ax.plot(xs, ys, color=MUTED, linestyle=dash, linewidth=1.5,
                        label=label)
    for series, (label, color, marker) in SERIES.items():
        points = sorted(by_series.get(series, []))
        if len(points) < 2:
            continue
        xs, ys = zip(*points)
        ax.plot(xs, ys, color=color, linewidth=2, marker=marker,
                markersize=7, markeredgecolor="white", label=label)
        ax.annotate(label.split(" ")[0], (xs[-1], ys[-1]), xytext=(8, 0),
                    textcoords="offset points", va="center", color=INK,
                    fontsize=9)
    ax.set_xscale("log", base=2)
    ax.set_xticks(sizes)
    ax.set_xticklabels([f"{n}\n{n * 16 * 32 / 2**20:g} GB" for n in sizes])
    ax.set_xlim(sizes[0] / 1.3, sizes[-1] * 1.6)
    ax.set_ylim(0, 70)
    style(ax, "Mixed workload: token hit rate by cache size",
          "cache size (blocks of 16 tokens)", "token hit rate (%)",
          legend=False)
    ax.legend(frameon=False, loc="upper center", bbox_to_anchor=(0.5, -0.2),
              ncol=3)
    fig.savefig(path, bbox_inches="tight", dpi=150)
    plt.close(fig)


def plot_by_workload(runs, num_blocks, key, title, ylabel, path,
                     percent=False):
    at_size = {
        run["series"]: run
        for run in runs.values()
        if run["config"]["num_gpu_blocks"] == num_blocks
    }
    series = [s for s in SERIES if s in at_size]
    columns = ["all"] + WORKLOADS
    x = np.arange(len(columns))
    width = 0.8 / len(series)
    fig, ax = plt.subplots(figsize=(8.5, 4))
    for i, name in enumerate(series):
        label, color, _ = SERIES[name]
        values = [
            at_size[name]["workloads"].get(c, {}).get(key, np.nan) *
            (100 if percent else 1) for c in columns
        ]
        rects = ax.bar(x + (i - (len(series) - 1) / 2) * width, values,
                       width - 0.02, color=color, label=label)
        ax.bar_label(rects, fmt="%.0f" if percent else "%.1f", padding=2,
                     color=INK, fontsize=7)
    ax.set_xticks(x)
    ax.set_xticklabels(["overall"] + [WORKLOAD_LABELS[w] for w in WORKLOADS])
    if percent:
        ax.set_ylim(0, 100)
    style(ax, title, "", ylabel, legend=False)
    ax.legend(frameon=False, loc="upper center", bbox_to_anchor=(0.5, -0.1),
              ncol=len(series))
    fig.savefig(path, bbox_inches="tight", dpi=150)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(
        description="Plots the policies on the mixed workload")
    parser.add_argument("--root", default="experiments/m3_task2")
    parser.add_argument("--trace", default="traces/mixed.json")
    parser.add_argument("--blocks", type=int, default=8192,
                        help="cache size of the per-workload figures")
    parser.add_argument("--offline",
                        help="offline_cache.py --output json, for the "
                        "infinite cache and Belady")
    parser.add_argument("--output-dir", default=None,
                        help="default: ROOT/figures")
    args = parser.parse_args()
    output_dir = args.output_dir or os.path.join(args.root, "figures")
    os.makedirs(output_dir, exist_ok=True)

    with open(args.trace) as f:
        trace_workloads = {
            e["conversation_id"]: e["workload"]
            for e in json.load(f)
        }
    offline = None
    if args.offline:
        with open(args.offline) as f:
            offline = json.load(f)
    runs = load_runs(args.root, trace_workloads)

    plot_vs_cache_size(runs, offline,
                       os.path.join(output_dir, "hit_rate_vs_cache_size.png"))
    plot_by_workload(
        runs, args.blocks, "hit_rate",
        f"Token hit rate by workload in the mix ({args.blocks} blocks)",
        "token hit rate (%)",
        os.path.join(output_dir, "hit_rate_by_workload.png"), percent=True)
    plot_by_workload(
        runs, args.blocks, "mean_latency_s",
        f"Mean latency by workload in the mix ({args.blocks} blocks)",
        "seconds", os.path.join(output_dir, "latency_by_workload.png"))

    summary = {
        name: {
            "config": run["config"],
            "num_failed": run["num_failed"],
            "num_preemptions": run["num_preemptions"],
            "workloads": run["workloads"],
        }
        for name, run in runs.items()
    }
    with open(os.path.join(output_dir, "mixed_summary.json"), "w") as f:
        json.dump(summary, f, indent=2)
    columns = ["all"] + WORKLOADS
    print(f"{'run':24s}" + "".join(f"{c:>10s}" for c in columns) +
          "  failed preempt")
    for name, run in runs.items():
        print(f"{name:24s}" + "".join(
            f"{run['workloads'].get(c, {}).get('hit_rate', np.nan) * 100:9.1f}%"
            for c in columns) + f"  {run['num_failed']:6d} "
              f"{run['num_preemptions']:7d}")
    print(f"wrote figures to {output_dir}")


if __name__ == "__main__":
    main()
