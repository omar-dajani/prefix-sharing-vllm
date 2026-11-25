"""Plots milestone 3 task 1: the eviction policies on each workload.

    python -m simulator_client.plot_workloads

Reads every ROOT/NAME/ made by `sweep --experiment m3_task1` and writes to
ROOT/figures:
    hit_rate_by_workload.png   token hit rate of each policy, and of an
                               infinite cache, per workload
    share_of_best.png          the same, as a share of the infinite cache
    reuse_gap_cdf.png          time between two uses of a block, per workload
    uses_per_block.png         how many times blocks are used, per workload
    workload_summary.json      the numbers behind the figures

The workload figures don't depend on the policy: they count every use of a
block, hit or not, so they show what a cache would have to keep and for how
long. They are taken from the LRU run. Times are scaled back to real seconds.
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
                                      load_stats, parse_request_id, summarize)
from simulator_client.plot_sweep import (INK, MUTED, POLICIES,  # noqa: E402
                                         POLICY_COLORS, infinite_cache_hit_rate,
                                         mean_latency, scale_times, style)

WORKLOADS = ["traceA", "traceB", "thinking", "coder"]
WORKLOAD_LABELS = {
    "traceA": "chat (traceA)",
    "traceB": "API (traceB)",
    "thinking": "thinking",
    "coder": "coder",
}
WORKLOAD_COLORS = dict(zip(WORKLOADS, COLORS))


def block_uses(blocks):
    """For every block, the times and conversations of its uses, in order.
    A use is any request that needed the block, hit or not."""
    uses = defaultdict(list)
    for record in sorted(blocks, key=lambda r: r["time"]):
        ids = parse_request_id(record["request_id"])
        conversation = ids[0] if ids else record["request_id"]
        uses[record["block"]].append((record["time"], conversation))
    return uses


def characterize(requests, blocks, block_size):
    """What the workload asks of the cache, the same for every policy."""
    uses = block_uses(blocks)
    gaps = []
    same = other = 0
    for block_uses_ in uses.values():
        first_conversation = block_uses_[0][1]
        for (before, _), (after, conversation) in zip(block_uses_,
                                                      block_uses_[1:]):
            gaps.append(after - before)
            if conversation == first_conversation:
                same += 1
            else:
                other += 1
    counts = np.array([len(u) for u in uses.values()])
    prefills = first_prefills(requests)
    reuses = np.sort(counts - 1)[::-1]
    top = max(1, len(reuses) // 100)
    return {
        "num_requests": len(prefills),
        "mean_prompt_tokens": float(
            np.mean([r["num_prompt_tokens"] for r in prefills])),
        "infinite_cache_hit_rate": infinite_cache_hit_rate(
            requests, blocks, block_size),
        "num_blocks": int(len(counts)),
        "blocks_used_once": float(np.mean(counts == 1)),
        "reuses_from_same_conversation": same / max(1, same + other),
        "reuses_on_top_1pct_blocks": float(reuses[:top].sum() /
                                           max(1, reuses.sum())),
        "median_reuse_gap_s": float(np.median(gaps)) if gaps else None,
        "p90_reuse_gap_s": float(np.percentile(gaps, 90)) if gaps else None,
        "reuse_gaps": gaps,
        "uses_per_block": counts,
    }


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
        if config.get("workload") not in WORKLOADS:
            continue
        requests, blocks = load_stats(paths["stats.jsonl"])
        scale_times(requests, config["time_scale"])
        scale_times(blocks, config["time_scale"])
        summary = summarize(requests, blocks)
        summary["mean_latency_s"] = mean_latency(paths["results.json"],
                                                 config["time_scale"])
        run = {"config": config, "summary": summary}
        if config["eviction_policy"] == "lru":
            run["workload"] = characterize(requests, blocks,
                                           config["block_size"])
        runs[name] = run
        print(f"loaded {name}: hit rate {summary['token_hit_rate']:.3f}")
    return runs


def by_workload(runs):
    """workload -> {"policies": {policy: summary}, "workload": ...}."""
    result = {}
    for run in runs.values():
        workload = run["config"]["workload"]
        entry = result.setdefault(workload, {"policies": {}})
        entry["policies"][run["config"]["eviction_policy"]] = run["summary"]
        if "workload" in run:
            entry["workload"] = run["workload"]
    return {w: result[w] for w in WORKLOADS if w in result}


def plot_hit_rates(workloads, path, share=False):
    names = list(workloads)
    x = np.arange(len(names))
    bars = POLICIES + ([] if share else ["infinite"])
    width = 0.8 / len(bars)
    fig, ax = plt.subplots(figsize=(7.5, 4))
    for i, bar in enumerate(bars):
        values = []
        for name in names:
            entry = workloads[name]
            bound = entry.get("workload", {}).get("infinite_cache_hit_rate")
            if bar == "infinite":
                value = bound
            else:
                value = entry["policies"].get(bar, {}).get("token_hit_rate")
                if share and value is not None and bound:
                    value = value / bound
            values.append(np.nan if value is None else value * 100)
        offset = (i - (len(bars) - 1) / 2) * width
        color = "#c9c9c9" if bar == "infinite" else POLICY_COLORS[bar]
        label = "infinite cache" if bar == "infinite" else bar.upper()
        rects = ax.bar(x + offset, values, width - 0.02, color=color,
                       label=label)
        ax.bar_label(rects, fmt="%.0f", padding=2, color=INK, fontsize=8)
    ax.set_xticks(x)
    ax.set_xticklabels([WORKLOAD_LABELS[n] for n in names])
    ax.set_ylim(0, 105 if share else 100)
    if share:
        title = "Hit rate as a share of an infinite cache (8192 blocks)"
        ylabel = "% of the infinite-cache hit rate"
    else:
        title = "Token hit rate by workload and eviction policy (8192 blocks)"
        ylabel = "token hit rate (%)"
    style(ax, title, "", ylabel, legend=False)
    ax.legend(frameon=False, loc="upper center", bbox_to_anchor=(0.5, -0.1),
              ncol=len(bars))
    fig.savefig(path, bbox_inches="tight", dpi=150)
    plt.close(fig)


def plot_workload_cdfs(workloads, output_dir):
    fig, ax = plt.subplots(figsize=(6.5, 4))
    for name, entry in workloads.items():
        gaps = [g for g in entry["workload"]["reuse_gaps"] if g > 0]
        if not gaps:
            continue
        gaps = np.sort(gaps)
        ax.plot(gaps, np.arange(1, len(gaps) + 1) / len(gaps),
                color=WORKLOAD_COLORS[name], linewidth=2,
                label=WORKLOAD_LABELS[name])
    ax.set_xscale("log")
    style(ax, "Time between two uses of the same block", "seconds",
          "CDF of reuses")
    fig.savefig(os.path.join(output_dir, "reuse_gap_cdf.png"),
                bbox_inches="tight", dpi=150)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(6.5, 4))
    for name, entry in workloads.items():
        counts = np.sort(entry["workload"]["uses_per_block"])
        ks = np.unique(np.geomspace(1, counts.max(), 60).astype(int))
        ax.plot(ks, [np.mean(counts >= k) for k in ks],
                color=WORKLOAD_COLORS[name], linewidth=2,
                label=WORKLOAD_LABELS[name])
    ax.set_xscale("log")
    ax.set_yscale("log")
    style(ax, "Uses per block", "uses (k)",
          "fraction of blocks used at least k times")
    fig.savefig(os.path.join(output_dir, "uses_per_block.png"),
                bbox_inches="tight", dpi=150)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(
        description="Plots the eviction policies on each workload")
    parser.add_argument("--root", default="experiments/m3_task1")
    parser.add_argument("--output-dir", default=None,
                        help="default: ROOT/figures")
    args = parser.parse_args()
    output_dir = args.output_dir or os.path.join(args.root, "figures")
    os.makedirs(output_dir, exist_ok=True)

    workloads = by_workload(load_runs(args.root))
    plot_hit_rates(workloads, os.path.join(output_dir,
                                           "hit_rate_by_workload.png"))
    plot_hit_rates(workloads, os.path.join(output_dir, "share_of_best.png"),
                   share=True)
    if all("workload" in entry for entry in workloads.values()):
        plot_workload_cdfs(workloads, output_dir)

    summary = {}
    for name, entry in workloads.items():
        character = {
            k: v
            for k, v in entry.get("workload", {}).items()
            if k not in ("reuse_gaps", "uses_per_block")
        }
        policies = {
            policy: {
                k: s[k]
                for k in ("token_hit_rate", "num_recomputed_blocks",
                          "num_preemptions", "mean_latency_s")
            }
            for policy, s in entry["policies"].items()
        }
        best = max(policies, key=lambda p: policies[p]["token_hit_rate"])
        summary[name] = {
            "workload": character,
            "policies": policies,
            "best_policy": best
        }
        print(f"{name:9s} best {best.upper():4s} " + "  ".join(
            f"{p.upper()} {policies[p]['token_hit_rate'] * 100:5.1f}%"
            for p in POLICIES if p in policies) +
              f"  infinite {character.get('infinite_cache_hit_rate', 0) * 100:5.1f}%")
    with open(os.path.join(output_dir, "workload_summary.json"), "w") as f:
        json.dump(summary, f, indent=2)
    print(f"wrote figures to {output_dir}")


if __name__ == "__main__":
    main()
