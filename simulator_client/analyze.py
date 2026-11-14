import argparse
import json
import os
import re
from collections import defaultdict

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

# One color per run, in this order
COLORS = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100"]
REQUEST_ID = re.compile(r"conv(\d+)-turn(\d+)")


def load_stats(path):
    """Reads the jsonl file the simulator writes with VLLM_SIMULATOR_STATS."""
    requests, blocks = [], []
    with open(path) as f:
        for line in f:
            record = json.loads(line)
            if record["type"] == "request":
                requests.append(record)
            else:
                blocks.append(record)
    return requests, blocks


def parse_request_id(request_id):
    """Returns (conversation, turn) from an id the client sent, or None."""
    match = REQUEST_ID.search(request_id)
    if match is None:
        return None
    return int(match.group(1)), int(match.group(2))


def first_prefills(requests):
    """A preempted request is prefilled again, only keep its first prefill."""
    seen = set()
    result = []
    for record in requests:
        if record["request_id"] not in seen:
            seen.add(record["request_id"])
            result.append(record)
    return result


def hit_fractions(requests):
    """The fraction of each prompt that was found in the prefix cache."""
    return [
        r["num_cached_tokens"] / r["num_prompt_tokens"]
        for r in first_prefills(requests) if r["num_prompt_tokens"] > 0
    ]


def hits_per_block(blocks):
    """How many times each block was found in the cache, including blocks
    that were never hit."""
    hits = defaultdict(int)
    for record in blocks:
        hits[record["block"]] += record["hit"]
    return list(hits.values())


def reuse_gaps(blocks):
    """Seconds between a hit and the previous use of the same block."""
    last_used = {}
    gaps = []
    for record in sorted(blocks, key=lambda r: r["time"]):
        block = record["block"]
        if record["hit"] and block in last_used:
            gaps.append(record["time"] - last_used[block])
        last_used[block] = record["time"]
    return gaps


def num_recomputed_blocks(blocks):
    """Misses on a block that was already computed before, so it must have
    been evicted in between."""
    seen = set()
    count = 0
    for record in sorted(blocks, key=lambda r: r["time"]):
        if not record["hit"] and record["block"] in seen:
            count += 1
        seen.add(record["block"])
    return count


def hit_sources(blocks):
    """Counts the hits on a block first computed by the same conversation,
    and hits on a block from another conversation."""
    owner = {}
    same, other = 0, 0
    for record in sorted(blocks, key=lambda r: r["time"]):
        ids = parse_request_id(record["request_id"])
        conversation = ids[0] if ids else record["request_id"]
        if record["block"] not in owner:
            owner[record["block"]] = conversation
        elif record["hit"]:
            if owner[record["block"]] == conversation:
                same += 1
            else:
                other += 1
    return same, other


def hit_fraction_by_turn(requests):
    """Mean fraction of the prompt found in the cache, for each turn."""
    by_turn = defaultdict(list)
    for r in first_prefills(requests):
        ids = parse_request_id(r["request_id"])
        if ids is not None and r["num_prompt_tokens"] > 0:
            by_turn[ids[1]].append(r["num_cached_tokens"] /
                                   r["num_prompt_tokens"])
    return {turn: (float(np.mean(v)), len(v))
            for turn, v in sorted(by_turn.items())}


def summarize(requests, blocks):
    prefills = first_prefills(requests)
    num_prompt = sum(r["num_prompt_tokens"] for r in prefills)
    num_cached = sum(r["num_cached_tokens"] for r in prefills)
    fractions = hit_fractions(requests)
    hits = hits_per_block(blocks)
    gaps = reuse_gaps(blocks)
    same, other = hit_sources(blocks)
    return {
        "num_requests": len(prefills),
        "num_preemptions": len(requests) - len(prefills),
        "token_hit_rate": num_cached / num_prompt if num_prompt else 0.0,
        "median_request_hit_fraction": float(np.median(fractions)),
        "requests_with_no_hit": float(np.mean(np.array(fractions) == 0)),
        "num_blocks": len(hits),
        "blocks_never_hit": float(np.mean(np.array(hits) == 0)),
        "max_hits_per_block": int(max(hits)),
        "median_reuse_gap_s": float(np.median(gaps)) if gaps else None,
        "num_recomputed_blocks": num_recomputed_blocks(blocks),
        "hits_same_conversation": same,
        "hits_other_conversation": other,
        "hit_fraction_by_turn": hit_fraction_by_turn(requests),
    }


def plot_cdf(ax, values, label, color):
    values = np.sort(values)
    ax.plot(values, np.arange(1, len(values) + 1) / len(values),
            label=label, color=color, linewidth=2)


def style(ax, title, xlabel, ylabel):
    ax.set_title(title, loc="left")
    ax.set_xlabel(xlabel)
    ax.set_ylabel(ylabel)
    ax.grid(color="#dddddd", linewidth=0.8)
    ax.spines[["top", "right"]].set_visible(False)
    ax.legend(frameon=False)


def plot(runs, output_dir):
    """runs is a list of (label, requests, blocks)."""
    os.makedirs(output_dir, exist_ok=True)

    fig, ax = plt.subplots(figsize=(6, 4))
    for (label, requests, _), color in zip(runs, COLORS):
        plot_cdf(ax, hit_fractions(requests), label, color)
    style(ax, "Fraction of each prompt found in the cache",
          "fraction of prompt tokens", "CDF of requests")
    fig.savefig(os.path.join(output_dir, "hit_fraction_cdf.png"),
                bbox_inches="tight", dpi=150)

    fig, ax = plt.subplots(figsize=(6, 4))
    for (label, _, blocks), color in zip(runs, COLORS):
        hits = np.sort(hits_per_block(blocks))
        counts = np.arange(1, hits.max() + 1)
        # Fraction of blocks that were hit at least k times
        at_least = [np.mean(hits >= k) for k in counts]
        ax.plot(counts, at_least, label=label, color=color, linewidth=2)
    ax.set_xscale("log")
    ax.set_yscale("log")
    style(ax, "Hits per cache block", "hits (k)",
          "fraction of blocks with at least k hits")
    fig.savefig(os.path.join(output_dir, "hits_per_block.png"),
                bbox_inches="tight", dpi=150)

    fig, ax = plt.subplots(figsize=(6, 4))
    for (label, _, blocks), color in zip(runs, COLORS):
        gaps = [gap for gap in reuse_gaps(blocks) if gap > 0]
        if gaps:
            plot_cdf(ax, gaps, label, color)
    ax.set_xscale("log")
    style(ax, "Time between reuses of a block", "seconds", "CDF of reuses")
    fig.savefig(os.path.join(output_dir, "reuse_gap_cdf.png"),
                bbox_inches="tight", dpi=150)

    fig, ax = plt.subplots(figsize=(6, 4))
    for (label, requests, _), color in zip(runs, COLORS):
        by_turn = hit_fraction_by_turn(requests)
        # Later turns have few requests, only show turns with at least 20
        turns = [t for t, (_, n) in by_turn.items() if n >= 20]
        ax.plot(turns, [by_turn[t][0] for t in turns], label=label,
                color=color, linewidth=2, marker="o", markersize=5)
    ax.set_ylim(0, 1)
    style(ax, "Fraction of the prompt found in the cache, by turn", "turn",
          "mean fraction of prompt tokens")
    fig.savefig(os.path.join(output_dir, "hit_fraction_by_turn.png"),
                bbox_inches="tight", dpi=150)
    plt.close("all")


def main():
    parser = argparse.ArgumentParser(
        description="Plots the prefix cache stats written by the simulator")
    parser.add_argument("--stats", nargs="+", required=True,
                        help="stats files, one per run")
    parser.add_argument("--labels", nargs="+", required=True,
                        help="name of each run, in the same order")
    parser.add_argument("--output-dir", default="figures")
    args = parser.parse_args()
    assert len(args.stats) == len(args.labels)

    runs = []
    summaries = {}
    for path, label in zip(args.stats, args.labels):
        requests, blocks = load_stats(path)
        runs.append((label, requests, blocks))
        summaries[label] = summarize(requests, blocks)

    plot(runs, args.output_dir)
    with open(os.path.join(args.output_dir, "summary.json"), "w") as f:
        json.dump(summaries, f, indent=2)
    print(json.dumps(summaries, indent=2))


if __name__ == "__main__":
    main()
