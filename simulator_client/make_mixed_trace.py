"""Mixes several workload traces into one, for milestone 3 task 2.

    python -m simulator_client.make_mixed_trace --output traces/mixed.json

Each entry keeps the name of its workload in "workload", the client puts it
in the request id (traceB-conv12-turn0) so the server and the analysis know
where a request comes from. Conversations are numbered again so the ids of
different traces don't collide.

The Bailian traces have send times. ShareGPT has none: its conversations
start as a poisson process and wait an exponential think time before each
later turn, like in milestone 2. Both are drawn here and written into the
trace (send_time, think_time), so every run replays the same requests.
--sample keeps that share of the conversations of every timed workload, so
the mix isn't too busy for one simulated GPU. ShareGPT sets its load with
--rate instead: it only has 1000 conversations, about 20 minutes at 0.8/s.
"""
import argparse
import json
import random
from collections import defaultdict

DEFAULT_TRACES = [
    "traceA=traces/traceA.json",
    "traceB=traces/traceB.json",
    "thinking=traces/thinking.json",
    "coder=traces/coder.json",
    "sharegpt=sharegpt_trace.json",
]


def group(entries):
    conversations = defaultdict(list)
    for entry in entries:
        conversations[entry["conversation_id"]].append(entry)
    for turns in conversations.values():
        turns.sort(key=lambda e: e["turn"])
    return [conversations[c] for c in sorted(conversations)]


def timed_conversations(conversations, duration):
    """Bailian: keep the turns sent within the first duration seconds."""
    result = []
    for turns in conversations:
        kept = [t for t in turns if t["send_time"] < duration]
        if kept:
            result.append(kept)
    return result


def add_poisson_times(conversations, duration, rate, think_time, rng):
    """ShareGPT: conversations start as a poisson process, until duration."""
    result = []
    now = 0.0
    for turns in conversations:
        now += rng.expovariate(rate)
        if now >= duration:
            break
        turns = [dict(t) for t in turns]
        turns[0]["send_time"] = round(now, 3)
        for turn in turns[1:]:
            turn["think_time"] = round(rng.expovariate(1 / think_time), 3)
        result.append(turns)
    return result


def mix(traces, duration, sample, rate, think_time, seed, samples=None):
    """traces is a list of (workload name, entries). samples can give some
    workloads their own share instead of sample."""
    samples = samples or {}
    rng = random.Random(seed)
    mixed = []
    for name, entries in traces:
        conversations = group(entries)
        if all("send_time" in turns[0] for turns in conversations):
            conversations = timed_conversations(conversations, duration)
            share = samples.get(name, sample)
            conversations = [
                c for c in conversations if rng.random() < share
            ]
        else:
            conversations = add_poisson_times(conversations, duration, rate,
                                              think_time, rng)
        for turns in conversations:
            mixed.append([{**turn, "workload": name} for turn in turns])
    mixed.sort(key=lambda turns: turns[0]["send_time"])
    entries = []
    for conversation_id, turns in enumerate(mixed):
        for turn in turns:
            entries.append({**turn, "conversation_id": conversation_id})
    return entries


def main():
    parser = argparse.ArgumentParser(
        description="Mixes workload traces into one")
    parser.add_argument("--traces", nargs="+", default=DEFAULT_TRACES,
                        help="name=path of each trace")
    parser.add_argument("--output", required=True)
    parser.add_argument("--duration", type=float, default=1200.0,
                        help="seconds of each trace to use")
    parser.add_argument("--sample", type=float, default=0.5,
                        help="share of the conversations of each workload "
                        "with send times")
    parser.add_argument("--sample-of", nargs="*", default=[],
                        help="name=share for workloads that keep another "
                        "share than --sample")
    parser.add_argument("--rate", type=float, default=0.8,
                        help="ShareGPT conversations per second")
    parser.add_argument("--think-time", type=float, default=30.0,
                        help="mean ShareGPT think time in seconds")
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()

    traces = []
    for spec in args.traces:
        name, path = spec.split("=", 1)
        with open(path) as f:
            traces.append((name, json.load(f)))
    samples = {
        name: float(share)
        for name, share in (spec.split("=", 1) for spec in args.sample_of)
    }
    entries = mix(traces, args.duration, args.sample, args.rate,
                  args.think_time, args.seed, samples)
    with open(args.output, "w") as f:
        json.dump(entries, f)

    by_workload = defaultdict(lambda: [0, 0])
    for e in entries:
        by_workload[e["workload"]][0] += 1
        by_workload[e["workload"]][1] += len(e["prompt_token_ids"])
    for name, (requests, tokens) in by_workload.items():
        print(f"{name:9s} {requests:6d} requests "
              f"{tokens / args.duration:8,.0f} prompt tokens/s")
    print(f"Wrote {len(entries)} requests to {args.output}")


if __name__ == "__main__":
    main()
