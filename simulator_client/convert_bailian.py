"""Turns a Qwen-Bailian trace into a simulator trace.

The traces are at https://github.com/alibaba-edu/qwen-bailian-usagetraces-anon
(Git LFS, download with the media URL in the README). Each line is a request:

    {"chat_id": 159, "parent_chat_id": 55, "timestamp": 61.114,
     "input_length": 521, "output_length": 132, "type": "text", "turn": 2,
     "hash_ids": [1089, 1090, ...]}

The prompt is only given as one hash per 16 tokens, so every hash is turned
into 16 made-up tokens. The same hash always gives the same tokens and
different hashes give different ones, so vLLM's prefix cache sees the same
sharing as the original prompts. Use --block-size 16 (vLLM's default) so the
blocks line up. The hash numbers of each trace start at 0, so the tokens also
depend on --name, and traces can be mixed without fake sharing.

A request and the requests that continue it (through parent_chat_id) are one
conversation. The client sends a turn at its timestamp, but never before the
response to the previous turn.
"""
import argparse
import hashlib
import json
import random

BLOCK_SIZE = 16
# Llama 3 has 128000 normal tokens, the ones above are special. Stay clear of
# the first ones as well.
FIRST_TOKEN = 1000
NUM_TOKENS = 128000 - FIRST_TOKEN


def block_tokens(name, hash_id):
    """The 16 tokens that stand for one hash of the trace called name."""
    digest = hashlib.blake2b(f"{name}:{hash_id}".encode(),
                             digest_size=4 * BLOCK_SIZE).digest()
    return [
        FIRST_TOKEN + int.from_bytes(digest[4 * i:4 * i + 4], "little") %
        NUM_TOKENS for i in range(BLOCK_SIZE)
    ]


def prompt_tokens(name, hash_ids, input_length):
    """input_length tokens from the hashes, the last block may be partial."""
    tokens = []
    for hash_id in hash_ids:
        tokens += block_tokens(name, hash_id)
    return tokens[:input_length]


def output_tokens(name, chat_id, output_length):
    """The response isn't in the trace, only its length. The next turn's
    hashes already contain it, so any tokens work, but avoid matching other
    prompts by mistake."""
    rng = random.Random(f"{name}:output:{chat_id}")
    return [
        FIRST_TOKEN + rng.randrange(NUM_TOKENS) for _ in range(output_length)
    ]


def find_roots(requests):
    """chat_id -> chat_id of the first request of its conversation. A parent
    that isn't in the requests (cut by the time window) starts a new one."""
    parent = {r["chat_id"]: r["parent_chat_id"] for r in requests}
    roots = {}
    for chat_id in parent:
        path = []
        node = chat_id
        while node not in roots and parent.get(node, -1) in parent:
            path.append(node)
            node = parent[node]
        root = roots.get(node, node)
        for visited in path + [node]:
            roots[visited] = root
    return roots


def convert(requests, name, start, duration, sample, max_model_len, seed):
    # vLLM rejects a request whose prompt and output don't fit in
    # max_model_len
    requests = [
        r for r in requests if start <= r["timestamp"] < start + duration
        and r["input_length"] > 0
        and r["input_length"] + max(1, r["output_length"]) <= max_model_len
    ]
    roots = find_roots(requests)
    rng = random.Random(seed)
    root_ids = sorted(set(roots.values()))
    kept = {root for root in root_ids if rng.random() < sample}

    conversations = {}
    for r in requests:
        root = roots[r["chat_id"]]
        if root in kept:
            conversations.setdefault(root, []).append(r)

    entries = []
    for conversation_id, root in enumerate(sorted(conversations)):
        turns = sorted(conversations[root], key=lambda r: r["timestamp"])
        for turn, r in enumerate(turns):
            entries.append({
                "conversation_id": conversation_id,
                "turn": turn,
                "send_time": round(r["timestamp"] - start, 3),
                "workload": name,
                "type": r["type"],
                "prompt_token_ids": prompt_tokens(name, r["hash_ids"],
                                                  r["input_length"]),
                # At least one token, so every request is a real request
                "output_token_ids": output_tokens(name, r["chat_id"],
                                                  max(1, r["output_length"])),
            })
    return entries


def main():
    parser = argparse.ArgumentParser(
        description="Turns a Qwen-Bailian trace into a simulator trace")
    parser.add_argument("--input", required=True, help="Bailian jsonl file")
    parser.add_argument("--output", required=True, help="trace file to write")
    parser.add_argument("--name", required=True,
                        help="workload name, e.g. traceA or coder")
    parser.add_argument("--start", type=float, default=0.0,
                        help="first second of the trace to use")
    parser.add_argument("--duration", type=float, default=1800.0,
                        help="how many seconds of the trace to use")
    parser.add_argument("--sample", type=float, default=1.0,
                        help="fraction of the conversations to keep")
    parser.add_argument("--max-model-len", type=int, default=32768,
                        help="skip requests whose prompt and output are "
                        "longer, use the server's --max-model-len")
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()

    with open(args.input) as f:
        requests = [json.loads(line) for line in f if line.strip()]
    entries = convert(requests, args.name, args.start, args.duration,
                      args.sample, args.max_model_len, args.seed)
    with open(args.output, "w") as f:
        json.dump(entries, f)
    num_conversations = len({e["conversation_id"] for e in entries})
    num_tokens = sum(len(e["prompt_token_ids"]) for e in entries)
    print(f"Wrote {len(entries)} requests from {num_conversations} "
          f"conversations ({num_tokens / args.duration:,.0f} prompt tokens/s) "
          f"to {args.output}")


if __name__ == "__main__":
    main()
