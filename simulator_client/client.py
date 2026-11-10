import argparse
import asyncio
import json
import random
import time

import aiohttp

MODEL = "unsloth/Llama-3.2-1B-Instruct"


def load_conversations(trace_path):
    """Groups the trace entries by conversation, turns in order."""
    with open(trace_path) as f:
        entries = json.load(f)
    conversations = {}
    for entry in entries:
        conversations.setdefault(entry["conversation_id"], []).append(entry)
    for turns in conversations.values():
        turns.sort(key=lambda entry: entry["turn"])
    return list(conversations.values())


def get_start_times(conversations, rate, seed):
    """When each conversation sends its first request, in seconds.

    The trace can give a send_time. If it doesn't, the conversations arrive
    as a poisson process, so the gaps between them are exponential.
    """
    rng = random.Random(seed)
    start_times = []
    time_now = 0.0
    for turns in conversations:
        if "send_time" in turns[0]:
            start_times.append(turns[0]["send_time"])
        else:
            time_now += rng.expovariate(rate)
            start_times.append(time_now)
    return start_times


async def send_request(session, url, model, entry, start):
    body = {
        "model": model,
        "prompt": entry["prompt_token_ids"],
        "max_tokens": len(entry["output_token_ids"]),
        "temperature": 0,
    }
    record = {
        "conversation_id": entry["conversation_id"],
        "turn": entry["turn"],
        "send_time": time.monotonic() - start,
        "num_prompt_tokens": len(entry["prompt_token_ids"]),
    }
    async with session.post(f"{url}/v1/completions", json=body) as response:
        record["status"] = response.status
        result = await response.json()
    record["latency"] = time.monotonic() - start - record["send_time"]

    if record["status"] == 200:
        record["num_output_tokens"] = result["usage"]["completion_tokens"]
    return record


async def run_conversation(session, url, model, turns, start_time, start):
    await asyncio.sleep(max(0, start_time - (time.monotonic() - start)))
    records = []
    for entry in turns:
        record = await send_request(session, url, model, entry, start)
        records.append(record)
        # The next turn needs this response, so stop if it failed
        if record["status"] != 200:
            break
    return records


async def run_client(conversations, url, model, rate, seed):
    start_times = get_start_times(conversations, rate, seed)
    start = time.monotonic()
    connector = aiohttp.TCPConnector(limit=0)
    timeout = aiohttp.ClientTimeout(total=None)
    async with aiohttp.ClientSession(connector=connector,
                                     timeout=timeout) as session:
        results = await asyncio.gather(*[
            run_conversation(session, url, model, turns, start_time, start)
            for turns, start_time in zip(conversations, start_times)
        ])
    return [record for records in results for record in records]


def main():
    parser = argparse.ArgumentParser(
        description="Replays a trace against a running vLLM server")
    parser.add_argument("--trace", required=True)
    parser.add_argument("--output", required=True, help="results file")
    parser.add_argument("--url", default="http://localhost:8000")
    parser.add_argument("--model", default=MODEL)
    parser.add_argument("--rate", type=float, default=1.0,
                        help="conversations started per second")
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()

    conversations = load_conversations(args.trace)
    results = asyncio.run(
        run_client(conversations, args.url, args.model, args.rate, args.seed))
    with open(args.output, "w") as f:
        json.dump(results, f)

    num_failed = sum(1 for r in results if r["status"] != 200)
    mean_latency = sum(r["latency"] for r in results) / len(results)
    print(f"Sent {len(results)} requests, {num_failed} failed, "
          f"mean latency {mean_latency:.3f}s. Results in {args.output}")


if __name__ == "__main__":
    main()
