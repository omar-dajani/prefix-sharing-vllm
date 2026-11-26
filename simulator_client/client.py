import argparse
import asyncio
import json
import random
import time

import aiohttp

MODEL = "unsloth/Llama-3.2-1B-Instruct"


def load_conversations(trace_path, single_turn=False):
    """Groups the trace entries by conversation, turns in order.

    With single_turn, only the first turn of each conversation is kept.
    """
    with open(trace_path) as f:
        entries = json.load(f)
    conversations = {}
    for entry in entries:
        conversations.setdefault(entry["conversation_id"], []).append(entry)
    for turns in conversations.values():
        turns.sort(key=lambda entry: entry["turn"])
        if single_turn:
            del turns[1:]
    return list(conversations.values())


def get_start_times(conversations, rate, seed, time_scale=1.0):
    """When each conversation sends its first request, in seconds.

    The trace can give a send_time, divided by time_scale. If it doesn't, the
    conversations arrive as a poisson process, so the gaps between them are
    exponential.
    """
    rng = random.Random(seed)
    start_times = []
    time_now = 0.0
    for turns in conversations:
        if "send_time" in turns[0]:
            start_times.append(turns[0]["send_time"] / time_scale)
        else:
            time_now += rng.expovariate(rate)
            start_times.append(time_now)
    return start_times


def get_think_times(conversations, mean_think_time, seed):
    """How long the user waits before each turn after the first one.

    The ShareGPT trace has no timestamps, so the wait is exponential with the
    given mean, in seconds.
    """
    rng = random.Random(seed + 1)
    think_times = []
    for turns in conversations:
        think_times.append([
            rng.expovariate(1 / mean_think_time) if mean_think_time else 0.0
            for _ in turns[1:]
        ])
    return think_times


def get_request_id(entry):
    """Sent to the server, so its prefix cache stats can be matched to a
    conversation and turn. A mixed trace also names the workload, which the
    server's eviction policy can use."""
    request_id = f"conv{entry['conversation_id']}-turn{entry['turn']}"
    if "workload" in entry:
        return f"{entry['workload']}-{request_id}"
    return request_id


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
    headers = {"X-Request-Id": get_request_id(entry)}
    async with session.post(f"{url}/v1/completions",
                            json=body,
                            headers=headers) as response:
        record["status"] = response.status
        result = await response.json()
    record["latency"] = time.monotonic() - start - record["send_time"]

    if record["status"] == 200:
        record["num_output_tokens"] = result["usage"]["completion_tokens"]
    return record


async def run_conversation(session, url, model, turns, start_time,
                           think_times, start, time_scale=1.0):
    await asyncio.sleep(max(0, start_time - (time.monotonic() - start)))
    records = []
    for i, entry in enumerate(turns):
        if i > 0 and "send_time" in entry:
            # A trace with timestamps: send the turn at its time, but not
            # before the previous response arrived.
            send_time = entry["send_time"] / time_scale
            await asyncio.sleep(max(0, send_time - (time.monotonic() - start)))
        elif i > 0 and "think_time" in entry:
            # The trace says how long the user thinks after the response
            await asyncio.sleep(entry["think_time"] / time_scale)
        elif i > 0:
            await asyncio.sleep(think_times[i - 1])
        record = await send_request(session, url, model, entry, start)
        records.append(record)
        # The next turn needs this response, so stop if it failed
        if record["status"] != 200:
            break
    return records


async def run_client(conversations,
                     url,
                     model,
                     rate,
                     seed,
                     mean_think_time=0.0,
                     time_scale=1.0):
    start_times = get_start_times(conversations, rate, seed, time_scale)
    think_times = get_think_times(conversations, mean_think_time, seed)
    start = time.monotonic()
    # A new connection for every request. With think time a pooled connection
    # can sit idle until the server closes it, and reusing it right then
    # fails with ServerDisconnectedError.
    connector = aiohttp.TCPConnector(limit=0, force_close=True)
    timeout = aiohttp.ClientTimeout(total=None)
    async with aiohttp.ClientSession(connector=connector,
                                     timeout=timeout) as session:
        results = await asyncio.gather(*[
            run_conversation(session, url, model, turns, start_time,
                             think_time, start, time_scale)
            for turns, start_time, think_time in zip(
                conversations, start_times, think_times)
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
    parser.add_argument("--think-time", type=float, default=0.0,
                        help="mean seconds a user waits between turns")
    parser.add_argument("--single-turn", action="store_true",
                        help="only send the first turn of each conversation")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--time-scale", type=float, default=1.0,
                        help="divide the send_time of the trace by this")
    args = parser.parse_args()

    conversations = load_conversations(args.trace, args.single_turn)
    results = asyncio.run(
        run_client(conversations, args.url, args.model, args.rate, args.seed,
                   args.think_time, args.time_scale))
    with open(args.output, "w") as f:
        json.dump(results, f)

    num_failed = sum(1 for r in results if r["status"] != 200)
    mean_latency = sum(r["latency"] for r in results) / len(results)
    print(f"Sent {len(results)} requests, {num_failed} failed, "
          f"mean latency {mean_latency:.3f}s. Results in {args.output}")


if __name__ == "__main__":
    main()
