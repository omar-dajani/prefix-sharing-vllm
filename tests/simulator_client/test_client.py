import asyncio
import json
import os
import socket
import subprocess
import sys
import time

import pytest
import requests
from aiohttp import web

from simulator_client.client import (MODEL, get_start_times,
                                     get_think_times, load_conversations,
                                     run_client)
from simulator_client.convert_sharegpt import convert

def make_entry(conversation_id, turn, **extra):
    return {
        "conversation_id": conversation_id,
        "turn": turn,
        "prompt_token_ids": [conversation_id, turn],
        "output_token_ids": [7, 8, 9],
        **extra,
    }


def test_load_conversations_groups_and_orders_turns(tmp_path):
    entries = [make_entry(0, 1), make_entry(1, 0), make_entry(0, 0)]
    trace = tmp_path / "trace.json"
    trace.write_text(json.dumps(entries))

    conversations = load_conversations(str(trace))
    assert len(conversations) == 2
    assert [e["turn"] for e in conversations[0]] == [0, 1]
    assert [e["conversation_id"] for e in conversations[1]] == [1]


def test_load_conversations_single_turn(tmp_path):
    entries = [make_entry(0, 1), make_entry(1, 0), make_entry(0, 0)]
    trace = tmp_path / "trace.json"
    trace.write_text(json.dumps(entries))

    conversations = load_conversations(str(trace), single_turn=True)
    assert [[e["turn"] for e in turns] for turns in conversations] == [[0],
                                                                      [0]]


def test_think_times():
    conversations = [[make_entry(i, t) for t in range(3)] for i in range(500)]
    think_times = get_think_times(conversations, 10, seed=0)
    # No wait before the first turn
    assert all(len(waits) == 2 for waits in think_times)
    assert think_times == get_think_times(conversations, 10, seed=0)
    mean = sum(map(sum, think_times)) / 1000
    assert mean == pytest.approx(10, rel=0.1)

    assert get_think_times(conversations, 0, seed=0)[0] == [0.0, 0.0]


def test_start_times_are_poisson():
    conversations = [[make_entry(i, 0)] for i in range(2000)]
    times = get_start_times(conversations, rate=5, seed=0)
    assert times == sorted(times)
    assert times == get_start_times(conversations, rate=5, seed=0)

    # The average gap should be about 1 / rate
    mean_gap = times[-1] / len(times)
    assert mean_gap == pytest.approx(0.2, rel=0.1)


def test_start_times_use_send_time_from_the_trace():
    conversations = [[make_entry(0, 0, send_time=3.5)], [make_entry(1, 0)]]
    times = get_start_times(conversations, rate=1, seed=0)
    assert times[0] == 3.5
    assert times[1] > 0


class FakeServer:
    """Answers like the completions api, and keeps track of what it gets."""

    def __init__(self, fail_on=None):
        self.fail_on = fail_on
        self.bodies = []
        self.request_ids = []
        self.num_active = 0
        self.max_active = 0

    async def completions(self, request):
        body = await request.json()
        self.bodies.append(body)
        self.request_ids.append(request.headers.get("X-Request-Id"))
        if body["prompt"] == self.fail_on:
            return web.json_response({"error": "failed"}, status=500)
        self.num_active += 1
        self.max_active = max(self.max_active, self.num_active)
        await asyncio.sleep(0.1)
        self.num_active -= 1
        return web.json_response(
            {"usage": {
                "completion_tokens": body["max_tokens"]
            }})


def replay(conversations, fail_on=None, rate=1000, think_time=0.0,
           time_scale=1.0):
    fake = FakeServer(fail_on)

    async def run():
        app = web.Application()
        app.router.add_post("/v1/completions", fake.completions)
        runner = web.AppRunner(app)
        await runner.setup()
        site = web.TCPSite(runner, "127.0.0.1", 0)
        await site.start()
        port = runner.addresses[0][1]
        try:
            return await run_client(conversations, f"http://127.0.0.1:{port}",
                                    "model", rate, seed=0,
                                    mean_think_time=think_time,
                                    time_scale=time_scale)
        finally:
            await runner.cleanup()

    return asyncio.run(run()), fake


def test_client_sends_every_request():
    conversations = [[make_entry(i, 0), make_entry(i, 1)] for i in range(3)]
    results, fake = replay(conversations)
    assert len(results) == 6
    assert all(r["status"] == 200 for r in results)
    # Each response should be as long as the trace says
    assert all(r["num_output_tokens"] == 3 for r in results)
    assert all(body["max_tokens"] == 3 for body in fake.bodies)


def test_next_turn_waits_for_the_previous_response():
    conversations = [[make_entry(0, 0), make_entry(0, 1), make_entry(0, 2)]]
    results, _ = replay(conversations)
    assert [r["turn"] for r in results] == [0, 1, 2]
    for before, after in zip(results, results[1:]):
        assert after["send_time"] >= before["send_time"] + before["latency"]


def test_sends_request_ids():
    conversations = [[make_entry(4, 0), make_entry(4, 1)]]
    _, fake = replay(conversations)
    assert fake.request_ids == ["conv4-turn0", "conv4-turn1"]


def test_user_thinks_between_turns():
    conversations = [[make_entry(0, 0), make_entry(0, 1)]]
    results, _ = replay(conversations, think_time=0.5)
    waits = get_think_times(conversations, 0.5, seed=0)[0]
    first, second = results
    assert second["send_time"] >= (first["send_time"] + first["latency"] +
                                   waits[0])


def test_conversations_run_at_the_same_time():
    conversations = [[make_entry(i, 0), make_entry(i, 1)] for i in range(5)]
    _, fake = replay(conversations)
    assert fake.max_active > 1


def test_conversation_stops_after_a_failed_request():
    conversations = [[make_entry(0, 0), make_entry(0, 1)],
                     [make_entry(1, 0), make_entry(1, 1)]]
    results, _ = replay(conversations, fail_on=[0, 0])

    failed = [r for r in results if r["status"] != 200]
    assert [(r["conversation_id"], r["turn"]) for r in failed] == [(0, 0)]
    assert len(results) == 3


def test_requests_start_at_the_poisson_times():
    conversations = [[make_entry(i, 0)] for i in range(5)]
    results, _ = replay(conversations, rate=10)
    expected = get_start_times(conversations, rate=10, seed=0)
    for record, start_time in zip(results, expected):
        assert record["send_time"] >= start_time


def test_turns_are_sent_at_their_send_time():
    # The server takes 0.1 s. Turn 1 is due later than that, turn 2 is due
    # before turn 1's response, so it waits for the response.
    conversations = [[
        make_entry(0, 0, send_time=0.0),
        make_entry(0, 1, send_time=0.3),
        make_entry(0, 2, send_time=0.35),
    ]]
    results, _ = replay(conversations)
    first, second, third = results
    assert 0.3 <= second["send_time"] < 0.38
    assert third["send_time"] >= second["send_time"] + second["latency"]


def test_time_scale_divides_send_times():
    conversations = [[make_entry(0, 0, send_time=0.4)],
                     [make_entry(1, 0, send_time=0.8)]]
    assert get_start_times(conversations, rate=1, seed=0,
                           time_scale=2) == [0.2, 0.4]
    results, _ = replay(conversations, time_scale=4)
    assert [round(r["send_time"], 1) for r in results] == [0.1, 0.2]


def get_free_port():
    with socket.socket() as s:
        s.bind(("", 0))
        return s.getsockname()[1]


@pytest.fixture(scope="module")
def sharegpt_trace(tmp_path_factory):
    from transformers import AutoTokenizer
    tokenizer = AutoTokenizer.from_pretrained(MODEL)

    def chat(*values):
        roles = ["human", "gpt"]
        return [{"from": roles[i % 2], "value": v}
                for i, v in enumerate(values)]

    conversations = [
        {"conversations": chat("Tell me a story about a dragon.",
                               "Once upon a time there was a dragon.",
                               "What was its name?",
                               "Its name was Smaug, and it loved gold.",
                               "Did it have friends?",
                               "No, it lived alone in a mountain.")},
        {"conversations": chat("Give me a recipe for pancakes.",
                               "Mix flour, milk and eggs, then fry them.",
                               "How long do I fry them?",
                               "About two minutes on each side.")},
    ]
    return convert(conversations, tokenizer, 10, True, 8192)


@pytest.fixture(scope="module")
def server(sharegpt_trace, tmp_path_factory):
    trace_file = tmp_path_factory.mktemp("trace") / "trace.json"
    trace_file.write_text(json.dumps(sharegpt_trace))
    port = get_free_port()

    env = dict(os.environ)
    env["VLLM_SIMULATOR"] = "1"
    env["VLLM_SIMULATOR_TRACE"] = str(trace_file)
    env["VLLM_NO_USAGE_STATS"] = "1"
    command = [
        sys.executable, "-m", "vllm.entrypoints.openai.api_server",
        "--model", MODEL, "--enable-prefix-caching", "--max-model-len",
        "8192", "--port", str(port)
    ]
    process = subprocess.Popen(command, env=env)

    url = f"http://localhost:{port}"
    for _ in range(120):
        assert process.poll() is None, "server stopped while starting"
        try:
            if requests.get(f"{url}/health").status_code == 200:
                break
        except requests.ConnectionError:
            pass
        time.sleep(1)
    else:
        process.kill()
        pytest.fail("server did not start in 2 minutes")

    yield url
    process.terminate()
    process.wait(timeout=30)


def test_replay_against_the_simulator(server, sharegpt_trace, tmp_path):
    trace_file = tmp_path / "trace.json"
    trace_file.write_text(json.dumps(sharegpt_trace))
    conversations = load_conversations(str(trace_file))
    results = asyncio.run(run_client(conversations, server, MODEL, 10, 0))

    assert len(results) == len(sharegpt_trace)
    assert all(r["status"] == 200 for r in results)

    by_turn = {(e["conversation_id"], e["turn"]): e for e in sharegpt_trace}
    for record in results:
        entry = by_turn[(record["conversation_id"], record["turn"])]
        assert record["num_output_tokens"] == len(entry["output_token_ids"])

    # Later turns start with the previous prompt, so they hit the cache
    metrics = requests.get(f"{server}/metrics").text
    line = [
        line for line in metrics.splitlines()
        if line.startswith("vllm:gpu_prefix_cache_hit_rate")
    ][0]
    assert float(line.split()[-1]) > 0
