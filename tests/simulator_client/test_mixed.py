import random

import pytest

from simulator_client.client import get_request_id
from simulator_client.make_mixed_trace import add_poisson_times, mix
from simulator_client.offline_cache import (HyperbolicPolicy, LruPolicy,
                                            Request, simulate)
from simulator_client.plot_mixed import workload_of


def entry(conversation_id, turn, send_time=None, tokens=(1, 2)):
    e = {
        "conversation_id": conversation_id,
        "turn": turn,
        "prompt_token_ids": list(tokens),
        "output_token_ids": [7],
    }
    if send_time is not None:
        e["send_time"] = send_time
    return e


def test_mix_renumbers_and_names_the_workloads():
    timed = [entry(0, 0, 5.0), entry(0, 1, 9.0), entry(1, 0, 2000.0)]
    chat = [entry(0, 0), entry(0, 1), entry(1, 0)]
    mixed = mix([("api", timed), ("chat", chat)], duration=100, sample=1.0,
                rate=1.0, think_time=30.0, seed=0)
    by_conversation = {}
    for e in mixed:
        by_conversation.setdefault(e["conversation_id"], []).append(e)
    # api conversation 1 starts after the 100 s
    workloads = sorted(turns[0]["workload"]
                       for turns in by_conversation.values())
    assert workloads == ["api", "chat", "chat"]
    for turns in by_conversation.values():
        assert "send_time" in turns[0]
        for turn in turns[1:]:
            assert "send_time" in turn or "think_time" in turn
    # Conversations are numbered in the order they start
    starts = [by_conversation[c][0]["send_time"]
              for c in sorted(by_conversation)]
    assert starts == sorted(starts)


def test_poisson_times_stop_at_the_duration():
    conversations = [[entry(i, 0)] for i in range(1000)]
    timed = add_poisson_times(conversations, 50, 2.0, 30.0,
                              random.Random(0))
    assert 60 < len(timed) < 140
    assert all(turns[0]["send_time"] < 50 for turns in timed)


def test_request_ids_name_the_workload():
    assert get_request_id(entry(3, 1)) == "conv3-turn1"
    assert get_request_id({**entry(3, 1), "workload": "traceB"}) == \
        "traceB-conv3-turn1"
    assert workload_of("cmpl-traceB-conv3-turn1-0") == "traceB"


def request(time, workload, blocks, num_prompt=None):
    return Request(time, workload, blocks[0], num_prompt or 16 * len(blocks),
                   len(blocks), blocks)


def test_offline_lru_hits_and_evicts():
    requests = [request(0, "a", [1, 2]), request(1, "a", [3, 4]),
                request(2, "a", [1, 2])]
    counts = simulate(requests, LruPolicy(), num_blocks=2)
    # 1 and 2 were evicted by 3 and 4
    assert counts["a"][0] == 0
    counts = simulate(requests, LruPolicy(), num_blocks=4)
    assert counts["a"][0] == 31


def test_offline_wahc_drops_the_workload_that_is_not_reused():
    requests = []
    t = 0.0
    # "chat" blocks come back, "api" blocks never do
    for i in range(30):
        requests.append(request(t, "chat", [1000 + i]))
        requests.append(request(t + 1, "chat", [1000 + i]))
        requests.append(request(t + 1, "api", [2000 + i]))
        t += 2
    requests.append(request(t, "chat", [1]))
    requests.append(request(t, "api", [2]))
    requests.append(request(t + 1, "api", [3]))  # needs a block
    requests.append(request(t + 2, "chat", [1]))
    counts = simulate(requests, HyperbolicPolicy(mode="wa-new", sample=1000),
                      num_blocks=2)
    # The last chat request found its block
    assert counts["chat"][0] >= 15
