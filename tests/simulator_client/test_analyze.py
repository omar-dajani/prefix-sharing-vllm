import json

import pytest

from simulator_client.analyze import (hit_fraction_by_turn, hit_fractions,
                                      hit_sources, hits_per_block, load_stats,
                                      num_recomputed_blocks, plot, reuse_gaps,
                                      summarize)


def request(request_id, num_prompt, num_cached, time=0.0):
    return {
        "type": "request",
        "time": time,
        "request_id": request_id,
        "num_prompt_tokens": num_prompt,
        "num_cached_tokens": num_cached,
    }


def block(request_id, name, hit, time):
    return {
        "type": "block",
        "time": time,
        "request_id": request_id,
        "block": name,
        "hit": hit,
    }


REQUESTS = [
    request("cmpl-conv0-turn0-0", 32, 0),
    request("cmpl-conv0-turn1-0", 64, 32),
    request("cmpl-conv1-turn0-0", 32, 16),
    # The same request prefilled again after a preemption
    request("cmpl-conv1-turn0-0", 40, 0),
]

BLOCKS = [
    block("cmpl-conv0-turn0-0", "a", False, 1.0),
    block("cmpl-conv0-turn0-0", "b", False, 1.0),
    block("cmpl-conv1-turn0-0", "a", True, 2.0),
    block("cmpl-conv0-turn1-0", "a", True, 5.0),
    block("cmpl-conv0-turn1-0", "b", True, 5.0),
    # b was evicted and is computed again
    block("cmpl-conv0-turn2-0", "b", False, 9.0),
]


def test_hit_fractions_skip_preemptions():
    assert hit_fractions(REQUESTS) == [0, 0.5, 0.5]


def test_hits_per_block():
    assert sorted(hits_per_block(BLOCKS)) == [1, 2]


def test_reuse_gaps():
    # a: 1 -> 2 -> 5, b: 1 -> 5
    assert sorted(reuse_gaps(BLOCKS)) == [1.0, 3.0, 4.0]


def test_recomputed_blocks():
    assert num_recomputed_blocks(BLOCKS) == 1


def test_hit_sources():
    # conv1 hits a block from conv0, conv0 hits its own blocks twice
    assert hit_sources(BLOCKS) == (2, 1)


def test_hit_fraction_by_turn():
    assert hit_fraction_by_turn(REQUESTS) == {
        0: (pytest.approx(0.25), 2),
        1: (0.5, 1),
    }


def test_load_summarize_and_plot(tmp_path):
    stats = tmp_path / "stats.jsonl"
    stats.write_text("".join(
        json.dumps(r) + "\n" for r in REQUESTS + BLOCKS))
    requests, blocks = load_stats(str(stats))
    assert len(requests) == 4 and len(blocks) == 6

    summary = summarize(requests, blocks)
    assert summary["num_requests"] == 3
    assert summary["num_preemptions"] == 1
    assert summary["token_hit_rate"] == pytest.approx(48 / 128)

    plot([("run", requests, blocks)], str(tmp_path / "figures"))
    assert (tmp_path / "figures" / "hit_fraction_cdf.png").exists()
    assert (tmp_path / "figures" / "reuse_gap_cdf.png").exists()
