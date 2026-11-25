import pytest

from simulator_client.plot_workloads import block_uses, characterize


def request(request_id, num_prompt, time):
    return {
        "type": "request",
        "time": time,
        "request_id": request_id,
        "num_prompt_tokens": num_prompt,
        "num_cached_tokens": 0,
    }


def block(request_id, name, hit, time):
    return {
        "type": "block",
        "time": time,
        "request_id": request_id,
        "block": name,
        "hit": hit,
    }


def test_block_uses_count_hits_and_misses():
    blocks = [block("conv0-turn0", "a", False, 0.0),
              block("conv1-turn0", "a", False, 5.0)]
    assert block_uses(blocks)["a"] == [(0.0, 0), (5.0, 1)]


def test_characterize():
    requests = [request("conv0-turn0", 32, 0.0),
                request("conv0-turn1", 48, 10.0),
                request("conv1-turn0", 16, 30.0)]
    blocks = [
        block("conv0-turn0", "a", False, 0.0),
        block("conv0-turn0", "b", False, 0.0),
        # The next turn uses a and b again
        block("conv0-turn1", "a", True, 10.0),
        block("conv0-turn1", "b", True, 10.0),
        block("conv0-turn1", "c", False, 10.0),
        # Another conversation uses a, which was evicted
        block("conv1-turn0", "a", False, 30.0),
    ]
    result = characterize(requests, blocks, 16)
    assert result["num_requests"] == 3
    assert result["num_blocks"] == 3
    assert result["blocks_used_once"] == pytest.approx(1 / 3)
    assert sorted(result["reuse_gaps"]) == [10.0, 10.0, 20.0]
    assert result["median_reuse_gap_s"] == 10.0
    assert result["reuses_from_same_conversation"] == pytest.approx(2 / 3)
    # With nothing evicted: turn 1 gets 32 of 48, conv1 gets 15 of 16
    assert result["infinite_cache_hit_rate"] == pytest.approx(47 / 96)
