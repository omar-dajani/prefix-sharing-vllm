import pytest

from simulator_client.plot_sweep import infinite_cache_hit_rate
from simulator_client.sweep import RUNS, run_config


def test_run_config_scales_all_times():
    config = run_config("cache4096_lfu", 4.0)
    assert config["num_gpu_blocks"] == 4096
    assert config["eviction_policy"] == "lfu"
    assert config["rate"] == 4.0
    assert config["think_time"] == 7.5
    assert config["decode_ms"] == 2.5
    assert config["prefill_ms_per_token"] == pytest.approx(0.0125)


def test_block_size_runs_keep_the_same_memory():
    memory = {
        block_size * num_blocks
        for name, (block_size, num_blocks, _) in RUNS.items()
        if name.startswith("bs") or name == "cache8192_lru"
    }
    assert memory == {16 * 8192}


def request(request_id, num_prompt, time):
    return {
        "type": "request",
        "time": time,
        "request_id": request_id,
        "num_prompt_tokens": num_prompt,
        "num_cached_tokens": 0,
    }


def block(request_id, name):
    return {"type": "block", "request_id": request_id, "block": name}


def test_infinite_cache_hit_rate():
    requests = [request("a", 32, 0.0), request("b", 48, 1.0)]
    # b starts with a's two blocks, then has a new one
    blocks = [block("a", 1), block("a", 2)]
    blocks += [block("b", 1), block("b", 2), block("b", 3)]
    assert infinite_cache_hit_rate(requests, blocks, 16) == 32 / 80


def test_infinite_cache_hit_rate_stops_at_the_first_miss():
    requests = [request("a", 16, 0.0), request("b", 48, 1.0)]
    # b's second block is new, so its third can't be used either
    blocks = [block("a", 1), block("a", 3)]
    blocks += [block("b", 1), block("b", 2), block("b", 3)]
    assert infinite_cache_hit_rate(requests, blocks, 16) == 16 / 64


def test_full_hit_is_one_token_short():
    requests = [request("a", 32, 0.0), request("b", 32, 1.0)]
    blocks = [block("a", 1), block("a", 2), block("b", 1), block("b", 2)]
    assert infinite_cache_hit_rate(requests, blocks, 16) == 31 / 64
