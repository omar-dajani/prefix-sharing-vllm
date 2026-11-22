import pytest

from vllm.core.evictor import EvictionPolicy, LFUEvictor, make_evictor

def test_lfu_evicts_least_frequently_used_block():
    evictor = LFUEvictor()

    evictor.add(1, 101, 16, 1.0, 5)
    evictor.add(2, 102, 16, 2.0, 2)
    evictor.add(3, 103, 16, 3.0, 8)

    assert evictor.evict() == (2, 102)
    assert evictor.num_blocks == 2


def test_lfu_breaks_frequency_ties_by_oldest_access():
    evictor = LFUEvictor()

    evictor.add(1, 101, 16, 3.0, 2)
    evictor.add(2, 102, 16, 1.0, 2)
    evictor.add(3, 103, 16, 2.0, 2)

    assert evictor.evict() == (2, 102)


def test_lfu_breaks_timestamp_ties_by_hashed_tokens():
    evictor = LFUEvictor()

    evictor.add(1, 101, 8, 1.0, 2)
    evictor.add(2, 102, 24, 1.0, 2)

    assert evictor.evict() == (2, 102)


def test_lfu_breaks_remaining_ties_by_block_id():
    evictor = LFUEvictor()

    evictor.add(5, 105, 16, 1.0, 2)
    evictor.add(3, 103, 16, 1.0, 2)

    assert evictor.evict() == (3, 103)


def test_lfu_remove_updates_block_count():
    evictor = LFUEvictor()

    evictor.add(1, 101, 16, 1.0, 2)
    evictor.add(2, 102, 16, 2.0, 3)

    evictor.remove(1)

    assert evictor.num_blocks == 1
    assert 1 not in evictor
    assert 2 in evictor


def test_lfu_remove_unknown_block_raises_error():
    evictor = LFUEvictor()

    with pytest.raises(ValueError):
        evictor.remove(99)


def test_lfu_evict_empty_cache_raises_error():
    evictor = LFUEvictor()

    with pytest.raises(ValueError, match="No usable cache memory left"):
        evictor.evict()


def test_make_evictor_creates_lfu():
    evictor = make_evictor(EvictionPolicy.LFU)

    assert isinstance(evictor, LFUEvictor)
