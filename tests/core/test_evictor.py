import pytest

from vllm.core.evictor import (EvictionPolicy, FIFOEvictor, LFUEvictor,
                               WorkloadAwareHyperbolicEvictor, make_evictor)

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


def test_lfu_update_changes_tie_break():
    evictor = LFUEvictor()

    evictor.add(1, 101, 16, 1.0, 2)
    evictor.add(2, 102, 16, 2.0, 2)
    # Block 1 is accessed again while in the evictor, so it is now newer.
    evictor.update(1, 3.0)

    assert evictor.evict() == (2, 102)
    assert evictor.evict() == (1, 101)


def test_lfu_skips_removed_and_readded_blocks():
    evictor = LFUEvictor()

    evictor.add(1, 101, 16, 1.0, 0)
    evictor.add(2, 102, 16, 2.0, 1)
    # Block 1 is hit, then freed again with a higher count.
    evictor.remove(1)
    evictor.add(1, 101, 16, 3.0, 5)

    assert evictor.evict() == (2, 102)
    assert evictor.evict() == (1, 101)
    assert evictor.num_blocks == 0


def test_fifo_evicts_first_inserted_and_ignores_hits():
    evictor = FIFOEvictor()

    evictor.add(1, 101, 16, 1.0, 0)
    evictor.add(2, 102, 16, 2.0, 0)
    evictor.add(3, 103, 16, 3.0, 0)
    # Block 1 is hit and freed again later: it keeps its position.
    evictor.remove(1)
    evictor.add(1, 101, 16, 10.0, 1)
    evictor.update(2, 20.0)

    assert evictor.evict() == (1, 101)
    assert evictor.evict() == (2, 102)
    assert evictor.evict() == (3, 103)


def test_fifo_evicts_tail_of_a_sequence_first():
    evictor = FIFOEvictor()

    # Blocks of one request are freed first to last with the same time.
    evictor.add(1, 101, 16, 1.0, 0)
    evictor.add(2, 102, 32, 1.0, 0)
    evictor.add(3, 103, 48, 1.0, 0)

    assert evictor.evict() == (3, 103)
    assert evictor.evict() == (2, 102)
    assert evictor.evict() == (1, 101)


def test_fifo_recomputed_content_gets_new_position():
    evictor = FIFOEvictor()

    evictor.add(1, 101, 16, 1.0, 0)
    evictor.add(2, 102, 16, 2.0, 0)
    assert evictor.evict() == (1, 101)

    # The same content is computed again into block 1 later.
    evictor.add(1, 101, 16, 5.0, 0)
    assert evictor.evict() == (2, 102)
    assert evictor.evict() == (1, 101)


def test_fifo_remove_unknown_block_raises_error():
    with pytest.raises(ValueError):
        FIFOEvictor().remove(99)


def test_fifo_evict_empty_cache_raises_error():
    with pytest.raises(ValueError, match="No usable cache memory left"):
        FIFOEvictor().evict()


def test_make_evictor_creates_fifo():
    assert isinstance(make_evictor(EvictionPolicy.FIFO), FIFOEvictor)


def test_make_evictor_creates_wahc():
    assert isinstance(make_evictor(EvictionPolicy.WAHC),
                      WorkloadAwareHyperbolicEvictor)


def test_wahc_new_blocks_go_by_their_workload():
    evictor = WorkloadAwareHyperbolicEvictor()
    # Workload "a": most new blocks are used again soon. "b": none are.
    for i in range(20):
        evictor.on_use(1000 + i, "a", 0.0)
        evictor.on_use(1000 + i, "a", 5.0)
        evictor.on_use(2000 + i, "b", 0.0)
    evictor.on_use(101, "a", 10.0)
    evictor.on_use(102, "b", 10.0)
    evictor.add(1, 101, 16, 10.0, 0)
    evictor.add(2, 102, 16, 10.0, 0)
    assert evictor.evict() == (2, 102)


def test_wahc_keeps_the_block_used_more_often():
    evictor = WorkloadAwareHyperbolicEvictor()
    for t in range(10):
        evictor.on_use(101, "a", float(t))
    evictor.on_use(102, "a", 0.0)
    evictor.on_use(102, "a", 9.0)
    evictor.add(1, 101, 16, 9.0, 9)
    evictor.add(2, 102, 16, 9.0, 1)
    assert evictor.evict() == (2, 102)


def test_wahc_remembers_evicted_blocks():
    evictor = WorkloadAwareHyperbolicEvictor()
    for t in range(5):
        evictor.on_use(101, "a", float(t))
    evictor.add(1, 101, 16, 4.0, 4)
    assert evictor.evict() == (1, 101)
    # Computed again later: still known as a block used many times
    evictor.on_use(101, "a", 6.0)
    evictor.on_use(102, "a", 6.0)
    evictor.add(1, 101, 16, 6.0, 0)
    evictor.add(2, 102, 16, 6.0, 0)
    assert evictor.evict() == (2, 102)


def test_wahc_ties_evict_the_deeper_block():
    evictor = WorkloadAwareHyperbolicEvictor()
    evictor.on_use(101, "a", 0.0)
    evictor.on_use(102, "a", 0.0)
    evictor.add(1, 101, 16, 0.0, 0)
    evictor.add(2, 102, 32, 0.0, 0)
    assert evictor.evict() == (2, 102)


def test_wahc_remove_and_count():
    evictor = WorkloadAwareHyperbolicEvictor()
    for i in range(100):
        evictor.on_use(1000 + i, "a", 0.0)
        evictor.add(i, 1000 + i, 16, 0.0, 0)
    evictor.remove(5)
    assert evictor.num_blocks == 99
    assert 5 not in evictor
    evicted = {evictor.evict()[0] for _ in range(99)}
    assert evicted == set(range(100)) - {5}
    with pytest.raises(ValueError):
        evictor.evict()
    with pytest.raises(ValueError):
        evictor.remove(5)
