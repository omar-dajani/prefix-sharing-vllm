import enum
import heapq
import math
import random
from abc import ABC, abstractmethod
from collections import OrderedDict, defaultdict
from typing import Dict, Hashable, List, Optional, Tuple


class EvictionPolicy(enum.Enum):
    """Enum for eviction policy used by make_evictor to instantiate the correct
       Evictor subclass.
    """
    LRU = enum.auto()
    LFU = enum.auto()
    FIFO = enum.auto()
    WAHC = enum.auto()


class Evictor(ABC):
    """The Evictor subclasses should be used by the BlockAllocator class to
    handle eviction of freed Blocks.
    """

    @abstractmethod
    def __init__(self):
        pass

    @abstractmethod
    def __contains__(self, block_id: int) -> bool:
        pass

    @abstractmethod
    def evict(self) -> Tuple[int, int]:
        """Runs the eviction algorithm and returns the evicted block's
        content hash along with physical block id along with physical block id
        """
        pass

    @abstractmethod
    def add(self, block_id: int, content_hash: int, num_hashed_tokens: int,
            last_accessed: float, access_count: int):
        """Adds block to the evictor, making it a candidate for eviction"""
        pass

    @abstractmethod
    def update(self, block_id: int, last_accessed: float):
        """Update corresponding block's access time in metadata"""
        pass

    @abstractmethod
    def remove(self, block_id: int):
        """Remove a given block id from the cache."""
        pass

    @property
    @abstractmethod
    def num_blocks(self) -> int:
        pass

    def on_use(self, content_hash: int, workload: Optional[Hashable],
               now: float):
        """Called when a request uses a full block: computed for the first
        time or found in the cache. Only evictors that learn from the uses
        need it."""
        pass


class BlockMetaData:
    """Data structure for storing key data describe cached block, so that
    evitor could use to make its decision which one to choose for eviction

    Here we use physical block id as the dict key, as there maybe several
    blocks with the same content hash, but their physical id is unique.
    """

    def __init__(self, content_hash: int, num_hashed_tokens: int,
                 last_accessed: float, access_count: int):
        self.content_hash = content_hash
        self.num_hashed_tokens = num_hashed_tokens
        self.last_accessed = last_accessed
        self.access_count = access_count


class LRUEvictor(Evictor):
    """Evicts in a least-recently-used order using the last_accessed timestamp
    that's recorded in the Block. If there are multiple blocks with
    the same last_accessed time, then the one with the largest num_hashed_tokens
    will be evicted. If two blocks each have the lowest last_accessed time and
    highest num_hashed_tokens value, then one will be chose arbitrarily
    """

    # CLEANUP_THRESHOLD determines the maximum allowable size of the priority
    # queue relative to the free table size. When this threshold is exceeded,
    # a cleanup operation is triggered to reduce memory usage.
    CLEANUP_THRESHOLD = 50

    def __init__(self):
        self.free_table: Dict[int, BlockMetaData] = {}
        self.priority_queue = []

    def __contains__(self, block_id: int) -> bool:
        return block_id in self.free_table

    def evict(self) -> Tuple[int, int]:
        if len(self.free_table) == 0:
            raise ValueError("No usable cache memory left")

        while self.priority_queue:
            # We do not remove outdated entries from the priority queue at the
            # time of updating the last_accessed timestamp. Instead, outdated
            # entries are filtered out here during eviction. Outdated entries
            # would either not in the free table, or have older last accessed
            # time.
            last_accessed, _, block_id, content_hash = heapq.heappop(
                self.priority_queue)
            if (block_id in self.free_table and
                    self.free_table[block_id].last_accessed == last_accessed):
                self.free_table.pop(block_id)
                return block_id, content_hash

        raise ValueError("No usable cache memory left")

    def add(self, block_id: int, content_hash: int, num_hashed_tokens: int,
            last_accessed: float, access_count: int):
        self.free_table[block_id] = BlockMetaData(content_hash,
                                                  num_hashed_tokens,
                                                  last_accessed,
                                                  access_count)
        heapq.heappush(
            self.priority_queue,
            (last_accessed, -num_hashed_tokens, block_id, content_hash))
        self._cleanup_if_necessary()

    def update(self, block_id: int, last_accessed: float):
        self.free_table[block_id].last_accessed = last_accessed

    def _cleanup_if_necessary(self):
        if len(self.priority_queue) > LRUEvictor.CLEANUP_THRESHOLD * len(
                self.free_table):
            self._cleanup()

    def _cleanup(self):
        new_priority_queue: List[Tuple[float, int, int, int]] = []

        for block_id, block in self.free_table.items():
            new_priority_queue.append(
                (block.last_accessed, -block.num_hashed_tokens, block_id,
                 block.content_hash))
        heapq.heapify(new_priority_queue)

        self.priority_queue = new_priority_queue

    def remove(self, block_id: int):
        if block_id not in self.free_table:
            raise ValueError(
                "Attempting to remove block that's not in the evictor")
        self.free_table.pop(block_id)

    @property
    def num_blocks(self) -> int:
        return len(self.free_table)

class LFUEvictor(Evictor):
    """Evicts the least frequently used cache block.

    If multiple blocks have the same access frequency, the least recently
    accessed block is evicted first, then the one with the most hashed tokens
    (the tail of a sequence), then the lowest block id.

    Uses a heap with lazy deletion like LRUEvictor, so an eviction is
    O(log n) instead of a scan over every evictable block. A block's
    access_count can't change while it is in the evictor (a hit removes it
    first), but update() can change last_accessed, so it pushes a new entry
    and the old one is skipped when popped.
    """

    CLEANUP_THRESHOLD = 50

    def __init__(self):
        self.free_table: Dict[int, BlockMetaData] = {}
        self.priority_queue: List[Tuple[int, float, int, int, int]] = []

    def __contains__(self, block_id: int) -> bool:
        return block_id in self.free_table

    @staticmethod
    def _entry(block_id: int,
               block: BlockMetaData) -> Tuple[int, float, int, int, int]:
        return (block.access_count, block.last_accessed,
                -block.num_hashed_tokens, block_id, block.content_hash)

    def evict(self) -> Tuple[int, int]:
        if not self.free_table:
            raise ValueError("No usable cache memory left")

        while self.priority_queue:
            entry = heapq.heappop(self.priority_queue)
            block_id = entry[3]
            block = self.free_table.get(block_id)
            if block is not None and self._entry(block_id, block) == entry:
                self.free_table.pop(block_id)
                return block_id, block.content_hash

        raise ValueError("No usable cache memory left")

    def add(self, block_id: int, content_hash: int, num_hashed_tokens: int,
            last_accessed: float, access_count: int):
        block = BlockMetaData(content_hash, num_hashed_tokens, last_accessed,
                              access_count)
        self.free_table[block_id] = block
        heapq.heappush(self.priority_queue, self._entry(block_id, block))
        self._cleanup_if_necessary()

    def update(self, block_id: int, last_accessed: float):
        block = self.free_table[block_id]
        block.last_accessed = last_accessed
        heapq.heappush(self.priority_queue, self._entry(block_id, block))
        self._cleanup_if_necessary()

    def _cleanup_if_necessary(self):
        if len(self.priority_queue) > LFUEvictor.CLEANUP_THRESHOLD * len(
                self.free_table):
            self.priority_queue = [
                self._entry(block_id, block)
                for block_id, block in self.free_table.items()
            ]
            heapq.heapify(self.priority_queue)

    def remove(self, block_id: int):
        if block_id not in self.free_table:
            raise ValueError(
                "Attempting to remove block that's not in the evictor")
        self.free_table.pop(block_id)

    @property
    def num_blocks(self) -> int:
        return len(self.free_table)


class FIFOEvictor(Evictor):
    """Evicts blocks in the order they were first added to the cache, and
    ignores later hits.

    A block's position is the last_accessed time it had the first time its
    content was added to the evictor, i.e. when the request that computed it
    finished. It keeps that position if it is hit and freed again. Blocks of
    the same request share that time, and the one with the most hashed tokens
    goes first, like LRUEvictor. Evicting the first block of a sequence
    first would make the rest of its blocks useless, because a prefix match
    stops at the first block that is missing.
    """

    CLEANUP_THRESHOLD = 50

    def __init__(self):
        self.free_table: Dict[int, BlockMetaData] = {}
        self.priority_queue: List[Tuple[float, int, int, int]] = []
        # content_hash -> time the content was first added. Kept while the
        # block is in use so it keeps its position when it is freed again;
        # dropped when the block is evicted.
        self.inserted_at: Dict[int, float] = {}

    @property
    def num_blocks(self) -> int:
        return len(self.free_table)

    def __contains__(self, block_id: int) -> bool:
        return block_id in self.free_table

    def _entry(self, block_id: int,
               block: BlockMetaData) -> Tuple[float, int, int, int]:
        return (self.inserted_at[block.content_hash],
                -block.num_hashed_tokens, block_id, block.content_hash)

    def evict(self) -> Tuple[int, int]:
        if not self.free_table:
            raise ValueError("No usable cache memory left")

        while self.priority_queue:
            entry = heapq.heappop(self.priority_queue)
            block_id = entry[2]
            block = self.free_table.get(block_id)
            # Skip entries of blocks that were removed (hit) or reused for
            # other content since they were pushed.
            if block is not None and self._entry(block_id, block) == entry:
                self.free_table.pop(block_id)
                self.inserted_at.pop(block.content_hash, None)
                return block_id, block.content_hash

        raise ValueError("No usable cache memory left")

    def add(self, block_id: int, content_hash: int, num_hashed_tokens: int,
            last_accessed: float, access_count: int):
        self.inserted_at.setdefault(content_hash, last_accessed)
        block = BlockMetaData(content_hash, num_hashed_tokens, last_accessed,
                              access_count)
        self.free_table[block_id] = block
        heapq.heappush(self.priority_queue, self._entry(block_id, block))
        self._cleanup_if_necessary()

    def update(self, block_id: int, last_accessed: float):
        # FIFO ignores hits, the position doesn't change.
        self.free_table[block_id].last_accessed = last_accessed

    def _cleanup_if_necessary(self):
        if len(self.priority_queue) > FIFOEvictor.CLEANUP_THRESHOLD * len(
                self.free_table):
            self.priority_queue = [
                self._entry(block_id, block)
                for block_id, block in self.free_table.items()
            ]
            heapq.heapify(self.priority_queue)

    def remove(self, block_id: int):
        if block_id not in self.free_table:
            raise ValueError(
                "Attempting to remove block that's not in the evictor")
        self.free_table.pop(block_id)


class WorkloadAwareHyperbolicEvictor(Evictor):
    """Workload-aware hyperbolic caching, for a mix of workloads.

    Hyperbolic caching (Blankstein et al., USENIX ATC 2017) values a block by
    how often it has been used since it first appeared, reuses / age, so a
    block used many times stays through a quiet spell and a block nobody
    uses any more slowly loses its value. A block that hasn't been reused yet
    has nothing of its own to go on, so it is valued by its workload instead:
        p / (age + H)
    p is the share of the workload's new blocks that are ever used again, H
    its typical time between two uses of a block (geometric mean). Blocks of
    a workload whose blocks are rarely used again, or only after a long
    time, go first.

    p and H are learned from every use, also of blocks that were already
    evicted: a bounded history of content hashes remembers when each was
    first and last used and how often. The allocator reports the uses with
    on_use() and the workload of each request (see vllm/core/workload.py).

    The values change with time, so an eviction looks at SAMPLE evictable
    blocks picked at random and drops the one worth the least, deeper blocks
    of a sequence first when tied, like the paper does.
    """

    SAMPLE = 64
    HISTORY_SIZE = 1_000_000
    # Weight of a new gap in the moving mean of log2(gap)
    GAP_WEIGHT = 0.01
    DEFAULT_LOG2_GAP = 5.0

    def __init__(self, seed: int = 0):
        self.free_table: Dict[int, BlockMetaData] = {}
        self.blocks: List[int] = []  # the keys of free_table, to sample
        self.index: Dict[int, int] = {}
        # content hash -> [first use, last use, reuses]
        self.history: OrderedDict = OrderedDict()
        # content hash -> workload of the request that last used it
        self.workload_of: Dict[int, Hashable] = {}
        self.log2_gap: Dict[Hashable, float] = {}
        self.new_blocks: defaultdict = defaultdict(int)
        self.reused_blocks: defaultdict = defaultdict(int)
        self.rng = random.Random(seed)
        self.now = 0.0

    def __contains__(self, block_id: int) -> bool:
        return block_id in self.free_table

    @property
    def num_blocks(self) -> int:
        return len(self.free_table)

    def on_use(self, content_hash: int, workload: Optional[Hashable],
               now: float):
        self.now = max(self.now, now)
        record = self.history.pop(content_hash, None)
        if record is None:
            self.new_blocks[workload] += 1
            record = [now, now, 0]
        else:
            gap = math.log2(max(now - record[1], 1e-3))
            for key in (workload, None):
                old = self.log2_gap.get(key)
                self.log2_gap[key] = gap if old is None else (
                    (1 - self.GAP_WEIGHT) * old + self.GAP_WEIGHT * gap)
            if record[2] == 0:
                self.reused_blocks[workload] += 1
            record = [record[0], now, record[2] + 1]
        self.history[content_hash] = record
        self.workload_of[content_hash] = workload
        if len(self.history) > self.HISTORY_SIZE:
            old_hash, _ = self.history.popitem(last=False)
            self.workload_of.pop(old_hash, None)

    def reuse_share(self, workload: Optional[Hashable]) -> float:
        return (self.reused_blocks[workload] + 1) / (
            self.new_blocks[workload] + 2)

    def typical_gap(self, workload: Optional[Hashable]) -> float:
        log2_gap = self.log2_gap.get(workload,
                                     self.log2_gap.get(None,
                                                       self.DEFAULT_LOG2_GAP))
        return 2**log2_gap

    def value(self, block_id: int, now: float) -> float:
        content_hash = self.free_table[block_id].content_hash
        first, _, reuses = self.history.get(content_hash, (now, now, 0))
        age = max(now - first, 0.0)
        if reuses:
            return reuses / max(age, 1e-3)
        workload = self.workload_of.get(content_hash)
        return self.reuse_share(workload) / (age +
                                             self.typical_gap(workload))

    def evict(self) -> Tuple[int, int]:
        if not self.free_table:
            raise ValueError("No usable cache memory left")
        now = self.now
        if len(self.blocks) <= self.SAMPLE:
            candidates = self.blocks
        else:
            candidates = [
                self.blocks[self.rng.randrange(len(self.blocks))]
                for _ in range(self.SAMPLE)
            ]
        block_id = min(
            candidates,
            key=lambda b:
            (self.value(b, now), -self.free_table[b].num_hashed_tokens, b))
        content_hash = self.free_table[block_id].content_hash
        self._drop(block_id)
        return block_id, content_hash

    def add(self, block_id: int, content_hash: int, num_hashed_tokens: int,
            last_accessed: float, access_count: int):
        self.free_table[block_id] = BlockMetaData(content_hash,
                                                  num_hashed_tokens,
                                                  last_accessed, access_count)
        if block_id not in self.index:
            self.index[block_id] = len(self.blocks)
            self.blocks.append(block_id)

    def update(self, block_id: int, last_accessed: float):
        self.free_table[block_id].last_accessed = last_accessed

    def remove(self, block_id: int):
        if block_id not in self.free_table:
            raise ValueError(
                "Attempting to remove block that's not in the evictor")
        self._drop(block_id)

    def _drop(self, block_id: int):
        self.free_table.pop(block_id)
        i = self.index.pop(block_id)
        last = self.blocks.pop()
        if last != block_id:
            self.blocks[i] = last
            self.index[last] = i


def make_evictor(eviction_policy: EvictionPolicy) -> Evictor:
    if eviction_policy == EvictionPolicy.LRU:
        return LRUEvictor()
    elif eviction_policy == EvictionPolicy.LFU:
        return LFUEvictor()
    elif eviction_policy == EvictionPolicy.FIFO:
        return FIFOEvictor()
    elif eviction_policy == EvictionPolicy.WAHC:
        return WorkloadAwareHyperbolicEvictor()
    else:
        raise ValueError(f"Unknown cache eviction policy: {eviction_policy}")
