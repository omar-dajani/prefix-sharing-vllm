import enum
import heapq
from abc import ABC, abstractmethod
from typing import Dict, List, Tuple


class EvictionPolicy(enum.Enum):
    """Enum for eviction policy used by make_evictor to instantiate the correct
       Evictor subclass.
    """
    LRU = enum.auto()
    LFU = enum.auto()
    FIFO = enum.auto()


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


def make_evictor(eviction_policy: EvictionPolicy) -> Evictor:
    if eviction_policy == EvictionPolicy.LRU:
        return LRUEvictor()
    elif eviction_policy == EvictionPolicy.LFU:
        return LFUEvictor()
    elif eviction_policy == EvictionPolicy.FIFO:
        return FIFOEvictor()
    else:
        raise ValueError(f"Unknown cache eviction policy: {eviction_policy}")
