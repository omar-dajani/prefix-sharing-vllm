"""Replays a trace against a model of the prefix cache, without vLLM.

    python -m simulator_client.offline_cache --trace traces/mixed.json \
        --blocks 8192 16384 --policies lru lfu fifo belady walfu

Each request uses its prompt blocks (hashed like vLLM, 16 tokens each, every
block depends on all the tokens before it) and then its output blocks. A
prompt hits the leading blocks that are in the cache, up to the first one
that isn't. The cache holds --blocks blocks. When it is full the policy picks
which block to drop, never one of the request that is being served.

It leaves out what vLLM adds around this: blocks of running requests can't
be evicted for as long as the request runs, not only while it is placed,
and there is no preemption. On the milestone 2 runs it was within 0.4
points of vLLM. Requests run in the order of their send times; a ShareGPT
turn without one is placed after the previous turn's estimated latency and
its think time.

Policies: lru, lfu, fifo (like vllm/core/evictor.py), belady (evicts the
block used again furthest in the future, the best any policy can do), and
the ones tried for task 2:
    walfu         workload-aware decayed LFU (WalfuPolicy), the first try
    hyperbolic    hyperbolic caching, no workloads (HyperbolicPolicy)
    wa-hyperbolic hyperbolic, every block valued with its workload's p and H
    wahc          hyperbolic, only blocks not reused yet valued by their
                  workload: what vllm/core/evictor.py implements
    wahc-prefix   wahc with requests grouped by their first block, no labels
    wahc-global   wahc with one group for all requests
and the walfu-* variants of WalfuPolicy.
"""
import argparse
import heapq
import json
import math
from collections import OrderedDict, defaultdict

BLOCK_SIZE = 16
# Simulated GPU time, to place ShareGPT turns that have no send time
DECODE_S = 0.010
PREFILL_S_PER_TOKEN = 0.05e-3


class Request:
    __slots__ = ("time", "workload", "group", "num_prompt", "prompt_blocks",
                 "blocks")

    def __init__(self, time, workload, group, num_prompt, prompt_blocks,
                 blocks):
        self.time = time
        self.workload = workload
        # Requests whose first block is the same: the label-free grouping
        self.group = group
        self.num_prompt = num_prompt
        self.prompt_blocks = prompt_blocks
        self.blocks = blocks


def chain(tokens):
    hashes = []
    h = None
    for i in range(len(tokens) // BLOCK_SIZE):
        h = hash((h, tuple(tokens[i * BLOCK_SIZE:(i + 1) * BLOCK_SIZE])))
        hashes.append(h)
    return hashes


def load_requests(path):
    with open(path) as f:
        entries = json.load(f)
    by_conversation = defaultdict(list)
    for e in entries:
        by_conversation[e["conversation_id"]].append(e)
    requests = []
    for turns in by_conversation.values():
        turns.sort(key=lambda e: e["turn"])
        now = 0.0
        for e in turns:
            prompt = e["prompt_token_ids"]
            output = e["output_token_ids"]
            if "send_time" in e:
                now = max(now, e["send_time"])
            else:
                now += e.get("think_time", 0.0)
            blocks = chain(prompt + output)
            requests.append(
                Request(now, e.get("workload", "all"),
                        blocks[0] if blocks else None, len(prompt),
                        len(prompt) // BLOCK_SIZE, blocks))
            # The next turn can't start before this response is done
            now += len(prompt) * PREFILL_S_PER_TOKEN + len(output) * DECODE_S
    requests.sort(key=lambda r: r.time)
    return requests


class HeapPolicy:
    """A policy that keeps a heap of (key, ...) and drops the smallest key.
    Old entries stay in the heap and are skipped when popped."""

    def __init__(self):
        self.heap = []
        self.version = {}

    def push(self, block, key):
        version = self.version.get(block, 0) + 1
        self.version[block] = version
        heapq.heappush(self.heap, (key, version, block))

    def victim(self, pinned):
        skipped = []
        while self.heap:
            key, version, block = heapq.heappop(self.heap)
            if self.version.get(block) != version:
                continue
            if block in pinned:
                skipped.append((key, version, block))
                continue
            for entry in skipped:
                heapq.heappush(self.heap, entry)
            del self.version[block]
            self.forget(block)
            return block
        raise RuntimeError("every cached block is pinned")

    def forget(self, block):
        pass


class LruPolicy(HeapPolicy):

    def use(self, block, depth, now, hit, request):
        self.push(block, (now, -depth))


class LfuPolicy(HeapPolicy):
    """Fewest hits first, then least recently used. The count starts again
    when the block is evicted, like LFUEvictor."""

    def __init__(self):
        super().__init__()
        self.hits = {}

    def use(self, block, depth, now, hit, request):
        if hit:
            self.hits[block] = self.hits.get(block, 0) + 1
        self.push(block, (self.hits.get(block, 0), now, -depth))

    def forget(self, block):
        self.hits.pop(block, None)


class FifoPolicy(HeapPolicy):

    def __init__(self):
        super().__init__()
        self.inserted = {}

    def use(self, block, depth, now, hit, request):
        if block not in self.inserted:
            self.inserted[block] = now
            self.push(block, (now, -depth))

    def forget(self, block):
        self.inserted.pop(block, None)


class BeladyPolicy(HeapPolicy):
    """Drops the block whose next use is furthest away. Needs the future, so
    it's only a bound for the others."""

    def __init__(self, requests):
        super().__init__()
        # For every use of a block, in order: the request that uses it next
        future = {}
        per_request = []
        for i in range(len(requests) - 1, -1, -1):
            blocks = requests[i].blocks
            per_request.append([future.get(b, math.inf) for b in blocks])
            for block in blocks:
                future[block] = i
        self.order = [n for uses in reversed(per_request) for n in uses]
        self.position = 0

    def use(self, block, depth, now, hit, request):
        next_use = self.order[self.position]
        self.position += 1
        self.push(block, (-next_use, -depth))


class WalfuPolicy:
    """Workload-aware decayed LFU: keeps the blocks expected to be used
    again soonest.

    Every block has a count of its uses that halves every H seconds, and a
    new block starts at p instead of 0:
        p  share of the workload's new blocks that are ever used again
        H  how long the block usually waits between two uses
    The count over H is a guess of how many times per second the block will
    be used, and the block with the lowest one is dropped. Blocks used often
    and soon are kept, blocks of a workload whose blocks are rarely used
    again, or only after a long time, go first.

    p and H are learned from every reuse, also of blocks that were already
    evicted: a bounded history of recent hashes remembers when each block
    was last used and its own gaps. A block's H starts at its workload's
    (geometric mean of the workload's gaps) and moves to its own gaps as it
    is reused, so the hot and the rarely used blocks of a workload each get
    their own.

    Blocks with the same H decay together, so their order doesn't change
    with time. H is rounded to steps of 2^(1/2) and there is one heap per
    step, with the fixed key log2(count / H) + t / H; the value now is
    key - now / H, and an eviction compares the heads of the heaps.
    """

    STEPS_PER_DOUBLING = 2

    def __init__(self, grouping="workload", scale=1.0, prior=True,
                 block_rate=True, rate=True, min_group=20,
                 history=1_000_000, shrink=2.0):
        self.grouping = grouping
        self.scale = scale
        self.prior = prior
        self.block_rate = block_rate
        self.rate = rate
        self.min_group = min_group
        self.shrink = shrink
        self.heaps = defaultdict(list)  # H step -> heap
        # block -> [log2 count at t, t, H step, version]
        self.state = {}
        self.log_gap = {}  # group -> moving mean of log2(gap)
        self.new_blocks = defaultdict(int)
        self.reused_blocks = defaultdict(int)
        self.requests_seen = defaultdict(int)
        # hash -> [last use, number of gaps, mean log2(gap)]
        self.history = OrderedDict()
        self.history_size = history
        self.now = 0.0

    def group_of(self, request):
        if self.grouping == "workload":
            return request.workload
        if self.grouping == "none":
            return "all"
        # Label free: requests that start with the same block, once there
        # have been enough of them to learn from
        if self.requests_seen[request.group] >= self.min_group:
            return request.group
        return "other"

    def start_request(self, request):
        self.requests_seen[request.group] += 1

    def group_log_gap(self, group):
        return self.log_gap.get(group, self.log_gap.get("all", 5.0))

    def reuse_share(self, group):
        if not self.prior:
            return 1e-3
        return (self.reused_blocks[group] + 1) / (self.new_blocks[group] + 2)

    def learn(self, block, group, now):
        """Updates the history with this use, returns the block's log2(H)."""
        record = self.history.pop(block, None)
        if record is None:
            self.new_blocks[group] += 1
            record = [now, 0, 0.0]
        else:
            last_use, num_gaps, mean = record
            gap = math.log2(max(now - last_use, 1e-3))
            for key in (group, "all"):
                old = self.log_gap.get(key)
                self.log_gap[key] = gap if old is None else (0.99 * old +
                                                             0.01 * gap)
            if num_gaps == 0:
                self.reused_blocks[group] += 1
            record = [now, num_gaps + 1, mean + (gap - mean) / (num_gaps + 1)]
        self.history[block] = record
        if len(self.history) > self.history_size:
            self.history.popitem(last=False)
        prior = self.group_log_gap(group)
        num_gaps, mean = record[1], record[2]
        if not self.block_rate or num_gaps == 0:
            return prior + math.log2(self.scale)
        # Few gaps of its own: stay near the workload's
        mixed = (num_gaps * mean + self.shrink * prior) / (num_gaps +
                                                           self.shrink)
        return mixed + math.log2(self.scale)

    def step_of(self, log_half_life):
        return round(log_half_life * self.STEPS_PER_DOUBLING)

    def half_life(self, step):
        return 2**(step / self.STEPS_PER_DOUBLING)

    def value_now(self, block, now):
        """log2 of the expected uses per second (or of the count)."""
        log_count, t, step, _ = self.state[block]
        half_life = self.half_life(step)
        value = log_count - (now - t) / half_life
        return value - math.log2(half_life) if self.rate else value

    def use(self, block, depth, now, hit, request):
        group = self.group_of(request)
        step = self.step_of(self.learn(block, group, now))
        half_life = self.half_life(step)
        old = self.state.get(block)
        if old is None:
            count = self.reuse_share(group)
            version = 1
        else:
            old_half_life = self.half_life(old[2])
            count = 2**(old[0] - (now - old[1]) / old_half_life) + 1
            version = old[3] + 1
        log_count = math.log2(count)
        self.state[block] = [log_count, now, step, version]
        key = log_count + now / half_life
        if self.rate:
            key -= math.log2(half_life)
        # Deeper blocks of a sequence first when tied, like the others
        heapq.heappush(self.heaps[step], (key, -depth, version, block))

    def victim(self, pinned):
        best = None
        for step, heap in self.heaps.items():
            skipped = []
            candidate = None
            while heap:
                key, depth, version, block = heap[0]
                state = self.state.get(block)
                if state is None or state[3] != version or state[2] != step:
                    heapq.heappop(heap)
                elif block in pinned:
                    skipped.append(heapq.heappop(heap))
                else:
                    candidate = heap[0]
                    break
            for entry in skipped:
                heapq.heappush(heap, entry)
            if candidate is None:
                continue
            value = self.value_now(candidate[3], self.now)
            if best is None or (value, candidate[1]) < best[0]:
                best = ((value, candidate[1]), candidate[3])
        if best is None:
            raise RuntimeError("every cached block is pinned")
        block = best[1]
        del self.state[block]
        return block


class HyperbolicPolicy:
    """Hyperbolic caching (Blankstein et al., USENIX ATC 2017), made
    workload aware.

    The value of a block is how often it has been used since it first
    appeared:
        (reuses + p) / (time since its first use + H)
    with p and H of its workload as for WalfuPolicy: p is the share of the
    workload's new blocks that are ever used again, H its typical gap. A new
    block is worth p / H, so blocks of a workload whose blocks are rarely
    used again, or only after a long time, go first. A block used many times
    stays valuable through a quiet spell, and a block nobody uses any more
    loses value as time goes by. The uses are remembered in a bounded
    history of hashes, also after the block is evicted.

    The order changes with time, so an eviction looks at --sample cached
    blocks picked at random and drops the one worth the least, like the
    paper does.
    """

    def __init__(self, grouping="workload", prior=True, sample=64, seed=0,
                 history=1_000_000, workload_aware=True, mode="wa"):
        # mode: "wa" uses p and H for every block, "wa-new" only for blocks
        # not reused yet, "wa-p" uses p and not H
        self.mode = mode
        self.grouping = grouping
        self.prior = prior
        self.sample = sample
        self.workload_aware = workload_aware
        self.rng = __import__("random").Random(seed)
        self.blocks = []  # cached blocks, for sampling
        self.index = {}
        self.group = {}  # block -> group
        self.log_gap = {}
        self.new_blocks = defaultdict(int)
        self.reused_blocks = defaultdict(int)
        self.requests_seen = defaultdict(int)
        self.min_group = 20
        # hash -> [first use, last use, reuses]
        self.history = OrderedDict()
        self.history_size = history
        self.now = 0.0

    group_of = WalfuPolicy.group_of
    start_request = WalfuPolicy.start_request

    def reuse_share(self, group):
        if not self.prior:
            return 1e-3
        return (self.reused_blocks[group] + 1) / (self.new_blocks[group] + 2)

    def half_life(self, group):
        return 2**self.log_gap.get(group, self.log_gap.get("all", 5.0))

    def use(self, block, depth, now, hit, request):
        group = self.group_of(request)
        record = self.history.pop(block, None)
        if record is None:
            self.new_blocks[group] += 1
            record = [now, now, 0]
        else:
            gap = math.log2(max(now - record[1], 1e-3))
            for key in (group, "all"):
                old = self.log_gap.get(key)
                self.log_gap[key] = gap if old is None else (0.99 * old +
                                                             0.01 * gap)
            if record[2] == 0:
                self.reused_blocks[group] += 1
            record = [record[0], now, record[2] + 1]
        self.history[block] = record
        if len(self.history) > self.history_size:
            self.history.popitem(last=False)
        self.group[block] = group
        if block not in self.index:
            self.index[block] = len(self.blocks)
            self.blocks.append(block)

    def value(self, block):
        first, _, reuses = self.history.get(block, (self.now, self.now, 0))
        if not self.workload_aware:
            return reuses / max(self.now - first, 1e-3)
        group = self.group[block]
        age = self.now - first
        if self.mode == "wa-new":
            if reuses:
                return reuses / max(age, 1e-3)
            return self.reuse_share(group) / (age + self.half_life(group))
        if self.mode == "wa-p":
            return (reuses + self.reuse_share(group)) / max(age, 1e-3)
        return (reuses + self.reuse_share(group)) / (age +
                                                     self.half_life(group))

    def victim(self, pinned):
        best = None
        for _ in range(self.sample):
            block = self.blocks[self.rng.randrange(len(self.blocks))]
            if block in pinned:
                continue
            value = self.value(block)
            if best is None or value < best[0]:
                best = (value, block)
        if best is None:
            raise RuntimeError("every sampled block is pinned")
        block = best[1]
        last = self.blocks.pop()
        i = self.index.pop(block)
        if last != block:
            self.blocks[i] = last
            self.index[last] = i
        del self.group[block]
        return block


def make_policy(name, requests, args):
    if name == "lru":
        return LruPolicy()
    if name == "lfu":
        return LfuPolicy()
    if name == "fifo":
        return FifoPolicy()
    if name == "belady":
        return BeladyPolicy(requests)
    if name == "walfu":
        return WalfuPolicy(scale=args.scale)
    if name == "walfu-prefix":
        return WalfuPolicy(grouping="prefix", scale=args.scale)
    if name == "walfu-noprior":
        return WalfuPolicy(scale=args.scale, prior=False)
    if name == "walfu-noblock":
        return WalfuPolicy(scale=args.scale, block_rate=False)
    if name == "walfu-count":
        return WalfuPolicy(scale=args.scale, rate=False)
    if name == "walfu-global":
        return WalfuPolicy(grouping="none", scale=args.scale)
    if name == "hyperbolic":
        return HyperbolicPolicy(workload_aware=False)
    if name == "wa-hyperbolic":
        return HyperbolicPolicy()
    # wahc is what vllm/core/evictor.py implements
    if name == "wahc":
        return HyperbolicPolicy(mode="wa-new")
    if name == "wahc-prefix":
        return HyperbolicPolicy(mode="wa-new", grouping="prefix")
    if name == "wahc-global":
        return HyperbolicPolicy(mode="wa-new", grouping="none")
    raise ValueError(f"unknown policy {name}")


POLICIES = ("lru", "lfu", "fifo", "belady", "walfu", "walfu-prefix",
            "walfu-noprior", "walfu-noblock", "walfu-count", "walfu-global",
            "hyperbolic", "wa-hyperbolic", "wahc", "wahc-prefix",
            "wahc-global")


def simulate(requests, policy, num_blocks):
    """Returns workload -> (cached prompt tokens, prompt tokens)."""
    cache = set()
    counts = defaultdict(lambda: [0, 0])
    for request in requests:
        policy.now = request.time
        if hasattr(policy, "start_request"):
            policy.start_request(request)
        num_hit = 0
        for block in request.blocks[:request.prompt_blocks]:
            if block not in cache:
                break
            num_hit += 1
        pinned = set(request.blocks)
        for depth, block in enumerate(request.blocks):
            hit = block in cache
            cache.add(block)
            policy.use(block, depth, request.time, hit, request)
        while len(cache) > num_blocks:
            cache.discard(policy.victim(pinned))
        # vLLM always computes the last prompt token
        cached = min(num_hit * BLOCK_SIZE, request.num_prompt - 1)
        for key in (request.workload, "all"):
            counts[key][0] += max(0, cached)
            counts[key][1] += request.num_prompt
    return counts


def infinite(requests):
    seen = set()
    counts = defaultdict(lambda: [0, 0])
    for request in requests:
        num_hit = 0
        for block in request.blocks[:request.prompt_blocks]:
            if block not in seen:
                break
            num_hit += 1
        seen.update(request.blocks)
        cached = min(num_hit * BLOCK_SIZE, request.num_prompt - 1)
        for key in (request.workload, "all"):
            counts[key][0] += max(0, cached)
            counts[key][1] += request.num_prompt
    return counts


def main():
    parser = argparse.ArgumentParser(
        description="Replays a trace against a model of the prefix cache")
    parser.add_argument("--trace", required=True)
    parser.add_argument("--blocks", type=int, nargs="+", default=[8192])
    parser.add_argument("--policies", nargs="+", default=list(POLICIES),
                        choices=POLICIES)
    parser.add_argument("--scale", type=float, default=1.0,
                        help="walfu: H as a multiple of the learned reuse "
                        "gap")
    parser.add_argument("--output", help="json file for the results")
    args = parser.parse_args()

    requests = load_requests(args.trace)
    workloads = sorted({r.workload for r in requests})
    columns = ["all"] + workloads
    bound = infinite(requests)
    print(f"{'':22s}" + "".join(f"{c:>10s}" for c in columns))
    print(f"{'infinite':22s}" + "".join(
        f"{bound[c][0] / bound[c][1] * 100:9.1f}%" for c in columns))
    results = {"infinite": {c: bound[c][0] / bound[c][1] for c in columns}}
    for num_blocks in args.blocks:
        for name in args.policies:
            counts = simulate(requests, make_policy(name, requests, args),
                              num_blocks)
            rates = {c: counts[c][0] / counts[c][1] for c in columns}
            results[f"{name}@{num_blocks}"] = rates
            print(f"{name + '@' + str(num_blocks):22s}" + "".join(
                f"{rates[c] * 100:9.1f}%" for c in columns), flush=True)
    if args.output:
        with open(args.output, "w") as f:
            json.dump(results, f, indent=2)


if __name__ == "__main__":
    main()
