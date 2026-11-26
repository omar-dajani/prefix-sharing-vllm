"""Tells which workload a request belongs to, for workload-aware eviction.

VLLM_WORKLOAD_GROUPING picks how:
    label   the workload name the client put in the request id, as in
            "traceB-conv12-turn0" (vLLM makes it "cmpl-traceB-conv12-turn0-0").
            A serving system knows which application or API key sent a
            request, the name stands for that.
    prefix  no names: requests that start with the same block of tokens
            (usually the same system prompt) are one group, once there have
            been min_group of them. Until then they share the group "other".
    none    every request is in one group.
"""
import re
from collections import defaultdict
from typing import Hashable, List

REQUEST_ID = re.compile(r"^([A-Za-z0-9_]+)-conv\d+-turn\d+")
GROUPINGS = ("label", "prefix", "none")


class WorkloadTagger:

    def __init__(self, grouping: str, block_size: int, min_group: int = 20):
        if grouping not in GROUPINGS:
            raise ValueError(f"Unknown workload grouping {grouping!r}, use "
                             f"one of {', '.join(GROUPINGS)}")
        self.grouping = grouping
        self.block_size = block_size
        self.min_group = min_group
        self.requests_seen: defaultdict = defaultdict(int)

    def tag(self, request_id: str, token_ids: List[int]) -> Hashable:
        if self.grouping == "label":
            # The OpenAI server adds "cmpl-" in front
            if request_id.startswith("cmpl-"):
                request_id = request_id[len("cmpl-"):]
            match = REQUEST_ID.match(request_id)
            return match.group(1) if match else "unknown"
        if self.grouping == "none":
            return "all"
        first_block = tuple(token_ids[:self.block_size])
        self.requests_seen[first_block] += 1
        if self.requests_seen[first_block] >= self.min_group:
            return hash(first_block)
        return "other"
