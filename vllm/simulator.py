import json
import time
from typing import Dict, List, Optional, Tuple

from vllm.logger import init_logger
from vllm.model_executor.layers.sampler import SamplerOutput
from vllm.sequence import (CompletionSequenceGroupOutput, Logprob,
                           SequenceGroupMetadata, SequenceOutput)

logger = init_logger(__name__)

NUM_GPU_BLOCKS = 8192
# Used for requests that are not in the trace.
FILLER_TOKEN_ID = 1000
FILLER_OUTPUT_LEN = 16


class Simulator:
    """Replaces the model. Instead of running on a GPU, it looks up each
    prompt in a trace and returns the recorded output tokens.

    The trace is a json file with a list of entries like this:
        {"prompt_token_ids": [1, 2, 3], "output_token_ids": [4, 5, 6]}

    If stats_path is set, it also writes a jsonl file with what the prefix
    cache did, one line per event:
        {"type": "request", ...}  a prompt was prefilled, and how much of it
                                  was found in the cache
        {"type": "block", ...}    a full block was used. hit is true if it
                                  came from the cache, false if it had to be
                                  computed (in a prefill or a decode)
    A block is named by a hash of its tokens and all the tokens before it,
    like vLLM does, so the same name always means the same cached data.
    This assumes chunked prefill is off.
    """

    def __init__(self,
                 trace_path: Optional[str],
                 eos_token_id: int,
                 block_size: int,
                 stats_path: Optional[str] = None,
                 decode_ms: float = 0.0,
                 prefill_ms_per_token: float = 0.0):
        self.eos_token_id = eos_token_id
        self.block_size = block_size
        self.num_gpu_blocks = NUM_GPU_BLOCKS
        self.num_trace_misses = 0
        self.decode_ms = decode_ms
        self.prefill_ms_per_token = prefill_ms_per_token
        self.trace: Dict[Tuple[int, ...], List[int]] = {}
        if trace_path is not None:
            self.load_trace(trace_path)

        self.stats_file = None
        if stats_path is not None:
            self.stats_file = open(stats_path, "w")
            logger.info("Simulator writes prefix cache stats to %s",
                        stats_path)
        # Hash of the last full block of each sequence, and how many full
        # blocks it has, so decode blocks can be named without rehashing.
        self.last_block: Dict[int, Tuple[Optional[int], int]] = {}

    def load_trace(self, trace_path: str) -> None:
        with open(trace_path) as f:
            entries = json.load(f)
        for entry in entries:
            prompt = tuple(entry["prompt_token_ids"])
            self.trace[prompt] = list(entry["output_token_ids"])
        logger.info("Simulator loaded %d requests from %s", len(self.trace),
                    trace_path)

    def get_next_token(self, prompt: Tuple[int, ...], num_output: int) -> int:
        """Returns the output token at position num_output for this prompt."""
        if prompt in self.trace:
            output = self.trace[prompt]
        else:
            if num_output == 0:
                self.num_trace_misses += 1
                logger.warning("Prompt with %d tokens is not in the trace, "
                               "using filler tokens", len(prompt))
            output = [FILLER_TOKEN_ID] * FILLER_OUTPUT_LEN

        if num_output < len(output):
            return output[num_output]
        return self.eos_token_id

    def get_step_time(
            self,
            seq_group_metadata_list: List[SequenceGroupMetadata]) -> float:
        """How long a GPU would take for this step, in seconds."""
        if not seq_group_metadata_list:
            return 0.0
        num_computed_tokens = 0
        for seq_group in seq_group_metadata_list:
            if seq_group.is_prompt:
                num_cached = len(seq_group.computed_block_nums
                                 or []) * self.block_size
                num_computed_tokens += max(
                    0, seq_group.token_chunk_size - num_cached)
        return (self.decode_ms +
                self.prefill_ms_per_token * num_computed_tokens) / 1000

    def write_stats(self, record: dict) -> None:
        self.stats_file.write(json.dumps(record) + "\n")

    def record_prefill(self, request_id: str, seq_id: int,
                       token_ids: List[int], num_cached_blocks: int,
                       now: float) -> None:
        self.write_stats({
            "type": "request",
            "time": now,
            "request_id": request_id,
            "num_prompt_tokens": len(token_ids),
            "num_cached_tokens": num_cached_blocks * self.block_size,
        })
        block_hash = None
        num_blocks = len(token_ids) // self.block_size
        for i in range(num_blocks):
            block = tuple(token_ids[i * self.block_size:(i + 1) *
                                    self.block_size])
            block_hash = hash((block_hash, block))
            self.write_stats({
                "type": "block",
                "time": now,
                "request_id": request_id,
                "block": block_hash,
                "hit": i < num_cached_blocks,
            })
        self.last_block[seq_id] = (block_hash, num_blocks)

    def record_decode(self, request_id: str, seq_id: int,
                      token_ids: List[int], now: float) -> None:
        # This step computes the last token. If that fills a block, the block
        # is now in the cache and later prompts can hit it.
        if seq_id not in self.last_block:
            return
        block_hash, num_blocks = self.last_block[seq_id]
        if len(token_ids) < (num_blocks + 1) * self.block_size:
            return
        block = tuple(token_ids[num_blocks * self.block_size:(num_blocks + 1) *
                                self.block_size])
        block_hash = hash((block_hash, block))
        self.write_stats({
            "type": "block",
            "time": now,
            "request_id": request_id,
            "block": block_hash,
            "hit": False,
        })
        self.last_block[seq_id] = (block_hash, num_blocks + 1)

    def execute_model(
            self, seq_group_metadata_list: List[SequenceGroupMetadata]
    ) -> List[SamplerOutput]:
        """Does what the model runner does, but only returns the tokens."""
        now = time.time()
        group_outputs = []
        for seq_group in seq_group_metadata_list:
            # The model runner records how much of the prompt was found in
            # the prefix cache, the engine reports it later.
            num_cached_blocks = len(seq_group.computed_block_nums or [])
            if seq_group.is_prompt and num_cached_blocks:
                for seq_data in seq_group.seq_data.values():
                    seq_data.update_num_cached_tokens(num_cached_blocks *
                                                      self.block_size)

            if self.stats_file is not None:
                for seq_id, seq_data in seq_group.seq_data.items():
                    # After a preemption the prefill also has the outputs
                    token_ids = seq_data.get_token_ids()
                    if seq_group.is_prompt:
                        self.record_prefill(seq_group.request_id, seq_id,
                                            token_ids, num_cached_blocks, now)
                    else:
                        self.record_decode(seq_group.request_id, seq_id,
                                           token_ids, now)

            samples = []
            # Skip sampling when this is only a chunk of a longer prompt.
            if seq_group.do_sample:
                for seq_id, seq_data in seq_group.seq_data.items():
                    token = self.get_next_token(seq_data.prompt_token_ids,
                                                seq_data.get_output_len())
                    samples.append(
                        SequenceOutput(parent_seq_id=seq_id,
                                       output_token=token,
                                       logprobs={token: Logprob(0.0)}))
            group_outputs.append(CompletionSequenceGroupOutput(samples, None))
        if self.stats_file is not None:
            self.stats_file.flush()
        return [SamplerOutput(outputs=group_outputs)]
