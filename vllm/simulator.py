import json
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
    """

    def __init__(self, trace_path: Optional[str], eos_token_id: int,
                 block_size: int):
        self.eos_token_id = eos_token_id
        self.block_size = block_size
        self.num_gpu_blocks = NUM_GPU_BLOCKS
        self.num_trace_misses = 0
        self.trace: Dict[Tuple[int, ...], List[int]] = {}
        if trace_path is not None:
            self.load_trace(trace_path)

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

    def execute_model(
            self, seq_group_metadata_list: List[SequenceGroupMetadata]
    ) -> List[SamplerOutput]:
        """Does what the model runner does, but only returns the tokens."""
        group_outputs = []
        for seq_group in seq_group_metadata_list:
            # The model runner records how much of the prompt was found in
            # the prefix cache, the engine reports it later.
            if seq_group.is_prompt and seq_group.computed_block_nums:
                num_blocks = len(seq_group.computed_block_nums)
                for seq_data in seq_group.seq_data.values():
                    seq_data.update_num_cached_tokens(num_blocks *
                                                      self.block_size)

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
        return [SamplerOutput(outputs=group_outputs)]
