import asyncio
import time
from typing import List, Set, Tuple

from vllm import envs
from vllm.executor.executor_base import ExecutorAsyncBase, ExecutorBase
from vllm.logger import init_logger
from vllm.lora.request import LoRARequest
from vllm.model_executor.layers.sampler import SamplerOutput
from vllm.prompt_adapter.request import PromptAdapterRequest
from vllm.sequence import ExecuteModelRequest
from vllm.simulator import Simulator

logger = init_logger(__name__)


class SimulatorExecutor(ExecutorBase):
    """Executor that never touches a GPU. It has no worker and loads no model,
    so the scheduler and cache manager run as usual but the tokens come from
    the Simulator.
    """

    uses_ray: bool = False

    def _init_executor(self) -> None:
        eos_token_id = self.model_config.hf_config.eos_token_id
        if isinstance(eos_token_id, list):
            eos_token_id = eos_token_id[0]
        self.simulator = Simulator(
            envs.VLLM_SIMULATOR_TRACE,
            eos_token_id,
            self.cache_config.block_size,
            stats_path=envs.VLLM_SIMULATOR_STATS,
            decode_ms=envs.VLLM_SIMULATOR_DECODE_MS,
            prefill_ms_per_token=envs.VLLM_SIMULATOR_PREFILL_MS_PER_TOKEN)
        self.last_step_end = 0.0

    def get_wait_time(self, execute_model_req: ExecuteModelRequest) -> float:
        """How long to wait so this step takes as long as on a GPU. The time
        the engine spent since the last step (scheduling, processing the
        outputs) counts as part of it."""
        step_time = self.simulator.get_step_time(
            execute_model_req.seq_group_metadata_list)
        return max(0.0, step_time - (time.monotonic() - self.last_step_end))

    def determine_num_available_blocks(self) -> Tuple[int, int]:
        return self.simulator.num_gpu_blocks, 0

    def initialize_cache(self, num_gpu_blocks: int,
                         num_cpu_blocks: int) -> None:
        logger.info("# GPU blocks: %d, # CPU blocks: %d", num_gpu_blocks,
                    num_cpu_blocks)

    def execute_model(
            self,
            execute_model_req: ExecuteModelRequest) -> List[SamplerOutput]:
        # Take as long as the GPU would, so time based things like LRU and
        # the reuse gaps are realistic.
        time.sleep(self.get_wait_time(execute_model_req))
        outputs = self.simulator.execute_model(
            execute_model_req.seq_group_metadata_list)
        self.last_step_end = time.monotonic()
        return outputs

    def add_lora(self, lora_request: LoRARequest) -> bool:
        raise NotImplementedError("LoRA is not supported by the simulator")

    def remove_lora(self, lora_id: int) -> bool:
        raise NotImplementedError("LoRA is not supported by the simulator")

    def pin_lora(self, lora_id: int) -> bool:
        raise NotImplementedError("LoRA is not supported by the simulator")

    def list_loras(self) -> Set[int]:
        return set()

    def add_prompt_adapter(
            self, prompt_adapter_request: PromptAdapterRequest) -> bool:
        raise NotImplementedError(
            "Prompt adapters are not supported by the simulator")

    def remove_prompt_adapter(self, prompt_adapter_id: int) -> bool:
        raise NotImplementedError(
            "Prompt adapters are not supported by the simulator")

    def pin_prompt_adapter(self, prompt_adapter_id: int) -> bool:
        raise NotImplementedError(
            "Prompt adapters are not supported by the simulator")

    def list_prompt_adapters(self) -> Set[int]:
        return set()

    def check_health(self) -> None:
        return


class SimulatorExecutorAsync(SimulatorExecutor, ExecutorAsyncBase):

    async def execute_model_async(
            self,
            execute_model_req: ExecuteModelRequest) -> List[SamplerOutput]:
        await asyncio.sleep(self.get_wait_time(execute_model_req))
        outputs = self.simulator.execute_model(
            execute_model_req.seq_group_metadata_list)
        self.last_step_end = time.monotonic()
        return outputs
