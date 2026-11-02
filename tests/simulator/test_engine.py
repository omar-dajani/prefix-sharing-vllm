"""Run these with VLLM_SIMULATOR=1 so vLLM picks the simulator."""
import json
import random

import pytest

from vllm import EngineArgs, LLMEngine, SamplingParams, envs
from vllm.executor.simulator_executor import SimulatorExecutor

pytestmark = pytest.mark.skipif(not envs.VLLM_SIMULATOR,
                                reason="set VLLM_SIMULATOR=1 to run")

MODEL = "facebook/opt-125m"
EOS = 2


def make_trace(num_requests, prompt_len, output_len, seed=0):
    rng = random.Random(seed)
    trace = []
    for _ in range(num_requests):
        trace.append({
            "prompt_token_ids":
            [rng.randint(100, 5000) for _ in range(prompt_len)],
            "output_token_ids":
            [rng.randint(100, 5000) for _ in range(output_len)],
        })
    return trace


def make_engine(tmp_path, monkeypatch, trace, **engine_kwargs):
    trace_file = tmp_path / "trace.json"
    trace_file.write_text(json.dumps(trace))
    monkeypatch.setenv("VLLM_SIMULATOR_TRACE", str(trace_file))
    monkeypatch.setenv("VLLM_NO_USAGE_STATS", "1")
    return LLMEngine.from_engine_args(
        EngineArgs(model=MODEL, **engine_kwargs))


def run_until_done(engine, trace):
    """Adds every request in the trace and steps until all are finished."""
    for i, entry in enumerate(trace):
        engine.add_request(str(i),
                           {"prompt_token_ids": entry["prompt_token_ids"]},
                           SamplingParams(max_tokens=200))
    finished = {}
    num_steps = 0
    while engine.has_unfinished_requests():
        num_steps += 1
        for output in engine.step():
            if output.finished:
                finished[output.request_id] = output
    return finished, num_steps


def check_outputs(finished, trace):
    assert len(finished) == len(trace)
    for i, entry in enumerate(trace):
        tokens = list(finished[str(i)].outputs[0].token_ids)
        assert tokens == entry["output_token_ids"] + [EOS]


def test_engine_uses_simulator_executor(tmp_path, monkeypatch):
    engine = make_engine(tmp_path, monkeypatch, make_trace(1, 10, 5))
    assert type(engine.model_executor) is SimulatorExecutor


def test_outputs_come_from_trace(tmp_path, monkeypatch):
    trace = make_trace(1, prompt_len=20, output_len=10)
    engine = make_engine(tmp_path, monkeypatch, trace)
    finished, _ = run_until_done(engine, trace)
    check_outputs(finished, trace)
    assert finished["0"].outputs[0].finish_reason == "stop"


def test_max_tokens_stops_early(tmp_path, monkeypatch):
    trace = make_trace(1, prompt_len=20, output_len=10)
    engine = make_engine(tmp_path, monkeypatch, trace)
    engine.add_request("0", {"prompt_token_ids": trace[0]["prompt_token_ids"]},
                       SamplingParams(max_tokens=4))
    while engine.has_unfinished_requests():
        for output in engine.step():
            if output.finished:
                tokens = list(output.outputs[0].token_ids)
                assert tokens == trace[0]["output_token_ids"][:4]
                assert output.outputs[0].finish_reason == "length"


def test_continuous_batching(tmp_path, monkeypatch):
    # 20 requests but only 4 can run at once, the rest wait in the queue
    trace = make_trace(20, prompt_len=30, output_len=15)
    engine = make_engine(tmp_path, monkeypatch, trace, max_num_seqs=4)
    finished, num_steps = run_until_done(engine, trace)
    check_outputs(finished, trace)

    total_tokens = 20 * 16
    assert num_steps < total_tokens


def test_prefix_caching(tmp_path, monkeypatch):
    # 2 requests share the first 32 tokens, which is 2 blocks of 16 tokens
    trace = make_trace(2, prompt_len=48, output_len=5)
    trace[1]["prompt_token_ids"][:32] = trace[0]["prompt_token_ids"][:32]
    engine = make_engine(tmp_path, monkeypatch, trace,
                         enable_prefix_caching=True)

    first, _ = run_until_done(engine, trace[:1])
    assert not first["0"].num_cached_tokens

    engine.add_request("1", {"prompt_token_ids": trace[1]["prompt_token_ids"]},
                       SamplingParams(max_tokens=200))
    second = None
    while engine.has_unfinished_requests():
        for output in engine.step():
            if output.finished:
                second = output
    assert second.num_cached_tokens == 32
    assert list(second.outputs[0].token_ids) == (trace[1]["output_token_ids"] +
                                                 [EOS])


def test_no_prefix_hits_when_caching_is_off(tmp_path, monkeypatch):
    trace = make_trace(2, prompt_len=48, output_len=5)
    trace[1]["prompt_token_ids"] = list(trace[0]["prompt_token_ids"])
    engine = make_engine(tmp_path, monkeypatch, trace,
                         enable_prefix_caching=False)
    run_until_done(engine, trace[:1])
    engine.add_request("1", {"prompt_token_ids": trace[1]["prompt_token_ids"]},
                       SamplingParams(max_tokens=200))
    while engine.has_unfinished_requests():
        for output in engine.step():
            if output.finished:
                assert not output.num_cached_tokens


def test_chunked_prefill(tmp_path, monkeypatch):
    # 200 token prompts are split into chunks of at most 64 tokens
    trace = make_trace(3, prompt_len=200, output_len=10)
    engine = make_engine(tmp_path, monkeypatch, trace,
                         enable_chunked_prefill=True,
                         max_num_batched_tokens=64,
                         max_num_seqs=8)
    finished, _ = run_until_done(engine, trace)
    check_outputs(finished, trace)


def test_preemption(tmp_path, monkeypatch):
    # The cache only has room for about 2 requests, so the scheduler has to
    # preempt requests and run them again later
    trace = make_trace(6, prompt_len=60, output_len=60)
    engine = make_engine(tmp_path, monkeypatch, trace,
                         num_gpu_blocks_override=16)
    finished, _ = run_until_done(engine, trace)
    check_outputs(finished, trace)
    assert engine.scheduler[0].num_cumulative_preemption > 0
