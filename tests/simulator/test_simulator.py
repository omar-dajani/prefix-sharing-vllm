import json

import pytest

from vllm import SamplingParams
from vllm.sequence import SequenceData, SequenceGroupMetadata
from vllm.simulator import (FILLER_OUTPUT_LEN, FILLER_TOKEN_ID,
                            Simulator)

EOS = 2
BLOCK_SIZE = 16
PROMPT = (5, 6, 7, 8)
OUTPUT = [11, 22, 33]


def make_simulator(tmp_path):
    trace = tmp_path / "trace.json"
    trace.write_text('[{"prompt_token_ids": [5, 6, 7, 8], '
                     '"output_token_ids": [11, 22, 33]}]')
    return Simulator(str(trace), EOS, BLOCK_SIZE)


def make_seq_group(prompt, output=(), do_sample=True, computed_blocks=None):
    seq_data = SequenceData.from_seqs(prompt, output)
    return SequenceGroupMetadata(request_id="req",
                                 is_prompt=len(output) == 0,
                                 seq_data={0: seq_data},
                                 sampling_params=SamplingParams(),
                                 block_tables={0: []},
                                 do_sample=do_sample,
                                 computed_block_nums=computed_blocks)


def next_token(simulator, seq_group):
    outputs = simulator.execute_model([seq_group])
    return outputs[0].outputs[0].samples[0].output_token


def test_returns_trace_tokens_in_order(tmp_path):
    simulator = make_simulator(tmp_path)
    generated = []
    for _ in OUTPUT:
        seq_group = make_seq_group(PROMPT, generated)
        generated.append(next_token(simulator, seq_group))
    assert generated == OUTPUT


def test_returns_eos_when_trace_is_finished(tmp_path):
    simulator = make_simulator(tmp_path)
    seq_group = make_seq_group(PROMPT, OUTPUT)
    assert next_token(simulator, seq_group) == EOS


def test_prompt_not_in_trace_uses_filler_tokens(tmp_path):
    simulator = make_simulator(tmp_path)
    prompt = (1, 2, 3)

    first = make_seq_group(prompt)
    assert next_token(simulator, first) == FILLER_TOKEN_ID
    assert simulator.num_trace_misses == 1

    last = make_seq_group(prompt, [FILLER_TOKEN_ID] * FILLER_OUTPUT_LEN)
    assert next_token(simulator, last) == EOS


def test_one_output_per_sequence_group(tmp_path):
    simulator = make_simulator(tmp_path)
    seq_groups = [make_seq_group(PROMPT), make_seq_group(PROMPT, OUTPUT[:1])]
    outputs = simulator.execute_model(seq_groups)
    assert len(outputs) == 1
    tokens = [group.samples[0].output_token for group in outputs[0].outputs]
    assert tokens == [11, 22]


def test_no_token_when_prefill_is_not_finished(tmp_path):
    simulator = make_simulator(tmp_path)
    seq_group = make_seq_group(PROMPT, do_sample=False)
    outputs = simulator.execute_model([seq_group])
    assert outputs[0].outputs[0].samples == []


def test_records_prefix_cache_hit(tmp_path):
    simulator = make_simulator(tmp_path)
    seq_group = make_seq_group(PROMPT, computed_blocks=[0, 1])
    simulator.execute_model([seq_group])
    seq_data = seq_group.seq_data[0]
    assert seq_data.get_num_cached_tokens() == 2 * BLOCK_SIZE


def make_seq_group_with_chunk(prompt, computed_blocks=None):
    seq_group = make_seq_group(prompt, computed_blocks=computed_blocks)
    seq_group.token_chunk_size = len(prompt)
    return seq_group


def test_step_time(tmp_path):
    simulator = Simulator(None, EOS, BLOCK_SIZE, decode_ms=10,
                          prefill_ms_per_token=0.5)
    assert simulator.get_step_time([]) == 0

    decode = make_seq_group(PROMPT, OUTPUT[:1])
    assert simulator.get_step_time([decode]) == pytest.approx(0.010)

    # 48 prompt tokens, 16 of them in the cache: 10 + 32 * 0.5 ms
    prefill = make_seq_group_with_chunk(tuple(range(48)), computed_blocks=[0])
    assert simulator.get_step_time([prefill, decode]) == pytest.approx(0.026)


def read_stats(path):
    with open(path) as f:
        return [json.loads(line) for line in f]


def test_writes_prefix_cache_stats(tmp_path):
    stats = tmp_path / "stats.jsonl"
    simulator = Simulator(None, EOS, BLOCK_SIZE, stats_path=str(stats))

    # 40 prompt tokens is 2 full blocks, the first one is in the cache
    prompt = tuple(range(40))
    simulator.execute_model([make_seq_group(prompt, computed_blocks=[3])])
    records = read_stats(stats)
    assert records[0] == {
        "type": "request",
        "time": records[0]["time"],
        "request_id": "req",
        "num_prompt_tokens": 40,
        "num_cached_tokens": 16,
    }
    blocks = records[1:]
    assert [b["hit"] for b in blocks] == [True, False]
    assert blocks[0]["block"] != blocks[1]["block"]

    # Decodes fill the third block when the sequence has 48 tokens
    for num_output in range(1, 9):
        simulator.execute_model(
            [make_seq_group(prompt, tuple(range(100, 100 + num_output)))])
    decode_blocks = read_stats(stats)[3:]
    assert len(decode_blocks) == 1
    assert decode_blocks[0]["hit"] is False


def test_block_names_depend_on_the_tokens_before(tmp_path):
    stats = tmp_path / "stats.jsonl"
    simulator = Simulator(None, EOS, BLOCK_SIZE, stats_path=str(stats))
    first, second, other = (tuple(range(16)), tuple(range(16, 32)),
                            tuple(range(100, 116)))
    simulator.execute_model([make_seq_group(first + second)])
    simulator.execute_model([make_seq_group(first + second)])
    simulator.execute_model([make_seq_group(other + second)])
    names = [r["block"] for r in read_stats(stats) if r["type"] == "block"]
    # Same prompt, same names
    assert names[0:2] == names[2:4]
    # Same tokens after a different first block is different data
    assert names[5] != names[1]
