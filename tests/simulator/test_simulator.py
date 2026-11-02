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
