from simulator_client.convert_bailian import (BLOCK_SIZE, block_tokens,
                                              convert, find_roots,
                                              prompt_tokens)


def request(chat_id, parent, timestamp, hash_ids, input_length=None,
            output_length=5):
    return {
        "chat_id": chat_id,
        "parent_chat_id": parent,
        "timestamp": timestamp,
        "input_length": input_length or BLOCK_SIZE * len(hash_ids),
        "output_length": output_length,
        "type": "text",
        "turn": 1,
        "hash_ids": hash_ids,
    }


def test_same_hash_same_tokens_and_trace_name_matters():
    assert block_tokens("a", 7) == block_tokens("a", 7)
    assert block_tokens("a", 7) != block_tokens("a", 8)
    assert block_tokens("a", 7) != block_tokens("b", 7)
    tokens = block_tokens("a", 7)
    assert len(tokens) == BLOCK_SIZE
    assert all(1000 <= t < 128000 for t in tokens)


def test_shared_hashes_give_a_shared_prefix():
    first = prompt_tokens("a", [1, 2, 3], 48)
    second = prompt_tokens("a", [1, 2, 4], 48)
    assert first[:32] == second[:32]
    assert first[32:] != second[32:]


def test_last_block_can_be_partial():
    tokens = prompt_tokens("a", [1, 2], 20)
    assert len(tokens) == 20
    assert tokens[16:] == block_tokens("a", 2)[:4]


def test_find_roots_follows_parents():
    requests = [request(1, -1, 0, [1]), request(2, 1, 1, [1]),
                request(3, 2, 2, [1]), request(4, 99, 3, [1])]
    # 4's parent is not in the requests, so it starts a conversation
    assert find_roots(requests) == {1: 1, 2: 1, 3: 1, 4: 4}


def test_convert_groups_turns_and_keeps_times():
    requests = [
        request(1, -1, 100.0, [1, 2]),
        request(2, 1, 130.0, [1, 2, 3]),
        request(3, -1, 110.0, [5]),
        request(4, -1, 500.0, [6]),  # after the window
        request(5, -1, 120.0, [7], input_length=40000),  # too long
        # The prompt fits, but not with the output
        request(6, -1, 121.0, [8], input_length=32000, output_length=1000),
    ]
    entries = convert(requests, "t", start=100, duration=300, sample=1.0,
                      max_model_len=32768, seed=0)
    by_conversation = {}
    for e in entries:
        by_conversation.setdefault(e["conversation_id"], []).append(e)
    assert sorted(len(v) for v in by_conversation.values()) == [1, 2]
    two_turns = next(v for v in by_conversation.values() if len(v) == 2)
    assert [e["turn"] for e in two_turns] == [0, 1]
    assert [e["send_time"] for e in two_turns] == [0.0, 30.0]
    # The second turn starts with the first turn's prompt
    first, second = two_turns
    assert second["prompt_token_ids"][:32] == first["prompt_token_ids"]
    assert all(len(e["output_token_ids"]) == 5 for e in entries)
    assert all(e["workload"] == "t" for e in entries)


def test_sample_keeps_whole_conversations():
    requests = []
    for root in range(200):
        requests.append(request(2 * root, -1, root, [root]))
        requests.append(request(2 * root + 1, 2 * root, root + 0.5, [root]))
    entries = convert(requests, "t", 0, 1000, sample=0.5,
                      max_model_len=32768, seed=0)
    turns = {}
    for e in entries:
        turns.setdefault(e["conversation_id"], []).append(e["turn"])
    assert 60 < len(turns) < 140
    assert all(sorted(t) == [0, 1] for t in turns.values())
