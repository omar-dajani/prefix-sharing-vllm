import pytest
from transformers import AutoTokenizer

from simulator_client.convert_sharegpt import (MODEL, clean, convert,
                                               convert_conversation)


@pytest.fixture(scope="module")
def tokenizer():
    return AutoTokenizer.from_pretrained(MODEL)


def message(role, value):
    return {"from": role, "value": value}


def conversation(*values):
    """Messages that alternate human, gpt, human, ..."""
    roles = ["human", "gpt"]
    return [message(roles[i % 2], v) for i, v in enumerate(values)]


def test_clean_keeps_a_good_conversation():
    messages = conversation("hi", "hello", "bye", "goodbye")
    assert clean(messages) == messages


def test_clean_drops_leading_gpt_messages():
    messages = [message("gpt", "old answer")] + conversation("hi", "hello")
    assert clean(messages) == conversation("hi", "hello")


def test_clean_drops_last_question_without_answer():
    messages = conversation("hi", "hello", "bye")
    assert clean(messages) == conversation("hi", "hello")


def test_clean_rejects_other_roles():
    messages = [message("system", "be nice")] + conversation("hi", "hello")
    assert clean(messages) == []


def test_clean_rejects_messages_that_do_not_alternate():
    messages = [message("human", "hi"), message("human", "hello")]
    assert clean(messages) == []


def test_clean_rejects_empty_messages():
    assert clean(conversation("hi", " ")) == []
    assert clean([]) == []


def test_single_turn_only_has_the_first_turn(tokenizer):
    messages = conversation("What is 1+1?", "It is 2.", "And 2+2?", "It is 4.")
    entries = convert_conversation(0, messages, tokenizer, False, 8192)
    assert len(entries) == 1
    entry = entries[0]
    assert entry["conversation_id"] == 0 and entry["turn"] == 0
    assert entry["output_token_ids"] == tokenizer(
        "It is 2.", add_special_tokens=False).input_ids

    prompt = tokenizer.decode(entry["prompt_token_ids"])
    assert "What is 1+1?" in prompt
    assert "And 2+2?" not in prompt
    # The prompt ends where the model should start answering
    assert prompt.endswith("assistant<|end_header_id|>\n\n")


def test_multi_turn_prompts_include_the_history(tokenizer):
    messages = conversation("What is 1+1?", "It is 2.", "And 2+2?", "It is 4.")
    entries = convert_conversation(0, messages, tokenizer, True, 8192)
    assert [e["turn"] for e in entries] == [0, 1]

    second = tokenizer.decode(entries[1]["prompt_token_ids"])
    assert "What is 1+1?" in second
    assert "It is 2." in second
    assert "And 2+2?" in second


def test_multi_turn_prompt_starts_with_the_previous_prompt(tokenizer):
    # This is what makes prefix sharing possible
    messages = conversation("Tell me a story.", "Once upon a time.",
                            "Go on.", "The end.", "Thanks.", "You are welcome.")
    entries = convert_conversation(0, messages, tokenizer, True, 8192)
    assert len(entries) == 3
    for before, after in zip(entries, entries[1:]):
        length = len(before["prompt_token_ids"])
        assert after["prompt_token_ids"][:length] == before["prompt_token_ids"]


def test_conversation_stops_when_the_prompt_is_too_long(tokenizer):
    messages = conversation("hi", "hello", "word " * 200, "ok")
    entries = convert_conversation(0, messages, tokenizer, True, 100)
    assert [e["turn"] for e in entries] == [0]
    assert convert_conversation(0, messages, tokenizer, True, 5) == []


def test_convert_skips_bad_conversations_and_stops_at_the_limit(tokenizer):
    conversations = [
        {"conversations": conversation("one", "1")},
        {"conversations": []},
        {"conversations": [message("gpt", "only gpt")]},
        {"conversations": conversation("two", "2")},
        {"conversations": conversation("three", "3")},
    ]
    entries = convert(conversations, tokenizer, 2, False, 8192)
    assert [e["conversation_id"] for e in entries] == [0, 1]
    assert "two" in tokenizer.decode(entries[1]["prompt_token_ids"])
