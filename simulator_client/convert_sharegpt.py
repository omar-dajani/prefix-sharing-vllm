import argparse
import json

from transformers import AutoTokenizer

MODEL = "unsloth/Llama-3.2-1B-Instruct"
# The chat template adds today's date to the prompt, so use a fixed one to
# get the same tokens every time.
DATE_STRING = "10 Nov 2026"
ROLES = ["human", "gpt"]


def clean(messages):
    """Returns the messages as human/gpt pairs, or [] if they can't be used."""
    start = 0
    while start < len(messages) and messages[start]["from"] == "gpt":
        start += 1
    messages = messages[start:]

    # A last human message has no response to replay
    if len(messages) % 2 == 1:
        messages = messages[:-1]

    for i, message in enumerate(messages):
        if message["from"] != ROLES[i % 2] or not message["value"].strip():
            return []
    return messages


def get_prompt_tokens(tokenizer, history):
    text = tokenizer.apply_chat_template(history,
                                         tokenize=False,
                                         add_generation_prompt=True,
                                         date_string=DATE_STRING)
    # The template already has the start token in it
    return tokenizer(text, add_special_tokens=False).input_ids


def convert_conversation(conversation_id, messages, tokenizer, multi_turn,
                         max_prompt_len):
    entries = []
    history = []
    for turn in range(len(messages) // 2):
        question = messages[2 * turn]["value"]
        answer = messages[2 * turn + 1]["value"]

        history.append({"role": "user", "content": question})
        prompt_tokens = get_prompt_tokens(tokenizer, history)
        if len(prompt_tokens) > max_prompt_len:
            break

        entries.append({
            "conversation_id":
            conversation_id,
            "turn":
            turn,
            "prompt_token_ids":
            prompt_tokens,
            "output_token_ids":
            tokenizer(answer, add_special_tokens=False).input_ids,
        })
        if not multi_turn:
            break
        history.append({"role": "assistant", "content": answer})
    return entries


def convert(conversations, tokenizer, num_conversations, multi_turn,
            max_prompt_len):
    entries = []
    num_done = 0
    for conversation in conversations:
        if num_done == num_conversations:
            break
        messages = clean(conversation["conversations"])
        new_entries = convert_conversation(num_done, messages, tokenizer,
                                           multi_turn, max_prompt_len)
        if new_entries:
            entries += new_entries
            num_done += 1
    return entries


def main():
    parser = argparse.ArgumentParser(
        description="Turns the ShareGPT dataset into a simulator trace")
    parser.add_argument("--input", required=True, help="ShareGPT json file")
    parser.add_argument("--output", required=True, help="trace file to write")
    parser.add_argument("--model", default=MODEL,
                        help="model whose tokenizer and chat template to use")
    parser.add_argument("--num-conversations", type=int, default=1000)
    parser.add_argument("--multi-turn", action="store_true",
                        help="replay all turns, not only the first one")
    parser.add_argument("--max-prompt-len", type=int, default=8192,
                        help="stop a conversation when a prompt is longer")
    args = parser.parse_args()

    tokenizer = AutoTokenizer.from_pretrained(args.model)
    with open(args.input) as f:
        conversations = json.load(f)

    entries = convert(conversations, tokenizer, args.num_conversations,
                      args.multi_turn, args.max_prompt_len)
    with open(args.output, "w") as f:
        json.dump(entries, f)
    num_conversations = len({e["conversation_id"] for e in entries})
    print(f"Wrote {len(entries)} requests from {num_conversations} "
          f"conversations to {args.output}")


if __name__ == "__main__":
    main()
