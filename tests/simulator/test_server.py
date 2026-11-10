import json
import os
import socket
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor

import pytest
import requests
from transformers import AutoTokenizer

MODEL = "facebook/opt-125m"


@pytest.fixture(scope="module")
def tokenizer():
    return AutoTokenizer.from_pretrained(MODEL)


def get_free_port():
    with socket.socket() as s:
        s.bind(("", 0))
        return s.getsockname()[1]


def encode(tokenizer, text):
    return tokenizer(text).input_ids


@pytest.fixture(scope="module")
def trace(tokenizer):
    prompts = [
        "The capital of France is",
        "Roses are red, violets are",
        "One plus one equals",
        "The sun rises in the",
    ]
    outputs = [
        " Paris, a very old city.",
        " blue and sugar is sweet.",
        " two.",
        " east and sets in the west.",
    ]
    return [{
        "prompt": prompt,
        "output": output,
        "prompt_token_ids": encode(tokenizer, prompt),
        "output_token_ids": tokenizer(output,
                                      add_special_tokens=False).input_ids,
    } for prompt, output in zip(prompts, outputs)]


@pytest.fixture(scope="module")
def server(trace, tmp_path_factory):
    trace_file = tmp_path_factory.mktemp("trace") / "trace.json"
    trace_file.write_text(json.dumps(trace))
    port = get_free_port()

    env = dict(os.environ)
    env["VLLM_SIMULATOR"] = "1"
    env["VLLM_SIMULATOR_TRACE"] = str(trace_file)
    env["VLLM_NO_USAGE_STATS"] = "1"
    command = [
        sys.executable, "-m", "vllm.entrypoints.openai.api_server",
        "--model", MODEL, "--enable-prefix-caching", "--port", str(port)
    ]
    process = subprocess.Popen(command, env=env)

    url = f"http://localhost:{port}"
    for _ in range(120):
        assert process.poll() is None, "server stopped while starting"
        try:
            if requests.get(f"{url}/health").status_code == 200:
                break
        except requests.ConnectionError:
            pass
        time.sleep(1)
    else:
        process.kill()
        pytest.fail("server did not start in 2 minutes")

    yield url
    process.terminate()
    process.wait(timeout=30)


def complete(url, prompt_token_ids, max_tokens=50):
    response = requests.post(f"{url}/v1/completions",
                             json={
                                 "model": MODEL,
                                 "prompt": prompt_token_ids,
                                 "max_tokens": max_tokens,
                                 "temperature": 0,
                             })
    assert response.status_code == 200
    return response.json()


def test_output_comes_from_trace(server, trace):
    entry = trace[0]
    result = complete(server, entry["prompt_token_ids"])
    choice = result["choices"][0]
    assert choice["text"] == entry["output"]
    assert choice["finish_reason"] == "stop"


def test_max_tokens(server, trace, tokenizer):
    entry = trace[0]
    result = complete(server, entry["prompt_token_ids"], max_tokens=2)
    choice = result["choices"][0]
    assert choice["text"] == tokenizer.decode(entry["output_token_ids"][:2])
    assert choice["finish_reason"] == "length"
    assert result["usage"]["completion_tokens"] == 2


def test_many_requests_at_once(server, trace):
    entries = trace * 8
    with ThreadPoolExecutor(max_workers=len(entries)) as pool:
        results = list(
            pool.map(lambda e: complete(server, e["prompt_token_ids"]),
                     entries))
    for entry, result in zip(entries, results):
        assert result["choices"][0]["text"] == entry["output"]


def test_prompt_not_in_trace(server, tokenizer):
    result = complete(server, encode(tokenizer, "This is not in the trace"))
    assert result["choices"][0]["finish_reason"] == "stop"
    assert result["usage"]["completion_tokens"] > 0


def test_prefix_cache_hit_rate(server):
    # Same prompt twice, the second one should hit the prefix cache. A prompt
    # is only cached in full blocks, so use a long one.
    prompt = list(range(100, 164))
    complete(server, prompt)
    complete(server, prompt)

    metrics = requests.get(f"{server}/metrics").text
    line = [
        line for line in metrics.splitlines()
        if line.startswith("vllm:gpu_prefix_cache_hit_rate")
    ][0]
    assert float(line.split()[-1]) > 0
