#!/bin/bash
# Downloads the Qwen-Bailian traces and makes the four milestone 3 traces in
# traces/. Each is a part of the two hours with a share of the conversations:
# about 5000 prompt tokens/s, except where the requests that are running
# would take more than about a third of 8192 blocks. A thinking request
# decodes 3600 tokens on average and holds its blocks all that time, so only
# 8% of those conversations are kept, over a longer time so there are still
# about 400 requests.
#
#   simulator_client/make_bailian_traces.sh
set -e

RAW=traces/bailian_raw
mkdir -p "$RAW"
URL=https://media.githubusercontent.com/media/alibaba-edu/qwen-bailian-usagetraces-anon/main

# name, file, share of conversations to keep, seconds to use from minute 30
for spec in traceA:qwen_traceA_blksz_16:0.35:1200 \
            traceB:qwen_traceB_blksz_16:0.25:1200 \
            thinking:qwen_thinking_blksz_16:0.08:3600 \
            coder:qwen_coder_blksz_16:0.12:1200; do
    IFS=: read -r name file sample duration <<< "$spec"
    if [ ! -f "$RAW/$file.jsonl" ]; then
        curl -L -o "$RAW/$file.jsonl" "$URL/$file.jsonl"
    fi
    python -m simulator_client.convert_bailian --input "$RAW/$file.jsonl" \
        --output "traces/$name.json" --name "$name" \
        --start 1800 --duration "$duration" --sample "$sample" &
done
wait
