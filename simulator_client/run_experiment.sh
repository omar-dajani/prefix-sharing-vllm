#!/bin/bash
# Starts the simulator server, replays a trace against it, then stops it.
#
#   simulator_client/run_experiment.sh OUTPUT_DIR [client options...]
#
# The server writes the prefix cache stats to OUTPUT_DIR/stats.jsonl and the
# client writes OUTPUT_DIR/results.json. Server settings can be changed with
# these environment variables:
#   TRACE (sharegpt_trace.json), MODEL (unsloth/Llama-3.2-1B-Instruct),
#   PORT (8000), DECODE_MS (10), PREFILL_MS_PER_TOKEN (0.05),
#   MAX_MODEL_LEN (8192), SERVER_ARGS (extra vllm arguments, e.g.
#   "--block-size 32")
set -e

OUTPUT_DIR=$1
shift
TRACE=${TRACE:-sharegpt_trace.json}
MODEL=${MODEL:-unsloth/Llama-3.2-1B-Instruct}
PORT=${PORT:-8000}
MAX_MODEL_LEN=${MAX_MODEL_LEN:-8192}
mkdir -p "$OUTPUT_DIR"

VLLM_SIMULATOR=1 VLLM_SIMULATOR_TRACE=$TRACE \
    VLLM_SIMULATOR_STATS=$OUTPUT_DIR/stats.jsonl \
    VLLM_SIMULATOR_DECODE_MS=${DECODE_MS:-10} \
    VLLM_SIMULATOR_PREFILL_MS_PER_TOKEN=${PREFILL_MS_PER_TOKEN:-0.05} \
    python -m vllm.entrypoints.openai.api_server --model "$MODEL" \
    --enable-prefix-caching --max-model-len "$MAX_MODEL_LEN" --port "$PORT" \
    $SERVER_ARGS > "$OUTPUT_DIR/server.log" 2>&1 &
SERVER=$!
trap 'kill $SERVER 2>/dev/null; wait $SERVER 2>/dev/null' EXIT

until curl -s "http://localhost:$PORT/health" > /dev/null; do
    if ! kill -0 $SERVER 2>/dev/null; then
        echo "Server stopped, see $OUTPUT_DIR/server.log"
        exit 1
    fi
    sleep 1
done

python -m simulator_client.client --trace "$TRACE" --model "$MODEL" \
    --url "http://localhost:$PORT" --output "$OUTPUT_DIR/results.json" "$@"
