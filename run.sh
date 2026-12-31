#!/bin/bash
# Same requests twice on one server: answer lengths hidden, then told to the engine. About 45 minutes each on an A40.
# Usage: ./run.sh [MODEL_PATH]     only one of the two: MODES=known ./run.sh     with a trace of the scheduler for why.py: TAILTRACE_OUT=trace.pkl ./run.sh
set -e; cd "$(dirname "$0")"; M=${1:-Qwen/Qwen3-8B}; MODES=${MODES:-hidden known}
python -m sglang.launch_server --model-path "$M" $([ -d "$M" ] || echo --revision b968826d9c46dd6066d109eabc6255188de91218) --port 30000 --random-seed 0 --incremental-streaming-output > server.log 2>&1 & S=$!; trap 'kill $S' EXIT
until curl -sf -m 2 localhost:30000/health > /dev/null; do sleep 2; kill -0 $S; done
for mode in $MODES; do
  curl -s -X POST localhost:30000/flush_cache > /dev/null; sleep 5
  python client.py --workload mixed --run 328 --n 1000 --rate 0.429 --out "mine/$mode" $([ $mode = known ] && echo --exact)
done
python p99.py $(for mode in $MODES; do echo "mine/$mode"; done)
