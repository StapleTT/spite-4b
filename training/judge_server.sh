#!/usr/bin/env bash
# Start or stop the llama-server that judge35.py talks to.
#   bash judge_server.sh start|stop
# Env: JUDGE_MODEL (HF repo:quant), LLAMA_SERVER (binary), JUDGE_PORT, JUDGE_THREADS, JUDGE_CPU_MOE.
# The 35B MoE doesn't fit in 16 GB, so the experts of the first JUDGE_CPU_MOE layers run on the CPU.
set -euo pipefail
M=${JUDGE_MODEL:-HauhauCS/Qwen3.6-35B-A3B-Uncensored-HauhauCS-Aggressive:Q4_K_M}
PORT=${JUDGE_PORT:-8093}; LOG=judge_server.log; PID=judge_server.pid
case "$1" in
  start)
    ${LLAMA_SERVER:-llama-server} -hf "$M" --no-mmproj --port "$PORT" -ngl 99 --n-cpu-moe "${JUDGE_CPU_MOE:-20}" \
      -t "${JUDGE_THREADS:-12}" -np 8 -c 16384 --reasoning off > $LOG 2>&1 &
    echo $! > $PID
    for _ in $(seq 600); do
      curl -sf "localhost:$PORT/health" > /dev/null && { echo "judge server up on $PORT"; exit 0; }
      kill -0 "$(cat $PID)" 2> /dev/null || { echo "judge server died, see $LOG"; exit 1; }
      sleep 1
    done
    echo "judge server timed out, see $LOG"; exit 1 ;;
  stop)
    [ -f $PID ] && kill "$(cat $PID)" 2> /dev/null || true
    rm -f $PID; sleep 5 ;;
esac
