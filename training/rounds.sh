#!/usr/bin/env bash
# Run several rounds in a row, each starting from the previous round's adapter.
#   bash rounds.sh <start adapter dir> <round>:<sft|dpo> [<round>:<sft|dpo> ...]
#   bash rounds.sh runs/b3-comeback/final 1:sft 2:sft 3:dpo 4:dpo
set -euo pipefail
prev=$1; shift
for spec in "$@"; do
  n=${spec%%:*}; mode=${spec#*:}
  if [ "$mode" = dpo ]; then DPO=1 bash round.sh "$n" "$prev"; else bash round.sh "$n" "$prev"; fi
  prev=runs/r$n/final
done
