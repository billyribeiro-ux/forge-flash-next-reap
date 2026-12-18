#!/usr/bin/env bash
set -euo pipefail

SESSION="forge-flash-reap"
ATTEMPT=0

while true; do
  ATTEMPT=$((ATTEMPT + 1))
  printf '[acquire_g4] Attempt #%d at %s — requesting G4 (RTX PRO 6000 96GB)...\n' "$ATTEMPT" "$(date -u +%H:%M:%SZ)"
  if colab new -s "$SESSION" --gpu G4; then
    GPU_INFO="$(echo '!nvidia-smi --query-gpu=name,memory.total --format=csv,noheader' | colab exec -s "$SESSION" 2>&1 || true)"
    printf '[acquire_g4] Acquired session %s -> %s\n' "$SESSION" "$GPU_INFO"
    if printf '%s' "$GPU_INFO" | grep -qiE "PRO 6000|H200|97887|98304|95830|143771"; then
      printf '[acquire_g4] VERIFIED TARGET GPU! Inspecting disk & RAM...\n'
      echo '!df -h /content && free -h && nvidia-smi' | colab exec -s "$SESSION"
      exit 0
    else
      printf '[acquire_g4] WARNING: Unexpected GPU (%s) — stopping session and retrying...\n' "$GPU_INFO"
      colab stop -s "$SESSION" || true
    fi
  else
    printf '[acquire_g4] Attempt #%d did not land G4; sleeping 15s before retry...\n' "$ATTEMPT"
  fi
  sleep 15
done
