#!/usr/bin/env bash
# Queue step (generalisation phase): wait until the GPU is free — no hardware-chain script of another session
# ("bash runs/hw_chain*") and no CUDA compute process — in two checks 30 s apart. Used before every GPU line of
# runs/gen_queue.txt (8 GB GPU: one GPU job at a time).
busy() { pgrep -f "bash runs/[h]w_chain" > /dev/null || [ -n "$(nvidia-smi --query-compute-apps=pid --format=csv,noheader 2>/dev/null)" ]; }
while true; do
  if ! busy; then
    sleep 30
    if ! busy; then exit 0; fi
  fi
  sleep 30
done
