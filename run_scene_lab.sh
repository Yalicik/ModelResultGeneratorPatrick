#!/usr/bin/env bash
# Start the Scene Lab web form (http://127.0.0.1:8766). Extra options go through, e.g. --port 9000, --device cpu.
cd "$(dirname "$0")"
exec scripts/py.sh -m cmrl.scene_lab "$@"
