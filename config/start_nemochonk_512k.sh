#!/usr/bin/env bash
set -euo pipefail
MODEL_DIR="<MODEL_DIR>"
BASE_CFG="$MODEL_DIR/strata-nemochonk-heretic-compact.json"
PY="<VENV_DIR>/bin/python"
[ -x "$PY" ] || PY="python3"
HOST="${HOST:-127.0.0.1}"
PORT="${PORT:-8095}"

MODE="default"
if [ "${1:-}" = "stop" ] || [ "${1:-}" = "fp8" ] || [ "${1:-}" = "ram20" ] || [ "${1:-}" = "default" ]; then
  MODE="$1"
  shift
fi

if [ "$MODE" = "stop" ]; then
  echo "[nemochonk] stopping NemoChonk 512K server..."
  pkill -TERM -f "serve\.server.*strata-nemochonk-heretic-compact" 2>/dev/null || true
  pkill -TERM -f "strata-nemochonk --serve.*Concise-NemoChonk" 2>/dev/null || true
  sleep 2
  echo "[nemochonk] done."
  exit 0
fi

CFG="$BASE_CFG"
if [ "$MODE" = "fp8" ] || [ "$MODE" = "ram20" ]; then
  CFG="$MODEL_DIR/.strata-nemochonk-override-${MODE}.json"
  "$PY" - "$BASE_CFG" "$CFG" "$MODE" <<'PY'
import json, sys
src, dst, mode = sys.argv[1], sys.argv[2], sys.argv[3]
cfg = json.loads(open(src, encoding="utf-8").read())
if mode == "fp8":
    cfg.setdefault("env", {})["NCX_IDX_K_TYPE"] = "fp8_g64"
elif mode == "ram20":
    for key in ("args", "user_args"):
        arr = list(cfg.get(key, []))
        for i in range(len(arr) - 1):
            if arr[i] == "--ram-gib":
                arr[i + 1] = "20"
        cfg[key] = arr
open(dst, "w", encoding="utf-8").write(json.dumps(cfg, indent=2) + "\n")
PY
fi

echo "================================================================"
echo " NemoChonk-95B 512K RDNA2 Server (mode=$MODE)"
echo " Endpoint: http://$HOST:$PORT/v1  (OpenAI & Anthropic + Vision)"
echo " Config  : $CFG"
echo "================================================================"
cd <REPO_ROOT>/terminal
exec "$PY" -m serve.server \
  --engine strata \
  --config "$CFG" \
  --host "$HOST" \
  --port "$PORT" \
  "$@"
