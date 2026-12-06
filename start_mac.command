#!/usr/bin/env bash
# Naqsh Khwan OCR — run on macOS (double-click this file in Finder)
set -e
cd "$(dirname "$0")"
echo; echo "  ====== Naqsh Khwan OCR ======"; echo

PY=""
command -v python3 >/dev/null 2>&1 && PY=python3
if [ -z "$PY" ]; then
  echo "  [!] Python3 nahi mila. python.org se install karen:"
  echo "      https://www.python.org/downloads/macos/"
  read -p "  Enter dabayen..."; exit 1
fi

if [ ! -x ".venv/bin/python" ]; then
  echo "  Pehli baar setup ho raha hai... (chand minute, internet chahiye)"
  "$PY" -m venv .venv
  if [ -d wheelhouse ]; then
    .venv/bin/python -m pip install --no-index --find-links wheelhouse -r requirements-runtime.txt
  else
    .venv/bin/python -m pip install -r requirements-runtime.txt
  fi
  echo "  Setup mukammal."
fi

URLFILE="$(mktemp)"
export NAQSH_MODEL_DIR="$(pwd)/models/versions/v3_panj_v3"
echo "  Editor chal raha hai... (yeh window khula rakhen)"
.venv/bin/python -m naqsh gui --scanner --lan --project "$HOME/NaqshProjects/default" --port 8700 --no-browser --url-file "$URLFILE" &
SRV=$!
for i in $(seq 1 30); do [ -s "$URLFILE" ] && break; sleep 1; done
URL="$(cat "$URLFILE" 2>/dev/null)"; [ -z "$URL" ] && URL="http://127.0.0.1:8700/"
echo "  Browser mein khol raha hoon: $URL"
open "$URL" >/dev/null 2>&1 || true
echo "  Band karne ke liye editor mein 'x', ya Ctrl+C."
wait $SRV
