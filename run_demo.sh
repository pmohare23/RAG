#!/usr/bin/env bash
# Launch the Gradio demo (starts Ollama if it isn't running).
set -e
cd "$(dirname "$0")"

if ! curl -s http://localhost:11434 >/dev/null; then
    nohup ollama serve >/dev/null 2>&1 &
    sleep 3
fi

PYTHONPATH=src .venv/bin/python -m rag.app
