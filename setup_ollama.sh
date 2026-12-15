#!/usr/bin/env bash
# One-time setup: install Ollama, start it, and download the Qwen model.
set -e

MODEL="qwen3:8b"   # fits easily in 16 GB VRAM; qwen3:14b also fits

# 1. Install Ollama (skipped if already installed)
if ! command -v ollama >/dev/null; then
    command -v zstd >/dev/null || sudo apt-get install -y zstd   # installer needs it to unpack
    curl -fsSL https://ollama.com/install.sh | sh
fi

# 2. Start the Ollama server (skipped if already running)
if ! curl -s http://localhost:11434 >/dev/null; then
    nohup ollama serve >/dev/null 2>&1 &
    sleep 3
fi

# 3. Download the model
ollama pull "$MODEL"
echo "Ready: $MODEL"
