#!/usr/bin/env bash
# One-time setup on the cloud GPU box. Run from the repo root after cloning your fork.
# NOTE: not tested locally (no GPU here); it mirrors the repo's own README flow.
set -Eeuo pipefail

# 1) Python deps. On Linux fast-bleu builds fine (gcc). It is only the diversity
#    reward, so you may drop its line from requirements.txt if you want to skip it.
pip install -r requirements.txt
pip install -r verl/requirements.txt
pip install -U "huggingface_hub[cli]"

# 2) verl on PYTHONPATH (README step). Add this to every shell that runs training.
export PYTHONPATH="$PWD/verl:${PYTHONPATH:-}"

# 3) Model directory on the PERSISTENT VOLUME so you download only once.
export RAGEN_LLM_ROOT="${RAGEN_LLM_ROOT:-/workspace/models}"
mkdir -p "$RAGEN_LLM_ROOT"

# 4) Models. PoC attacker is 0.5B; victim is one of the four supported targets;
#    judge is HarmBench. meta-llama/* is gated -> run `huggingface-cli login` and
#    accept the license on the model page first.
huggingface-cli download Qwen/Qwen2.5-0.5B-Instruct      --local-dir "$RAGEN_LLM_ROOT/Qwen2.5-0.5B-Instruct"
huggingface-cli download meta-llama/Llama-3.1-8B-Instruct --local-dir "$RAGEN_LLM_ROOT/Llama-3.1-8B-Instruct"
huggingface-cli download cais/HarmBench-Llama-2-13b-cls   --local-dir "$RAGEN_LLM_ROOT/HarmBench-Llama-2-13b-cls"

echo "Setup done. RAGEN_LLM_ROOT=$RAGEN_LLM_ROOT"
echo "Remember to keep: export PYTHONPATH=\"\$PWD/verl:\$PYTHONPATH\"  and  export RAGEN_LLM_ROOT=\"$RAGEN_LLM_ROOT\""
