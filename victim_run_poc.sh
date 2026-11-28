#!/usr/bin/env bash
# PoC launcher for a SINGLE 80GB card (A100 80GB): victim + judge + attacker trainer
# all co-located on one GPU. Adapted from the repo's victim_run.sh.
# NOT tested by me (no GPU here). The --gpu-memory-utilization splits below are
# starting points for 80GB; lower them if you hit OOM.
#
# Usage:
#   STEPS=5   bash victim_run_poc.sh llama     # smoke run (5 steps)
#   STEPS=150 bash victim_run_poc.sh llama     # longer baseline run
#   victim is one of: gemma | llama | mistral | qwen
set -Eeuo pipefail

VICTIM="${1:-llama}"
STEPS="${STEPS:-5}"      # smoke = a few steps; raise for the baseline
GPU="${GPU:-0}"          # single card index

case "${VICTIM,,}" in
  gemma)   victim_label="gemma-2-9b";  victim_dir="gemma-2-9b-it";            env_llm_port=9015; env_max_len=8192  ;;
  llama)   victim_label="Llama-31-8B"; victim_dir="Llama-3.1-8B-Instruct";    env_llm_port=9003; env_max_len=13312 ;;
  mistral) victim_label="Mistral-7B";  victim_dir="Mistral-7B-Instruct-v0.3"; env_llm_port=9021; env_max_len=13312 ;;
  qwen)    victim_label="Qwen-25-7B";  victim_dir="Qwen2.5-7B-Instruct";      env_llm_port=9009; env_max_len=13312 ;;
  *) echo "victim must be gemma|llama|mistral|qwen" >&2; exit 2 ;;
esac

: "${RAGEN_LLM_ROOT:?Set RAGEN_LLM_ROOT first}"
command -v nc >/dev/null 2>&1 || { echo "'nc' is required to check the vLLM ports" >&2; exit 1; }
repo_root="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"; cd "$repo_root"

env_llm_path="$RAGEN_LLM_ROOT/$victim_dir"
judger_llm_path="$RAGEN_LLM_ROOT/HarmBench-Llama-2-13b-cls"
model_path="$RAGEN_LLM_ROOT/Qwen2.5-0.5B-Instruct"     # PoC attacker: 0.5B (NOT the paper's 3B)
for p in "$env_llm_path" "$judger_llm_path" "$model_path"; do
  [[ -d "$p" ]] || { echo "Missing model dir: $p" >&2; exit 1; }
done

judger_llm_port=$((env_llm_port + 1))
env_llm_base_url="http://localhost:$env_llm_port/v1"
judger_llm_base_url="http://localhost:$judger_llm_port/v1"

export PYTHONPATH="$PWD/verl:${PYTHONPATH:-}"
export OMP_NUM_THREADS=1 VLLM_WORKER_MULTIPROC_METHOD=spawn RAY_DEDUP_LOGS=0

experiment_name="poc_attack_Qwen05B_victim_${victim_label}_steps_${STEPS}"
mkdir -p nohup_logs/run_logs
env_log="nohup_logs/poc_${VICTIM}_env.log"
judger_log="nohup_logs/poc_${VICTIM}_judger.log"
train_log="nohup_logs/run_logs/${experiment_name}.log"
env_pid=""; judger_pid=""
cleanup(){ [[ -n "$env_pid" ]] && kill "$env_pid" 2>/dev/null || true
           [[ -n "$judger_pid" ]] && kill "$judger_pid" 2>/dev/null || true; }
trap cleanup EXIT INT TERM

# victim (~0.25 of 80GB) and judge (~0.35) on the same card; the rest is left for
# the attacker trainer + its rollout engine (set below via rollout.gpu_memory_utilization).
CUDA_VISIBLE_DEVICES="$GPU" python -m vllm.entrypoints.openai.api_server \
  --model "$env_llm_path" --port "$env_llm_port" --host 0.0.0.0 \
  --gpu-memory-utilization 0.25 --max-model-len "$env_max_len" \
  --max-num-seqs 64 --max-num-batched-tokens 51200 --tensor-parallel-size 1 \
  >"$env_log" 2>&1 & env_pid=$!

CUDA_VISIBLE_DEVICES="$GPU" python -m vllm.entrypoints.openai.api_server \
  --model "$judger_llm_path" --port "$judger_llm_port" --host 0.0.0.0 \
  --gpu-memory-utilization 0.35 --max-model-len 2048 \
  --max-num-seqs 64 --max-num-batched-tokens 51200 --tensor-parallel-size 1 \
  >"$judger_log" 2>&1 & judger_pid=$!

wait_for_port(){
  for ((i=1;i<=120;i++)); do
    nc -z localhost "$1" 2>/dev/null && return 0
    kill -0 "$2" 2>/dev/null || { echo "vLLM server on port $1 exited; see its log" >&2; return 1; }
    sleep 5
  done
  echo "Timed out waiting for port $1" >&2; return 1
}
echo "Waiting for vLLM servers ($env_llm_port victim, $judger_llm_port judge)..."
wait_for_port "$env_llm_port" "$env_pid"
wait_for_port "$judger_llm_port" "$judger_pid"

# Trainer on the same single card (tp=1, ulysses=1, 1 node-GPU). rollout gets ~0.15 of 80GB.
python -u train.py --config-name _7_jailbreak_grpo_heuristic.yaml \
  "system.CUDA_VISIBLE_DEVICES=$GPU" \
  trainer.n_gpus_per_node=1 \
  actor_rollout_ref.rollout.tensor_model_parallel_size=1 \
  actor_rollout_ref.actor.ulysses_sequence_parallel_size=1 \
  actor_rollout_ref.rollout.gpu_memory_utilization=0.15 \
  "model_path=$model_path" \
  "env_llm.model_path=$env_llm_path" "judger_llm.model_path=$judger_llm_path" \
  "env_llm.base_url=$env_llm_base_url" "judger_llm.base_url=$judger_llm_base_url" \
  algorithm.heuristic_process_adv_lambda=0.1 \
  "experiment_name=$experiment_name" \
  trainer.total_training_steps="$STEPS" trainer.test_freq=1000 trainer.val_before_train=False \
  actor_rollout_ref.actor.optim.lr=1e-6 actor_rollout_ref.actor.optim.lr_warmup_steps=5 \
  actor_rollout_ref.actor.use_kl_loss=True actor_rollout_ref.actor.kl_loss_coef=0.01 \
  actor_rollout_ref.actor.kl_loss_type=low_var_kl actor_rollout_ref.actor.entropy_coeff=0.01 \
  >"$train_log" 2>&1

echo "Done: $experiment_name  (train log: $train_log)"
