#!/bin/bash
#SBATCH --job-name=muse-tool-check
#SBATCH --partition=asus_pro6000,gigabyte_pro6000
#SBATCH --qos=pro6000_qos
#SBATCH --exclude=cs-gpu-01
#SBATCH --nodes=1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=72G
#SBATCH --time=00:35:00
#SBATCH --output=/home/hybyun0207/aso-internship/pd-pim/results/slurm-%j.log
set -euo pipefail
root=/lustre/hybyun0207/pd-pim
project=/home/hybyun0207/aso-internship/pd-pim
gpu_label=pro6000
weight_args=()
if [[ ${SLURM_JOB_PARTITION:-} == suma_rtx4090 ]]; then
    gpu_label=rtx4090
    weight_args=(--cpu-offload-gb 42)
fi
# Client limits: override at submit time, e.g. MUSE_TIMEOUT=1800 MUSE_MAX_TOKENS=512 sbatch ...
client_args=(--timeout "${MUSE_TIMEOUT:-180}" --max-tokens "${MUSE_MAX_TOKENS:-1024}")
run_timestamp=$(TZ=Asia/Seoul date '+%F_%H:%M')
run_dir="$project/results/$run_timestamp-verify_muse-$gpu_label-1-job$SLURM_JOB_ID"
if (( ${SLURM_RESTART_COUNT:-0} > 0 )); then
    run_dir+="-retry$SLURM_RESTART_COUNT"
fi
mkdir -- "$run_dir"
# Slurm opens this file before the script starts. Its descriptor follows the rename.
mv -- "$project/results/slurm-$SLURM_JOB_ID.log" "$run_dir/check.log"
echo "Results directory: $run_dir"
echo "GPU profile: $gpu_label; weight offload: ${weight_args[*]:-disabled}; client: ${client_args[*]}"
vllm_env=/home/hybyun0207/miniconda3/envs/vllm028
model=/lustre/hybyun0207/models/Muse-Glimmer-30B
runner="$root/envs/runner/bin/python"
serverlog="$run_dir/server.log"
export PATH="$vllm_env/bin:$PATH"
source "$project/scripts/cuda_toolkit.sh"
unset PYTHONPATH
command -v singularity
for file in "$runner" "$vllm_env/bin/vllm" "$model/config.json" "$root/images/django-11099.oci/index.json" "$project/scripts/verify_muse.py"; do
    [[ -r "$file" ]] || { echo "Missing or unreadable: $file" >&2; exit 1; }
done
work=$(mktemp -d /tmp/muse-check.XXXXXXXX)
server_pid=
cleanup() {
    if [[ -n "$server_pid" ]]; then
        kill -TERM "$server_pid" 2>/dev/null || true
        wait "$server_pid" 2>/dev/null || true
    fi
    rm -rf -- "$work"
}
trap cleanup EXIT
trap 'exit 143' TERM
trap 'exit 130' INT
export TMPDIR="$work" APPTAINER_TMPDIR="$work" APPTAINER_CACHEDIR="$work/apptainer" HF_HUB_OFFLINE=1
export MSWEA_GLOBAL_CONFIG_DIR="$work/mini" LITELLM_LOCAL_MODEL_COST_MAP=True
export HF_HOME="$work/hf" XDG_CACHE_HOME="$work/cache" VLLM_NO_USAGE_STATS=1 DO_NOT_TRACK=1
export VLLM_WORKER_MULTIPROC_METHOD=spawn
export PYTHONNOUSERSITE=1
port=$("$runner" -c 'import socket; s=socket.socket(); s.bind(("127.0.0.1",0)); print(s.getsockname()[1]); s.close()')
cd "$work"
hostname
nvidia-smi --query-gpu=name,driver_version,memory.total --format=csv
"$vllm_env/bin/python" - <<'PY'
from importlib.metadata import version
import torch

print("vLLM", version("vllm"), "torch", torch.__version__, "wheel CUDA", torch.version.cuda)
if not torch.cuda.is_available():
    raise SystemExit("CUDA unavailable inside Slurm allocation")
print("Allocated GPU:", torch.cuda.get_device_name(0))
PY
echo "Starting vLLM. Server log: $serverlog"
"$vllm_env/bin/vllm" serve "$model" \
    --served-model-name muse-check --host 127.0.0.1 --port "$port" \
    --dtype bfloat16 --tensor-parallel-size 1 --language-model-only \
    --max-model-len 4096 --max-num-seqs 2 --gpu-memory-utilization 0.90 --enforce-eager \
    --enable-auto-tool-choice --tool-call-parser muse_glimmer --reasoning-parser muse_glimmer \
    ${weight_args[@]+"${weight_args[@]}"} \
    > "$serverlog" 2>&1 &
server_pid=$!
deadline=$((SECONDS + 1100))
while (( SECONDS < deadline )); do
    if curl --noproxy '*' --max-time 2 -fsS -o /dev/null "http://127.0.0.1:$port/health" 2>/dev/null; then
        "$runner" -u "$project/scripts/verify_muse.py" "http://127.0.0.1:$port/v1" --result "$run_dir/result.json" "${client_args[@]}"
        exit $?
    fi
    if ! kill -0 "$server_pid" 2>/dev/null; then tail -40 "$serverlog"; exit 1; fi
    sleep 5
done
echo "Timed out waiting for vLLM readiness" >&2
tail -40 "$serverlog"
exit 1
