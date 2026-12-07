#!/bin/bash
#SBATCH --job-name=verify_muse_pd
#SBATCH --partition=asus_pro6000,gigabyte_pro6000
#SBATCH --qos=pro6000_qos
#SBATCH --exclude=cs-gpu-01
#SBATCH --nodes=1
#SBATCH --gres=gpu:2
#SBATCH --cpus-per-task=8
#SBATCH --mem=144G
#SBATCH --time=00:40:00
#SBATCH --output=/home/hybyun0207/aso-internship/pd-pim/results/slurm-%j.log
set -euo pipefail
project=/home/hybyun0207/aso-internship/pd-pim
export PATH="/home/hybyun0207/miniconda3/envs/vllm028/bin:$PATH"
unset PYTHONPATH
export PYTHONNOUSERSITE=1 HF_HUB_OFFLINE=1 VLLM_NO_USAGE_STATS=1 VLLM_WORKER_MULTIPROC_METHOD=spawn
model=/lustre/hybyun0207/models/Muse-Glimmer-30B
gpu_label=pro6000
weight_args=()
if [[ ${SLURM_JOB_PARTITION:-} == suma_rtx4090 ]]; then
    gpu_label=rtx4090
    weight_args=(--cpu-offload-gb 42)
fi
# Client limit: override at submit time, e.g. MUSE_TIMEOUT=1800 sbatch ...
client_args=(--timeout "${MUSE_TIMEOUT:-180}")
run_dir="$project/results/$(TZ=Asia/Seoul date '+%F_%H:%M')-verify_muse_pd-$gpu_label-2-job$SLURM_JOB_ID"
if (( ${SLURM_RESTART_COUNT:-0} > 0 )); then run_dir+="-retry$SLURM_RESTART_COUNT"; fi
mkdir -- "$run_dir"
mv -- "$project/results/slurm-$SLURM_JOB_ID.log" "$run_dir/check.log"
source "$project/scripts/cuda_toolkit.sh"
echo "GPU profile: $gpu_label; weight offload: ${weight_args[*]:-disabled}; client: ${client_args[*]}"
hostname
IFS=, read -ra gpus <<< "${CUDA_VISIBLE_DEVICES:?Missing Slurm GPU allocation}"
if (( ${#gpus[@]} != 2 )) || [[ ${gpus[0]} == "${gpus[1]}" ]]; then
    echo "Expected two distinct allocated GPUs, got $CUDA_VISIBLE_DEVICES" >&2
    exit 1
fi
nvidia-smi --query-gpu=index,uuid,name,memory.total --format=csv
python -c 'from nixl._api import nixl_agent, nixl_agent_config; from importlib.metadata import version; print("NIXL", version("nixl"))'
work=$(mktemp -d /tmp/verify-muse-pd.XXXXXXXX)
pids=()
cleanup() {
    for pid in "${pids[@]}"; do kill -TERM "$pid" 2>/dev/null || true; done
    for pid in "${pids[@]}"; do wait "$pid" 2>/dev/null || true; done
    rm -rf -- "$work"
}
trap cleanup EXIT
trap 'exit 143' TERM
trap 'exit 130' INT
export TMPDIR="$work" HF_HOME="$work/hf" XDG_CACHE_HOME="$work/cache"
ports=$(python - <<'PY'
import socket
from contextlib import ExitStack
with ExitStack() as stack:
    sockets = [stack.enter_context(socket.socket()) for _ in range(4)]
    for s in sockets:
        s.bind(("127.0.0.1", 0))
    print(*(s.getsockname()[1] for s in sockets))
PY
)
read -r pport dport pside dside <<< "$ports"
export VLLM_NIXL_SIDE_CHANNEL_HOST=127.0.0.1
start_server() {
    local name=$1 gpu=$2 port=$3 role=$4 side_port=$5
    local config
    config=$(printf '{"kv_connector":"NixlConnector","kv_role":"%s","kv_buffer_device":"cuda","kv_load_failure_policy":"fail","kv_connector_extra_config":{"backends":["UCX"]}}' "$role")
    echo "$name: GPU=$gpu port=$port NIXL side channel=$side_port"
    CUDA_VISIBLE_DEVICES="$gpu" VLLM_NIXL_SIDE_CHANNEL_PORT="$side_port" vllm serve "$model" --served-model-name muse-pd \
        --host 127.0.0.1 --port "$port" --dtype bfloat16 --tensor-parallel-size 1 \
        --language-model-only --max-model-len 4096 --max-num-seqs 1 --enforce-eager \
        --block-size 16 --disable-hybrid-kv-cache-manager --no-enable-prefix-caching \
        --kv-transfer-config "$config" ${weight_args[@]+"${weight_args[@]}"} > "$run_dir/$name.log" 2>&1 &
    pids+=("$!")
}
start_server prefill "${gpus[0]}" "$pport" kv_producer "$pside"
start_server decode "${gpus[1]}" "$dport" kv_consumer "$dside"
deadline=$((SECONDS + 1900))
while (( SECONDS < deadline )); do
    for pid in "${pids[@]}"; do
        if ! kill -0 "$pid" 2>/dev/null; then
            echo "Server exited during startup. See prefill.log and decode.log." >&2
            exit 1
        fi
    done
    if curl --noproxy '*' -fsS --max-time 2 "http://127.0.0.1:$pport/health" >/dev/null 2>&1 &&
       curl --noproxy '*' -fsS --max-time 2 "http://127.0.0.1:$dport/health" >/dev/null 2>&1; then
        python "$project/scripts/verify_muse_pd.py" "$pport" "$dport" "$run_dir/result.json" "${client_args[@]}"
        exit $?
    fi
    sleep 3
done
echo "Timed out waiting for both servers" >&2
exit 1
