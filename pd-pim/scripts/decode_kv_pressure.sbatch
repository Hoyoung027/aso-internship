#!/bin/bash
#SBATCH --job-name=decode-kv-pressure
#SBATCH --partition=asus_pro6000,gigabyte_pro6000
#SBATCH --qos=pro6000_qos
#SBATCH --exclude=cs-gpu-01
#SBATCH --nodes=1
#SBATCH --gres=gpu:2
#SBATCH --cpus-per-task=8
#SBATCH --mem=144G
#SBATCH --time=3-00:00:00
#SBATCH --output=/home/hybyun0207/aso-internship/pd-pim/results/slurm-%j.log
set -euo pipefail

project=/home/hybyun0207/aso-internship/pd-pim
code="$project/scripts/kv_pressure"
root=/lustre/hybyun0207/pd-pim
experiment=${PRESSURE_DATA:-$root/kv-pressure}
steps=${AGENT_STEPS:-250}
context=${MAX_MODEL_LEN:-131072}
# Smoke tests only: TASK_LIMIT=4 AGENT_STEPS=3 sbatch --array=8 ... runs 4 tasks.
limit=${TASK_LIMIT:-}
# Array index i runs levels[i/2]; even i = integrated, odd i = pd.
# Closed loop (default): levels are concurrencies.
# Poisson: ARRIVAL_RATES="0.5 1.0" gives session arrivals per minute; MAX_ACTIVE caps active sessions.
rates=${ARRIVAL_RATES:-}
read -ra levels <<< "${rates:-${CONCURRENCIES:-32 16 8 4 2 1}}"
# KV_CACHE_GIB=16 caps each engine's KV cache (vLLM --kv-cache-memory-bytes); default uses all free memory.
kv_gib=${KV_CACHE_GIB:-}
# CPU_OFFLOAD_GIB=64 gives each engine a CPU KV tier of that size (vLLM OffloadingConnector, native backend).
# PD wraps it with NixlConnector in a MultiConnector; --kv-offloading-size would replace NixlConnector instead.
offload_gib=${CPU_OFFLOAD_GIB:-}
# HYBRID_KV=off stores full-context KV in all 52 layers (as a model without sliding-window layers would).
hybrid=${HYBRID_KV:-auto}
[[ $hybrid == auto || $hybrid == off ]] || { echo "HYBRID_KV must be auto or off" >&2; exit 2; }
export PATH="/home/hybyun0207/miniconda3/envs/vllm028/bin:$PATH"
export PYTHONPATH="$code" HF_HUB_OFFLINE=1 PYTHONNOUSERSITE=1 VLLM_NO_USAGE_STATS=1
export VLLM_WORKER_MULTIPROC_METHOD=spawn
model=/lustre/hybyun0207/models/Muse-Glimmer-30B
[[ ${1:-live} == live ]] || { echo "Submit the live experiment with --array=0-$((2 * ${#levels[@]} - 1))" >&2; exit 2; }
index=${SLURM_ARRAY_TASK_ID:?Submit with --array=0-$((2 * ${#levels[@]} - 1))}
(( index >= 0 && index < 2 * ${#levels[@]} )) || { echo "Array index $index outside CONCURRENCIES=(${levels[*]})" >&2; exit 2; }
repeat=1
if [[ -n $rates ]]; then
    rate=${levels[index / 2]}
    concurrency=${MAX_ACTIVE:-64}
    label="poisson${rate}_cap${concurrency}"
else
    rate=
    concurrency=${levels[index / 2]}
    label="c${concurrency}"
fi
# Earlier runs used 32; larger loads need one engine slot per session.
max_seqs=$(( concurrency > 32 ? concurrency : 32 ))
if (( index % 2 )); then mode=pd; else mode=integrated; fi
tag=${limit:+_n$limit}
if [[ $hybrid == off ]]; then tag+=_nohma; fi
if [[ -n $kv_gib ]]; then tag+=_kv${kv_gib}g; fi
if [[ -n $offload_gib ]]; then tag+=_cpu${offload_gib}g; fi
run="$project/results/$(TZ=Asia/Seoul date '+%F_%H:%M')-kv_pressure_live_${mode}_${label}_r${repeat}${tag}-pro6000-${SLURM_GPUS_ON_NODE:-2}-job$SLURM_JOB_ID"
if (( ${SLURM_RESTART_COUNT:-0} > 0 )); then run+="-retry$SLURM_RESTART_COUNT"; fi
mkdir -- "$run"
mv -- "$project/results/slurm-$SLURM_JOB_ID.log" "$run/check.log"
source "$project/scripts/cuda_toolkit.sh"
[[ -s "$experiment/tasks.json" ]] || { echo "Stage tasks with prepare.py first" >&2; exit 1; }
IFS=, read -ra gpus <<< "${CUDA_VISIBLE_DEVICES:?Missing Slurm GPU allocation}"
[[ ${#gpus[@]} == 2 && ${gpus[0]} != "${gpus[1]}" ]] || exit 1
hostname
nvidia-smi --query-gpu=index,uuid,name,memory.total,driver_version --format=csv
echo "mode=$mode concurrency=$concurrency context=$context steps=$steps task_limit=${limit:-all} hybrid_kv=$hybrid arrival_rate=${rate:-closed} kv_cache_gib=${kv_gib:-auto} cpu_offload_gib=${offload_gib:-off} max_num_seqs=$max_seqs cpus=${SLURM_CPUS_PER_TASK:-?} data=$experiment"
python - "$run/manifest.json" "$mode" "$concurrency" "$context" "$steps" "$experiment" "$code" "$repeat" "$limit" "$hybrid" "$max_seqs" "$rate" "$kv_gib" "$offload_gib" <<'PYMETA'
import hashlib
import json
import os
import socket
import sys
from importlib.metadata import version
from pathlib import Path

out, mode, concurrency, context, steps, data, code, repeat, limit, hybrid, max_seqs, rate, kv_gib, offload_gib = sys.argv[1:]
manifest = dict(job=os.environ["SLURM_JOB_ID"], host=socket.gethostname(), partition=os.environ.get("SLURM_JOB_PARTITION"), mode=mode,
                gpu_ids=os.environ["CUDA_VISIBLE_DEVICES"], concurrency=int(concurrency),
                repeat=int(repeat), tensor_parallel_size=1, hybrid_kv_policy="disabled" if hybrid == "off" else "auto", max_num_seqs=int(max_seqs),
                arrival="poisson" if rate else "closed", arrival_rate_per_min=float(rate) if rate else None,
                kv_cache_gib=float(kv_gib) if kv_gib else None,
                cpu_offload_gib=float(offload_gib) if offload_gib else None,
                cpus=os.environ.get("SLURM_CPUS_PER_TASK"), memory_mb=os.environ.get("SLURM_MEM_PER_NODE"), context_limit=int(context), workload="live", agent_steps=int(steps), task_limit=int(limit) if limit else None, data_directory=data,
                software={p: version(p) for p in ("torch", "vllm", "transformers")},
                sha256={p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in Path(code).glob("*.py")})
Path(out).write_text(json.dumps(manifest, indent=2))
PYMETA
work=$(mktemp -d /tmp/muse-pressure.XXXXXXXX)
pids=()
cleanup() {
    for pid in "${pids[@]}"; do kill -TERM "$pid" 2>/dev/null || true; done
    for pid in "${pids[@]}"; do wait "$pid" 2>/dev/null || true; done
    rm -rf -- "$work"
}
trap cleanup EXIT
trap 'exit 143' TERM
trap 'exit 130' INT
cd "$work"
export TMPDIR="$work" HF_HOME="$work/hf" XDG_CACHE_HOME="$work/cache"
export APPTAINER_TMPDIR="$work" APPTAINER_CACHEDIR="$work/apptainer" MSWEA_GLOBAL_CONFIG_DIR="$work/mini"
export LITELLM_LOCAL_MODEL_COST_MAP=True VLLM_NIXL_SIDE_CHANNEL_HOST=127.0.0.1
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
read -r port pport side pside <<< "$ports"
start_server() {
    local role=$1 gpu=$2 endpoint=$3 sideport=$4 tp=$5
    local flags=(--enable-auto-tool-choice --tool-call-parser muse_glimmer --reasoning-parser muse_glimmer
                 --scheduler-cls pressure_scheduler.PressureScheduler --no-async-scheduling)
    if [[ $hybrid == off ]]; then flags+=(--disable-hybrid-kv-cache-manager); fi
    if [[ -n $kv_gib ]]; then flags+=(--kv-cache-memory-bytes "$(python -c "print(int(float('$kv_gib') * 2**30))")"); fi
    local offload="" nixl=""
    if [[ -n $offload_gib ]]; then
        offload="{\"kv_connector\":\"OffloadingConnector\",\"kv_role\":\"kv_both\",\"kv_connector_extra_config\":{\"cpu_bytes_to_use\":$(python -c "print(int(float('$offload_gib') * 2**30))")}}"
    fi
    if [[ $mode == pd ]]; then
        local kv_role=kv_consumer
        if [[ $role == prefill ]]; then kv_role=kv_producer; fi
        nixl="{\"kv_connector\":\"NixlConnector\",\"kv_role\":\"$kv_role\",\"kv_buffer_device\":\"cuda\",\"kv_load_failure_policy\":\"fail\",\"kv_connector_extra_config\":{\"backends\":[\"UCX\"]}}"
    fi
    # MultiConnector loads from the first child that reports a hit, so NIXL stays first on D.
    if [[ -n $nixl && -n $offload ]]; then
        flags+=(--kv-transfer-config "{\"kv_connector\":\"MultiConnector\",\"kv_role\":\"kv_both\",\"kv_connector_extra_config\":{\"connectors\":[$nixl,$offload]}}")
    elif [[ -n $nixl || -n $offload ]]; then
        flags+=(--kv-transfer-config "$nixl$offload")
    fi
    CUDA_VISIBLE_DEVICES="$gpu" PRESSURE_ENGINE_EVENTS="$run/$role-engine.jsonl" VLLM_NIXL_SIDE_CHANNEL_PORT="$sideport" \
        vllm serve "$model" --served-model-name muse-pressure --host 127.0.0.1 --port "$endpoint" \
        --tensor-parallel-size "$tp" --dtype bfloat16 --language-model-only --enforce-eager \
        --max-model-len "$context" --max-num-seqs "$max_seqs" --block-size 16 --enable-prefix-caching \
        --enable-prompt-tokens-details "${flags[@]}" > "$run/$role.log" 2>&1 &
    pids+=("$!")
}
servers=("$port")
if [[ $mode == pd ]]; then
    start_server prefill "${gpus[0]}" "$pport" "$pside" 1
    start_server decode "${gpus[1]}" "$port" "$side" 1
    servers+=("$pport")
else
    start_server replica0 "${gpus[0]}" "$port" "$side" 1
    start_server replica1 "${gpus[1]}" "$pport" "$pside" 1
    servers+=("$pport")
fi
deadline=$((SECONDS + 1900))
while true; do
    for pid in "${pids[@]}"; do kill -0 "$pid" || { echo "Engine exited; see server log" >&2; exit 1; }; done
    ready=1
    for ep in "${servers[@]}"; do
        curl --noproxy '*' -fsS --max-time 2 -o /dev/null "http://127.0.0.1:$ep/health" 2>/dev/null || ready=0
    done
    if (( ready )); then break; fi
    (( SECONDS < deadline )) || { echo "Server startup timed out" >&2; exit 1; }
    sleep 3
done
if [[ $mode == pd ]]; then routing=(--prefill-port "$pport"); else routing=(--replica-port "$pport"); fi
if [[ -n $limit ]]; then routing+=(--limit "$limit"); fi
if [[ -n $rate ]]; then routing+=(--rate "$rate"); fi
"$root/envs/runner/bin/python" -u "$code/live.py" "$experiment" "$run" "$concurrency" "$port" \
    --repeat "$repeat" --steps "$steps" --max-model-len "$context" "${routing[@]}"
python "$code/analyze.py" "$run"
