#!/usr/bin/env bash
#SBATCH --job-name=kv-exp-b
#SBATCH --partition=suma_rtx4090
#SBATCH --exclude=cs-gpu-01
#SBATCH --qos=base_qos
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:RTX4090:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=48G
#SBATCH --time=04:00:00
#SBATCH --output=slurm-bootstrap-%j.out
set -euo pipefail
PROJECT=/home/hybyun0207/aso-internship/kv-lossless-bench
PYTHON=$PROJECT/.venv/bin/python
cd "$PROJECT"
SCENARIO=${KV_SCENARIO:?Set KV_SCENARIO=b1, b2 or b3}
CONTEXT=${KV_CONTEXT:?Set KV_CONTEXT=512, 1024, 2048, 4096 or 8192}
case "$SCENARIO" in b1|b2|b3) ;; *) echo 'Invalid KV_SCENARIO'; exit 1 ;; esac
if [[ ${SLURMD_NODENAME:-$(hostname -s)} == cs-gpu-01 ]]; then exit 1; fi
export CUDA_HOME=${KV_CUDA_HOME:-/opt/ohpc/pub/apps/cuda/12.8}
export PATH="$PROJECT/.venv/bin:$CUDA_HOME/bin:$PATH"
export TORCH_CUDA_ARCH_LIST=8.9
export MAX_JOBS=2
export CUDA_MODULE_LOADING=EAGER
export OMP_NUM_THREADS=${SLURM_CPUS_PER_TASK:-8}
export HF_HUB_OFFLINE=1
export TOKENIZERS_PARALLELISM=false
export KV_RUN_TIMESTAMP=$(TZ=Asia/Seoul date +%y%m%d_%H%M%S)
export KV_EXPERIMENT=exp-b-$SCENARIO
RUN_ID=$("$PYTHON" src/run_metadata.py)
RUN=$PROJECT/results/$RUN_ID
mkdir -p "$PROJECT/results"
mkdir "$RUN"
exec > "$RUN/$RUN_ID.log" 2>&1
echo "RUN_ID=$RUN_ID scenario=$SCENARIO context=$CONTEXT"
hostname
export TORCH_EXTENSIONS_DIR="$RUN/extensions"
"$PYTHON" -c 'import torch; print(torch.__version__, torch.version.cuda); assert torch.cuda.is_available(); print(torch.cuda.get_device_name(0))'
"$PYTHON" -m pip freeze > "$RUN/requirements.txt"
nvcc --version
nvidia-smi
mkdir "$RUN/source"
cp -r csrc src tests slurm "$RUN/source/"
export PYTHONPATH="$RUN/source/src"
git rev-parse HEAD > "$RUN/project_commit.txt"
git diff -- . > "$RUN/project_tracked.diff"
git -C /home/hybyun0207/ZipServ_ASPLOS26 rev-parse HEAD > "$RUN/zipserv_commit.txt"
git -C /home/hybyun0207/ZipServ_ASPLOS26 diff > "$RUN/zipserv.diff"
# Correctness and a tiny-model end-to-end graph check precede timing, in separate processes.
"$PYTHON" -m unittest discover -s "$RUN/source/tests" -p 'test_zipserv*.py' -v
"$PYTHON" -m unittest discover -s "$RUN/source/tests" -p 'test_benchmark_b.py' -v
read -r -a MODES <<< "${KV_MODES:-eager graph}"
SOURCE=${KV_SOURCE_RUN:-$PROJECT/results/261005_022642_exp-a_job-2392257}
"$PYTHON" "$RUN/source/src/benchmark_b.py" \
    --scenario "$SCENARIO" --context "$CONTEXT" --modes "${MODES[@]}" \
    --model "${KV_MODEL:-/lustre/hybyun0207/models/Llama-3.1-8B-Instruct}" \
    --tokenizer "${KV_TOKENIZER:-/lustre/hybyun0207/models/Llama-3.1-8B-Instruct}" \
    --prompts "${KV_PROMPTS:-$PROJECT/data/prompts_wikitext.jsonl}" \
    --calibration "$SOURCE/analysis/calibration.json" --output "$RUN/benchmark" \
    --warmup "${KV_WARMUP:-100}" --repeats "${KV_REPEATS:-100}" --trials "${KV_TRIALS:-3}"
nvidia-smi
touch "$RUN/COMPLETE"
echo "Completed $RUN_ID"
