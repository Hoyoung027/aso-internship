#!/usr/bin/env bash
#SBATCH --job-name=kv-decoder-validation
#SBATCH --partition=suma_rtx4090
#SBATCH --exclude=cs-gpu-01
#SBATCH --qos=base_qos
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:RTX4090:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=00:15:00
#SBATCH --output=slurm-bootstrap-%j.out
set -euo pipefail

PROJECT=/home/hybyun0207/aso-internship/kv-lossless-bench
PYTHON=$PROJECT/.venv/bin/python
cd "$PROJECT"
export CUDA_HOME=${KV_CUDA_HOME:-/opt/ohpc/pub/apps/cuda/12.8}
export PATH="$PROJECT/.venv/bin:$CUDA_HOME/bin:$PATH"
export TORCH_CUDA_ARCH_LIST=8.9
export MAX_JOBS=2
# Resolve CUDA modules eagerly during validation, including under Sanitizer.
export CUDA_MODULE_LOADING=EAGER
export OMP_NUM_THREADS=${SLURM_CPUS_PER_TASK:-4}
export KV_RUN_TIMESTAMP=$(TZ=Asia/Seoul date +%y%m%d_%H%M%S)
export KV_EXPERIMENT=exp-b-decoder-validation
RUN_ID=$("$PYTHON" src/run_metadata.py)
RUN=$PROJECT/results/$RUN_ID
mkdir -p "$PROJECT/results"
mkdir "$RUN"
exec > "$RUN/$RUN_ID.log" 2>&1
echo "RUN_ID=$RUN_ID"
hostname
if [[ ${SLURMD_NODENAME:-$(hostname -s)} == cs-gpu-01 ]]; then exit 1; fi
export TORCH_EXTENSIONS_DIR="$RUN/extensions"
"$PYTHON" -c 'import torch; print(torch.__version__, torch.version.cuda); assert torch.cuda.is_available(); print(torch.cuda.get_device_name(0))'
"$PYTHON" -m pip freeze > "$RUN/requirements.txt"
nvcc --version
nvidia-smi
mkdir "$RUN/source"
cp -r csrc src tests slurm "$RUN/source/"
export PYTHONPATH="$RUN/source/src"
"$PYTHON" -c 'import json; from run_metadata import new_metadata; print(json.dumps(new_metadata(), indent=2))' > "$RUN/run_metadata.json"
git rev-parse HEAD > "$RUN/project_commit.txt"
git diff -- . > "$RUN/project_tracked.diff"
git -C /home/hybyun0207/ZipServ_ASPLOS26 rev-parse HEAD > "$RUN/zipserv_commit.txt"
git -C /home/hybyun0207/ZipServ_ASPLOS26 diff > "$RUN/zipserv.diff"

# Original ZipServ CPU encoder oracle runs without GPU kernels.
nvcc -std=c++17 -O2 -I /home/hybyun0207/ZipServ_ASPLOS26/kernel_benchmark \
    "$RUN/source/tests/zipserv_cpu_oracle.cu" -o "$RUN/cpu_oracle"
export KV_ZIPSERV_CPU_ORACLE="$RUN/cpu_oracle"
"$PYTHON" -m unittest discover -s "$RUN/source/tests" -p 'test_zipserv*.py' -v
for TOOL in memcheck racecheck synccheck; do
    echo "Sanitizer tool=$TOOL CUDA_MODULE_LOADING=$CUDA_MODULE_LOADING"
    "$CUDA_HOME/bin/compute-sanitizer" --tool "$TOOL" --error-exitcode 1 \
        "$PYTHON" -m unittest discover -s "$RUN/source/tests" -p 'test_zipserv_decoder.py' -v
done
SOURCE=${KV_SOURCE_RUN:-$PROJECT/results/261005_022642_exp-a_job-2392257}
"$PYTHON" "$RUN/source/src/verify_decoder.py" \
    --input "$SOURCE/kv" --calibration "$SOURCE/analysis/calibration.json" \
    --output "$RUN/real_kv_correctness.json" --sample "${KV_SAMPLE:-eval_wiki_000}"
touch "$RUN/COMPLETE"
echo "Completed $RUN_ID"
