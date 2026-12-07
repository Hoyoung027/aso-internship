# Sourced by all GPU job scripts before starting vLLM.
export CUDA_HOME=/home/hybyun0207/miniconda3/envs/cuda-toolkit-130
export CUDA_PATH="$CUDA_HOME"
export FLASHINFER_NVCC="$CUDA_HOME/bin/nvcc"
export PATH="$CUDA_HOME/bin:$PATH"
cuda_lib="$CUDA_HOME/targets/x86_64-linux/lib"
export LIBRARY_PATH="$cuda_lib${LIBRARY_PATH:+:$LIBRARY_PATH}"
export LD_LIBRARY_PATH="$cuda_lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
echo "CUDA Toolkit: $CUDA_HOME"
"$FLASHINFER_NVCC" --version
