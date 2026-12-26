#!/usr/bin/env bash
set -euo pipefail
cd "$SLURM_SUBMIT_DIR"
model=$1
phase=$2
cfg_file=$3
root=$HOME/workspace/haok1402
venv=$root/deltamatch-e2efp8/pith-train/.venv
export CUDA_HOME=$root/local/cuda-13.2
export PATH="$CUDA_HOME/bin:$venv/bin:$PATH"
export LD_LIBRARY_PATH="$CUDA_HOME/compat:$CUDA_HOME/lib64${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
export PYTHONPATH="$PWD:$root/dm-moe-scaling/delta-matching"
export PYTHONDONTWRITEBYTECODE=1
export PYTHONNOUSERSITE=1
export WANDB_MODE=disabled
export OMP_NUM_THREADS=2
export TORCHINDUCTOR_COMPILE_THREADS=4
export MAX_JOBS=4
export TORCH_LOGS=recompiles
unset PYTORCH_ALLOC_CONF PYTORCH_CUDA_ALLOC_CONF PYTORCH_NO_CUDA_MEMORY_CACHING
cache=$(mktemp -d "/dev/shm/deltamatch-dense-${SLURM_JOB_ID}.XXXXXX")
trap 'rm -rf -- "$cache"' EXIT
export TMPDIR=$cache/tmp XDG_CACHE_HOME=$cache/xdg
export TORCHINDUCTOR_CACHE_DIR=$cache/inductor TORCH_EXTENSIONS_DIR=$cache/torch-extensions
export TRITON_CACHE_DIR=$cache/triton CUDA_CACHE_PATH=$cache/cuda CUTLASS_DSL_CACHE_DIR=$cache/cutlass
export DG_JIT_CACHE_DIR=$cache/deep-gemm PITHTRAIN_TUNING_DIR=$cache/tuning HF_HOME=$cache/hf
export FLASH_ATTENTION_CUTE_DSL_CACHE_DIR=$cache/fa4 NUMBA_CACHE_DIR=$cache/numba
mkdir -p "$TMPDIR"
printf 'job=%s node=%s commit=%s model=%s phase=%s\n' "$SLURM_JOB_ID" "$(hostname -s)" "$(git rev-parse HEAD)" "$model" "$phase"
"$venv/bin/python" -c 'import importlib.metadata as m; print({k:m.version(k) for k in ("torch","flash-attn-4","quack-kernels","deep-gemm")}); assert m.version("flash-attn-4") == "4.0.0b28"'
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader
entry=(-m benchmarks.end2end.qwen35_dense_gb200)
if [[ $phase == final ]]; then
    entry=(workspace/h200/timed.py)
fi
while read -r label precision mb group reshard replay options; do
    [[ -n $label && $label != \#* ]] || continue
    log="workspace/h200/logs/$SLURM_JOB_ID-$model-$phase-$label.log"
    echo "START $label $precision $mb $group $reshard $replay $options"
    read -r -a extra <<< "$options"
    status=0
    srun -A nvr_elm_llm -W 0 -N1 -n1 --input=none --gpus=8 --cpu-bind=none --open-mode=truncate -o "$log" -e "$log" \
        "$venv/bin/python" -m torch.distributed.run --standalone --nproc-per-node=8 \
        --max-restarts=0 "${entry[@]}" \
        "$model" "$precision" "$mb" "$group" "$reshard" "$replay" "${extra[@]}" || status=$?
    echo "END $label status=$status"
    if (( status != 0 )) && [[ $phase == final ]]; then
        exit "$status"
    fi
done < "$cfg_file"
