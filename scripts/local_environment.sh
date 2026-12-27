# Source this file from the project launchers.
project_root="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
if [[ ! -f "$project_root/SAMOT/samot/predictor.py" ]]; then
  printf 'SAMOT is missing. Run bash scripts/setup_samot.sh from the project root.\n' >&2
  return 1
fi
export SAMOT_ENV="${SAMOT_ENV:-$project_root/.conda_env}"
export PATH="$SAMOT_ENV/bin:$PATH"
if [[ -d "$SAMOT_ENV/cuda-12.1" ]]; then
  export CUDA_HOME="${CUDA_HOME:-$SAMOT_ENV/cuda-12.1}"
fi
if [[ -n "${CUDA_HOME:-}" ]]; then
  export PATH="$CUDA_HOME/bin:$PATH"
  export LD_LIBRARY_PATH="$CUDA_HOME/lib64:${LD_LIBRARY_PATH:-}"
fi
export TMPDIR="$project_root/runtime/tmp"
export XDG_CACHE_HOME="$project_root/runtime/cache"
export TORCH_HOME="$project_root/runtime/torch"
export HF_HOME="$project_root/runtime/huggingface"
export MPLCONFIGDIR="$project_root/runtime/matplotlib"
export PYTHONNOUSERSITE=1
export PYTHONDONTWRITEBYTECODE=1
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-8}"
export MKL_NUM_THREADS="${MKL_NUM_THREADS:-8}"
mkdir -p "$TMPDIR" "$XDG_CACHE_HOME" "$TORCH_HOME" "$HF_HOME" "$MPLCONFIGDIR"
