#!/bin/bash
# SLURM array submission — the whole experiment matrix as one sbatch.
#
#   sbatch scripts/submit.sh                    # every condition x every seed
#   sbatch --array=0-2 scripts/submit.sh        # just the first condition
#   ./scripts/submit.sh 5                       # run array index 5 locally, no SLURM
#
# The array index maps to (condition, seed) below. Nothing else varies between
# array tasks, so a result that differs between two indices differs because the
# condition differs — which is the entire point of running them this way rather
# than by hand.
#
# Requeue on pre-emption is on: a cluster job that dies at 12 M of 15 M steps
# resumes from its last checkpoint rather than starting over. That is why
# --resume is unconditional below; it is a no-op on a fresh run.

#SBATCH --job-name=quad-hrl
#SBATCH --array=0-47
#SBATCH --cpus-per-task=16
#SBATCH --mem=16G
#SBATCH --time=24:00:00
#SBATCH --output=slurm/%x_%A_%a.out
#SBATCH --error=slurm/%x_%A_%a.out
#SBATCH --requeue

set -euo pipefail

CONDITIONS=(
  stage_a                # E1 arm: full HRL worker (the reference run)
  e1_worker_only         # E1 arm: fixed subgoal, no gait selection
  e1_end_to_end          # E1 arm: no trajectory generator prior
  e2_no_curriculum       # E2 control: terrain curriculum off
  e2_no_difficulty_curriculum   # E2 companion: difficulty ladder off
  e3_energy_0x           # E3 sweep
  e3_energy_0p5x
  e3_energy_1x           # identical to stage_a; kept so the sweep is readable
  e3_energy_2x
  # Added for T12 (2026-12-04), at the end so the indices above keep their
  # meaning. The hierarchy conditions need the matrix's own runs of the same
  # seed (wired below): run stage_a first, then stage_b_task, then the rest.
  # scripts/matrix.py runs the whole matrix in that order on one machine.
  stage_b_task           # the manager over this matrix's stage_a (main result)
  stage_c                # Stage C: that worker fine-tuned under that manager
  e3_energy_10x          # E3 sweep, a weight large enough to bite
  stage_b_task_energy0x  # manager energy sweep
  stage_b_task_energy5x
  stage_b_task_energy20x
  e3_energy_50x          # E3 sweep, the largest weight (pilots: still learns)
)
SEEDS=(0 1 2)

IDX="${SLURM_ARRAY_TASK_ID:-${1:-0}}"
N_SEEDS=${#SEEDS[@]}
N_TASKS=$(( ${#CONDITIONS[@]} * N_SEEDS ))

# An out-of-range index would expand to an empty condition and train a run named
# after nothing, which is the sort of thing you discover when the results table
# has a hole in it. Fail loudly instead.
if [ "$IDX" -ge "$N_TASKS" ]; then
  echo "array index $IDX is out of range: ${#CONDITIONS[@]} conditions x $N_SEEDS seeds = $N_TASKS tasks (0-$((N_TASKS - 1)))" >&2
  exit 2
fi

COND=${CONDITIONS[$((IDX / N_SEEDS))]}
SEED=${SEEDS[$((IDX % N_SEEDS))]}

REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$REPO"

# One thread per worker process. Sixteen workers each spawning a machine-sized
# BLAS pool is ~256 threads fighting for the node's cores; measured at ~18% of
# throughput on the development laptop.
export OMP_NUM_THREADS=1
export MKL_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1

# Prefer the repo venv; fall back to whatever python3 is on PATH so this also
# works under a module-loaded or conda environment on the cluster.
PY="$REPO/.venv/bin/python"
[ -x "$PY" ] || PY="$(command -v python3)"

mkdir -p slurm
echo "host      : $(hostname)"
echo "array idx : $IDX  ->  condition=$COND  seed=$SEED"
echo "cpus      : ${SLURM_CPUS_PER_TASK:-$(nproc)}"
echo "python    : $PY"
echo "started   : $(date -Is)"

# The hierarchy conditions build on the matrix's runs of the same seed.
# MATRIX_OUT must match the --out you pass (default runs/matrix).
M="${MATRIX_OUT:-runs/matrix}"
WIRING=()
case "$COND" in
  stage_b_task*) WIRING=(--set "worker_run=$M/stage_a_seed$SEED") ;;
  stage_c)       WIRING=(--set "manager_run=$M/stage_b_task_seed$SEED"
                         --set "init_run=$M/stage_a_seed$SEED") ;;
esac

exec "$PY" scripts/train.py \
  --config "configs/train/${COND}.yaml" \
  --seed "$SEED" \
  --resume \
  ${WIRING[@]+"${WIRING[@]}"} \
  "${@:2}"
