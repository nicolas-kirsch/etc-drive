#!/usr/bin/env bash
# After launch_baseline_phase_runs.sh has finished: evaluate every run on phases a, b and c
# (80x80 start x end angle grid) and build one comparison table / figure.
#   cd Drive/experiments/Converter && bash eval_baseline_phase_runs.sh [RUN_FOLDER ...]
# Without arguments the run folders are read from train_baseline_<ph>.out ("Saved results to ...",
# written only when a training run has finished). Runs can also be given explicitly, relative to
# saved_results (e.g. 1_phases_lost/perf_boost_jax_11_27_14_00_05_phase_a).
set -euo pipefail
cd "$(dirname "$0")"

GRID=80
PARALLEL=4                                   # evaluations run at the same time
REFERENCE=1_phases_lost/perf_boost_jax_11_26_15_46_01_phase_c   # original run, added to the comparison
OUT=comparison_baseline_$(date +%m_%d_%H_%M)

RUNS=()
if [ $# -gt 0 ]; then
  RUNS=("$@")
else
  for ph in a b c random; do
    f="train_baseline_${ph}.out"
    [ -f "$f" ] || { echo "missing $f (training not launched?)"; exit 1; }
    dir=$(grep -o 'Saved results to .*' "$f" | tail -1 | sed 's/Saved results to //')
    [ -n "$dir" ] || { echo "phase $ph: training not finished yet ($f has no 'Saved results to' line)"; exit 1; }
    RUNS+=("${dir#*saved_results/}")
  done
fi
echo "Runs:"; printf '  %s\n' "${RUNS[@]}"

# ---- evaluations: every run x every lost phase (skipped if already done) ----
jobs=()
for run in "${RUNS[@]}" "$REFERENCE"; do
  for ph in a b c; do
    sub="angle_grid_${GRID}x${GRID}"; [ "$ph" = c ] || sub="${sub}_phase_${ph}"
    if [ -f "saved_results/${run}/${sub}/summary.txt" ]; then
      echo "already evaluated: $run phase $ph"
    else
      jobs+=("$run $ph")
    fi
  done
done

if [ ${#jobs[@]} -gt 0 ]; then
  echo "Running ${#jobs[@]} evaluations, ${PARALLEL} at a time..."
  printf '%s\n' "${jobs[@]}" | xargs -P "$PARALLEL" -n 2 sh -c '
    log="saved_results/$0/eval_phase_$1.log"
    if python3 eval_fault_angle_grid.py "$0" --n-start '"$GRID"' --n-end '"$GRID"' --lost-phase "$1" > "$log" 2>&1; then
      echo "  done: $0 phase $1"
    else
      echo "  FAILED: $0 phase $1 (see $log)"
    fi'
fi

# ---- comparison of all runs (+ reference) ----
python3 compare_angle_grid_runs.py "$REFERENCE" "${RUNS[@]}" --grid "${GRID}x${GRID}" --out "$OUT"
echo
echo "Per-run results:   saved_results/<run>/angle_grid_${GRID}x${GRID}[_phase_a|_phase_b]/"
echo "Comparison:        saved_results/${OUT}/comparison.md / .csv / .png"
