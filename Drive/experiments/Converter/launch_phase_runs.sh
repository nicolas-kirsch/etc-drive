#!/usr/bin/env bash
# Launch several run_jax.py trainings in parallel, THREADS CPU threads each.
#   cd Drive/experiments/Converter && bash launch_phase_runs.sh
# Console output: train_<name>.out ; results: saved_results/1_phases_lost/perf_boost_jax_<time>_phase_<ph>/
#
# Settings (11_27 follow-up): all phases in one dataset, separate peak penalties at fault start
# (--alpha-peak) and fault end (--alpha-peak-end), heavier current penalty, real gradient clipping,
# cosine lr decay and rollback (+ lr halving) on non-finite gradients.
set -euo pipefail
cd "$(dirname "$0")"

THREADS=4          # 2 runs x 4 threads = 8 performance cores

COMMON=(
  --phase-loss 1 --lost-phase random
  --horizon 3800 --train-horizon 3800 --num-rollouts 1000 --batch-size 200
  --epochs 400 --log-epoch 20 --dim-internal 22 --l 22
  --Q 0.1 --alpha-v-max 200 --alpha-i-max 2000
  --alpha-peak 50 --alpha-peak-end 500 --peak-dev 150
  --fault-t0 40 --fault-length 2000 --random-start-angle --random-end-angle
  --mlp-input pu --grad-start 40 --grad-clip 1e5
  --lr 1e-3 --lr-schedule cosine --lr-min 1e-4 --rollback-on-nan
)

# name  -> run-specific arguments (one run per entry)
NAMES=(hold400 hold200)
EXTRA_hold400=(--hold-steps 400)
EXTRA_hold200=(--hold-steps 200)

export XLA_FLAGS="--xla_cpu_multi_thread_eigen=true intra_op_parallelism_threads=${THREADS}"
export OMP_NUM_THREADS=${THREADS}

for name in "${NAMES[@]}"; do
  extra="EXTRA_${name}[@]"
  nohup python3 run_jax.py "${COMMON[@]}" "${!extra}" > "train_${name}.out" 2>&1 &
  echo "${name}: pid $!"
  sleep 5   # run folders are named by the second they start: avoid collisions
done
echo "All launched. Follow with: tail -f train_*.out"
