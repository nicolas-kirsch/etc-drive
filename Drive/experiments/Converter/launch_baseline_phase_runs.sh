#!/usr/bin/env bash
# Baseline: the loss of perf_boost_jax_11_26_15_46_01_phase_c (no peak penalties), plus the training
# stabilizers (grad clip 1e5, cosine lr 1e-3 -> 1e-4, rollback + lr halving on non-finite gradients),
# trained once per lost phase: a, b, c and all (random per rollout).
#   cd Drive/experiments/Converter && bash launch_baseline_phase_runs.sh
# Console output: train_baseline_<ph>.out ; results: saved_results/1_phases_lost/perf_boost_jax_<time>_phase_<ph>/
set -euo pipefail
cd "$(dirname "$0")"

THREADS=2          # 4 runs x 2 threads = 8 performance cores

COMMON=(
  --phase-loss 1
  --horizon 3800 --train-horizon 3800 --num-rollouts 1000 --batch-size 200
  --epochs 600 --log-epoch 20 --dim-internal 22 --l 22 --cont-init-std 0.1
  --lr 1e-3 --Q 0.1 --alpha-v-max 200 --alpha-i-max 800
  --fault-t0 40 --fault-length 2000 --random-start-angle --random-end-angle
  --ren-input delta --mlp-input pu --hold-steps 400
  --grad-start 40
  # training stabilizers (not in the 11_26 run): tighter clipping, cosine lr decay, rollback on NaN/inf
  --grad-clip 1e5 --lr-schedule cosine --lr-min 1e-4 --rollback-on-nan
)
PHASES=(a b c random)

export XLA_FLAGS="--xla_cpu_multi_thread_eigen=true intra_op_parallelism_threads=${THREADS}"
export OMP_NUM_THREADS=${THREADS}

for ph in "${PHASES[@]}"; do
  nohup python3 run_jax.py "${COMMON[@]}" --lost-phase "$ph" > "train_baseline_${ph}.out" 2>&1 &
  echo "phase $ph: pid $!"
  sleep 5   # run folders are named by the second they start: avoid collisions
done
echo "All launched. Follow with: tail -f train_baseline_*.out"
