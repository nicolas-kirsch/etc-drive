#!/usr/bin/env python3
"""
Time one training step (rollout + loss + gradient) in torch vs JAX on CPU, same data/weights.

    python3 jax_port/benchmark.py [--T 2500] [--N 15] [--reps 3] [--no-torch] [--threads 0]

Also times a no-grad validation rollout and, for JAX, larger batches (cost per step grows
slowly with N on CPU, so bigger batches are nearly free).
"""
import os, sys, argparse, time
sys.path.insert(1, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

ap = argparse.ArgumentParser()
ap.add_argument('--T', type=int, default=2500)
ap.add_argument('--N', type=int, default=15)
ap.add_argument('--reps', type=int, default=3)
ap.add_argument('--no-torch', action='store_true')
ap.add_argument('--threads', type=int, default=0, help='torch.set_num_threads (0 = torch default)')
ap.add_argument('--extra-N', type=str, default='60,300', help='extra JAX batch sizes to time (comma list)')
args = ap.parse_args()

import numpy as np
import torch
import jax
import jax.numpy as jnp

from jax_port import closed_loop as jcl
from jax_port.params import params_from_torch
from jax_port.loss import LossConfig, converter_loss
from jax_port.torch_setup import build_plant, build_controller, H
from plants import ConverterDataset
from loss_functions import ConverterLoss

if args.threads > 0:
    torch.set_num_threads(args.threads)
Nmax = max([args.N] + [int(v) for v in args.extra_N.split(',') if v])
data_all, _ = ConverterDataset(random_seed=1, horizon=args.T, h=H, n_phases_lost=1, fault_t0=300,
                               fault_length=1810, random_start_angle=True).get_data(
    num_train_samples=Nmax, num_test_samples=1)
data_all = data_all[:, :args.T].float()
L = LossConfig(Q_vdc=0.1, alpha_v_max=200.0, alpha_i_max=800.0)

plant = build_plant()
plant.set_rollout_mode(functional=True)
ctl = build_controller(plant, 22, 22, args.N)
K, cfg, params = jcl.PlantConsts.from_torch(plant), jcl.CtlConfig.from_torch(ctl), params_from_torch(ctl)


def timeit(fn, reps):
    ts = []
    for _ in range(reps):
        t0 = time.perf_counter(); fn(); ts.append(time.perf_counter() - t0)
    return min(ts), np.mean(ts)


print(f'T={args.T}, N={args.N}, reps={args.reps}, torch threads={torch.get_num_threads()}, jax {jax.__version__} {jax.devices()}')

# ---------------- torch
if not args.no_torch:
    loss_t = ConverterLoss(R=0, Q_Q=0, Q_vdc=L.Q_vdc, x_min=torch.tensor([70.]), yref=torch.tensor([5000., 0.]),
                           imax=L.imax, alpha_v_max=L.alpha_v_max, alpha_i_max=L.alpha_i_max)
    d = data_all[:args.N]

    def torch_train_step():
        ctl.zero_grad()
        xs, *_ = plant.rollout(ctl, d)
        loss_t.forward(xs, xs[:, :, :2]).backward()

    def torch_fwd():
        with torch.no_grad():
            plant.rollout(ctl, d)

    tb, tm = timeit(torch_train_step, args.reps)
    print(f'torch  train step (fwd+bwd)  N={args.N:4d}: best {tb:7.3f} s   mean {tm:7.3f} s   ({tb / args.T * 1e6:7.1f} us/step)')
    fb, _ = timeit(torch_fwd, args.reps)
    print(f'torch  forward (no grad)     N={args.N:4d}: best {fb:7.3f} s')

# ---------------- jax
vg = jax.jit(jax.value_and_grad(lambda p, d: converter_loss(jcl.rollout(p, d, K, cfg)['xs'], L)[0]))
fw = jax.jit(lambda p, d: converter_loss(jcl.rollout(p, d, K, cfg)['xs'], L)[0])

for N in [args.N] + [int(v) for v in args.extra_N.split(',') if v]:
    d = jnp.asarray(data_all[:N].numpy())
    t0 = time.perf_counter(); jax.block_until_ready(vg(params, d)); tc = time.perf_counter() - t0
    jb, jm = timeit(lambda: jax.block_until_ready(vg(params, d)), args.reps)
    t0 = time.perf_counter(); jax.block_until_ready(fw(params, d)); fc = time.perf_counter() - t0
    jf, _ = timeit(lambda: jax.block_until_ready(fw(params, d)), args.reps)
    msg = f'jax    train step (fwd+bwd)  N={N:4d}: best {jb:7.3f} s   mean {jm:7.3f} s   ({jb / args.T * 1e6:7.1f} us/step)'
    msg += f'   [first call incl. compile {tc:5.1f} s]'
    print(msg)
    print(f'jax    forward (no grad)     N={N:4d}: best {jf:7.3f} s   [first call incl. compile {fc:5.1f} s]')
    if N == args.N and not args.no_torch:
        print(f'   -> speedup at N={N}: train step x{tb / jb:.1f}, forward x{fb / jf:.1f}')
