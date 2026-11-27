#!/usr/bin/env python3
"""
Parity check: torch FunctionalClosedLoop vs the JAX scan rollout, same weights and data.
Compares state trajectories, PB outputs, loss value and gradients w.r.t. every parameter.

    python3 jax_port/test_parity.py [--T 2500] [--N 4] [--grad-start 0]

Cases: (1) random init, "delta" REN input, raw MLP input; (1b) same with per-unit MLP input; (2) the trained 10_23 checkpoint,
"gated" input (it predates ctl_cfg). Float32 in both, so expect relative differences around
1e-5..1e-3 over 2500 steps (chaotic amplification of rounding), not exact equality.
"""
import os, sys, argparse
sys.path.insert(1, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np
import torch
import jax
import jax.numpy as jnp

from jax_port import closed_loop as jcl
from jax_port.params import params_from_torch, REN_NAMES, MLP_LAYERS
from jax_port.loss import LossConfig, converter_loss
from jax_port.torch_setup import build_plant, build_controller, H, EXP_DIR
from plants import ConverterDataset
from loss_functions import ConverterLoss

ap = argparse.ArgumentParser()
ap.add_argument('--T', type=int, default=2500)
ap.add_argument('--N', type=int, default=4)
ap.add_argument('--grad-start', type=int, default=0)
args = ap.parse_args()

torch.manual_seed(0)
data_t, _ = ConverterDataset(random_seed=1, horizon=args.T, h=H, n_phases_lost=1,
                             fault_t0=300, fault_length=1810, random_start_angle=True).get_data(
    num_train_samples=args.N, num_test_samples=1)
data_t = data_t[:, :args.T].float()
data_j = jnp.asarray(data_t.numpy())

L = LossConfig(Q_vdc=0.1, alpha_v_max=200.0, alpha_i_max=800.0)
loss_t = ConverterLoss(R=0, Q_Q=0, Q_vdc=L.Q_vdc, x_min=torch.tensor([70.]), yref=torch.tensor([5000., 0.]),
                       imax=L.imax, alpha_v_max=L.alpha_v_max, alpha_i_max=L.alpha_i_max)

plant = build_plant('steady_state_init.pt')
plant.set_rollout_mode(functional=True)
K = jcl.PlantConsts.from_torch(plant)


def rel(a, b):
    a, b = np.asarray(a, np.float64), np.asarray(b, np.float64)
    return np.abs(a - b).max() / max(np.abs(b).max(), 1e-12)


def run_case(name, ctl):
    print(f'\n===== {name}  (N={args.N}, T={args.T}, grad_start={args.grad_start}) =====')
    cfg = jcl.CtlConfig.from_torch(ctl)
    params = params_from_torch(ctl)

    # ---- torch
    ctl.zero_grad()
    xs_t, _, upb_t, _ = plant.rollout(ctl, data_t, grad_start=args.grad_start)
    lt = loss_t.forward(xs_t, xs_t[:, :, :2])
    lt.backward()
    g_t = {k: getattr(ctl.c_ren, k).grad for k in REN_NAMES}
    for i, l in enumerate(MLP_LAYERS):
        lin = ctl.MLP.mlp[int(l.split('.')[1])]
        g_t[f'mlp{i}.W'], g_t[f'mlp{i}.b'] = lin.weight.grad, lin.bias.grad

    # ---- jax
    def f(p):
        out = jcl.rollout(p, data_j, K, cfg, grad_start=args.grad_start)
        return converter_loss(out['xs'], L)[0], out
    (lj, out), g = jax.value_and_grad(f, has_aux=True)(params)
    g_j = dict(g['ren'])
    for i, (gW, gb) in enumerate(g['mlp']):
        g_j[f'mlp{i}.W'], g_j[f'mlp{i}.b'] = gW, gb

    xs_t, upb_t = xs_t.detach().numpy(), upb_t.detach().numpy()
    print(f'loss      torch {lt.item():.6e}   jax {float(lj):.6e}   rel diff {rel(lj, lt.item()):.2e}')
    print(f'states    max rel diff (per state, over all t):')
    names = ['vdc', 'ig_a', 'ig_b', 'idc', 'igv_a', 'igv_b', 'w', 'w_v']
    print('          ' + '  '.join(f'{n}={rel(out["xs"][..., i], xs_t[..., i]):.1e}' for i, n in enumerate(names)))
    print(f'u_PB      max rel diff {rel(out["u_PB"], upb_t):.2e}')
    print('gradients (rel diff of the gradient tensor, and cosine similarity):')
    worst = 0
    for k in g_t:
        a, b = np.asarray(g_j[k], np.float64).ravel(), g_t[k].detach().numpy().astype(np.float64).ravel()
        cos = a @ b / (np.linalg.norm(a) * np.linalg.norm(b) + 1e-30)
        r = rel(a, b)
        worst = max(worst, r)
        print(f'   {k:8s} |g|={np.linalg.norm(b):.3e}  rel {r:.2e}  cos {cos:.6f}')
    return worst


worst = []
ctl = build_controller(plant, 22, 22, args.N, ren_input_mode='delta')
worst.append(run_case('random init, delta input, raw MLP input', ctl))
torch.manual_seed(0)
ctl = build_controller(plant, 22, 22, args.N, ren_input_mode='delta', mlp_input_mode='pu')
worst.append(run_case('random init, delta input, per-unit MLP input', ctl))

ck = os.path.join(EXP_DIR, 'saved_results', '1_phases_lost', 'perf_boost_10_23_11_32_45', 'best_controller_params.pth')
if os.path.isfile(ck):
    ctl = build_controller(plant, 22, 22, args.N, ren_input_mode='gated')
    p = torch.load(ck, weights_only=False)
    ctl.set_parameters_as_vector(p['REN'])
    ctl.set_MLP_parameters(p['MLP'])
    worst.append(run_case('trained 10_23 checkpoint, gated input', ctl))

print('\nworst gradient rel diff per case:', ', '.join(f'{w:.2e}' for w in worst))
