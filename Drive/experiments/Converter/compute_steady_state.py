#!/usr/bin/env python3
"""
Compute a true periodic steady state of the converter + base controller on a healthy grid,
and save a full state snapshot (plant state xs + hidden filter/mechanical states) that
Converter.set_initial_state() can start every rollout from.

The snapshot is taken at a step that is a multiple of one grid period (80 steps), so its
grid phase matches t=0 of every dataset (0 deg = peak of v_a).

Usage:  python3 compute_steady_state.py [n_periods]      (default 250 periods = 5 s)
Output: experiments/Converter/steady_state_init.pt
NOTE: re-run whenever plant parameters, gains or the load torque change.
"""
import sys, os
import numpy as np
import torch
import scipy.io

BASE_DIR = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(1, BASE_DIR)
from config import device
from controllers import PerfBoostController
from plants import ConverterDataset, Converter

h = 2.5e-4
PERIOD = 80
N_PERIODS = int(sys.argv[1]) if len(sys.argv) > 1 else 250
here = os.path.dirname(os.path.abspath(__file__))
out_path = os.path.join(here, 'steady_state_init.pt')

# ---- plant (same parameters as run_v2.py) ----
mat = scipy.io.loadmat(os.path.join(here, "gains_small.mat"))
mat = {k: torch.tensor(v, dtype=torch.float32) for k, v in mat.items() if not k.startswith('__')}
l, r = 9.6544e-04, 1.9211e-02
plant = Converter(torch.zeros((1, 1, 8)), 125.66, 5000, 0, h, 43645, 1e-4, 0.0040, 1e-4,
                  np.diag([l, l]), np.diag([r, r]), l, None,
                  mat['A_1rb'].to(device), mat['B_1rb'].T.unsqueeze(0).to(device),
                  mat['C_2rb'].T.unsqueeze(0).to(device), mat['E_1rb'].T.unsqueeze(0).to(device)).to(device)
# any controller: on a healthy grid with no_PB=True the PB output is not used
ctl = PerfBoostController(noiseless_forward=plant.noiseless_forward, input_init=plant.x0,
                          output_init=plant.u_init, d_init=plant.d, dim_internal=4, dim_nl=4,
                          vdc_ref=5000, Q_ref=0, batch_size=1).to(device)


def healthy(T):
    # fault placed after the horizon -> healthy grid throughout
    return ConverterDataset(random_seed=1, horizon=T, h=h, n_phases_lost=1,
                            fault_t0=T + 10)._generate_data(1).to(device)


def periodic_residual(xs):
    """max over the last period of |x(t) - x(t-80)|, per state, relative to state scale"""
    x = xs[0]
    scale = x[-PERIOD:].abs().max(0).values.clamp(min=1e-6)
    return ((x[-PERIOD:] - x[-2 * PERIOD:-PERIOD]).abs().max(0).values / scale)


names = ['vdc', 'ig_a', 'ig_b', 'idc', 'igv_a', 'igv_b', 'w', 'w_v']

# 1) settle from the hard-coded start; T-1 is a multiple of PERIOD so the end has phase 0
T = N_PERIODS * PERIOD + 1
plant.set_initial_state(None)
with torch.no_grad():
    xs, *_ = plant.rollout(ctl, healthy(T), no_PB=True)
snap = plant.get_state_snapshot(xs[:, -1:, :])
res = periodic_residual(xs)
print(f"after {N_PERIODS} periods: relative period-to-period change per state:")
print("  " + "  ".join(f"{n}={v:.1e}" for n, v in zip(names, res.tolist())))

# 2) validate: restart from the snapshot and check that nothing drifts
plant.set_initial_state(snap)
Tv = 20 * PERIOD + 1
with torch.no_grad():
    xv, *_ = plant.rollout(ctl, healthy(Tv), no_PB=True)
vdc = xv[0, :, 0]
print(f"restart check over {Tv} steps: vdc in [{vdc.min():.3f}, {vdc.max():.3f}] V, "
      f"max |x(t)-x(t-80)| rel = {periodic_residual(xv).max():.1e}, "
      f"|x(end)-x(0)| rel = {((xv[0,-1]-xv[0,0]).abs() / xv[0].abs().max(0).values.clamp(min=1e-6)).max():.1e}")
plant.set_initial_state(None)

torch.save(snap, out_path)
print(f"saved {out_path}")
