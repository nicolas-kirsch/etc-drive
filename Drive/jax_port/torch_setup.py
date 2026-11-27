"""Builds the torch Converter + PerfBoostController exactly as experiments/Converter/run_v2.py
does. The JAX port reads its constants / initial weights from these objects, so there is a
single source of truth for plant parameters and gains."""
import os
import numpy as np
import scipy.io
import torch

from config import device
from controllers import PerfBoostController
from plants import Converter

H = 2.5e-4
VREF, WREF, QREF = 5000, 125.66, 0
EXP_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'experiments', 'Converter')


def build_plant(ss_init='steady_state_init.pt'):
    mat = scipy.io.loadmat(os.path.join(EXP_DIR, 'gains_small.mat'))
    mat = {k: torch.tensor(v, dtype=torch.float32) for k, v in mat.items() if not k.startswith('__')}
    l, r = 9.6544e-04, 1.9211e-02
    plant = Converter(torch.zeros((1, 1, 8)), WREF, VREF, QREF, H, 43645, 1e-4, 0.0040, 1e-4,
                      np.array([[l, 0], [0, l]]), np.array([[r, 0], [0, r]]), l, None,
                      mat['A_1rb'].to(device), mat['B_1rb'].T.unsqueeze(0).to(device),
                      mat['C_2rb'].T.unsqueeze(0).to(device), mat['E_1rb'].T.unsqueeze(0).to(device)).to(device)
    if ss_init and ss_init.lower() != 'none':
        path = ss_init if os.path.isabs(ss_init) else os.path.join(EXP_DIR, ss_init)
        if not os.path.isfile(path):
            raise FileNotFoundError(f"{path} not found: run compute_steady_state.py first, or pass --ss-init none")
        plant.set_initial_state(path)
    return plant


def build_controller(plant, dim_internal, dim_nl, batch_size, init_std=0.1,
                     ren_input_mode='delta', hold_steps=None, init_impulse=False, mlp_input_mode='raw'):
    return PerfBoostController(
        noiseless_forward=plant.noiseless_forward, input_init=plant.x0, output_init=plant.u_init,
        d_init=plant.d, dim_internal=dim_internal, dim_nl=dim_nl, vdc_ref=VREF, Q_ref=QREF,
        batch_size=batch_size, initialization_std=init_std, output_amplification=20,
        contraction_rate_lb=1, ren_input_mode=ren_input_mode, hold_steps=hold_steps,
        init_impulse=init_impulse, mlp_input_mode=mlp_input_mode).to(device)
