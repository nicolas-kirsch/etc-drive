#!/usr/bin/env python3
"""
Grid the grid-voltage phase angle at which a full single-phase fault starts / ends,
and compare the DC-bus voltage of the base controller vs base + rPB.

Fault: phase c fully lost (offset 0), as in the 1-phase-lost training data.
Case k (k = 0..N_PHASES-1): fault starts at T_START + k*step and lasts FAULT_LEN steps.
FAULT_LEN is a whole number of grid periods, so the end happens at the same phase
angle as the start; it is long enough for the start transient to settle before the end.
Phase angle is measured w.r.t. phase a: theta = 2*pi*50*t*h (0 deg = peak of v_a).

Each case is simulated on its own (batch size 1), because the controller's fault
detection takes a norm over the whole batch and would couple the trajectories.
"""
import sys, os
import numpy as np
import torch
import scipy.io
import matplotlib.pyplot as plt

BASE_DIR = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(1, BASE_DIR)

from config import device
from controllers import PerfBoostController
from plants import ConverterDataset, Converter

# ---------------- settings ----------------
RUN = '1_phases_lost/perf_boost_10_23_11_32_45'
DIM_INTERNAL, DIM_NL = 22, 22          # from the run's log

h = 2.5e-4
WIN_PRE, WIN_POST = 100, 1200          # plot/metric window around each event (steps)
F_GRID = 50
PERIOD = int(round(1 / (F_GRID * h)))  # 80 steps per grid period
N_PHASES = int(sys.argv[1]) if len(sys.argv) > 1 else 10
# start offsets within one period; rounded to whole steps when PERIOD % N_PHASES != 0
OFFSETS = [int(round(k * PERIOD / N_PHASES)) for k in range(N_PHASES)]
T_START = 400                          # first fault start (system settled)
FAULT_LEN = 25 * PERIOD                # 2000 steps = 0.5 s, whole periods
POST = WIN_POST + 100                           # steps simulated after the last fault end
# extra (t_start, t_end, label) cases: same fault window as test_single_fault.py
# (phase c zero for 300 < t < 2240 -> start 274.5 deg, end 0 deg)
EXTRA_CASES = [(301, 2240, 'single-fault')]
HORIZON = max([T_START + OFFSETS[-1] + FAULT_LEN] + [e for _, e, _ in EXTRA_CASES]) + POST

VG = 3150
VREF = 5000

save_dir = os.path.join(BASE_DIR, 'experiments', 'Converter', 'saved_results', RUN,
                        'phase_grid' if N_PHASES == 10 else f'phase_grid_{N_PHASES}')
os.makedirs(save_dir, exist_ok=True)

# ---------------- plant ----------------
here = os.path.dirname(os.path.abspath(__file__))
mat = scipy.io.loadmat(os.path.join(here, "gains_small.mat"))
mat = {k: torch.tensor(v, dtype=torch.float32) for k, v in mat.items() if not k.startswith('__')}
Ared = mat['A_1rb'].to(device)
Bred = mat['B_1rb'].T.unsqueeze(0).to(device)
Cred = mat['C_2rb'].T.unsqueeze(0).to(device)
Ered = mat['E_1rb'].T.unsqueeze(0).to(device)

M, D, C, G = 43645, 1e-4, 0.0040, 1e-4
l = 9.6544e-04
r = 1.9211e-02
Lg = np.array([[l, 0], [0, l]])
Z = np.array([[r, 0], [0, r]])
x0 = torch.zeros((1, 1, 8))

plant = Converter(x0, 125.66, VREF, 0, h, M, D, C, G, Lg, Z, l, None, Ared, Bred, Cred, Ered)
plant = plant.to(device)

# ---------------- controller ----------------
params = torch.load(os.path.join(here, 'saved_results', RUN, 'best_controller_params.pth'), weights_only=False)
ctl = PerfBoostController(
    noiseless_forward=plant.noiseless_forward,
    input_init=plant.x0, output_init=plant.u_init, d_init=plant.d,
    dim_internal=DIM_INTERNAL, dim_nl=DIM_NL,
    vdc_ref=VREF, Q_ref=0, batch_size=1,
    initialization_std=0.1, output_amplification=20, contraction_rate_lb=1,
    **params.get('ctl_cfg', {})
).to(device)
ctl.set_parameters_as_vector(params["REN"])
ctl.set_MLP_parameters(params["MLP"])

# ---------------- data ----------------
# base sample from the dataset (initial state + load torque); grid voltage overwritten below
base_sample = ConverterDataset(random_seed=1, horizon=HORIZON, h=h, n_phases_lost=1)._generate_data(1)


def make_case(t_start, t_end):
    data = base_sample.clone()
    t = np.arange(HORIZON)
    theta = 2 * np.pi * F_GRID * t * h
    va = VG * np.cos(theta)
    vb = VG * np.cos(theta - 2 * np.pi / 3)
    vc = VG * np.cos(theta + 2 * np.pi / 3)
    vc = np.where((t >= t_start) & (t < t_end), 0.0, vc)   # full loss of phase c
    v_alpha = (2 / 3) * (va - 0.5 * vb - 0.5 * vc)
    v_beta = (2 / 3) * (np.sqrt(3) / 2) * (vb - vc)
    data[0, :, 6] = torch.tensor(v_alpha, dtype=torch.float32)
    data[0, :, 7] = torch.tensor(v_beta, dtype=torch.float32)
    return data.to(device)


# ---------------- simulate ----------------
def phase_deg(t):
    return (t % PERIOD) / PERIOD * 360


case_defs = [(T_START + o, T_START + o + FAULT_LEN, None) for o in OFFSETS] + EXTRA_CASES
cases = []
for k, (t_start, t_end, tag) in enumerate(case_defs):
    angle = phase_deg(t_start)
    data = make_case(t_start, t_end)
    with torch.no_grad():
        x_base, *_ = plant.rollout(ctl, data, no_PB=True)
        x_pb, *_ = plant.rollout(ctl, data, no_PB=False)
    cases.append(dict(angle_start=angle, angle_end=phase_deg(t_end), tag=tag,
                      t_start=t_start, t_end=t_end,
                      vdc_base=x_base[0, :, 0].cpu().numpy(),
                      vdc_pb=x_pb[0, :, 0].cpu().numpy()))
    print(f"case {k}: angle {angle:5.1f} deg, start {t_start}, end {t_end} done")


# ---------------- metrics ----------------
def metrics(vdc, t0):
    w = vdc[t0:t0 + WIN_POST] - VREF
    return dict(min=w.min(), max=w.max(), peak=np.abs(w).max(),
                iae=np.abs(w).sum() * h)   # integral of |vdc - vref| [V*s]


rows = []
for c in cases:
    for event in ('start', 'end'):
        t0 = c['t_' + event]
        for name in ('base', 'pb'):
            rows.append(dict(angle=c['angle_' + event], tag=c['tag'], event=event, ctl=name, **metrics(c['vdc_' + name], t0)))


def get(event, ctl_name, key, extra=False):
    """Grid cases (extra=False) or extra cases (extra=True), in case order."""
    return np.array([r[key] for r in rows if r['event'] == event and r['ctl'] == ctl_name
                     and (r['tag'] is not None) == extra])


angles = np.array([c['angle_start'] for c in cases if c['tag'] is None])   # grid: start == end angle

print("\nDC-voltage deviation in the %d steps (%.0f ms) after each event [V]" % (WIN_POST, WIN_POST * h * 1e3))
print(f"{'event':6s} {'angle':>6s} | {'base min':>9s} {'base max':>9s} {'base IAE':>9s} | "
      f"{'rPB min':>9s} {'rPB max':>9s} {'rPB IAE':>9s}")
for event in ('start', 'end'):
    for r_b, r_p in zip([r for r in rows if r['event'] == event and r['ctl'] == 'base'],
                        [r for r in rows if r['event'] == event and r['ctl'] == 'pb']):
        tag = f"  ({r_b['tag']})" if r_b['tag'] else ''
        print(f"{event:6s} {r_b['angle']:6.1f} | {r_b['min']:9.1f} {r_b['max']:9.1f} {r_b['iae']:9.3f} | "
              f"{r_p['min']:9.1f} {r_p['max']:9.1f} {r_p['iae']:9.3f}{tag}")

with open(os.path.join(save_dir, 'metrics.csv'), 'w') as f:
    f.write('event,angle_deg,controller,min_dev_V,max_dev_V,peak_abs_dev_V,iae_Vs,case\n')
    for r in rows:
        f.write(f"{r['event']},{r['angle']:.1f},{r['ctl']},{r['min']:.3f},{r['max']:.3f},{r['peak']:.3f},{r['iae']:.5f},{r['tag'] or 'grid'}\n")

# ---------------- plots ----------------
cmap = plt.get_cmap('tab10')
colors = [cmap(k / N_PHASES) for k in range(N_PHASES)] + ['k'] * len(EXTRA_CASES)
t_rel = (np.arange(-WIN_PRE, WIN_POST)) * h * 1e3   # ms

fig, axs = plt.subplots(3, 2, figsize=(14, 11))
for col, event in enumerate(('start', 'end')):
    for row, name in enumerate(('base', 'pb')):
        ax = axs[row, col]
        for k, c in enumerate(cases):
            t0 = c['t_' + event]
            extra = c['tag'] is not None
            lbl = (f"{c['angle_start']:g}°→{c['angle_end']:g}° ({c['tag']})" if extra
                   else f"{c['angle_start']:g}°")
            ax.plot(t_rel, c['vdc_' + name][t0 - WIN_PRE:t0 + WIN_POST], color=colors[k],
                    ls='--' if extra else '-', lw=1.8 if extra else 1.5, label=lbl, zorder=3 if extra else 2)
        ax.axvline(0, color='k', lw=0.8, ls=':')
        ax.axhline(VREF, color='red', lw=0.8, ls='--')
        ax.set_title(f"Fault {event} — {'base only' if name == 'base' else 'base + rPB'}")
        ax.set_ylabel(r"$v_{dc}$ [V]")
        ax.grid(True)
    # share y within column for easy comparison
    lo = min(axs[0, col].get_ylim()[0], axs[1, col].get_ylim()[0])
    hi = max(axs[0, col].get_ylim()[1], axs[1, col].get_ylim()[1])
    axs[0, col].set_ylim(lo, hi)
    axs[1, col].set_ylim(lo, hi)

    ax = axs[2, col]
    ax.plot(angles, get(event, 'base', 'min'), 'o-', color='#FF7F0E', label='base: min dev')
    ax.plot(angles, get(event, 'base', 'max'), 's--', color='#FF7F0E', label='base: max dev')
    ax.plot(angles, get(event, 'pb', 'min'), 'o-', color='#1F77B4', label='rPB: min dev')
    ax.plot(angles, get(event, 'pb', 'max'), 's--', color='#1F77B4', label='rPB: max dev')
    ea = get(event, 'base', 'angle', extra=True)
    if len(ea):
        for ctl_name, col_ in (('base', '#FF7F0E'), ('pb', '#1F77B4')):
            ax.scatter(ea, get(event, ctl_name, 'min', extra=True), marker='*', s=180, color=col_,
                       edgecolor='k', zorder=4)
            ax.scatter(ea, get(event, ctl_name, 'max', extra=True), marker='*', s=180, color=col_,
                       edgecolor='k', zorder=4)
        ax.scatter([], [], marker='*', s=120, color='w', edgecolor='k', label='single-fault case')
    ax.axhline(0, color='k', lw=0.8)
    ax.set_xlabel(f"Phase angle at fault {event} [deg]  (0° = peak of $v_a$)")
    ax.set_ylabel(r"$v_{dc} - v_{dc}^*$ [V]")
    ax.set_xticks(angles)
    ax.grid(True)
    ax.legend(fontsize=8, loc='best')
    # put time axis label on the trace plots
    axs[1, col].set_xlabel("Time from event [ms]")
    axs[0, col].set_xlim(t_rel[0], t_rel[-1])
    axs[1, col].set_xlim(t_rel[0], t_rel[-1])

axs[0, 1].legend(title='angle', fontsize=8, loc='upper right', ncol=2)
fig.suptitle(f"Full phase-c fault: phase-angle grid ({RUN.split('/')[-1]})")
fig.tight_layout()
fig.savefig(os.path.join(save_dir, 'phase_grid_vdc.png'), dpi=150)

fig2, ax2 = plt.subplots(1, 2, figsize=(12, 4), sharey=True)
for col, event in enumerate(('start', 'end')):
    ax2[col].plot(angles, get(event, 'base', 'iae'), 'o-', color='#FF7F0E', label='base')
    ax2[col].plot(angles, get(event, 'pb', 'iae'), 'o-', color='#1F77B4', label='base + rPB')
    ea = get(event, 'base', 'angle', extra=True)
    if len(ea):
        ax2[col].scatter(ea, get(event, 'base', 'iae', extra=True), marker='*', s=180, color='#FF7F0E', edgecolor='k', zorder=4)
        ax2[col].scatter(ea, get(event, 'pb', 'iae', extra=True), marker='*', s=180, color='#1F77B4', edgecolor='k', zorder=4,
                         label='single-fault case')
    ax2[col].set_title(f"IAE of $v_{{dc}}$ in {WIN_POST * h * 1e3:.0f} ms after fault {event}")
    ax2[col].set_xlabel("Phase angle [deg]")
    ax2[col].set_xticks(angles)
    ax2[col].grid(True)
    ax2[col].legend()
ax2[0].set_ylabel("IAE [V·s]")
fig2.tight_layout()
fig2.savefig(os.path.join(save_dir, 'phase_grid_iae.png'), dpi=150)

print(f"\nSaved figures and metrics.csv to {save_dir}")
plt.show()
