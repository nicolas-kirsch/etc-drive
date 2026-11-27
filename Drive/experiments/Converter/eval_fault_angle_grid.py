#!/usr/bin/env python3
"""
Evaluate a trained rPB controller (run_jax.py / run_v2.py checkpoint) over a grid of fault
START angle x fault END angle, and compare it with the base controller.

The fault matches the training distribution of a run trained with --random-start-angle and
--random-end-angle: one phase fully lost (--lost-phase a|b|c, default = trained phase), start = first step >= fault_t0 at the start angle,
end = first step >= start + fault_length at the end angle (fault length in
[fault_length, fault_length + 79]). Config (horizon, t0, length, loss weights, REN size,
steady-state init) is read from the run's log; controller options from the checkpoint.

    python3 eval_fault_angle_grid.py 1_phases_lost/perf_boost_jax_11_26_15_46_01 [--n-start 20] [--n-end 20]

--n-start / --n-end = number of angles over one period (80 = every step, 4.5 deg).
The JAX rollout is per-sample (no batch coupling), so all cases are simulated in chunks.

Outputs (in <run>/angle_grid_<n_start>x<n_end>/):
    metrics.csv            one row per (start angle, end angle) case, base and rPB
    heatmaps.png           loss / min v_dc / peak |i_g| for base, rPB and their ratio
    event_profiles.png     start-event metrics vs start angle, end-event metrics vs end angle
    summary.txt            consistency verdict (fraction improved, worst case, spread)
"""
import sys, os, re, argparse
import numpy as np

BASE_DIR = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(1, BASE_DIR)

import torch
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import jax
import jax.numpy as jnp

from plants import ConverterDataset
from jax_port import closed_loop as jcl
from jax_port.params import params_from_torch, from_checkpoint
from jax_port.loss import LossConfig
from jax_port.torch_setup import build_plant, build_controller, H, VREF

EXP_DIR = os.path.join(BASE_DIR, 'experiments', 'Converter')
PERIOD = 80          # steps per 50 Hz period
VG = 3150
WIN = 1200           # steps (300 ms) analysed after each event
MAX_DEV = 150        # maximum accepted v_dc undershoot after an event [V]

ap = argparse.ArgumentParser()
ap.add_argument('run', help='run folder relative to saved_results, e.g. 1_phases_lost/perf_boost_jax_11_26_15_46_01')
ap.add_argument('--ckpt', default='best_controller_params.pth')
ap.add_argument('--n-start', type=int, default=20, help='start angles over one period (divisor of 80 recommended)')
ap.add_argument('--n-end', type=int, default=20, help='end angles over one period')
ap.add_argument('--chunk', type=int, default=400, help='rollouts per compiled call')
ap.add_argument('--lost-phase', default=None, choices=['a', 'b', 'c'],
                help='phase lost in the evaluation (default: the phase the run was trained on, c if random/older run)')
args = ap.parse_args()

# accept 'saved_results'-relative, absolute, or any path containing 'saved_results/'
_r = args.run.rstrip('/')
if 'saved_results' + os.sep in _r:
    _r = _r.split('saved_results' + os.sep, 1)[1]
args.run = _r
run_dir = os.path.join(EXP_DIR, 'saved_results', args.run)
if not os.path.isfile(os.path.join(run_dir, 'log')):
    sys.exit(f'No run found at {run_dir} (expected e.g. 1_phases_lost/perf_boost_jax_11_26_15_46_01)')

# ---------------- config from the run log ----------------
log = open(os.path.join(run_dir, 'log')).read()


def grab(pattern, cast=float, default=None):
    m = re.search(pattern, log)
    return cast(m.group(1)) if m else default


cfg_run = dict(
    horizon=grab(r'test horizon: (\d+)', int),
    t0=grab(r't0: (\d+)', int),
    length=grab(r'length: (\d+)', int),
    n_phases=grab(r'phase lost: (\d+)', int),
    dim_internal=grab(r'dimension of the internal state: (\d+)', int),
    dim_nl=grab(r'dim_nl: (\d+)', int),
    ss_init=grab(r'Initial state: (\S+)', str, 'steady_state_init.pt'),
    Q=grab(r'Q_vdc: ([\d.eE+-]+)'),
    av=grab(r'alpha_v_max: ([\d.eE+-]+)'),
    ai=grab(r'alpha_i_max: ([\d.eE+-]+)'),
    ap=grab(r'alpha_peak: ([\d.eE+-]+)', float, 0.0),
    ape=grab(r'alpha_peak_end: ([\d.eE+-]+)', float, 0.0),
    peak_dev=grab(r'peak_dev: ([\d.eE+-]+)', float, 150.0),
)
assert cfg_run['n_phases'] == 1, 'this script simulates a full loss of a single phase only'
trained_phase = grab(r'phase lost: 1 \(phase (\w+)\)', str, 'c')
LOST = args.lost_phase or (trained_phase if trained_phase in 'abc' else 'c')
print(f'trained on phase {trained_phase}, evaluating loss of phase {LOST}')
out_dir = os.path.join(run_dir, f'angle_grid_{args.n_start}x{args.n_end}' + ('' if LOST == 'c' else f'_phase_{LOST}'))
os.makedirs(out_dir, exist_ok=True)
print('run config:', cfg_run)
L = LossConfig(Q_vdc=cfg_run['Q'], alpha_v_max=cfg_run['av'], alpha_i_max=cfg_run['ai'],
               alpha_peak=cfg_run['ap'], alpha_peak_end=cfg_run['ape'], peak_dev=cfg_run['peak_dev'])

# ---------------- plant + controller ----------------
ckpt = torch.load(os.path.join(run_dir, args.ckpt), weights_only=False)
plant = build_plant(cfg_run['ss_init'])
ctl = build_controller(plant, cfg_run['dim_internal'], cfg_run['dim_nl'], 1, **ckpt.get('ctl_cfg', {}))
K = jcl.PlantConsts.from_torch(plant)
cfg = jcl.CtlConfig.from_torch(ctl)
shapes = {k: v.shape for k, v in params_from_torch(ctl)['ren'].items()}
params = from_checkpoint(ckpt, shapes)

# ---------------- cases ----------------
T = cfg_run['horizon']


def angle_to_step(angle_deg, t_min):
    return ConverterDataset.angle_to_step(angle_deg, t_min, PERIOD)


start_angles = np.arange(args.n_start) * 360.0 / args.n_start
end_angles = np.arange(args.n_end) * 360.0 / args.n_end
cases = []   # (i_start, i_end, t_start, t_end)
for i, a_s in enumerate(start_angles):
    ts = angle_to_step(a_s, cfg_run['t0'])
    for j, a_e in enumerate(end_angles):
        te = angle_to_step(a_e, ts + cfg_run['length'])
        cases.append((i, j, ts, te))
cases = np.array(cases)
assert cases[:, 3].max() + WIN <= T, 'horizon too short for the analysis window after the fault end'
print(f'{len(cases)} cases: start steps {cases[:,2].min()}..{cases[:,2].max()}, '
      f'fault length {(cases[:,3]-cases[:,2]).min()}..{(cases[:,3]-cases[:,2]).max()} steps')

# base sample (initial noise row + load torque); grid voltages overwritten per case
base = ConverterDataset(random_seed=1, horizon=T, h=H, n_phases_lost=1)._generate_data(1)[0].numpy()
t = np.arange(T)
theta = 2 * np.pi * 50 * t * H
va, vb, vc_nom = VG * np.cos(theta), VG * np.cos(theta - 2 * np.pi / 3), VG * np.cos(theta + 2 * np.pi / 3)


def make_data(rows):
    n = len(rows)
    d = np.repeat(base[None], n, 0).astype(np.float32)
    in_fault = (t[None] >= rows[:, 2:3]) & (t[None] < rows[:, 3:4])
    ph = {p_: np.broadcast_to(v_[None], in_fault.shape) for p_, v_ in (('a', va), ('b', vb), ('c', vc_nom))}
    ph[LOST] = np.where(in_fault, 0.0, ph[LOST])                 # full loss of the selected phase
    d[:, :, 6] = (2 / 3) * (ph['a'] - 0.5 * ph['b'] - 0.5 * ph['c'])
    d[:, :, 7] = (2 / 3) * (np.sqrt(3) / 2) * (ph['b'] - ph['c'])
    return jnp.asarray(d)


# ---------------- metrics (computed in-jit, per sample) ----------------
def per_sample_metrics(xs, ts, te):
    v = xs[:, :, 0]
    i_norm = jcl._norm(xs[:, :, 1:3], keepdims=False)
    loss = dict(
        vref=L.Q_vdc * jnp.mean((v - L.vref) ** 2, 1),
        vmin=L.alpha_v_max * jnp.mean(jnp.maximum(L.vmin - v, 0) ** 2, 1),
        vmax=L.alpha_v_max * jnp.mean(jnp.maximum(v - L.vmax, 0) ** 2, 1),
        imax=L.alpha_i_max * jnp.mean(jnp.maximum(i_norm - L.imax, 0) ** 2, 1),
        peak=L.alpha_peak * jnp.max(jnp.maximum(L.vref - L.peak_dev - v, 0), 1) ** 2,
        peak_end=L.alpha_peak_end * jnp.max(jnp.where(jnp.arange(v.shape[1])[None] >= te[:, None],
                                                     jnp.maximum(L.vref - L.peak_dev - v, 0), 0), 1) ** 2)
    loss['total'] = loss['vref'] + loss['vmin'] + loss['vmax'] + loss['imax'] + loss['peak'] + loss['peak_end']
    m = {'loss_' + k: val for k, val in loss.items()}
    m['vmin_all'] = jnp.min(v, 1)
    m['ipeak_all'] = jnp.max(i_norm, 1)
    m['t_below'] = jnp.sum(v < L.vmin, 1) * H * 1e3          # ms below 0.98 Vref
    for name, t_ev in (('start', ts), ('end', te)):
        idx = t_ev[:, None] + jnp.arange(WIN)[None]
        vw = jnp.take_along_axis(v, idx, 1) - VREF
        iw = jnp.take_along_axis(i_norm, idx, 1)
        m[f'{name}_vmin'] = jnp.min(vw, 1)
        m[f'{name}_vmax'] = jnp.max(vw, 1)
        m[f'{name}_iae'] = jnp.sum(jnp.abs(vw), 1) * H
        m[f'{name}_ipeak'] = jnp.max(iw, 1)
    return m


@jax.jit
def run_chunk(params, data, ts, te):
    xb = jcl.rollout(params, data, K, cfg, no_PB=True)['xs']
    xp = jcl.rollout(params, data, K, cfg)['xs']
    return per_sample_metrics(xb, ts, te), per_sample_metrics(xp, ts, te)


res = {'base': {}, 'pb': {}}
for c0 in range(0, len(cases), args.chunk):
    rows = cases[c0:c0 + args.chunk]
    pad = args.chunk - len(rows)                      # keep one compiled shape
    rows_p = np.concatenate([rows, np.repeat(rows[-1:], pad, 0)]) if pad else rows
    mb, mp = run_chunk(params, make_data(rows_p), jnp.asarray(rows_p[:, 2]), jnp.asarray(rows_p[:, 3]))
    for tag, m in (('base', mb), ('pb', mp)):
        for k, v in m.items():
            res[tag].setdefault(k, []).append(np.asarray(v)[:len(rows)])
    print(f'  {min(c0 + args.chunk, len(cases))}/{len(cases)} cases done')
res = {tag: {k: np.concatenate(v) for k, v in m.items()} for tag, m in res.items()}
keys = list(res['base'])

# ---------------- csv ----------------
with open(os.path.join(out_dir, 'metrics.csv'), 'w') as f:
    f.write('start_angle_deg,end_angle_deg,t_start,t_end,' +
            ','.join(f'{tag}_{k}' for tag in ('base', 'pb') for k in keys) + '\n')
    for n, (i, j, ts, te) in enumerate(cases):
        vals = [res[tag][k][n] for tag in ('base', 'pb') for k in keys]
        f.write(f'{start_angles[i]:.1f},{end_angles[j]:.1f},{ts},{te},' + ','.join(f'{x:.6g}' for x in vals) + '\n')


def grid(arr):
    g = np.full((args.n_start, args.n_end), np.nan)
    g[cases[:, 0], cases[:, 1]] = arr
    return g


# ---------------- summary / consistency ----------------
B, P = res['base'], res['pb']
ratio = P['loss_total'] / B['loss_total']
lines = []
add = lines.append
add(f'Run: {args.run}  ckpt: {args.ckpt}  lost phase: {LOST} (trained on: {trained_phase})')
add(f'Grid: {args.n_start} start x {args.n_end} end angles = {len(cases)} cases '
    f'(fault length {(cases[:,3]-cases[:,2]).min()}-{(cases[:,3]-cases[:,2]).max()} steps)\n')
add(f'Mean loss          base {B["loss_total"].mean():.4g}   rPB {P["loss_total"].mean():.4g}   '
    f'(mean ratio {P["loss_total"].mean() / B["loss_total"].mean():.3f})')
add(f'Per-case ratio rPB/base: median {np.median(ratio):.3f}  min {ratio.min():.3f}  max {ratio.max():.3f}  '
    f'std {ratio.std():.3f}')
add(f'Cases improved (ratio < 1): {np.mean(ratio < 1) * 100:.1f}%   '
    f'improved >= 20%: {np.mean(ratio < 0.8) * 100:.1f}%   worse than base: {np.sum(ratio >= 1)}')
for k, lbl, better in (('vmin_all', 'min v_dc [V]', 'higher'), ('ipeak_all', 'peak |i_g| [A]', 'lower'),
                       ('t_below', 'time v_dc < 0.98 Vref [ms]', 'lower'),
                       ('start_vmin', 'min dv_dc after fault start [V]', 'higher'),
                       ('end_vmin', 'min dv_dc after fault end [V]', 'higher'),
                       ('end_vmax', 'max dv_dc after fault end [V]', 'lower'),
                       ('start_ipeak', 'peak |i_g| after fault start [A]', 'lower'),
                       ('end_ipeak', 'peak |i_g| after fault end [A]', 'lower')):
    b, p = B[k], P[k]
    win = (p > b) if better == 'higher' else (p < b)
    add(f'{lbl:36s} base [{b.min():9.1f}, {b.max():9.1f}] mean {b.mean():9.1f} | '
        f'rPB [{p.min():9.1f}, {p.max():9.1f}] mean {p.mean():9.1f} | rPB better in {win.mean() * 100:5.1f}%')

# which angle drives the variation of the benefit? (variance of the ratio explained by start / end angle)
g = grid(ratio)
var = np.var(g)
add(f'\nVariance of the ratio explained by start angle: {np.var(g.mean(1)) / var * 100:.0f}%, '
    f'by end angle: {np.var(g.mean(0)) / var * 100:.0f}%, interaction/rest: '
    f'{(1 - (np.var(g.mean(1)) + np.var(g.mean(0))) / var) * 100:.0f}%')
iw = np.unravel_index(np.nanargmax(g), g.shape)
ib = np.unravel_index(np.nanargmin(g), g.shape)
add(f'Worst case (least benefit): start {start_angles[iw[0]]:.1f} deg, end {end_angles[iw[1]]:.1f} deg, ratio {g[iw]:.3f}')
add(f'Best case:                  start {start_angles[ib[0]]:.1f} deg, end {end_angles[ib[1]]:.1f} deg, ratio {g[ib]:.3f}')
consistent = ratio.max() < 1 and (ratio.max() - ratio.min()) < 0.3
add('\nVERDICT (loss): ' + ('rPB beats base in every case with a narrow spread of benefit.' if consistent else
                     ('rPB beats base everywhere, but the benefit varies strongly with the angles.' if ratio.max() < 1 else
                      f'NOT consistent: rPB is worse than or equal to base in {np.sum(ratio >= 1)} case(s).')))
# secondary checks the loss average can hide
sa_all = start_angles[cases[:, 0]]
worse_tb = P['t_below'] > B['t_below']
if worse_tb.any():
    add(f'WARNING: v_dc stays below 0.98 Vref LONGER with rPB in {worse_tb.mean() * 100:.1f}% of cases '
        f'(max {P["t_below"].max():.0f} ms vs base max {B["t_below"].max():.0f} ms); start angles '
        f'{sa_all[worse_tb].min():.1f}..{sa_all[worse_tb].max():.1f} deg involved: ' +
        ', '.join(f'{a:g}' for a in sorted(set(sa_all[worse_tb]))))
over_i = P['ipeak_all'] > L.imax
if over_i.any():
    add(f'WARNING: rPB exceeds |i_g| max ({L.imax:g} A) in {over_i.mean() * 100:.1f}% of cases '
        f'(peak {P["ipeak_all"].max():.0f} A; base peak {B["ipeak_all"].max():.0f} A)')
summary = '\n'.join(lines)
print('\n' + summary)
open(os.path.join(out_dir, 'summary.txt'), 'w').write(summary + '\n')

# ---------------- heatmaps ----------------
panels = [('loss_total', 'total loss'), ('vmin_all', 'min $v_{dc}$ [V]'), ('ipeak_all', 'peak $|i_g|$ [A]')]
fig, axs = plt.subplots(3, 3, figsize=(15, 13))
ext = [-0.5 * 360 / args.n_end, 360 - 0.5 * 360 / args.n_end, 360 - 0.5 * 360 / args.n_start, -0.5 * 360 / args.n_start]
for r, (k, title) in enumerate(panels):
    gb, gp = grid(B[k]), grid(P[k])
    lo, hi = min(gb.min(), gp.min()), max(gb.max(), gp.max())
    for c, (gg, name) in enumerate(((gb, 'base'), (gp, 'base + rPB'))):
        im = axs[r, c].imshow(gg, extent=ext, aspect='auto', vmin=lo, vmax=hi, cmap='viridis')
        axs[r, c].set_title(f'{title} — {name}')
        fig.colorbar(im, ax=axs[r, c])
    if k == 'loss_total':
        d, cm, lbl = gp / gb, 'RdBu_r', 'ratio rPB / base'
        im = axs[r, 2].imshow(d, extent=ext, aspect='auto', cmap=cm, vmin=min(d.min(), 2 - d.max(), 0.99), vmax=max(d.max(), 2 - d.min(), 1.01))
    else:
        d = gp - gb
        s = np.abs(d).max() or 1
        cm = 'RdBu' if k == 'vmin_all' else 'RdBu_r'       # blue = rPB better
        im = axs[r, 2].imshow(d, extent=ext, aspect='auto', cmap=cm, vmin=-s, vmax=s)
        lbl = 'rPB - base'
    axs[r, 2].set_title(f'{title} — {lbl} (blue = rPB better)')
    fig.colorbar(im, ax=axs[r, 2])
for a in axs.flat:
    a.set_xlabel('fault end angle [deg]')
    a.set_ylabel('fault start angle [deg]')
fig.suptitle(f'Phase {LOST} lost: fault start x end angle grid — {args.run}   (0 deg = peak of $v_a$)')
fig.tight_layout()
fig.savefig(os.path.join(out_dir, 'heatmaps.png'), dpi=130)

# ---------------- event profiles (mean +- range over the other angle) ----------------
fig, axs = plt.subplots(2, 3, figsize=(16, 8))
prof = [('start', start_angles, 1, 'start'), ('end', end_angles, 0, 'end')]
for r, (ev, angs, ax_other, lbl) in enumerate(prof):
    for c, (k, ttl) in enumerate(((f'{ev}_vmin', f'min $\\Delta v_{{dc}}$ after fault {ev} [V]'),
                                  (f'{ev}_iae', f'IAE $v_{{dc}}$ after fault {ev} [V·s]'),
                                  (f'{ev}_ipeak', f'peak $|i_g|$ after fault {ev} [A]'))):
        ax = axs[r, c]
        for tag, col, name in (('base', '#FF7F0E', 'base'), ('pb', '#1F77B4', 'base + rPB')):
            gg = grid(res[tag][k])
            mean, lo, hi = gg.mean(ax_other), gg.min(ax_other), gg.max(ax_other)
            ax.plot(angs, mean, 'o-', color=col, label=name, ms=3)
            ax.fill_between(angs, lo, hi, color=col, alpha=0.25)
        if k.endswith('ipeak'):
            ax.axhline(L.imax, ls='--', c='r', lw=0.8)
        if k.endswith('vmin'):
            ax.axhline(-MAX_DEV, ls='--', c='r', lw=0.8, label=f'max accepted deviation (-{MAX_DEV:g} V)')
        ax.set_title(ttl)
        ax.set_xlabel(f'fault {lbl} angle [deg]')
        ax.grid(True)
        ax.legend(fontsize=8)
fig.suptitle('Event metrics vs the angle of that event (band = min..max over the other angle)')
fig.tight_layout()
fig.savefig(os.path.join(out_dir, 'event_profiles.png'), dpi=130)

# ---------------- rollout plots of the hard cases ----------------
hard = {'longest_below_vmin': int(np.argmax(P['t_below'])),    # rPB keeps v_dc < 0.98 Vref the longest
        'worst_loss_ratio': int(np.argmax(ratio)),              # least relative benefit
        'max_current': int(np.argmax(P['ipeak_all']))}          # largest |i_g| overshoot
_merged = {}
for name, n in hard.items():                                     # one plot per distinct case
    _merged.setdefault(n, []).append(name)
hard = {'+'.join(names): n for n, names in _merged.items()}
hard_rows = cases[sorted(set(hard.values()))]
data_h = make_data(hard_rows)
out_b = jcl.rollout(params, data_h, K, cfg, no_PB=True)
out_p = jcl.rollout(params, data_h, K, cfg)
tt = np.arange(T) * H
Z = 400          # zoom window after each event [steps]
for name, n in hard.items():
    s = int(np.where((hard_rows == cases[n]).all(1))[0][0])
    i, j, ts, te = cases[n]
    xb, xp = np.asarray(out_b['xs'][s]), np.asarray(out_p['xs'][s])
    mb, mp = np.asarray(out_b['u_cont'][s]), np.asarray(out_p['u_cont'][s])
    ib_, ip_ = np.linalg.norm(xb[:, 1:3], axis=-1), np.linalg.norm(xp[:, 1:3], axis=-1)
    fig, axs = plt.subplots(4, 2, figsize=(14, 13))

    def trace(ax, yb, yp, sl=slice(None), ref=None, title=''):
        ax.plot(tt[sl], yb[sl], color='#FF7F0E', label='base')
        ax.plot(tt[sl], yp[sl], color='#1F77B4', label='base + rPB')
        if ref is not None:
            ax.axhline(ref, ls='--', c='r', lw=0.8)
        for tev in (ts, te):
            if tt[sl][0] <= tev * H <= tt[sl][-1]:
                ax.axvline(tev * H, color='k', ls=':', lw=0.8)
        ax.set_title(title)
        ax.legend(fontsize=8)

    trace(axs[0, 0], xb[:, 0], xp[:, 0], ref=L.vmin, title='$v_{dc}$ [V]')
    trace(axs[0, 1], ib_, ip_, ref=L.imax, title='$|i_g|$ [A]')
    trace(axs[1, 0], xb[:, 0], xp[:, 0], slice(ts - 40, ts + Z), L.vmin, '$v_{dc}$ — zoom on fault start')
    trace(axs[1, 1], xb[:, 0], xp[:, 0], slice(te - 40, te + Z), L.vmin, '$v_{dc}$ — zoom on fault end')
    trace(axs[2, 0], ib_, ip_, slice(ts - 40, ts + Z), L.imax, '$|i_g|$ — zoom on fault start')
    trace(axs[2, 1], ib_, ip_, slice(te - 40, te + Z), L.imax, '$|i_g|$ — zoom on fault end')
    trace(axs[3, 0], np.linalg.norm(mb, axis=-1), np.linalg.norm(mp, axis=-1), ref=1 / np.sqrt(2), title='$|M_g|$')
    upb = np.asarray(out_p['u_PB'][s])
    for c_ in range(upb.shape[1]):
        axs[3, 1].plot(tt, upb[:, c_], color=('#2CA02C', '#9467BD')[c_ % 2], lw=0.8, label=f'channel {c_}')
    for tev in (ts, te):
        axs[3, 1].axvline(tev * H, color='k', ls=':', lw=0.8)
    axs[3, 1].set_title('rPB output (base + rPB run)')
    axs[3, 1].legend(fontsize=8)
    for a in axs.flat:
        a.grid(True)
        a.set_xlabel('Time (s)')
    fig.suptitle(f'Hard case "{name}": start {start_angles[i]:.1f} deg (step {ts}), end {end_angles[j]:.1f} deg '
                 f'(step {te})\nloss base {B["loss_total"][n]:.3g}, rPB {P["loss_total"][n]:.3g}, '
                 f'time < 0.98 Vref base {B["t_below"][n]:.0f} ms, rPB {P["t_below"][n]:.0f} ms')
    fig.tight_layout()
    fig.savefig(os.path.join(out_dir, f'rollout_{name}.png'), dpi=130)
    plt.close(fig)
    print(f'hard case {name}: start {start_angles[i]:.1f} deg, end {end_angles[j]:.1f} deg -> rollout_{name}.png')

print(f'\nSaved metrics.csv, summary.txt, heatmaps.png, event_profiles.png, rollout_*.png to {out_dir}')
