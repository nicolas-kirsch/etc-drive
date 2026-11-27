#!/usr/bin/env python3
"""
Compare several runs evaluated with eval_fault_angle_grid.py on each lost phase.

    python3 compare_angle_grid_runs.py RUN [RUN ...] [--grid 80x80] [--out NAME]

RUN is relative to saved_results (e.g. 1_phases_lost/perf_boost_jax_11_27_11_00_05_phase_a) or any path
containing saved_results/. For each run and each phase a/b/c it reads
<run>/angle_grid_<grid>[_phase_<ph>]/metrics.csv (missing ones are skipped).

Every run is scored with the SAME metrics, independent of its training loss weights:
  common loss = vref + vmin + vmax + imax terms (the peak terms, whose weights differ per run, are left out)
  physical    = v_dc dips after fault start / end vs the -MAX_DEV limit, peak |i_g| vs imax,
                time below 0.98 Vref, overshoot after the fault end.

Outputs in saved_results/<out>/ : comparison.csv, comparison.md, comparison.png
"""
import os, re, sys, argparse
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

EXP_DIR = os.path.dirname(os.path.abspath(__file__))
SR = os.path.join(EXP_DIR, 'saved_results')
MAX_DEV, IMAX = 150.0, 2222.2

ap = argparse.ArgumentParser()
ap.add_argument('runs', nargs='+')
ap.add_argument('--grid', default='80x80')
ap.add_argument('--out', default=None, help='output folder name under saved_results (default: comparison_<first run time>)')
args = ap.parse_args()


def rel(r):
    r = r.rstrip('/')
    return r.split('saved_results' + os.sep, 1)[1] if 'saved_results' + os.sep in r else r


def run_label(r):
    log = open(os.path.join(SR, r, 'log')).read()
    m = re.search(r'phase lost: 1 \(phase (\w+)\)', log)
    trained = m.group(1) if m else 'c'
    ape = re.search(r'alpha_peak_end: ([\d.eE+-]+)', log)
    apk = re.search(r'alpha_peak: ([\d.eE+-]+)', log)
    pen = []
    if apk and float(apk.group(1)) > 0:
        pen.append(f'peak {float(apk.group(1)):g}')
    if ape and float(ape.group(1)) > 0:
        pen.append(f'peak-end {float(ape.group(1)):g}')
    return f"train {trained}" + (f" ({', '.join(pen)})" if pen else ' (no peak)') + f" [{os.path.basename(r).replace('perf_boost_', '')}]"


def load(path):
    with open(path) as f:
        head = f.readline().strip().split(',')
        rows = np.array([[float(x) for x in line.strip().split(',')] for line in f if line.strip()])
    return {h: rows[:, i] for i, h in enumerate(head)}


def common_loss(m, tag):
    return sum(m[f'{tag}_loss_{k}'] for k in ('vref', 'vmin', 'vmax', 'imax'))


def scores(m, tag):
    end_dip, start_dip = m[f'{tag}_end_vmin'], m[f'{tag}_start_vmin']
    return {
        'common loss (mean)': common_loss(m, tag).mean(),
        '% start dip < -150 V': np.mean(start_dip < -MAX_DEV) * 100,
        '% end dip < -150 V': np.mean(end_dip < -MAX_DEV) * 100,
        '% any dip < -150 V': np.mean((start_dip < -MAX_DEV) | (end_dip < -MAX_DEV)) * 100,
        'worst start dip [V]': start_dip.min(),
        'worst end dip [V]': end_dip.min(),
        'max end overshoot [V]': m[f'{tag}_end_vmax'].max(),
        '% |i_g| > imax': np.mean(m[f'{tag}_ipeak_all'] > IMAX) * 100,
        'peak |i_g| [A]': m[f'{tag}_ipeak_all'].max(),
        'mean t < 0.98 Vref [ms]': m[f'{tag}_t_below'].mean(),
    }


runs = [rel(r) for r in args.runs]
records = []      # (label, phase, scores, ratio stats)
base_by_phase = {}
for r in runs:
    lbl = run_label(r)
    for ph in 'abc':
        sub = f'angle_grid_{args.grid}' + ('' if ph == 'c' else f'_phase_{ph}')
        path = os.path.join(SR, r, sub, 'metrics.csv')
        if not os.path.isfile(path):
            print(f'skip (not evaluated): {r} phase {ph}')
            continue
        m = load(path)
        s = scores(m, 'pb')
        ratio = common_loss(m, 'pb') / common_loss(m, 'base')
        s['loss ratio rPB/base (median)'] = np.median(ratio)
        s['loss ratio rPB/base (max)'] = ratio.max()
        s['% cases better than base'] = np.mean(ratio < 1) * 100
        records.append((lbl, ph, s))
        base_by_phase.setdefault(ph, scores(m, 'base'))

for ph, s in sorted(base_by_phase.items()):
    s.update({'loss ratio rPB/base (median)': 1.0, 'loss ratio rPB/base (max)': 1.0, '% cases better than base': np.nan})
    records.insert(0, ('base controller', ph, s))

keys = list(records[-1][2].keys())
out = os.path.join(SR, args.out or ('comparison_' + os.path.basename(runs[0]).replace('perf_boost_', '')))
os.makedirs(out, exist_ok=True)

with open(os.path.join(out, 'comparison.csv'), 'w') as f:
    f.write('controller,lost_phase,' + ','.join(f'"{k}"' for k in keys) + '\n')
    for lbl, ph, s in records:
        f.write(f'"{lbl}",{ph},' + ','.join(f'{s[k]:.6g}' for k in keys) + '\n')

with open(os.path.join(out, 'comparison.md'), 'w') as f:
    f.write(f'# Angle-grid comparison ({args.grid}, all start x end angles)\n\nRuns: ' + ', '.join(runs) + '\n\n')
    for ph in 'abc':
        f.write(f'## Phase {ph} lost\n\n| controller | ' + ' | '.join(keys) + ' |\n|' + '---|' * (len(keys) + 1) + '\n')
        for lbl, p, s in records:
            if p == ph:
                f.write(f'| {lbl} | ' + ' | '.join('-' if np.isnan(s[k]) else f'{s[k]:.3g}' for k in keys) + ' |\n')
        f.write('\n')

# ---------------- figure: one panel per metric, grouped by phase ----------------
plot_keys = ['common loss (mean)', '% cases better than base', '% start dip < -150 V', '% end dip < -150 V',
             'worst start dip [V]', 'worst end dip [V]', 'max end overshoot [V]', '% |i_g| > imax',
             'peak |i_g| [A]', 'mean t < 0.98 Vref [ms]']
labels = list(dict.fromkeys(l for l, _, _ in records))
fig, axs = plt.subplots(2, 5, figsize=(24, 9))
w = 0.8 / len(labels)
cols = plt.get_cmap('tab10')
for ax, k in zip(axs.flat, plot_keys):
    for i, lbl in enumerate(labels):
        vals = [next((s[k] for l, p, s in records if l == lbl and p == ph), np.nan) for ph in 'abc']
        ax.bar(np.arange(3) + (i - (len(labels) - 1) / 2) * w, vals, w,
               color='#888888' if lbl == 'base controller' else cols(i), label=lbl)
    if 'dip' in k and 'worst' in k:
        ax.axhline(-MAX_DEV, ls='--', c='r', lw=0.8)
    if k == 'peak |i_g| [A]':
        ax.axhline(IMAX, ls='--', c='r', lw=0.8)
        ax.set_ylim(IMAX * 0.9, None)
    if k == 'common loss (mean)':
        ax.set_yscale('log')
    ax.set_xticks(range(3))
    ax.set_xticklabels([f'phase {p} lost' for p in 'abc'])
    ax.set_title(k)
    ax.grid(True, axis='y')
axs[0, 0].legend(fontsize=8, loc='upper left', bbox_to_anchor=(0, -0.12), ncol=1)
fig.suptitle(f'rPB runs vs base controller over the full fault start x end angle grid ({args.grid}); red = limits')
fig.tight_layout()
fig.savefig(os.path.join(out, 'comparison.png'), dpi=120)
print(open(os.path.join(out, 'comparison.md')).read())
print('Saved to', out)
