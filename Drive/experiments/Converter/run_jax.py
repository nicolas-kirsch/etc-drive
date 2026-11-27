#!/usr/bin/env python3
"""
JAX version of run_v2.py: same arguments, dataset, plant, controller initialization, loss,
Adam + grad clipping, minibatching, validation and checkpoint format. The closed loop runs
as one compiled jax.lax.scan (jax_port/closed_loop.py), on CPU.

    python3 run_jax.py --phase-loss 1 --horizon 2500 --train-horizon 2500 --num-rollouts 300 \
        --batch-size 15 --epochs 1000 --dim-internal 22 --l 22 --Q 0.1 --alpha-v-max 200 --alpha-i-max 800

Checkpoints are torch files with the same 'REN' / 'MLP' / 'ctl_cfg' entries as run_v2.py, so
test_single_fault.py, test_fault_phase_grid.py, ... load them unchanged. Ignored here:
--rollout, --compile (torch only).
"""
import sys, os, logging, time
from datetime import datetime

BASE_DIR = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(1, BASE_DIR)

import numpy as np
import torch
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import jax
import jax.numpy as jnp
import optax

from arg_parser import argument_parser, print_args
from assistive_functions import WrapLogger
from plants import ConverterDataset
from jax_port import closed_loop as jcl
from jax_port.params import params_from_torch, to_checkpoint
from jax_port.loss import LossConfig, converter_loss
from jax_port.torch_setup import build_plant, build_controller, H, VREF

# ----- arguments / logger -----
args = argument_parser()
n_phase = str(args.phase_loss) + "_phases_lost"
now = datetime.now().strftime("%m_%d_%H_%M_%S")
phase_tag = ('_phase_' + ('all' if args.lost_phase == 'random' else args.lost_phase)) if args.phase_loss == 1 else ''
save_folder = os.path.join(BASE_DIR, 'experiments', 'Converter', 'saved_results', n_phase, 'perf_boost_jax_' + now + phase_tag)
os.makedirs(save_folder)
logging.basicConfig(filename=os.path.join(save_folder, 'log'), format='%(asctime)s %(message)s', filemode='w')
logger = logging.getLogger('perf_boost_jax_')
logger.setLevel(logging.DEBUG)
logger = WrapLogger(logger)
logger.info(print_args(args))
logger.info('[INFO] Framework: JAX %s on %s -- remat: %s' % (jax.__version__, jax.devices(), args.remat))

# ------------ 1. Dataset (same generator as run_v2.py) ------------
logger.info('Creating the dataset')
dataset = ConverterDataset(
    random_seed=args.random_seed, horizon=args.horizon, h=H, n_phases_lost=args.phase_loss,
    fault_t0=args.fault_t0, fault_length=args.fault_length,
    fault_start_angle=args.fault_start_angle, random_start_angle=args.random_start_angle,
    fault_end_angle=args.fault_end_angle, random_end_angle=args.random_end_angle, lost_phase=args.lost_phase,
)
train_data, _ = dataset.get_data(num_train_samples=args.num_rollouts, num_test_samples=30)
if not (args.random_start_angle or args.random_end_angle):
    _fs, _fe = dataset.fault_times(1)
    logger.info('Fault: start step %i (%.1f deg), end step %i (%.1f deg)' % (
        int(_fs[0]), dataset.step_to_angle(int(_fs[0])), int(_fe[0]), dataset.step_to_angle(int(_fe[0]))))
train_np = train_data[:, :args.train_horizon, :].float().cpu().numpy()
train_j = jnp.asarray(train_np)

# ------------ 2./3. Plant + controller (torch objects only provide constants / initial weights) ------------
plant = build_plant(args.ss_init)
if args.ss_init.lower() != 'none':
    logger.info('Starting rollouts from steady-state snapshot %s' % args.ss_init)
CTL_CFG = {'ren_input_mode': args.ren_input, 'hold_steps': args.hold_steps if args.hold_steps >= 0 else None,
           'init_impulse': False,
           'mlp_input_mode': args.mlp_input}
ctl = build_controller(plant, args.dim_internal, args.l, args.batch_size, init_std=args.cont_init_std, **CTL_CFG)
K = jcl.PlantConsts.from_torch(plant)
cfg = jcl.CtlConfig.from_torch(ctl)
params = params_from_torch(ctl)

# ------------ 4. Loss ------------
L = LossConfig(Q_vdc=float(args.Q), alpha_v_max=float(args.alpha_v_max), alpha_i_max=float(args.alpha_i_max),
               alpha_peak=float(args.alpha_peak), alpha_peak_end=float(args.alpha_peak_end), peak_dev=float(args.peak_dev))
logger.info('R: %.2f --- Q_Q: %.2f --- Q_vdc: %.2f --- alpha_v_max: %.2f --- alpha_i_max: %.2f --- alpha_peak: %.2f --- alpha_peak_end: %.2f --- peak_dev: %.1f' % (
    0, 0, L.Q_vdc, L.alpha_v_max, L.alpha_i_max, L.alpha_peak, L.alpha_peak_end, L.peak_dev))


@jax.jit
def evaluate(params, data, loss_scale):
    out = jcl.rollout(params, data, K, cfg)
    return converter_loss(out['xs'], L, loss_scale, data=data)


@jax.jit
def evaluate_base(params, data):
    out = jcl.rollout(params, data, K, cfg, no_PB=True)
    return converter_loss(out['xs'], L, data=data)[0], out


logger.info('Rolling out the base controller')
loss_base, out_base = evaluate_base(params, train_j)
loss_base = float(loss_base)
logger.info('Base controller loss: %.2f' % loss_base)
loss_scale = 1.0
if args.normalize_loss:
    loss_scale = loss_base
    logger.info('Loss normalized by the base controller loss (%.2f): all losses below are relative, 1.0 = base controller' % loss_scale)

# ------------ 5. Optimizer (torch.optim.Adam defaults; clip as torch.nn.utils.clip_grad_norm_) ------------
# Adam = scale_by_adam then * -lr; lr is passed per step so a schedule / rollback can change it without recompiling
optimizer = optax.scale_by_adam()
opt_state = optimizer.init(params)
max_norm = args.grad_clip if args.grad_clip > 0 else float('inf')
steps_per_epoch = -(-train_np.shape[0] // args.batch_size)
total_steps = (1 + args.epochs) * steps_per_epoch
lr_min = args.lr_min if args.lr_min is not None else args.lr / 10
if args.lr_schedule == 'cosine':
    lr_at = optax.cosine_decay_schedule(args.lr, total_steps, alpha=lr_min / args.lr)
else:
    lr_at = lambda step: args.lr
logger.info('[INFO] LR: %s, %.2e%s -- rollback on non-finite: %s' % (
    args.lr_schedule, args.lr, (' -> %.2e over %i steps' % (lr_min, total_steps)) if args.lr_schedule == 'cosine' else '',
    args.rollback_on_nan))


def loss_of(params, batch, loss_scale):
    out = jcl.rollout(params, batch, K, cfg, grad_start=args.grad_start, remat=args.remat)
    return converter_loss(out['xs'], L, loss_scale, data=batch)[0]


@jax.jit
def train_step(params, opt_state, batch, loss_scale, lr):
    loss, grads = jax.value_and_grad(loss_of)(params, batch, loss_scale)
    gnorm = optax.global_norm(grads)
    coef = jnp.minimum(max_norm / (gnorm + 1e-6), 1.0)
    grads = jax.tree_util.tree_map(lambda g: g * coef, grads)
    updates, new_opt = optimizer.update(grads, opt_state, params)
    updates = jax.tree_util.tree_map(lambda u: -lr * u, updates)
    new_params = optax.apply_updates(params, updates)
    ok = jnp.isfinite(loss) & jnp.isfinite(gnorm)            # skip the update if not finite (as run_v2.py)
    keep = lambda new, old: jax.tree_util.tree_map(lambda a, b: jnp.where(ok, a, b), new, old)
    return keep(new_params, params), keep(new_opt, opt_state), loss, gnorm, ok


# ------------ 6. Training ------------
logger.info('\n------------ Begin training ------------')
rng = np.random.default_rng(args.random_seed)
best_valid_loss, best_params = 1e20, params
loss_log, grad_norm_log = [], []
n_train = train_np.shape[0]
t_epoch0 = time.time()
step, lr_factor = 0, 1.0                       # lr_factor: halved at each rollback
good_state = (params, opt_state)               # last state at the start of an epoch with only finite steps
epoch_clean = True

for epoch in range(1 + args.epochs):
    if args.rollback_on_nan and epoch_clean:
        good_state = (params, opt_state)
    epoch_clean = True
    perm = rng.permutation(n_train)                                  # shuffle=True, drop_last=False
    for i in range(0, n_train, args.batch_size):
        batch = train_j[perm[i:i + args.batch_size]]
        lr = float(lr_at(step)) * lr_factor
        step += 1
        params, opt_state, loss, gnorm, ok = train_step(params, opt_state, batch, loss_scale, lr)
        if not bool(ok):
            epoch_clean = False
            if args.rollback_on_nan:
                params, opt_state = good_state
                lr_factor *= 0.5
                logger.info('Epoch %i: non-finite loss (%s) or grad norm (%s): rolled back to the start of the last clean epoch, '
                            'lr factor now %.3g' % (epoch, float(loss), float(gnorm), lr_factor))
                break                                                # restart from the good state next epoch
            logger.info('Epoch %i: non-finite loss (%s) or grad norm (%s), skipping update' % (epoch, float(loss), float(gnorm)))
            continue
        grad_norm_log.append(float(gnorm))
    loss_log.append(float(loss))

    if epoch % args.log_epoch == 0:
        dt = time.time() - t_epoch0
        msg = 'Epoch: %i --- lr %.2e --- TRAIN LOSS : %.4g' % (epoch, float(lr_at(step)) * lr_factor, float(loss))
        if grad_norm_log:
            recent = grad_norm_log[-args.log_epoch:]
            msg += ' --- grad norm (last %i): mean %.3e, max %.3e' % (len(recent), np.mean(recent), np.max(recent))
        if args.return_best:
            loss_valid, parts = evaluate(params, train_j, loss_scale)        # valid data = train data (as run_v2.py)
            loss_valid = float(loss_valid)
            msg += ' ---||---  TESTING LOSS: %.4g ---||--- Vref Loss: %.4g ---||--- Vmin loss %.4g ---||--- Imax loss %.4g ---||--- Peak loss %.4g ---||--- Peak-end loss %.4g' % (
                loss_valid, float(parts['vref']), float(parts['vmin']), float(parts['imax']), float(parts['peak']), float(parts['peak_end']))
            if loss_valid < best_valid_loss:
                best_valid_loss, best_params = loss_valid, params
                save = {'epoch': epoch, **to_checkpoint(params), 'ctl_cfg': CTL_CFG, 'framework': 'jax',
                        'opt_state': jax.device_get(opt_state), 'numpy_rng': rng.bit_generator.state}
                torch.save(save, os.path.join(save_folder, 'best_controller_params_epoch_' + str(epoch) + '.pth'))
                msg += ' (*** best so far ***)'
        msg += ' --- %.1f s since last log' % dt
        logger.info(msg)
        t_epoch0 = time.time()

# ------------ 7. Final evaluation ------------
if args.return_best:
    params = best_params
    torch.save({**to_checkpoint(params), 'ctl_cfg': CTL_CFG, 'framework': 'jax'},
               os.path.join(save_folder, 'best_controller_params.pth'))

out = jax.jit(lambda p, d: jcl.rollout(p, d, K, cfg))(params, train_j)
test_loss = float(converter_loss(out['xs'], L, loss_scale, data=train_j)[0])
logger.info('\n TEST loss: %.4g' % test_loss)

# ------------ 8. Plot (sample 1: base vs PB) ------------
s = 1 if n_train > 1 else 0
t = np.arange(train_np.shape[1]) * H
xb, xp = np.asarray(out_base['xs'][s]), np.asarray(out['xs'][s])
mb, mp = np.asarray(out_base['u_cont'][s]), np.asarray(out['u_cont'][s])
fig, axs = plt.subplots(3, 2, figsize=(13, 8))
axs[0, 0].plot(t, xb[:, 0], color='#FF7F0E', label='Base'); axs[0, 0].plot(t, xp[:, 0], label='PB')
axs[0, 0].axhline(0.98 * VREF, ls='--', c='r'); axs[0, 0].set_title('Vdc'); axs[0, 0].legend()
axs[0, 1].plot(t, xb[:, 6], color='#FF7F0E'); axs[0, 1].plot(t, xp[:, 6]); axs[0, 1].set_title('w')
axs[1, 0].plot(t, np.linalg.norm(xb[:, 1:3], axis=-1), color='#FF7F0E', label='Base')
axs[1, 0].plot(t, np.linalg.norm(xp[:, 1:3], axis=-1), label='PB')
axs[1, 0].axhline(L.imax, ls='--', c='r'); axs[1, 0].set_title('||i_g||'); axs[1, 0].legend()
axs[1, 1].plot(t, np.linalg.norm(mb, axis=-1), color='#FF7F0E'); axs[1, 1].plot(t, np.linalg.norm(mp, axis=-1))
axs[1, 1].axhline(1 / np.sqrt(2), ls='--', c='r'); axs[1, 1].set_title('||Mg||')
axs[2, 0].plot(t, np.asarray(out['u_PB'][s])); axs[2, 0].set_title('PB output')
axs[2, 1].plot(t, train_np[s, :, 6:8]); axs[2, 1].set_title('grid voltage (alpha, beta)')
for a in axs.flat:
    a.grid(); a.set_xlabel('Time (s)')
plt.tight_layout()
plt.savefig(os.path.join(save_folder, 'system_evolution.png'), dpi=200, bbox_inches='tight')
logger.info('Saved results to %s' % save_folder)
