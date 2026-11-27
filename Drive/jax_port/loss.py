"""JAX version of loss_functions/converter_loss.py (ConverterLoss.forward).

Only the terms that enter the total are computed: Q_vdc * mean_t (v_dc - v_ref)^2 plus the
v_dc band and |i_g| bound penalties. (R and Q_Q terms are computed but unused in the torch
version.) Extra, JAX only (--peak-dev sets the accepted undershoot, default 150 V):
    --alpha-peak:     alpha_peak     * max_{all t}       (max(vref - peak_dev - v_dc, 0))^2
    --alpha-peak-end: alpha_peak_end * max_{t >= t_end} (max(vref - peak_dev - v_dc, 0))^2
per rollout, where t_end = fault end, found from the grid voltage in the data (fault_end_steps).
The fault-end term is separate so the (larger) fault-start dip cannot hide the post-fault dip."""
from dataclasses import dataclass

import jax.numpy as jnp

from jax_port.closed_loop import _norm


@dataclass(frozen=True)
class LossConfig:
    Q_vdc: float = 1.0
    alpha_v_max: float = 0.0
    alpha_i_max: float = 0.0
    alpha_peak: float = 0.0          # weight of the peak-undershoot penalty over the whole rollout (0 = off)
    alpha_peak_end: float = 0.0      # weight of the peak-undershoot penalty after the fault end (0 = off)
    peak_dev: float = 150.0          # max accepted v_dc undershoot [V] for the peak penalties
    imax: float = 2222.2
    vref: float = 5000.0
    vmin: float = 0.98 * 5000
    vmax: float = 1.02 * 5000
    vg_nom: float = 3150.0           # nominal grid-voltage norm (fault detection in fault_end_steps)


def fault_end_steps(data, L: LossConfig = LossConfig(), tol=1.0):
    """(N,) first step after the last step where |v_g| deviates from nominal by more than tol [V]
    (= fault end for a fault that clears before the horizon end; 0 if no fault)."""
    vg_dev = jnp.abs(_norm(data[:, :, 6:8], keepdims=False) - L.vg_nom) > tol
    t = jnp.arange(data.shape[1])
    return jnp.max(jnp.where(vg_dev, t[None] + 1, 0), axis=1)


def converter_loss(xs, L: LossConfig, loss_scale=1.0, data=None):
    """xs (N,T,8). Returns (scalar total, dict of per-term batch means), all / loss_scale.
    data (N,T,8) is needed only for alpha_peak_end > 0 (to find the fault end)."""
    v = xs[:, :, 0]
    i_norm = _norm(xs[:, :, 1:3], keepdims=False)
    loss_ev = L.Q_vdc * jnp.mean((v - L.vref) ** 2, axis=1)
    loss_vmax = L.alpha_v_max * jnp.mean(jnp.maximum(v - L.vmax, 0.0) ** 2, axis=1)
    loss_vmin = L.alpha_v_max * jnp.mean(jnp.maximum(L.vmin - v, 0.0) ** 2, axis=1)
    loss_imax = L.alpha_i_max * jnp.mean(jnp.maximum(i_norm - L.imax, 0.0) ** 2, axis=1)
    # peak penalties: worst undershoot below vref - peak_dev (not time-averaged, so one short
    # crossing costs as much as a long one)
    under = jnp.maximum(L.vref - L.peak_dev - v, 0.0)
    loss_peak = L.alpha_peak * jnp.max(under, axis=1) ** 2
    if L.alpha_peak_end > 0:
        if data is None:
            raise ValueError('alpha_peak_end > 0 needs the data to find the fault end: converter_loss(..., data=data)')
        post = jnp.arange(v.shape[1])[None] >= fault_end_steps(data, L)[:, None]
        loss_peak_end = L.alpha_peak_end * jnp.max(jnp.where(post, under, 0.0), axis=1) ** 2
    else:
        loss_peak_end = jnp.zeros_like(loss_peak)
    total = jnp.mean(loss_ev + loss_vmax + loss_vmin + loss_imax + loss_peak + loss_peak_end) / loss_scale
    parts = dict(vref=jnp.mean(loss_ev), vmax=jnp.mean(loss_vmax), vmin=jnp.mean(loss_vmin), imax=jnp.mean(loss_imax),
                 peak=jnp.mean(loss_peak), peak_end=jnp.mean(loss_peak_end))
    return total, {k: p / loss_scale for k, p in parts.items()}
