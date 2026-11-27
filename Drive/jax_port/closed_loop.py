"""
JAX version of plants/converter/closed_loop_functional.py:
    Converter plant + base controller  ->  PerfBoostController (REN x MLP),
with the whole horizon compiled as one jax.lax.scan.

Shapes: the singleton time axis of the torch code is dropped, so a state is (N, k)
instead of (N, 1, k). Data is (N, T, 8) = [noise w (4) | disturbance d (4)] as in torch;
d = [tau_l, -, v_alpha, v_beta].

The math mirrors FunctionalClosedLoop operation by operation. The only reordering is in
the REN implicit layer: x @ C1^T + u @ D12^T is computed once for all rows instead of row
by row (same result up to float32 rounding).

Usage:
    consts = PlantConsts.from_torch(plant)              # plant: a torch Converter
    cfg    = CtlConfig.from_torch(ctl)                  # ctl:   a torch PerfBoostController
    params = params_from_torch(ctl)                     # pytree {'ren': ..., 'mlp': ...}
    out    = rollout(params, data, consts, cfg, no_PB=False, grad_start=0)
    out['xs'] (N,T,8), out['u_PB'] (N,T,2), out['u_cont'] (N,T,2) = mg, ...
"""
from dataclasses import dataclass, field
from functools import partial
from typing import Optional

import numpy as np
import jax
import jax.numpy as jnp


# ============================================================== constants
@dataclass(frozen=True, eq=False)        # eq=False: hashed by identity (static jit arg)
class PlantConsts:
    """Everything the plant step reads (never written). Arrays are numpy float32, so the
    object is hashable by identity and can be passed as a static jit argument."""
    h: float
    C: float
    G: float
    igmax: float
    tau_max: float
    vg_nom: float
    vref: float
    wref: float
    KP_m: float
    KI_m: float
    KP_g: float
    KI_g: float
    KP_dc: float
    KI_dc: float
    mg_max: float
    sat_integrator: float
    Z: np.ndarray            # (2,2)
    Lg_inv: np.ndarray       # (2,2)
    Ared: np.ndarray         # (2,2)
    Bred: np.ndarray         # (1,2)
    Cred_w: np.ndarray       # (2,)   column of Cred that gives the speed w
    Ered: np.ndarray         # (1,2)
    # initial states (one sample; broadcast over the batch)
    x0: np.ndarray           # (8,)
    w_aug0: np.ndarray       # (2,)
    lpf_vdcerr0: float
    lpf_iff0: float
    Qs0: float
    vg0: np.ndarray          # (2,) grid voltage the controller sees at t=0

    @staticmethod
    def from_torch(p):
        f = lambda v: float(v.detach().cpu().reshape(-1)[0]) if hasattr(v, 'detach') else float(np.asarray(v).reshape(-1)[0])
        a = lambda v: np.asarray(v.detach().cpu() if hasattr(v, 'detach') else v, dtype=np.float32)
        Cred = a(p.Cred)[0]                                     # (2,2)
        x0 = np.array([4.9999545898e+03, 1.7959554443e+03, -1.4134530640e+02,
                       1.1349514160e+03, 3.6052986979e-02, -9.1764920950e-01,
                       1.2566484619e+02, -4.3395047188e+00], dtype=np.float32)
        w_aug0 = np.array([0.0, 125.66 / Cred[0, 0]], dtype=np.float32)
        lpf_vdcerr0, lpf_iff0, Qs0 = 0.0, 1129.7187500000, f(p.original_Qref)
        if p.ss_init is not None:
            s = p.ss_init
            x0, w_aug0 = a(s['x']).reshape(8), a(s['w_aug']).reshape(2)
            lpf_vdcerr0, lpf_iff0, Qs0 = f(s['lpf_vdcerr']), f(s['lpf_iff']), f(s['Qs'])
        return PlantConsts(
            h=float(p.h), C=float(p.C), G=float(p.G), igmax=float(p.igmax), tau_max=float(p.tau_max),
            vg_nom=float(p.vg_nom), vref=float(p.vref_float), wref=f(p.wref),
            KP_m=f(p.KP_m), KI_m=f(p.KI_m), KP_g=f(p.KP_g), KI_g=f(p.KI_g),
            KP_dc=f(p.KP_dc), KI_dc=f(p.KI_dc), mg_max=float(p.mg_max),
            sat_integrator=float(p.sat_integrator),
            Z=a(p.Z), Lg_inv=a(p.Lg_inv), Ared=a(p.Ared), Bred=a(p.Bred)[0], Cred_w=Cred[:, 1].copy(),
            Ered=a(p.Ered)[0], x0=x0, w_aug0=w_aug0, lpf_vdcerr0=lpf_vdcerr0, lpf_iff0=lpf_iff0,
            Qs0=Qs0, vg0=a(p.vg).reshape(2))


@dataclass(frozen=True)
class CtlConfig:
    """Static PerfBoostController settings (hashable -> static jit argument)."""
    dim_internal: int
    dim_nl: int
    posdef_tol: float
    contraction_rate_lb: float
    ren_input_mode: str           # "delta" | "gated"
    hold_steps: Optional[int]
    init_impulse: bool
    mlp_input_mode: str = "raw"   # "raw" | "pu" (MLP input / mlp_base)
    mlp_base: tuple = (1.0,) * 16
    period_step: int = 80
    v_norm_nom: float = 3150.0
    threshold: float = 9e-3
    Vbase: float = 5000.0
    vdc_ref: float = 5000.0
    base: tuple = (5000.0, 2222.2, 2222.2)
    base_w: tuple = (5000.0, 2222.2, 2222.2, 5000.0, 2222.2, 2222.2, 126.66, 126.66)

    @staticmethod
    def from_torch(c):
        r = c.c_ren
        return CtlConfig(
            dim_internal=r.dim_internal, dim_nl=r.dim_nl, posdef_tol=float(r.epsilon),
            contraction_rate_lb=float(r.contraction_rate_lb), ren_input_mode=c.ren_input_mode,
            hold_steps=c.hold_steps, init_impulse=bool(c.init_impulse),
            mlp_input_mode=c.mlp_input_mode, mlp_base=tuple(float(v) for v in c.mlp_base.cpu()),
            period_step=int(c.period_step),
            v_norm_nom=float(c.v_norm_nom), threshold=float(c.threshold), Vbase=float(c.Vbase),
            vdc_ref=float(c.vdc_ref), base=tuple(float(v) for v in c.base.cpu()),
            base_w=tuple(float(v) for v in c.base_w.cpu()))


# ================================================================ helpers
def _norm(v, keepdims=True):
    """2-norm over the last axis with a finite gradient at 0 (jnp.linalg.norm gives NaN there;
    torch gives 0). Identical value everywhere."""
    sq = jnp.sum(v * v, axis=-1, keepdims=keepdims)
    safe = jnp.where(sq > 0, sq, 1.0)
    return jnp.where(sq > 0, jnp.sqrt(safe), 0.0)


def _to_dq(c, s, sig):
    # signal @ [[c, -s], [s, c]]
    return jnp.concatenate((sig[:, 0:1] * c + sig[:, 1:2] * s,
                            -sig[:, 0:1] * s + sig[:, 1:2] * c), axis=-1)


def _to_ab(c, s, sig):
    return _to_dq(c, -s, sig)


# ================================================================== plant
def _gen_igs(K, vg, P_ref, Q_ref):
    vg_norm2 = jnp.sum(vg * vg, axis=-1, keepdims=True)
    vg_norm_safe = jnp.maximum(vg_norm2, 1.0)
    va, vb = vg[:, 0:1], vg[:, 1:2]
    i_ref = jnp.concatenate((P_ref * va + Q_ref * vb, -Q_ref * va + P_ref * vb), axis=-1) / vg_norm_safe
    i_ref = jnp.clip(i_ref, -8 * K.igmax, 8 * K.igmax)
    n = _norm(i_ref)
    scale = jnp.where(n > 0, K.igmax / jnp.where(n > 0, n, 1.0), jnp.inf)
    return i_ref * jnp.minimum(scale, 1.0)


def _gen_mg(K, ms):
    ms_norm = jnp.minimum(_norm(ms), K.mg_max)
    ang = jnp.arctan2(ms[:, 1:2], ms[:, 0:1])
    return jnp.concatenate((jnp.cos(ang), jnp.sin(ang)), axis=-1) * ms_norm


def plant_noiseless(K: PlantConsts, x, u_PB, d, ps, no_PB):
    """Converter.noiseless_forward. x (N,8), u_PB (N,2), d (N,4),
    ps = (w_aug (N,2), lpf_vdcerr (N,1), lpf_iff (N,1), Qs (N,1)). Returns f, ps, aux."""
    w_aug, lpf_vdcerr, lpf_iff, Qs = ps
    h = K.h
    v_dc, ig, idc, ig_v, w, w_v = x[:, 0:1], x[:, 1:3], x[:, 3:4], x[:, 4:6], x[:, 6:7], x[:, 7:8]
    tau_l, vg = d[:, 0:1], d[:, 2:4]

    vg_norm = _norm(vg)
    P_max = 6.6 / 7 * vg_norm * K.igmax

    # mechanical side
    tau_max = P_max / jnp.abs(w)
    w_e = w - K.wref
    w_v = jnp.clip(w_v + h * w_e, -K.tau_max, K.tau_max)
    tau_m = -w_e * K.KP_m - w_v * K.KI_m
    tau_max = jnp.minimum(tau_max, K.tau_max * 1.05)
    tau_m = jnp.clip(tau_m, -tau_max, tau_max)
    P_mech = tau_m * w
    mech_input = tau_l @ K.Ered + tau_m @ K.Bred
    w_aug = w_aug + h * (mech_input + w_aug @ K.Ared.T)
    w_ = (w_aug @ K.Cred_w)[:, None]

    P_mech_sat = jnp.clip(P_mech, -P_max, P_max)
    iff = P_mech_sat / v_dc

    # DC-voltage loop
    vdc_e = v_dc - K.vref
    idc_max = P_max / v_dc
    vdce_lpf = (vdc_e - lpf_vdcerr) * 2 * np.pi * 45
    lpf_vdcerr_new = lpf_vdcerr + h * vdce_lpf
    iff_lpf = (iff - lpf_iff) * 2 * np.pi * 450
    lpf_iff_new = lpf_iff + h * iff_lpf
    PI_dc = vdce_lpf * K.KP_dc + lpf_vdcerr * K.KI_dc
    i_dc = PI_dc + iff_lpf
    idc_ = idc + i_dc * h
    idc_max = jnp.clip(idc_max, 0.0, 1.2 * K.igmax * K.vg_nom / K.vref)
    idc_ = jnp.clip(idc_, -idc_max, idc_max)
    P_dc = idc_ * K.vref

    # current reference and current loop
    vg_norm_safe = jnp.maximum(vg_norm, 1.0)
    igs = _gen_igs(K, vg, P_dc, Qs)
    ig_e = ig - igs
    vff = vg - igs @ K.Z.T
    c, s = vg[:, 0:1] / vg_norm_safe, vg[:, 1:2] / vg_norm_safe
    ig_v_ab = ig_v + h * _to_dq(c, s, ig_e)
    ig_v_rot = _to_ab(c, s, ig_v)
    ig_v_ab = jnp.clip(ig_v_ab, -K.sat_integrator, K.sat_integrator)
    us = -ig_e * K.KP_g - ig_v_rot * K.KI_g + vff
    mg_in = us / v_dc if no_PB else us / v_dc + u_PB
    mg = _gen_mg(K, mg_in)

    # electrical dynamics
    mg_ig = jnp.sum(mg * ig, axis=-1, keepdims=True)
    mgig = K.h / K.C * mg_ig
    v_dc_ = (1 - h * K.G / K.C) * v_dc - h / K.C * iff + h / K.C * mg_ig
    A_ig = (np.eye(2, dtype=np.float32) - h * K.Lg_inv @ K.Z).T
    ig_ = ig @ A_ig - h * (mg * v_dc) @ K.Lg_inv.T + h * vg @ K.Lg_inv.T

    f = jnp.concatenate((v_dc_, ig_, idc_, ig_v_ab, w_, w_v), axis=-1)
    aux = dict(d_mech=P_mech, u_cont=mg, ig_ref=igs, iff=-h / K.C * iff, mgo=mgig, P_max=P_max, tm=tau_m)
    return f, (w_aug, lpf_vdcerr_new, lpf_iff_new, Qs), aux


def _remap_noise(w):
    z = jnp.zeros_like(w[:, 0:1])
    return jnp.concatenate((w[:, 1:4], z, z, z, w[:, 0:1], z), axis=-1)


# ============================================================= controller
def ren_matrices(ren, cfg: CtlConfig):
    """ContractiveREN._update_model_param (+ E^-1). Called once per rollout."""
    n, nl = cfg.dim_internal, cfg.dim_nl
    X, Y = ren['X'], ren['Y']
    H = X.T @ X + cfg.posdef_tol * jnp.eye(2 * n + nl, dtype=X.dtype)
    H11, H21, H22 = H[:n, :n], H[n:n + nl, :n], H[n:n + nl, n:n + nl]
    H31, H32, H33 = H[n + nl:, :n], H[n + nl:, n:n + nl], H[n + nl:, n + nl:]
    E = 0.5 * (H11 + cfg.contraction_rate_lb * H33 + Y - Y.T)
    return dict(C1=-H21, D11=-jnp.tril(H22, -1), D12=ren['D12'], Lambda=0.5 * jnp.diag(H22),
                F=H31, B1=H32, B2=ren['B2'], E_inv=jnp.linalg.inv(E),
                C2=ren['C2'], D21=ren['D21'], D22=ren['D22'])


def _ren(R, u_in, x, nl):
    """Acyclic REN step. u_in (N,din), x (N,n). Returns y (N,2), x_next (N,n)."""
    base = x @ R['C1'].T + u_in @ R['D12'].T          # (N, nl): the w-independent part of v
    w = jnp.zeros_like(base)
    for i in range(nl):                                # unrolled: D11 strictly lower-triangular
        v = base[:, i] if i == 0 else base[:, i] + w @ R['D11'][i]
        w = w.at[:, i].set(jnp.tanh(v / R['Lambda'][i]))
    x = (x @ R['F'].T + w @ R['B1'].T + u_in @ R['B2'].T) @ R['E_inv'].T
    y = x @ R['C2'].T + w @ R['D21'].T + u_in @ R['D22'].T
    return y, x


def mlp_apply(mlp, z):
    """controllers.MLP: 16 -> 6 -> 10 -> 10 -> 2 (ReLU, ReLU, ReLU, Tanh)."""
    for i, (W, b) in enumerate(mlp):
        z = z @ W.T + b
        z = jnp.tanh(z) if i == len(mlp) - 1 else jax.nn.relu(z)
    return z


def ctl_step(cfg: CtlConfig, mlp, R, x_meas, w_raw, d, vg, cs):
    """PerfBoostController.forward. cs = (t, ren_x, last_t, sign_happened, v_beta_prev)."""
    t, ren_x, last_t, sign_happened, v_beta_prev = cs
    theta = (2 * np.pi / cfg.period_step) * jnp.remainder(t, cfg.period_step).astype(x_meas.dtype)

    v_norm = _norm(vg)
    in_dist = jnp.abs(v_norm - cfg.v_norm_nom) > cfg.threshold
    v_beta = vg[:, 1:2]

    last_t = jnp.where(in_dist, t, last_t)
    sign_happened = jnp.where(in_dist, False, sign_happened)
    within = (t - last_t) <= cfg.period_step
    sign_change = (v_beta_prev * v_beta <= 0) & (t > last_t) & (~sign_happened) & within
    sign_happened = jnp.where(sign_change, True, sign_happened)
    still_active = within & (~sign_happened)
    if cfg.hold_steps is not None:
        still_active = (last_t >= 0) & ((t - last_t) <= cfg.hold_steps)
    is_dist = still_active.astype(x_meas.dtype)

    base_w = jnp.asarray(cfg.base_w, x_meas.dtype)
    base = jnp.asarray(cfg.base, x_meas.dtype)
    w_ = w_raw / base_w
    pu_vals = x_meas[:, 0:3] / base
    error_vdc = x_meas[:, 0:1] - cfg.vdc_ref
    if cfg.ren_input_mode == "delta":
        vg_nom = cfg.v_norm_nom * jnp.stack((jnp.cos(theta), jnp.sin(theta)))[None, :]
        dvg = (vg - vg_nom) / cfg.Vbase
        dvnorm = (v_norm - cfg.v_norm_nom) / cfg.Vbase
        context = jnp.concatenate((error_vdc / cfg.Vbase, pu_vals[:, 1:3]), axis=-1) * is_dist
        ren_input = jnp.concatenate((w_, context, dvnorm, dvg), axis=-1)
    else:
        v_norm_dist = jnp.where(in_dist, v_norm, 0.0) / cfg.Vbase
        ren_input = jnp.concatenate((w_, pu_vals * is_dist, v_norm_dist, vg / cfg.Vbase * is_dist), axis=-1)

    mlp_input = jnp.concatenate((w_[:, 0:4], d, x_meas), axis=-1)
    if cfg.mlp_input_mode == "pu":
        mlp_input = mlp_input / jnp.asarray(cfg.mlp_base, x_meas.dtype)
    y_ren, ren_x = _ren(R, ren_input, ren_x, cfg.dim_nl)
    out = y_ren * mlp_apply(mlp, mlp_input)
    return out, (t + 1, ren_x, last_t, sign_happened, v_beta)


# ================================================================ rollout
def initial_states(K: PlantConsts, cfg: CtlConfig, n, dt=jnp.float32):
    x0 = jnp.broadcast_to(jnp.asarray(K.x0, dt), (n, 8))
    ps = (jnp.broadcast_to(jnp.asarray(K.w_aug0, dt), (n, 2)),
          jnp.full((n, 1), K.lpf_vdcerr0, dt),
          jnp.full((n, 1), K.lpf_iff0, dt),
          jnp.full((n, 1), K.Qs0, dt))
    cs = (jnp.zeros((), jnp.int32),
          jnp.zeros((n, cfg.dim_internal), dt),
          jnp.full((n, 1), -1000, jnp.int32),
          jnp.zeros((n, 1), bool),
          jnp.zeros((n, 1), dt))
    return x0, ps, cs


@partial(jax.jit, static_argnames=('K', 'cfg', 'no_PB', 'grad_start', 'remat'))
def rollout(params, data, K: PlantConsts, cfg: CtlConfig, no_PB=False, grad_start=0, remat=False):
    """Closed-loop rollout over the full horizon (one compiled scan).
    params = {'ren': {X,Y,B2,C2,D21,D22,D12}, 'mlp': [(W,b), ...]}; data (N,T,8).
    grad_start: steps t < grad_start get no gradient (as FunctionalClosedLoop.rollout).
    remat: recompute the step in the backward pass instead of storing it (less memory)."""
    n, T = data.shape[0], data.shape[1]
    w_all, d_all = data[:, :, :4], data[:, :, 4:]

    def prepare(p):
        return p['mlp'], ren_matrices(p['ren'], cfg)

    mlp_g, R_g = prepare(params)
    mlp_ng, R_ng = jax.tree_util.tree_map(jax.lax.stop_gradient, (mlp_g, R_g))

    x0, ps, cs = initial_states(K, cfg, n, data.dtype)

    # t = 0: controller only (vg = nominal), no plant step
    mlp0, R0 = (mlp_g, R_g) if grad_start <= 0 else (mlp_ng, R_ng)
    w0 = x0 if cfg.init_impulse else jnp.zeros_like(x0)
    vg0 = jnp.broadcast_to(jnp.asarray(K.vg0, data.dtype), (n, 2))
    u0, cs = ctl_step(cfg, mlp0, R0, x0, w0, d_all[:, 0], vg0, cs)

    def make_body(mlp, R):
        def body(carry, inp):
            x, u, ps, cs = carry
            noise_t, d_prev, d_t = inp
            f, ps, aux = plant_noiseless(K, x, u, d_prev, ps, no_PB)
            x = f + _remap_noise(noise_t)
            u, cs = ctl_step(cfg, mlp, R, x, x - f, d_t, d_t[:, 2:4], cs)
            return (x, u, ps, cs), (x, u, aux)
        return jax.checkpoint(body) if remat else body

    # time-major inputs for steps t = 1 .. T-1
    xs_in = (jnp.swapaxes(w_all[:, 1:], 0, 1), jnp.swapaxes(d_all[:, :-1], 0, 1), jnp.swapaxes(d_all[:, 1:], 0, 1))
    carry = (x0, u0, ps, cs)
    gs = int(min(max(grad_start, 1), T))          # first step (>=1) that gets a gradient
    outs = []
    if gs > 1:                                     # warm-up segment without gradient
        seg = jax.tree_util.tree_map(lambda a: a[:gs - 1], xs_in)
        carry, o = jax.lax.scan(make_body(mlp_ng, R_ng), carry, seg)
        carry = jax.tree_util.tree_map(jax.lax.stop_gradient, carry)
        outs.append(jax.tree_util.tree_map(jax.lax.stop_gradient, o))
    if gs < T:
        seg = jax.tree_util.tree_map(lambda a: a[gs - 1:], xs_in)
        carry, o = jax.lax.scan(make_body(mlp_g, R_g), carry, seg)
        outs.append(o)
    xs_t, u_t, aux_t = jax.tree_util.tree_map(lambda *a: jnp.concatenate(a, 0), *outs) if len(outs) > 1 else outs[0]

    bm = lambda a: jnp.swapaxes(a, 0, 1)           # (T-1, N, k) -> (N, T-1, k)
    xs = jnp.concatenate((x0[:, None], bm(xs_t)), 1)
    u_PB = jnp.concatenate((u0[:, None], bm(u_t)), 1)
    dt = data.dtype
    aux0 = dict(d_mech=jnp.zeros((n, 1), dt), u_cont=jnp.zeros((n, 2), dt), ig_ref=jnp.zeros((n, 2), dt),
                iff=jnp.zeros((n, 1), dt), mgo=jnp.zeros((n, 1), dt),
                P_max=jnp.full((n, 1), 6.6 / 7 * 3150 * K.igmax, dt), tm=jnp.zeros((n, 1), dt))
    aux = {k: jnp.concatenate((aux0[k][:, None], bm(aux_t[k])), 1) for k in aux0}
    return dict(xs=xs, u_PB=u_PB, **aux)
