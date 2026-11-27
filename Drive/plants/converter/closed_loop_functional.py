"""
Functional (state-in / state-out) version of one closed-loop step:
    Converter plant + base controller  ->  PerfBoostController (REN x MLP).

Why: the object version keeps all state in attributes that are overwritten every step
(self.w_aug, self.lpf_*, self.t, self.c_ren.x, ...). torch.compile cannot trace those
attribute writes (graph breaks). Here every state is an explicit input and output, so
one time step is a pure function that compiles into a single graph.

The math mirrors Converter.noiseless_forward / PerfBoostController.forward /
ContractiveREN.forward operation by operation. One deliberate difference:
the controller's noise reconstruction w_ = x_t - f(x_{t-1}, u_{t-1}, d_{t-1}) reuses
the plant's own noiseless prediction f instead of re-simulating the plant a second
time with mirrored "_c" states. Both computations take identical inputs, so the result
is the same (bit-identical when the "_c" states equal the plant states, e.g. with a
steady-state snapshot start) and roughly 40% of the per-step work is saved.

Usage:
    cl = FunctionalClosedLoop(plant, controller)
    cl.enable_compile()                      # optional
    xs, u_cont, u_PB, d_mech = cl.rollout(data, no_PB=False, grad_start=0)
Same return values and same plant attributes afterwards (ig_ref, iff_traj, mgo,
P_max, tm) as Converter.rollout.
"""
import numpy as np
import torch
import torch.nn.functional as F

from config import device


class FunctionalClosedLoop:
    def __init__(self, plant, controller):
        self.plant = plant
        self.ctl = controller
        p = plant
        # ---- plant constants (read once; never written inside the step) ----
        self.h, self.C, self.G = p.h, p.C, p.G
        self.igmax, self.tau_max, self.vg_nom = p.igmax, p.tau_max, p.vg_nom
        self.vref, self.vref_float = p.vref, p.vref_float
        dev = lambda v: v.to(device) if torch.is_tensor(v) else v
        self.wref = dev(p.wref)
        self.KP_m, self.KI_m = dev(p.KP_m), dev(p.KI_m)
        self.KP_g, self.KI_g = dev(p.KP_g), dev(p.KI_g)
        self.KP_dc, self.KI_dc = dev(p.KP_dc), dev(p.KI_dc)
        self.Z, self.Lg_inv, self.eye = p.Z, p.Lg_inv, p.eye
        self.Ared, self.Bred, self.Cred, self.Ered = p.Ared, p.Bred, p.Cred, p.Ered
        self.mg_max, self.mg_max_99 = p.mg_max, p.mg_max_99
        self.sat_integrator = p.sat_integrator
        self.state_dim = p.state_dim
        self._compiled = None

    # ------------------------------------------------------------------ compile
    def enable_compile(self, **kwargs):
        """Compile the per-step function with torch.compile (kwargs passed through)."""
        self._compiled = torch.compile(self._step, **kwargs)

    def disable_compile(self):
        self._compiled = None

    # ------------------------------------------------------------ plant pieces
    @staticmethod
    def _to_dq(angle, signal):
        # same matrix as Converter.to_dq: [[c, -s], [s, c]] built from angle=(c, s)
        c, s = angle[:, 0, 0], angle[:, 0, 1]
        M = torch.stack((torch.stack((c, -s), -1), torch.stack((s, c), -1)), -2)   # (N,2,2)
        return torch.matmul(signal, M)

    def _to_ab(self, angle, signal):
        angle = torch.cat((angle[:, :, 0:1], -angle[:, :, 1:2]), -1)
        return self._to_dq(angle, signal)

    def _gen_igs(self, vg, P_ref, Q_ref):
        vg_norm = torch.linalg.norm(vg, ord=2, dim=-1, keepdim=True)**2
        vg_norm_safe = torch.maximum(vg_norm, torch.full_like(vg_norm, 1))
        PQ_ref = torch.cat((P_ref, Q_ref), 2)
        a = PQ_ref.roll(-1, 2)
        a = torch.cat((-a[:, :, 0:1], a[:, :, 1:]), 2)
        i_ref_presat = torch.cat((torch.matmul(PQ_ref, vg.transpose(1, 2)),
                                  torch.matmul(a, vg.transpose(1, 2))), dim=2)
        i_ref_presat = i_ref_presat / vg_norm_safe
        i_ref = torch.clamp(i_ref_presat, min=-8*self.igmax, max=8*self.igmax)
        return i_ref * (self.igmax / torch.linalg.norm(i_ref, ord=2, dim=-1, keepdim=True)).clamp(max=1)

    def _gen_mg(self, ms):
        ms_norm = torch.linalg.norm(ms, ord=2, dim=-1, keepdim=True)
        ms_lin_norm_sat = torch.minimum(ms_norm, torch.full_like(ms_norm, self.mg_max))
        atan = torch.atan2(ms[:, :, 1], ms[:, :, 0]).reshape(-1, 1, 1)
        return torch.cat((torch.cos(atan), torch.sin(atan)), -1) * ms_lin_norm_sat

    def plant_noiseless(self, x, u_PB, d, ps, no_PB):
        """Converter.noiseless_forward as a pure function.
        ps = (w_aug, lpf_vdcerr, lpf_iff, Qs). Returns f (next state w/o noise), new ps, aux."""
        w_aug, lpf_vdcerr, lpf_iff, Qs = ps
        h = self.h
        x = x.view(-1, 1, self.state_dim*2)
        v_dc, ig, idc, ig_v = x[:, 0:1, 0:1], x[:, 0:1, 1:3], x[:, 0:1, 3:4], x[:, 0:1, 4:6]
        tau_l, vg = d[:, 0:1, 0:1], d[:, 0:1, 2:4]

        vg_norm = torch.linalg.norm(vg, ord=2, dim=-1, keepdim=True)
        P_max = 6.6/7*vg_norm*self.igmax

        # mechanical side (compute_P_mech / compute_tau_m / PI_m / mech_dynamics)
        xm = x[:, :, 6:8].view(-1, 1, 2)
        w, w_v = xm[:, 0:1, 0:1], xm[:, 0:1, 1:2]
        tau_max = P_max/torch.abs(w)
        w_e = w - self.wref
        w_v = torch.clamp(w_v + h*w_e, min=-self.tau_max, max=self.tau_max)
        tau_m = -F.linear(w_e, self.KP_m) - F.linear(w_v, self.KI_m)
        tau_max = torch.minimum(tau_max, torch.full_like(tau_max, self.tau_max*1.05))
        tau_m = torch.clamp(tau_m, -tau_max, tau_max)
        P_mech = tau_m*w
        mech_input = torch.matmul(tau_l, self.Ered) + torch.matmul(tau_m, self.Bred)
        w_aug = w_aug + h*(mech_input + torch.matmul(w_aug, self.Ared.T))
        w_ = torch.matmul(w_aug, self.Cred)[:, :, 1:2]

        P_mech_sat = torch.clamp(P_mech, min=-P_max, max=P_max)
        iff = P_mech_sat / v_dc

        # gen_mg: DC-voltage loop (PI_dc with its two low-pass filters)
        vg_norm_safe = torch.maximum(vg_norm, torch.full_like(vg_norm, 1))
        vdc_e = v_dc - self.vref
        idc_max = P_max/v_dc
        vdce_lpf = (vdc_e - lpf_vdcerr)*2*np.pi*45
        lpf_vdcerr_new = lpf_vdcerr + h*vdce_lpf
        iff_lpf = (iff - lpf_iff)*2*np.pi*450
        lpf_iff_new = lpf_iff + h*iff_lpf
        PI_dc = vdce_lpf*self.KP_dc + lpf_vdcerr*self.KI_dc
        i_dc = PI_dc + iff_lpf
        idc_ = idc + i_dc*h
        idc_max = torch.clamp(idc_max, min=torch.zeros_like(i_dc),
                              max=torch.full_like(idc_max, 1.2*self.igmax*self.vg_nom/self.vref_float))
        idc_ = torch.clamp(idc_, min=-idc_max, max=idc_max)
        P_dc = idc_ * self.vref

        # current reference and current loop (gen_igs_G1 / PI_g)
        igs = self._gen_igs(vg, P_dc, Qs)
        ig_e = ig - igs
        vff = vg - F.linear(igs, self.Z)
        vg_angle = vg / vg_norm_safe
        ig_v_ab = ig_v + h*self._to_dq(vg_angle, ig_e)
        ig_v_rot = self._to_ab(vg_angle, ig_v)
        ig_v_ab = torch.clamp(ig_v_ab, min=-self.sat_integrator, max=self.sat_integrator)
        us = -ig_e*self.KP_g - ig_v_rot*self.KI_g + vff
        mg_in = us / v_dc if no_PB else us / v_dc + u_PB[:, :, 0:2]
        mg = self._gen_mg(mg_in)

        # electrical dynamics
        mg_ig = torch.bmm(mg, ig.transpose(1, 2))
        mgig = (self.h/self.C*mg_ig)
        v_dc_ = (1-self.h*self.G/self.C)*v_dc - self.h/self.C*iff + self.h/self.C*mg_ig
        ig_ = F.linear(ig, self.eye-self.h*self.Lg_inv@self.Z) - self.h*F.linear(
            mg*v_dc, self.Lg_inv) + self.h*F.linear(vg, self.Lg_inv)

        f = torch.cat((v_dc_, ig_, idc_, ig_v_ab, w_, w_v), 2)
        aux = (P_mech, mg, igs, -self.h/self.C*iff, mgig, P_max, tau_m)
        return f, (w_aug, lpf_vdcerr_new, lpf_iff_new, Qs), aux

    @staticmethod
    def _remap_noise(w):
        v = torch.zeros_like(w)
        return torch.cat((w[:, :, 1:4], v[:, :, 1:4], w[:, :, 0:1], v[:, :, 0:1]), 2)

    # ------------------------------------------------------- controller pieces
    def ren_matrices(self):
        """REN matrices from the current parameters (once per rollout)."""
        r = self.ctl.c_ren
        r._update_model_param()
        return dict(C1=r.C1, D11=r.D11, D12=r.D12, Lambda=r.Lambda, F=r.F, B1=r.B1, B2=r.B2,
                    E_inv=r.E.inverse(), C2=r.C2, D21=r.D21, D22=r.D22)

    def _ren(self, u_in, x, R):
        B = u_in.shape[0]
        nl = self.ctl.c_ren.dim_nl
        eye_w = self.ctl.c_ren.eye_mask_w
        w = torch.zeros(B, 1, nl, device=u_in.device)
        for i in range(nl):
            v = F.linear(x, R['C1'][i, :]) + F.linear(w, R['D11'][i, :]) + F.linear(u_in, R['D12'][i, :])
            w = w + (eye_w[i, :] * torch.tanh(v / R['Lambda'][i])).reshape(B, 1, nl)
        x = F.linear(F.linear(x, R['F']) + F.linear(w, R['B1']) + F.linear(u_in, R['B2']), R['E_inv'])
        y = F.linear(x, R['C2']) + F.linear(w, R['D21']) + F.linear(u_in, R['D22'])
        return y, x

    def ctl_step(self, input_t, w_raw, d, vg, cs, R):
        """PerfBoostController.forward as a pure function.
        cs = (t, ren_x, last_disturbance_t, sign_change_happened, v_beta_prev)."""
        c = self.ctl
        t, ren_x, last_t, sign_happened, v_beta_prev = cs
        w_ = w_raw
        theta = (2*np.pi/c.period_step) * torch.remainder(t, c.period_step).to(torch.float32)

        v_norm = torch.norm(vg[:, :, 0:2], p=2, dim=-1).unsqueeze(-1)
        in_dist = (v_norm - c.v_norm_nom).abs() > c.threshold
        v_norm_dist = torch.where(in_dist, v_norm, torch.zeros_like(v_norm))/c.Vbase
        vg_pu = vg / c.Vbase
        v_beta = vg[:, :, 1:2]

        last_t = torch.where(in_dist, t, last_t)
        sign_happened = torch.where(in_dist, torch.zeros_like(sign_happened), sign_happened)
        within = (t - last_t <= c.period_step)
        sign_change = (v_beta_prev * v_beta <= 0) & (t > last_t) & (~sign_happened) & within
        sign_happened = torch.where(sign_change, torch.ones_like(sign_happened), sign_happened)
        still_active = within & (~sign_happened)
        if c.hold_steps is not None:
            still_active = (last_t >= 0) & ((t - last_t) <= c.hold_steps)
        is_dist = torch.where(still_active, torch.ones_like(v_norm), torch.zeros_like(v_norm))

        w_ = w_ / c.base_w.view(1, 1, -1)
        pu_vals = input_t[:, :, 0:3] / c.base.view(1, 1, -1)
        error_vdc = input_t[:, :, 0:1] - c.vdc_ref
        if c.ren_input_mode == "delta":
            vg_nom = c.v_norm_nom * torch.stack((torch.cos(theta), torch.sin(theta))).to(vg.dtype).view(1, 1, 2)
            dvg = (vg[:, :, 0:2] - vg_nom) / c.Vbase
            dvnorm = (v_norm - c.v_norm_nom) / c.Vbase
            context = torch.cat((error_vdc / c.Vbase, pu_vals[:, :, 1:3]), dim=2) * is_dist
            ren_input = torch.cat((w_, context, dvnorm, dvg), dim=2)
        else:
            ren_input = torch.cat((w_, pu_vals*is_dist, v_norm_dist, vg_pu*is_dist), dim=2)

        mlp_input = torch.cat((w_[:, :, 0:4], d, input_t), dim=2).view(input_t.shape[0], 1, -1)
        if c.mlp_input_mode == "pu":
            mlp_input = mlp_input / c.mlp_base.view(1, 1, -1)
        y_ren, ren_x = self._ren(ren_input, ren_x, R)
        out = y_ren * c.MLP(mlp_input)
        return out, (t + 1, ren_x, last_t, sign_happened, v_beta)

    # ------------------------------------------------------------------- step
    def _step(self, x, u, noise_t, d_prev, d_t, vg_t, ps, cs, R, no_PB):
        """One closed-loop step: plant x_{t-1} -> x_t, then controller u_t. Pure function."""
        f, ps, aux = self.plant_noiseless(x, u, d_prev, ps, no_PB)
        x = f + self._remap_noise(noise_t)
        # noise reconstruction (PerfBoostController: input_t - noiseless_forward(last ...)),
        # reusing the plant's identical noiseless prediction f
        u, cs = self.ctl_step(x, x - f, d_t, vg_t, cs, R)
        return x, u, ps, cs, aux

    # ---------------------------------------------------------------- rollout
    def _initial_states(self, n):
        p = self.plant
        w_aug = torch.zeros((1, 1, 2), device=device)
        w_aug[:, :, 1:] = 125.66/p.Cred[0, 0, 0]
        lpf_vdcerr = torch.zeros((n, 1, 1), device=device)    # Converter.rollout leaves it at 0
        lpf_iff = torch.full((n, 1, 1), 1129.7187500000, device=device)
        Qs = torch.full((n, 1, 1), float(p.original_Qref), device=device)
        x0 = torch.tensor([4.9999545898e+03, 1.7959554443e+03, -1.4134530640e+02,
                           1.1349514160e+03, 3.6052986979e-02, -9.1764920950e-01,
                           1.2566484619e+02, -4.3395047188e+00], device=device).view(1, 1, 8).expand(n, 1, 8).clone()
        if p.ss_init is not None:
            s = p.ss_init
            ex = lambda v: v.to(device).expand(n, *v.shape[1:]).clone() if torch.is_tensor(v) else torch.full((n, 1, 1), float(v), device=device)
            x0 = ex(s['x'])
            w_aug, lpf_vdcerr, lpf_iff, Qs = ex(s['w_aug']), ex(s['lpf_vdcerr']), ex(s['lpf_iff']), ex(s['Qs'])
        return x0, (w_aug, lpf_vdcerr, lpf_iff, Qs)

    def rollout(self, data, no_PB=False, grad_start=0):
        p, c = self.plant, self.ctl
        n, T = data.shape[0], data.shape[1]
        sd = self.state_dim
        w, d = data[:, :, :sd], data[:, :, sd:]
        grad_enabled = torch.is_grad_enabled()

        x0, ps = self._initial_states(n)
        c.reset()
        cs = (torch.zeros((), dtype=torch.long, device=device),
              c.c_ren.init_x.clone(),
              torch.full((n, 1, 1), -1000, dtype=torch.long, device=device),
              torch.zeros((n, 1, 1), dtype=torch.bool, device=device),
              torch.zeros((n, 1, 1), device=device))
        with torch.set_grad_enabled(grad_enabled):      # REN matrices: once, with autograd if training
            R = self.ren_matrices()

        # t = 0: controller only (PerfBoostController init=True; vg = nominal (3150, 0))
        vg0 = p.vg.to(device).repeat(n, 1, 1)
        with torch.set_grad_enabled(grad_enabled and grad_start <= 0):
            w0 = x0 if c.init_impulse else torch.zeros_like(x0)
            u, cs = self.ctl_step(x0, w0, d[:, 0:1, :], vg0, cs, R)

        step = self._compiled or self._step
        xs_l, u_l = [x0], [u]
        aux_l = [[torch.zeros(n, 1, 1, device=device)], [torch.zeros(n, 1, 2, device=device)],
                 [torch.zeros(n, 1, 2, device=device)], [torch.zeros(n, 1, 1, device=device)],
                 [torch.zeros(n, 1, 1, device=device)],
                 [torch.full((n, 1, 1), 6.6/7*3150*p.igmax, device=device)],
                 [torch.zeros(n, 1, 1, device=device)]]
        x = x0
        for t in range(1, T):
            with torch.set_grad_enabled(grad_enabled and t >= grad_start):
                x, u, ps, cs, aux = step(x, u, w[:, t:t+1, :], d[:, t-1:t, :], d[:, t:t+1, :],
                                         data[:, t:t+1, sd+2:sd+4], ps, cs, R, no_PB)
            xs_l.append(x)
            u_l.append(u)
            for lst, a in zip(aux_l, aux):
                lst.append(a)

        d_mech, u_cont, ig_ref, iff, mgo, P_max, tm = [torch.cat(l, 1) for l in aux_l]
        # same plant attributes as Converter.rollout, for downstream scripts
        p.ig_ref, p.iff_traj, p.mgo, p.P_max, p.tm = ig_ref, iff, mgo, P_max, tm
        p.Q_ref_e = torch.zeros(n, 1, 1, device=device)
        p.w_aug, p.lpf_vdcerr, p.lpf_iff, p.Qs = ps
        c.reset()
        return torch.cat(xs_l, 1), u_cont, torch.cat(u_l, 1), d_mech
