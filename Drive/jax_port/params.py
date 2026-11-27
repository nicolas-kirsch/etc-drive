"""
Conversion between the torch PerfBoostController parameters and the JAX pytree
    params = {'ren': {'X','Y','B2','C2','D21','D22','D12'}, 'mlp': [(W0,b0), ..., (W3,b3)]}
and torch-compatible checkpoints (same "REN" vector / "MLP" state_dict format as run_v2.py,
so test_single_fault.py, test_fault_phase_grid.py, ... load them unchanged).
"""
import numpy as np
import jax.numpy as jnp
import torch

REN_NAMES = ['X', 'Y', 'B2', 'C2', 'D21', 'D22', 'D12']      # = ContractiveREN.training_param_names order
MLP_LAYERS = ['mlp.0', 'mlp.2', 'mlp.4', 'mlp.6']             # nn.Sequential indices of the Linear layers


def params_from_torch(ctl):
    ren = {k: jnp.asarray(getattr(ctl.c_ren, k).detach().cpu().numpy()) for k in REN_NAMES}
    sd = ctl.MLP.state_dict()
    mlp = [(jnp.asarray(sd[f'{l}.weight'].cpu().numpy()), jnp.asarray(sd[f'{l}.bias'].cpu().numpy()))
           for l in MLP_LAYERS]
    return {'ren': ren, 'mlp': mlp}


def params_to_torch(params, ctl):
    """Write the JAX params into a torch PerfBoostController (in place)."""
    with torch.no_grad():
        for k in REN_NAMES:
            getattr(ctl.c_ren, k).copy_(torch.from_numpy(np.asarray(params['ren'][k])))
        sd = {}
        for l, (W, b) in zip(MLP_LAYERS, params['mlp']):
            sd[f'{l}.weight'] = torch.from_numpy(np.array(W))
            sd[f'{l}.bias'] = torch.from_numpy(np.array(b))
        ctl.MLP.load_state_dict(sd)
    ctl.c_ren.invalidate_cache()


def to_checkpoint(params):
    """{'REN': flat numpy vector, 'MLP': torch state_dict}, as ctl.get_parameters_as_vector()/get_MLP_parameters()."""
    ren_vec = np.concatenate([np.asarray(params['ren'][k]).ravel() for k in REN_NAMES])
    mlp = {}
    for l, (W, b) in zip(MLP_LAYERS, params['mlp']):
        mlp[f'{l}.weight'] = torch.from_numpy(np.array(W))
        mlp[f'{l}.bias'] = torch.from_numpy(np.array(b))
    return {'REN': ren_vec, 'MLP': mlp}


def from_checkpoint(ckpt, shapes):
    """Inverse of to_checkpoint. shapes: {name: shape} of the REN params (e.g. from params_from_torch)."""
    vec, idx, ren = np.asarray(ckpt['REN']), 0, {}
    for k in REN_NAMES:
        n = int(np.prod(shapes[k]))
        ren[k] = jnp.asarray(vec[idx:idx + n].reshape(shapes[k]), jnp.float32)
        idx += n
    assert idx == vec.size, (idx, vec.size)
    mlp = [(jnp.asarray(ckpt['MLP'][f'{l}.weight'].cpu().numpy()), jnp.asarray(ckpt['MLP'][f'{l}.bias'].cpu().numpy()))
           for l in MLP_LAYERS]
    return {'ren': ren, 'mlp': mlp}
