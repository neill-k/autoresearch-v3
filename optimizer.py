"""
OptiSearch: the optimizer under test.

This is the ONLY file experiment workers may modify.

Current implementation: MuonAdamW (Muon for 2D matrix params, AdamW for everything else).
The goal is to find optimizers that converge faster than Muon in steps-to-loss
on a fixed model and dataset within a 5-minute wall-clock budget.

Theoretical ceiling: full Gauss-Newton achieves ~16x fewer steps than Muon.
Current SOTA (Muon) achieves ~2x over AdamW. The gap is purely a matter of
finding better curvature approximations.

Key insight (Abreu et al. 2025): layerwise preconditioning captures nearly all
the gains of full GN. Cross-layer interactions are far less critical.

Explore:
- Better approximations of the layerwise Hessian/GN matrix
- Spectral preconditioning strategies (like Turbo-Muon's AOL)
- Hybrid momentum schemes
- Higher-order polynomial Newton-Schulz iterations
- Kronecker-factored approaches (KFAC/Shampoo family)
- Novel matrix decomposition strategies for preconditioning
- Memory-efficient second-order methods (GB10 has 128GB unified memory)

Constraints:
- Must run in bf16 on a single GPU within the 5-minute time budget
- No new dependencies allowed
- The optimizer must work with the param_groups interface defined in train.py
"""

import torch

# ---------------------------------------------------------------------------
# Newton-Schulz polar decomposition coefficients
# ---------------------------------------------------------------------------

polar_express_coeffs = [
    (8.156554524902461, -22.48329292557795, 15.878769915207462),
    (4.042929935166739, -2.808917465908714, 0.5000178451051316),
    (3.8916678022926607, -2.772484153217685, 0.5060648178503393),
    (3.285753657755655, -2.3681294933425376, 0.46449024233003106),
    (2.3465413258596377, -1.7097828382687081, 0.42323551169305323),
]

# ---------------------------------------------------------------------------
# Fused kernel: AdamW step
# ---------------------------------------------------------------------------

@torch.compile(dynamic=False, fullgraph=True)
def adamw_step_fused(p, grad, exp_avg, exp_avg_sq, step_t, lr_t, beta1_t, beta2_t, eps_t, wd_t):
    p.mul_(1 - lr_t * wd_t)
    exp_avg.lerp_(grad, 1 - beta1_t)
    exp_avg_sq.lerp_(grad.square(), 1 - beta2_t)
    bias1 = 1 - beta1_t ** step_t
    bias2 = 1 - beta2_t ** step_t
    denom = (exp_avg_sq / bias2).sqrt() + eps_t
    step_size = lr_t / bias1
    p.add_(exp_avg / denom, alpha=-step_size)

# ---------------------------------------------------------------------------
# Fused kernel: Muon step (Newton-Schulz + NorMuon variance reduction)
# ---------------------------------------------------------------------------

@torch.compile(dynamic=False, fullgraph=True)
def muon_step_fused(stacked_grads, stacked_params, momentum_buffer, second_momentum_buffer,
                    cos_sim_ema, momentum_t, lr_t, wd_t, beta2_t, gamma_t, ns_steps, red_dim):
    # Gradient standardization (centralize + normalize by column std)
    stacked_grads = (stacked_grads - stacked_grads.mean(dim=-2, keepdim=True)) / (stacked_grads.std(dim=-2, keepdim=True) + 1e-5)
    # Cosine-gated adaptive momentum with EMA smoothing
    cos_num = (stacked_grads * momentum_buffer).sum()
    cos_den = stacked_grads.norm() * momentum_buffer.norm() + 1e-8
    cos_sim = (cos_num / cos_den).clamp(0.0, 1.0)
    cos_sim_ema.lerp_(cos_sim, 0.1)  # EMA with beta_s=0.9
    adaptive_momentum = 0.8 + 0.15 * cos_sim_ema  # range [0.8, 0.95]
    # MARS-M with adaptive gamma (lower when aligned, higher when misaligned)
    adaptive_gamma = 0.015 + 0.020 * (1.0 - cos_sim_ema)  # range [0.015, 0.035]
    momentum_factor = (1.0 - adaptive_gamma) * (1.0 - adaptive_momentum) / adaptive_momentum
    momentum_buffer.mul_(adaptive_momentum).add_(stacked_grads, alpha=momentum_factor)
    g = stacked_grads.mul_(adaptive_gamma).add_(momentum_buffer, alpha=adaptive_momentum)
    # Second standardization: ensure NS input is column-standardized after MARS-M
    g = (g - g.mean(dim=-2, keepdim=True)) / (g.std(dim=-2, keepdim=True) + 1e-5)
    # Polar express orthogonalization
    X = g.bfloat16()
    X = X / (X.norm(dim=(-2, -1), keepdim=True) + 1e-6)
    if g.size(-2) > g.size(-1):
        for a, b, c in polar_express_coeffs[:ns_steps]:
            A = X.mT @ X
            B = b * A + c * (A @ A)
            X = a * X + X @ B
    else:
        for a, b, c in polar_express_coeffs[:ns_steps]:
            A = X @ X.mT
            B = b * A + c * (A @ A)
            X = a * X + B @ X
    g = X
    # Post-NS polishing: one Newton refinement step (X @ (2I - X^T X) = 2X - X @ X^T @ X)
    g = 2.0 * g - g @ (g.mT @ g)
    # NorMuon variance reduction
    beta2 = beta2_t.to(g.dtype)
    v_mean = g.float().square().mean(dim=red_dim, keepdim=True)
    red_dim_size = g.size(red_dim)
    v_norm_sq = v_mean.sum(dim=(-2, -1), keepdim=True) * red_dim_size
    v_norm = v_norm_sq.sqrt()
    second_momentum_buffer.lerp_(v_mean.to(dtype=second_momentum_buffer.dtype), 1 - beta2)
    step_size = second_momentum_buffer.clamp_min(1e-10).rsqrt()
    scaled_sq_sum = (v_mean * red_dim_size) * step_size.float().square()
    v_norm_new = scaled_sq_sum.sum(dim=(-2, -1), keepdim=True).sqrt()
    final_scale = step_size * (v_norm / v_norm_new.clamp_min(1e-10))
    g = g * final_scale.to(g.dtype)
    # Standard decoupled weight decay + parameter update
    lr = lr_t.to(g.dtype)
    wd = wd_t.to(g.dtype)
    stacked_params.mul_(1 - lr * wd)
    stacked_params.sub_(lr * g)

# ---------------------------------------------------------------------------
# MuonAdamW optimizer
# ---------------------------------------------------------------------------

class MuonAdamW(torch.optim.Optimizer):
    """Combined optimizer: Muon for 2D matrix params, AdamW for others."""

    def __init__(self, param_groups):
        super().__init__(param_groups, defaults={})
        # 0-D CPU tensors to avoid torch.compile recompilation when values change
        self._adamw_step_t = torch.tensor(0.0, dtype=torch.float32, device="cpu")
        self._adamw_lr_t = torch.tensor(0.0, dtype=torch.float32, device="cpu")
        self._adamw_beta1_t = torch.tensor(0.0, dtype=torch.float32, device="cpu")
        self._adamw_beta2_t = torch.tensor(0.0, dtype=torch.float32, device="cpu")
        self._adamw_eps_t = torch.tensor(0.0, dtype=torch.float32, device="cpu")
        self._adamw_wd_t = torch.tensor(0.0, dtype=torch.float32, device="cpu")
        self._muon_momentum_t = torch.tensor(0.0, dtype=torch.float32, device="cpu")
        self._muon_lr_t = torch.tensor(0.0, dtype=torch.float32, device="cpu")
        self._muon_wd_t = torch.tensor(0.0, dtype=torch.float32, device="cpu")
        self._muon_beta2_t = torch.tensor(0.0, dtype=torch.float32, device="cpu")
        self._muon_gamma_t = torch.tensor(0.025, dtype=torch.float32, device="cpu")

    def _step_adamw(self, group):
        for p in group['params']:
            if p.grad is None:
                continue
            grad = p.grad
            if grad.dim() >= 2:
                grad = (grad - grad.mean(dim=-2, keepdim=True)) / (grad.std(dim=-2, keepdim=True) + 1e-5)
            state = self.state[p]
            if not state:
                state['step'] = 0
                state['exp_avg'] = torch.zeros_like(p)
                state['exp_avg_sq'] = torch.zeros_like(p)
            state['step'] += 1
            self._adamw_step_t.fill_(state['step'])
            self._adamw_lr_t.fill_(group['lr'])
            self._adamw_beta1_t.fill_(group['betas'][0])
            self._adamw_beta2_t.fill_(group['betas'][1])
            self._adamw_eps_t.fill_(group['eps'])
            wd = group['weight_decay']
            if p.dim() >= 2 and wd == 0.0:
                wd = 0.05
            self._adamw_wd_t.fill_(wd)
            adamw_step_fused(p, grad, state['exp_avg'], state['exp_avg_sq'],
                            self._adamw_step_t, self._adamw_lr_t, self._adamw_beta1_t,
                            self._adamw_beta2_t, self._adamw_eps_t, self._adamw_wd_t)

    def _step_muon(self, group):
        params = group['params']
        if not params:
            return
        p = params[0]
        state = self.state[p]
        num_params = len(params)
        shape, device, dtype = p.shape, p.device, p.dtype
        if "momentum_buffer" not in state:
            state["momentum_buffer"] = torch.zeros(num_params, *shape, dtype=dtype, device=device)
        if "second_momentum_buffer" not in state:
            state_shape = (num_params, shape[-2], 1) if shape[-2] >= shape[-1] else (num_params, 1, shape[-1])
            state["second_momentum_buffer"] = torch.zeros(state_shape, dtype=dtype, device=device)
        if "cos_sim_ema" not in state:
            state["cos_sim_ema"] = torch.zeros((), dtype=torch.float32, device=device)
        red_dim = -1 if shape[-2] >= shape[-1] else -2
        stacked_grads = torch.stack([p.grad for p in params])
        stacked_params = torch.stack(params)
        self._muon_momentum_t.fill_(group["momentum"])
        self._muon_beta2_t.fill_(group["beta2"] if group["beta2"] is not None else 0.0)
        self._muon_lr_t.fill_(group["lr"] * max(1.0, shape[-2] / shape[-1])**0.5)
        self._muon_wd_t.fill_(group["weight_decay"])
        muon_step_fused(stacked_grads, stacked_params,
                        state["momentum_buffer"], state["second_momentum_buffer"],
                        state["cos_sim_ema"],
                        self._muon_momentum_t, self._muon_lr_t, self._muon_wd_t,
                        self._muon_beta2_t, self._muon_gamma_t, group["ns_steps"], red_dim)
        torch._foreach_copy_(params, list(stacked_params.unbind(0)))

    @torch.no_grad()
    def step(self):
        for group in self.param_groups:
            if group['kind'] == 'adamw':
                self._step_adamw(group)
            elif group['kind'] == 'muon':
                self._step_muon(group)
