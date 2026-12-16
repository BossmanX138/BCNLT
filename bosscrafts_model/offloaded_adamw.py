"""AdamW with CPU-resident gradients and moments for memory-limited CUDA training."""
from __future__ import annotations

import math

import torch


class OffloadedAdamW(torch.optim.Optimizer):
    """Keep model weights on their device and accumulate gradients on CPU.

    Hooks are required for every trainable parameter. Each backward transfers its
    completed gradient to CPU, allowing gradient accumulation across examples.
    """

    def __init__(self, params, lr=0.001, betas=(0.9, 0.999), eps=1e-8, weight_decay=0.01):
        if lr <= 0 or eps <= 0 or weight_decay < 0 or not all(0 <= b < 1 for b in betas):
            raise ValueError("invalid AdamW hyperparameters")
        super().__init__(params, dict(lr=lr, betas=betas, eps=eps, weight_decay=weight_decay))
        self._gradients: dict[torch.Tensor, torch.Tensor] = {}
        self._hooks = []
        for group in self.param_groups:
            for parameter in group["params"]:
                if parameter.requires_grad:
                    self._hooks.append(parameter.register_post_accumulate_grad_hook(self._capture))

    def _capture(self, parameter: torch.Tensor) -> None:
        if parameter.grad is None:
            return
        gradient = parameter.grad.detach().to(device="cpu", copy=True)
        parameter.grad = None
        if parameter in self._gradients:
            self._gradients[parameter].add_(gradient)
        else:
            self._gradients[parameter] = gradient

    def gradients_finite(self) -> bool:
        return bool(self._gradients) and all(
            bool(torch.isfinite(gradient).all()) for gradient in self._gradients.values()
        )

    def scale_gradients(self, factor: float) -> None:
        for gradient in self._gradients.values():
            gradient.mul_(factor)

    def zero_grad(self, set_to_none: bool = True) -> None:
        self._gradients.clear()
        super().zero_grad(set_to_none=set_to_none)

    @torch.no_grad()
    def step(self, closure=None):
        if closure is not None:
            raise ValueError("offloaded AdamW does not support closures")
        if not self.gradients_finite():
            raise RuntimeError("offloaded AdamW requires finite gradients")
        for group in self.param_groups:
            beta1, beta2 = group["betas"]
            for parameter in group["params"]:
                gradient = self._gradients.get(parameter)
                if gradient is None:
                    continue
                state = self.state[parameter]
                if not state:
                    state["step"] = 0
                    state["exp_avg"] = torch.zeros_like(gradient)
                    state["exp_avg_sq"] = torch.zeros_like(gradient)
                state["step"] += 1
                step = state["step"]
                mean, variance = state["exp_avg"], state["exp_avg_sq"]
                mean.lerp_(gradient, 1 - beta1)
                variance.mul_(beta2).addcmul_(gradient, gradient, value=1 - beta2)
                denominator = variance.sqrt().div_(math.sqrt(1 - beta2**step)).add_(group["eps"])
                update = mean.div(denominator).to(parameter.device)
                parameter.mul_(1 - group["lr"] * group["weight_decay"])
                parameter.add_(update, alpha=-group["lr"] / (1 - beta1**step))
        return None

    def load_state_dict(self, state_dict):
        # Optimizer.load_state_dict normally moves moments to the parameter device.
        # Restore group metadata using the base implementation and retain CPU state.
        saved_state = state_dict["state"]
        super().load_state_dict({"state": {}, "param_groups": state_dict["param_groups"]})
        saved_ids = [item for group in state_dict["param_groups"] for item in group["params"]]
        parameters = [item for group in self.param_groups for item in group["params"]]
        if set(saved_state) - set(saved_ids):
            raise ValueError("unknown offloaded optimizer parameter")
        for key, parameter in zip(saved_ids, parameters, strict=True):
            if key not in saved_state:
                continue
            state = saved_state[key]
            if (
                set(state) != {"step", "exp_avg", "exp_avg_sq"}
                or type(state["step"]) is not int or state["step"] < 1
                or any(not isinstance(state[name], torch.Tensor) or state[name].shape != parameter.shape
                       or state[name].dtype != parameter.dtype for name in ("exp_avg", "exp_avg_sq"))
            ):
                raise ValueError("invalid offloaded AdamW state")
            self.state[parameter] = {
                "step": state["step"],
                "exp_avg": state["exp_avg"].to("cpu", copy=True),
                "exp_avg_sq": state["exp_avg_sq"].to("cpu", copy=True),
            }
