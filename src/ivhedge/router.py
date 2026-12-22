"""Task 2 - sigmoid routing operator of the brief, as a PyTorch module.

    rho(v, x) = sigmoid(s * (v - tau) + w'x + b)

``v`` is the rolling vol-of-vol and ``x`` the daily features. The first term is the deterministic
router ``rho(v; tau, s)``; the linear term is the learned correction of the snippet in the brief
(``self.linear(x)``). The blend of the quiet and turbulent estimators is then

    estimate = (1 - rho) * M_Q + rho * M_T.

Differences from the snippet, all deliberate:

* ``tau`` and ``s`` are initialised from the logistic regression of Task 2 (``s = b1``,
  ``tau = -b0 / b1``) instead of the constants 0.005 and 10. The snippet's values are consistent
  with ours only if ``v`` is standardised; here ``v`` is in its natural units, so ``s`` is about
  4,600 one day ahead.
* The linear layer starts at zero, so an untrained router reproduces the deterministic one
  exactly; training (in Tasks 3 and 5) can then only move away from it if the loss asks for it.
* ``tau`` and ``s`` are fixed by default and become trainable with ``learn_threshold=True``.
"""

from __future__ import annotations

import torch
from torch import nn


class VolatilityRegimeRouter(nn.Module):
    """Routing weight rho in (0, 1): probability of the turbulent regime for each sample."""

    def __init__(
        self,
        input_dim: int,
        threshold: float = 0.005,
        sharpness: float = 10.0,
        learn_threshold: bool = False,
    ) -> None:
        super().__init__()
        tau = torch.tensor(float(threshold))
        s = torch.tensor(float(sharpness))
        if learn_threshold:
            self.threshold = nn.Parameter(tau)
            self.sharpness = nn.Parameter(s)
        else:
            self.register_buffer("threshold", tau)
            self.register_buffer("sharpness", s)
        self.linear = nn.Linear(input_dim, 1)
        nn.init.zeros_(self.linear.weight)
        nn.init.zeros_(self.linear.bias)

    @classmethod
    def from_logit(cls, input_dim: int, tau: float, s: float, **kwargs) -> VolatilityRegimeRouter:
        """Router initialised from the Task 2 logistic regression on the vol-of-vol."""
        return cls(input_dim, threshold=tau, sharpness=s, **kwargs)

    def forward(self, x: torch.Tensor, vol_of_vol: torch.Tensor) -> torch.Tensor:
        """Routing weight, shape ``(n, 1)``; ``vol_of_vol`` has shape ``(n,)`` or ``(n, 1)``."""
        v = vol_of_vol.reshape(-1, 1)
        return torch.sigmoid(self.sharpness * (v - self.threshold) + self.linear(x))

    @staticmethod
    def blend(rho: torch.Tensor, quiet: torch.Tensor, turbulent: torch.Tensor) -> torch.Tensor:
        """(1 - rho) * M_Q + rho * M_T."""
        return (1.0 - rho) * quiet + rho * turbulent
