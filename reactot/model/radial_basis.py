"""Radial basis functions for LEFTNet.

Three families are provided:

* :class:`RBFEmb` - the original React-OT exponential basis (``exp(-r)``
  centres uniform on ``[exp(-r_upper), 1]``), unchanged and used by the dense
  Transition1x path and by the transfer arms that reuse the pretrained
  buffers;
* :class:`LinearGaussianRBF` - a linear-in-``r`` Gaussian basis over an
  explicit ``[r_min, r_max]`` window (default ``[0.8, 6.0] A``, ``num_rbf=96``)
  that puts resolution on organometallic bond lengths (``Pd-P/Cl/Br/I`` around
  ``2.2-2.8 A``) and forming/breaking TS distances (``2.8-3.5 A``);
* :class:`LinearBesselRBF` - a linear-in-``r`` Bessel basis over the same
  window, offered as an alternative.

The linear bases keep the same ``means`` / ``betas`` buffer names and shapes
as :class:`RBFEmb` (``[num_rbf]`` each) so they are drop-in replacements for
``LEFTNet.radial_emb``.
"""

from __future__ import annotations

import math
from typing import Optional

import torch
from torch import nn, Tensor

RBF_KINDS = ("exponential", "linear_gaussian", "linear_bessel")


class RBFEmb(nn.Module):
    r"""
    radial basis function to embed distances
    modified: delete cutoff with r
    """

    def __init__(self, num_rbf, rbound_upper, rbf_trainable=False):
        super().__init__()
        self.rbound_upper = rbound_upper
        self.rbound_lower = 0
        self.num_rbf = num_rbf
        self.rbf_trainable = rbf_trainable
        means, betas = self._initial_params()

        self.register_buffer("means", means)
        self.register_buffer("betas", betas)

    def _initial_params(self):
        start_value = torch.exp(torch.scalar_tensor(-self.rbound_upper))
        end_value = torch.exp(torch.scalar_tensor(-self.rbound_lower))
        means = torch.linspace(start_value, end_value, self.num_rbf)
        betas = torch.tensor(
            [(2 / self.num_rbf * (end_value - start_value)) ** -2] * self.num_rbf
        )
        return means, betas

    def reset_parameters(self):
        means, betas = self._initial_params()
        self.means.data.copy_(means)
        self.betas.data.copy_(betas)

    def forward(self, dist):
        dist = dist.unsqueeze(-1)
        rbounds = 0.5 * (torch.cos(dist * math.pi / self.rbound_upper) + 1.0)
        rbounds = rbounds * (dist < self.rbound_upper).float()
        return rbounds * torch.exp(
            -self.betas * torch.square((torch.exp(-dist) - self.means))
        )


class LinearGaussianRBF(nn.Module):
    """Gaussian basis with centres uniformly spaced in ``r`` over ``[r_min, r_max]``.

    ``phi_k(r) = exp(-beta * (r - mu_k)^2) * envelope(r)`` with a cosine
    envelope that vanishes at ``r_max``. Buffers ``means`` / ``betas`` mirror
    :class:`RBFEmb`.
    """

    def __init__(self, num_rbf: int, r_min: float = 0.8, r_max: float = 6.0):
        super().__init__()
        if num_rbf <= 1:
            raise ValueError("num_rbf must be >= 2")
        if r_max <= r_min:
            raise ValueError("r_max must exceed r_min")
        self.num_rbf = int(num_rbf)
        self.rbound_lower = float(r_min)
        self.rbound_upper = float(r_max)
        self.rbf_trainable = False
        means, betas = self._initial_params()
        self.register_buffer("means", means)
        self.register_buffer("betas", betas)

    def _initial_params(self):
        means = torch.linspace(self.rbound_lower, self.rbound_upper, self.num_rbf)
        delta = (self.rbound_upper - self.rbound_lower) / (self.num_rbf - 1)
        # sigma = delta so neighbouring Gaussians overlap at ~exp(-1).
        beta = 1.0 / (2.0 * delta * delta)
        betas = torch.full((self.num_rbf,), float(beta))
        return means, betas

    def reset_parameters(self):
        means, betas = self._initial_params()
        self.means.data.copy_(means)
        self.betas.data.copy_(betas)

    def forward(self, dist: Tensor) -> Tensor:
        dist = dist.unsqueeze(-1)
        rbound_upper = self.rbound_upper
        envelope = 0.5 * (torch.cos(dist * math.pi / rbound_upper) + 1.0) * (dist < rbound_upper).float()
        expected = torch.exp(-self.betas * torch.square(dist - self.means))
        return expected * envelope


class LinearBesselRBF(nn.Module):
    """Bessel basis with integer frequencies over ``[r_min, r_max]``.

    ``phi_k(r) = sqrt(2/span) * sin(pi * k * (r - r_min)/span) / r * envelope(r)``
    for ``k = 1..num_rbf``. ``means`` stores the integer frequency ``k`` and
    ``betas`` stores the normalisation constant.
    """

    def __init__(self, num_rbf: int, r_min: float = 0.8, r_max: float = 6.0):
        super().__init__()
        if num_rbf <= 1:
            raise ValueError("num_rbf must be >= 2")
        if r_max <= r_min:
            raise ValueError("r_max must exceed r_min")
        self.num_rbf = int(num_rbf)
        self.rbound_lower = float(r_min)
        self.rbound_upper = float(r_max)
        self.rbf_trainable = False
        means, betas = self._initial_params()
        self.register_buffer("means", means)
        self.register_buffer("betas", betas)

    def _initial_params(self):
        means = torch.arange(1, self.num_rbf + 1, dtype=torch.float32)
        betas = torch.full((self.num_rbf,), float(math.sqrt(2.0 / (self.rbound_upper - self.rbound_lower))))
        return means, betas

    def reset_parameters(self):
        means, betas = self._initial_params()
        self.means.data.copy_(means)
        self.betas.data.copy_(betas)

    def forward(self, dist: Tensor) -> Tensor:
        dist = dist.unsqueeze(-1)
        span = self.rbound_upper - self.rbound_lower
        envelope = 0.5 * (torch.cos(dist * math.pi / self.rbound_upper) + 1.0) * (dist < self.rbound_upper).float()
        arg = (dist - self.rbound_lower) / span
        bessel = torch.sin(math.pi * self.means * arg) / torch.clamp(dist, min=1e-6)
        return bessel * self.betas * envelope


def build_radial_basis(
    kind: str,
    num_rbf: int = 96,
    cutoff: float = 10.0,
    r_min: float = 0.8,
    r_max: float = 6.0,
) -> nn.Module:
    """Build a radial basis module.

    ``kind`` is one of :data:`RBF_KINDS`:
    ``"exponential"`` (pretrained React-OT basis, bound to ``cutoff``),
    ``"linear_gaussian"`` / ``"linear_bessel"`` (linear bases on
    ``[r_min, r_max]``; their cosine envelope uses ``r_max``).
    """
    if kind == "exponential":
        return RBFEmb(num_rbf=num_rbf, rbound_upper=cutoff)
    if kind == "linear_gaussian":
        return LinearGaussianRBF(num_rbf=num_rbf, r_min=r_min, r_max=r_max)
    if kind == "linear_bessel":
        return LinearBesselRBF(num_rbf=num_rbf, r_min=r_min, r_max=r_max)
    raise ValueError(f"unknown radial basis kind {kind!r}; expected one of {RBF_KINDS}")
