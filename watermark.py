"""Keyed, sampling-time watermarks for FedTabDiff latent noise.

The watermark is applied only by the party that samples the final aggregated
model.  It is therefore independent from client data and from FedAvg.
"""

from __future__ import annotations

import math
from typing import Dict, Tuple

import torch


def _generator(device: torch.device, key: int) -> torch.Generator:
    """Create a local generator; never modify the caller's global RNG state."""
    generator = torch.Generator(device=device.type)
    generator.manual_seed(int(key))
    return generator


def _half_normal(bits: torch.Tensor, generator: torch.Generator) -> torch.Tensor:
    """Sample N(0,1), conditioned on the sign given by ``bits``."""
    eps = torch.finfo(torch.float32).eps
    uniform = torch.rand(bits.shape, device=bits.device, generator=generator)
    # Phi^-1(U/2) is negative and Phi^-1(1/2 + U/2) is positive.
    probs = (uniform * 0.5 + bits.to(torch.float32) * 0.5).clamp(eps, 1 - eps)
    return torch.distributions.Normal(0.0, 1.0).icdf(probs)


def _generate_latents(
    adjusted_bit_string: torch.Tensor, generator: torch.Generator
) -> torch.Tensor:
    """Generate ``latents`` with TabWak's conditional-quantile sampling.

    This follows ``TabWak-main/watermark/sample.py``: condition 0 draws from
    the lower half of N(0, 1), while condition 1 draws from its upper half.
    ``adjusted_bit_string`` is the keyed, permuted bit matrix.
    """
    if not torch.all((adjusted_bit_string == 0) | (adjusted_bit_string == 1)):
        raise ValueError("adjusted_bit_string must contain only 0 and 1")

    eps = torch.finfo(torch.float32).eps
    num_samples, num_dimensions = adjusted_bit_string.shape
    random_samples = torch.rand(
        num_samples, num_dimensions,
        device=adjusted_bit_string.device,
        generator=generator,
    )
    normal_dist = torch.distributions.Normal(0.0, 1.0)
    latents = torch.empty_like(adjusted_bit_string, dtype=torch.float32)

    # Same conditional ``adjusted_bit_string`` logic as TabWak sample.py.
    condition_0 = adjusted_bit_string == 0
    condition_1 = adjusted_bit_string == 1
    latents[condition_0] = normal_dist.icdf(
        (random_samples[condition_0] * 0.5).clamp(eps, 1 - eps)
    )
    latents[condition_1] = normal_dist.icdf(
        (random_samples[condition_1] * 0.5 + 0.5).clamp(eps, 1 - eps)
    )
    return latents


def watermark_noise(
    noise: torch.Tensor, method: str = "tabwak", key: int = 217
) -> Tuple[torch.Tensor, Dict[str, int | str]]:
    """Return a watermarked copy of Gaussian ``noise`` and public metadata.

    ``tabwak`` encodes a random bit in each pair of keyed dimensions in every
    row; it preserves the marginal standard-normal distribution. ``gs`` uses a
    single key-derived sign pattern shared by all rows. ``none`` is a no-op.
    """
    method = method.lower()
    if method not in {"none", "tabwak", "gs"}:
        raise ValueError("watermark method must be one of: none, tabwak, gs")
    if noise.ndim != 2:
        raise ValueError("noise must have shape [n_samples, latent_dim]")
    if method == "none":
        return noise, {"method": method, "key": int(key), "paired_dim": 0}

    n_samples, latent_dim = noise.shape
    generator = _generator(noise.device, key)
    if method == "gs":
        signs = torch.randint(0, 2, (latent_dim,), device=noise.device, generator=generator)
        bits = signs.expand(n_samples, -1)
        return _half_normal(bits, generator), {
            "method": method, "key": int(key), "paired_dim": latent_dim,
        }

    paired_dim = latent_dim - (latent_dim % 2)
    if paired_dim < 2:
        raise ValueError("TabWak requires a latent dimension of at least two")
    permutation = torch.randperm(paired_dim, device=noise.device, generator=generator)
    payload = torch.randint(0, 2, (n_samples, paired_dim // 2), device=noise.device, generator=generator)
    paired_bits = torch.cat((payload, payload), dim=1)
    result = noise.clone()
    # The permutation is deliberately keyed; pairing is invisible without it.
    result[:, permutation] = _half_normal(paired_bits, generator)
    return result, {"method": method, "key": int(key), "paired_dim": paired_dim}


@torch.no_grad()
def detect_noise_watermark(
    noise: torch.Tensor, method: str = "tabwak", key: int = 217
) -> Dict[str, float | int | str]:
    """Detect a keyed watermark from initial (or correctly inverted) noise.

    A detector needs the diffusion initial noise.  For a released table this
    means supplying a model-specific diffusion inversion; FedTabDiff's original
    stochastic DDPM sampler has no exact inverse, so this function intentionally
    does not claim to detect directly from decoded CSV values.
    """
    method = method.lower()
    if method not in {"none", "tabwak", "gs"}:
        raise ValueError("watermark method must be one of: none, tabwak, gs")
    if noise.ndim != 2:
        raise ValueError("noise must have shape [n_samples, latent_dim]")

    n_samples, latent_dim = noise.shape
    generator = _generator(noise.device, key)
    signs = noise >= 0
    if method == "gs":
        expected = torch.randint(0, 2, (latent_dim,), device=noise.device, generator=generator).bool()
        matches = (signs == expected).sum().item()
        n_bits = noise.numel()
    elif method in {"none", "tabwak"}:
        paired_dim = latent_dim - (latent_dim % 2)
        if paired_dim < 2:
            raise ValueError("TabWak requires a latent dimension of at least two")
        permutation = torch.randperm(paired_dim, device=noise.device, generator=generator)
        ordered = signs[:, permutation]
        matches = (ordered[:, : paired_dim // 2] == ordered[:, paired_dim // 2 :]).sum().item()
        n_bits = n_samples * (paired_dim // 2)

    accuracy = matches / n_bits
    z_score = (matches - 0.5 * n_bits) / math.sqrt(0.25 * n_bits)
    # One-sided p-value under the unwatermarked Bernoulli(0.5) null.
    p_value = 0.5 * math.erfc(z_score / math.sqrt(2.0))
    return {"method": method, "accuracy": accuracy, "z_score": z_score, "p_value": p_value, "n_bits": n_bits}
