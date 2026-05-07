"""PIMS / PIBS / PIES metrics for cross-prompt stability.

This file contains differentiable PyTorch variants for training and NumPy
variants for evaluation.

Definitions follow the paper artifact:
  PIMS = 1 - IoU(mask_i, mask_j)
  PIBS = squared/L2 disagreement between boundary maps
  PIES = 1 - cosine(decoder_bottleneck_i, decoder_bottleneck_j)
"""

from __future__ import annotations

import numpy as np


def soft_pims(mask_a, mask_b, eps: float = 1e-6):
    """Differentiable PIMS surrogate: soft mask-IoU disagreement."""
    import torch

    a = torch.sigmoid(mask_a)
    b = torch.sigmoid(mask_b)
    inter = (a * b).sum(dim=(-3, -2, -1))
    union = (a + b - a * b).sum(dim=(-3, -2, -1))
    return (1.0 - (inter + eps) / (union + eps)).mean()


def boundary_map(mask):
    """Finite-difference 3D boundary map for tensors shaped [B, C, D, H, W]."""
    import torch
    import torch.nn.functional as F

    dz = torch.abs(mask[:, :, 1:, :, :] - mask[:, :, :-1, :, :])
    dy = torch.abs(mask[:, :, :, 1:, :] - mask[:, :, :, :-1, :])
    dx = torch.abs(mask[:, :, :, :, 1:] - mask[:, :, :, :, :-1])

    dz = F.pad(dz, (0, 0, 0, 0, 0, 1))
    dy = F.pad(dy, (0, 0, 0, 1, 0, 0))
    dx = F.pad(dx, (0, 1, 0, 0, 0, 0))
    return (dx + dy + dz).clamp(0, 1)


def soft_pibs(mask_a, mask_b):
    """Differentiable PIBS surrogate: L2/MSE distance between soft boundary maps."""
    import torch.nn.functional as F

    ba = boundary_map(torch_sigmoid(mask_a))
    bb = boundary_map(torch_sigmoid(mask_b))
    return F.mse_loss(ba, bb)


def torch_sigmoid(x):
    import torch
    return torch.sigmoid(x)


def soft_pies(embed_a, embed_b, eps: float = 1e-8):
    """Differentiable PIES surrogate: cosine distance between bottleneck features."""
    import torch.nn.functional as F

    if embed_a is None or embed_b is None:
        raise ValueError("soft_pies requires non-None embeddings")
    a = embed_a.flatten(1)
    b = embed_b.flatten(1)
    return (1.0 - F.cosine_similarity(a, b, dim=1, eps=eps)).mean()


def naive_mse_consistency(mask_i, mask_j):
    """Naive MSE consistency baseline: MSE between soft masks."""
    import torch
    import torch.nn.functional as F

    return F.mse_loss(torch.sigmoid(mask_i), torch.sigmoid(mask_j))


def dice_np(pred, gt, threshold: float = 0.5) -> float:
    p = np.asarray(pred) > threshold
    g = np.asarray(gt) > 0
    denom = p.sum() + g.sum()
    if denom == 0:
        return float("nan")
    return float(2.0 * np.logical_and(p, g).sum() / denom)


def nsd_np(pred, gt, threshold: float = 0.5, tolerance: float = 5.0) -> float:
    try:
        import surface_distance
        from surface_distance import metrics
    except Exception:
        return float("nan")

    p = np.asarray(pred) > threshold
    g = np.asarray(gt) > 0
    if p.sum() == 0 or g.sum() == 0:
        return float("nan")
    try:
        ssd = surface_distance.compute_surface_distances(
            g.astype(bool), p.astype(bool), spacing_mm=(1, 1, 1)
        )
        return float(metrics.compute_surface_dice_at_tolerance(ssd, tolerance))
    except Exception:
        return float("nan")


def pims_np(a, b, threshold: float = 0.5, eps: float = 1e-6) -> float:
    A = np.asarray(a) > threshold
    B = np.asarray(b) > threshold
    inter = np.logical_and(A, B).sum()
    union = np.logical_or(A, B).sum()
    return float(1.0 - (inter + eps) / (union + eps))


def boundary_np(mask):
    m = np.asarray(mask).astype(np.float32)
    dz = np.abs(m[1:, :, :] - m[:-1, :, :])
    dy = np.abs(m[:, 1:, :] - m[:, :-1, :])
    dx = np.abs(m[:, :, 1:] - m[:, :, :-1])
    dz = np.pad(dz, ((0, 1), (0, 0), (0, 0)))
    dy = np.pad(dy, ((0, 0), (0, 1), (0, 0)))
    dx = np.pad(dx, ((0, 0), (0, 0), (0, 1)))
    return np.clip(dx + dy + dz, 0, 1)


def pibs_np(a, b, threshold: float = 0.5) -> float:
    A = boundary_np(np.asarray(a) > threshold)
    B = boundary_np(np.asarray(b) > threshold)
    return float(np.mean((A - B) ** 2))


def pies_np(a, b, eps: float = 1e-8) -> float:
    if a is None or b is None:
        return float("nan")
    a = np.asarray(a).reshape(-1).astype(np.float32)
    b = np.asarray(b).reshape(-1).astype(np.float32)
    denom = np.linalg.norm(a) * np.linalg.norm(b) + eps
    return float(1.0 - np.dot(a, b) / denom)
