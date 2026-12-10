""" Basic functions used in RetinaMIL to select and zoom into the patches hierarchically."""

import torch
import torch.nn.functional as F

###############################
""" code adapted from https://github.com/histocartography/zoommil"""

def topk_one_hot(scores, k, sigma=None):
    if sigma is not None:
        return PerturbedTopK.apply(scores, k, sigma)
    idx = torch.topk(scores, k=k, dim=-1, sorted=False).indices
    idx = torch.sort(idx, dim=-1).values
    return F.one_hot(idx, num_classes=scores.shape[-1]).float()

def zoom(select, ratio, features):
    """select: (B, k, N_coarse) one-hot selection; features: (B, N_coarse * ratio, C)."""
    eye = torch.eye(ratio, device=select.device)
    return torch.einsum("bkn,bnd->bkd", torch.kron(select, eye), features)

def expand_parents(select, ratio, features):
    """Repeat the feature of each selected coarse patch `ratio` times (aligned with `zoom`)."""
    ones = torch.ones(ratio, 1, device=select.device)
    return torch.einsum("bkn,bnd->bkd", torch.kron(select, ones), features)

def index_grid(batch, n, device):
    return torch.arange(n, device=device, dtype=torch.float32).view(1, n, 1).expand(batch, -1, -1)

class PerturbedTopK(torch.autograd.Function):
    """Differentiable top-k, from Cordonnier et al. 2021: Differentiable patch selection for image recognition."""

    N_SAMPLES = 100

    @staticmethod
    def forward(ctx, scores, k, sigma):
        B, N = scores.shape
        noise = torch.randn(B, PerturbedTopK.N_SAMPLES, N, device=scores.device)
        perturbed = scores[:, None, :] + sigma * noise
        idx = torch.topk(perturbed, k=k, dim=-1, sorted=False).indices
        idx = torch.sort(idx, dim=-1).values
        one_hot = F.one_hot(idx, num_classes=N).float()   # (B, n_samples, k, N)
        ctx.save_for_backward(one_hot, noise)
        ctx.sigma = sigma
        return one_hot.mean(dim=1)                        # (B, k, N)

    @staticmethod
    def backward(ctx, grad_output):
        one_hot, noise = ctx.saved_tensors
        expected = torch.einsum("bskn,bsn->bkn", one_hot, noise) / (PerturbedTopK.N_SAMPLES * ctx.sigma)
        grad_scores = torch.einsum("bkn,bkn->bn", grad_output, expected)
        return grad_scores, None, None