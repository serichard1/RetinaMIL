""" Basic functions used in RetinaMIL to select and zoom into the patches hierarchically."""

import torch
import torch.nn.functional as F


###############################
""" code adapted from https://github.com/histocartography/zoommil"""

def topk_one_hot(scores, k):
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
