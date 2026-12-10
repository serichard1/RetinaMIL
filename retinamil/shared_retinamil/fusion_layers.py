import torch
import torch.nn as nn

###############################
### Layers

def trunk(in_dim, out_dim, dropout=0.4):
    return nn.Sequential(
        nn.Linear(in_dim, out_dim, bias=False),
        nn.LayerNorm(out_dim),
        nn.GELU(),
        nn.Dropout(dropout),
    )


def head(in_dim, hidden_dim, out_dim, dropout=0.4):
    return nn.Sequential(
        nn.Linear(in_dim, hidden_dim, bias=False),
        nn.LayerNorm(hidden_dim),
        nn.GELU(),
        nn.Dropout(dropout),
        nn.Linear(hidden_dim, out_dim),
    )


def projector(in_dim, hidden_dim, out_dim, dropout=0.35):
    return nn.Sequential(
        nn.Linear(in_dim, hidden_dim, bias=False),
        nn.ReLU(),
        nn.BatchNorm1d(hidden_dim),
        nn.Dropout(dropout),
        nn.Linear(hidden_dim, hidden_dim, bias=False),
        nn.ReLU(),
        nn.BatchNorm1d(hidden_dim),
        nn.Linear(hidden_dim, out_dim, bias=False),
    )

###############################
### Scores

INDEPENDENT_SIGNS = ["DCLA", "DPOIN", "DSINT", "DSD", "DSIND", "DRET", "SURFD", "HYPER", "HYPO"]
AMD_CLASSES = ["NO_LATE_AMD", "STADE_ATRO", "STADE_NEO"]
SCORES = INDEPENDENT_SIGNS + AMD_CLASSES

def to_scores(outputs, signs):
    """Each RetinaMIL 'submodel' only participate to its own/corresponding set of clinical signs (0 for the other signs)."""
    scores = torch.zeros(outputs.shape[0], len(SCORES), device=outputs.device)
    for column, sign in enumerate(signs):
        scores[:, SCORES.index(sign)] = outputs[:, column]
    return scores


def amd_logits(amd_scores):
    """The two advanced AMD are treated as a special case because they are the only mutually EXCLUSIVE signs
    so we define 3 scores (no late AMD, atrophy, neovascular) and then project back to 2 logits space 
    (it's easier for the next parts, so we can consider them the same as the rest)."""
    no_amd, atrophy, neovascular = amd_scores.unbind(dim=-1)
    others = torch.stack([no_amd, neovascular], dim=-1)
    atrophy_logit = atrophy - torch.logsumexp(others, dim=-1)
    others = torch.stack([no_amd, atrophy], dim=-1)
    neovascular_logit = neovascular - torch.logsumexp(others, dim=-1)
    return atrophy_logit, neovascular_logit



