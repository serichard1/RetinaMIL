""" Essential components, that are defined and used in the RetinaMIL model"""

import torch
import torch.nn as nn
import torch.nn.functional as F


class GatedAttention(nn.Module):
    def __init__(self, L, D, dropout=None, n_cls=1):
        """
        Gated attention module, that was copied from https://github.com/histocartography/zoommil/blob/main/zoommil/models/zoommil.py
        Args:
            L (int): Input feature dimension.
            D (int): Hidden layer feature dimension.
            dropout (float, optional): Dropout. Defaults to None.
            n_cls (int, optional): Number of output classes. Defaults to 1.
        """        
        super().__init__()
        if dropout is not None:
            self.attention_a = nn.Sequential(nn.Linear(L, D), nn.Tanh(), nn.Dropout(dropout))
            self.attention_b = nn.Sequential(nn.Linear(L, D), nn.Sigmoid(), nn.Dropout(dropout))
        else:
            self.attention_a = nn.Sequential(nn.Linear(L, D), nn.Tanh())
            self.attention_b = nn.Sequential(nn.Linear(L, D), nn.Sigmoid())
        self.attention_c = nn.Linear(D, n_cls)

    def forward(self, x):
        a = self.attention_a(x)
        b = self.attention_b(x)
        A = self.attention_c(a * b)
        return A


class HierarchicalFeatureFusion(nn.Module):
    """Hierarchical/pyramidal fusion across the RetinaMIL scales
    """
    def __init__(self, dim, num_levels=3, dropout=0.1):
        super().__init__()
        self.num_levels = num_levels

        self.norm1 = nn.LayerNorm(dim)
        self.norm2 = nn.LayerNorm(dim)
        if num_levels == 3:
            self.norm3 = nn.LayerNorm(dim)

        self.fusion = nn.Sequential(
            nn.Linear(dim * num_levels, dim * 2),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(dim * 2, dim)
        )

        self.gate = nn.Sequential(
            nn.Linear(dim * num_levels, num_levels),
            nn.Sigmoid()
        )

    def forward(self, low_feat, mid_feat, high_feat=None):
        low_feat = self.norm1(low_feat)
        mid_feat = self.norm2(mid_feat)

        if self.num_levels == 3:
            high_feat = self.norm3(high_feat)
            concat_feat = torch.cat([low_feat, mid_feat, high_feat], dim=-1)
        else:
            concat_feat = torch.cat([low_feat, mid_feat], dim=-1)

        gates = self.gate(concat_feat)  # (B, N, num_levels)

        if self.num_levels == 3:
            gated_feat = torch.cat([
                low_feat * gates[..., 0:1], # 0:1 keeps last dim B,N,1 instead of B,N
                mid_feat * gates[..., 1:2],
                high_feat * gates[..., 2:3]
            ], dim=-1)
        else:
            gated_feat = torch.cat([
                low_feat * gates[..., 0:1],
                mid_feat * gates[..., 1:2]
            ], dim=-1)

        return self.fusion(gated_feat)


class AdditivePooling(nn.Module):
    """
    Additive multiple-instance pooling, implemented from Javed et al. 2022:
    Additive MIL: Intrinsically Interpretable Multiple Instance Learning for Pathology

    Each path (= one instance), has its logits computed BEFORE actually doing the sum,
    which means instance logits are therefore the exact contribution of each patch to the prediction"""

    def __init__(self, L, D, dropout=None, n_classes=1):
        super().__init__()
        self.attention = GatedAttention(L, D, dropout)
        if dropout is not None:
            drop = [nn.Dropout(dropout)]
        else:
            drop = []
        self.instance_predictor = nn.Sequential(nn.Linear(L, D),
                                                nn.ReLU(),
                                                *drop,
                                                nn.Linear(D, n_classes))

    def forward(self, x):
        scores = self.attention(x).permute(0, 2, 1)
        A = F.softmax(scores, dim=-1)                          # (B, 1, N)
        weighted = x * A.permute(0, 2, 1)
        instance_logits = self.instance_predictor(weighted)   # (B, N, n_classes)
        logits = instance_logits.sum(dim=1)
        return logits, A, instance_logits
