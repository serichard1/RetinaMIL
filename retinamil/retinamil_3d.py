import torch
import torch.nn as nn
import torch.nn.functional as F

from .basic_components import AdditivePooling, GatedAttention, HierarchicalFeatureFusion
from .mil_functions import expand_parents, index_grid, topk_one_hot, zoom
from .patchify import FEAT_DIM, PatchEncoder, block_reorder_3d, multiscale_patches_3d

# 18 B-scans of 512x512 pixels at the high resolution, cut into blocks of 3 B-scans
GRID = (6, 4, 4)


class RetinaMIL3D(nn.Module):
    def __init__(self, n_classes, k_sample=12, patch_size=128, patch_depth=3,
                 hidden_dim=256, dropout=0.3, k_sigma=0.002):
        super().__init__()
        self.k_sample = k_sample
        self.k_sigma = k_sigma
        self.patch_size, self.patch_depth = patch_size, patch_depth
        self.scales = (0.5, 1.0)
        n_high = GRID[0] * GRID[1] * GRID[2]  # 96

        self.feature_extractor = PatchEncoder()
        self.pos_emb_high = nn.Parameter(torch.zeros(1, n_high, FEAT_DIM))

        self.aux_ga_low_mag = GatedAttention(FEAT_DIM, hidden_dim, dropout)

        self.self_attnx2 = nn.MultiheadAttention(FEAT_DIM, num_heads=16, batch_first=True, dropout=0.25)

        self.hierarchical_fusion = HierarchicalFeatureFusion(FEAT_DIM, num_levels=2, dropout=dropout)
        self.self_attnfused = nn.MultiheadAttention(FEAT_DIM, num_heads=16, batch_first=True, dropout=0.25)

        self.additive_pooling = AdditivePooling(FEAT_DIM, hidden_dim, dropout, n_classes)

    def forward(self, x, return_attention=False, return_embedding=False):
        """x = (B, 18, 512, 512)"""

        p_low, p_high = multiscale_patches_3d(x, self.patch_size, self.patch_depth, self.scales)

        x1 = self.feature_extractor(p_low)
        x2 = block_reorder_3d(self.feature_extractor(p_high) + self.pos_emb_high, 2, *GRID)

        ratio = x2.shape[1] // x1.shape[1]  # 8 high patches per low patch

        if self.training:
            sigma = self.k_sigma
        else:
            sigma = None

        # LEVEL 1
        a1 = F.softmax(self.aux_ga_low_mag(x1).permute(0, 2, 1), dim=-1).squeeze(1)
        select_1 = topk_one_hot(a1, self.k_sample, sigma)
        x2_zoomed = zoom(select_1, ratio, x2)

        # LEVEL 2
        x2_zoomed = x2_zoomed + self.self_attnx2(x2_zoomed, x2_zoomed, x2_zoomed)[0]
        x1_parents = expand_parents(select_1, ratio, x1)

        fused = self.hierarchical_fusion(x1_parents, x2_zoomed)
        fused = fused + self.self_attnfused(fused, fused, fused)[0]
        logits, A, instance_logits = self.additive_pooling(fused)

        if not return_attention and not return_embedding:
            return logits
        indices = index_grid(x.shape[0], x2.shape[1], x.device)
        patches = zoom(select_1, ratio, block_reorder_3d(indices, 2, *GRID))
        attention = {"patches": patches.squeeze(-1).round().long(),
                     "instance_logits": instance_logits.float()}
        if return_embedding:
            # as used by Shared RetinaMIL
            embedding = torch.bmm(A, fused).squeeze(1)
            return logits, embedding, attention
        return logits, attention
