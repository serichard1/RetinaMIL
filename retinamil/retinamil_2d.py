import torch
import torch.nn as nn
import torch.nn.functional as F

from .basic_components import AdditivePooling, GatedAttention, HierarchicalFeatureFusion
from .mil_functions import expand_parents, index_grid, topk_one_hot, zoom
from .patchify import (FEAT_DIM, PatchEncoder, block_reorder_2d, multiscale_patches_2d,
                       reorder_subimages_blockwise)

# 1536x1536 pixels at the high resolution
GRID = (12, 12)  


class RetinaMIL2D(nn.Module):
    def __init__(self, n_classes, k_low=3, k_mid=8, patch_size=128, img_size=1536,
                 scales=(0.25, 0.5, 1.0), hidden_dim=256, dropout=0.3, k_sigma=0.004):
        

        super().__init__()
        self.k_low, self.k_mid = k_low, k_mid
        self.k_sigma = k_sigma
        self.patch_size, self.scales = patch_size, scales
        self.n_high = int((img_size * scales[2] / patch_size) ** 2)  # 144

        self.feature_extractor = PatchEncoder()
        self.pos_emb_high = nn.Parameter(torch.zeros(1, self.n_high, FEAT_DIM))

        self.aux_ga_low_mag = GatedAttention(FEAT_DIM, hidden_dim, dropout)
        self.aux_ga_mid_mag = GatedAttention(FEAT_DIM, hidden_dim, dropout)

        self.self_attnx3 = nn.MultiheadAttention(FEAT_DIM, num_heads=8, batch_first=True, dropout=0.15)

        self.hierarchical_fusion = HierarchicalFeatureFusion(FEAT_DIM, num_levels=3, dropout=dropout)
        self.self_attn_fused = nn.MultiheadAttention(FEAT_DIM, num_heads=8, batch_first=True, dropout=0.15)

        self.additive_pooling = AdditivePooling(FEAT_DIM, hidden_dim, dropout, n_classes)

    def forward(self, x, return_attention=False, return_embedding=False):
        """x = (B, 3, 1536, 1536)"""

        p_low, p_mid, p_high = multiscale_patches_2d(x, self.patch_size, self.scales)
        r_mid = int(self.scales[1] / self.scales[0])
        r_high = int(self.scales[2] / self.scales[0])

        x1 = self.feature_extractor(p_low)
        x2 = block_reorder_2d(self.feature_extractor(p_mid), r_mid)
        x3 = block_reorder_2d(self.feature_extractor(p_high) + self.pos_emb_high, r_high)

        ratio_mid_low = x2.shape[1] // x1.shape[1]    # 4 mid patches per low patch
        ratio_high_low = x3.shape[1] // x1.shape[1]   # 16 high patches per low patch
        ratio_high_mid = x3.shape[1] // x2.shape[1]   # 4 high patches per mid patch

        if self.training:
            sigma = self.k_sigma
        else:
            sigma = None

        # LEVEL 1
        a1 = F.softmax(self.aux_ga_low_mag(x1).permute(0, 2, 1), dim=-1).squeeze(1)
        select_1 = topk_one_hot(a1, self.k_low, sigma)
        x2_zoomed = zoom(select_1, ratio_mid_low, x2)
        x1_parents = expand_parents(select_1, ratio_mid_low, x1)

        # LEVEL 2
        a2 = F.softmax(self.aux_ga_mid_mag(x2_zoomed).permute(0, 2, 1), dim=-1).squeeze(1)
        select_2 = topk_one_hot(a2, self.k_mid, sigma)

        def to_level_3(t):
            t = reorder_subimages_blockwise(zoom(select_1, ratio_high_low, t), ratio_high_low, ratio_high_mid)
            return zoom(select_2, ratio_high_mid, t)

        # LEVEL 3
        x3_zoomed = to_level_3(x3)
        x3_zoomed = x3_zoomed + self.self_attnx3(x3_zoomed, x3_zoomed, x3_zoomed)[0]
        x2_parents = expand_parents(select_2, ratio_high_mid, x2_zoomed)
        x1_parents = expand_parents(select_2, ratio_high_mid, x1_parents)

        fused = self.hierarchical_fusion(x1_parents, x2_parents, x3_zoomed)
        fused = fused + self.self_attn_fused(fused, fused, fused)[0]
        logits, A, instance_logits = self.additive_pooling(fused)

        if not return_attention and not return_embedding:
            return logits
        patches = to_level_3(block_reorder_2d(index_grid(x.shape[0], self.n_high, x.device), r_high))
        attention = {"patches": patches.squeeze(-1).round().long(),
                     "instance_logits": instance_logits.float()}
        if return_embedding:
            # as used by Shared RetinaMIL
            embedding = torch.bmm(A, fused).squeeze(1)
            return logits, embedding, attention
        return logits, attention
