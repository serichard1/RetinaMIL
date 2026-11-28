""" Basic functions that are used in RetinaMIL for creating the patches from the imaging modalities,
encoding them, and reordering them."""

import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision.models import resnet34

FEAT_DIM = 512  # corresponds to the output vector size of ResNet34 = representation of each patch

###############################
### Extraction of patches

def patchify_2d(x, p_h, p_w):
    """
    code taken from https://gist.github.com/JVGD/1805d8eb4c80a676a82bbb54999ac129
    (B, C, H, W) -> (B, N, C, p, p), patches in raster order (row by row).
    """

    B, C = x.size(0), x.size(1)
    # Along dim=2 (height), we unfold i.e we slice height into blocks of size p_h,
    # and by setting step=p_h, we ensure no overlap between patches.
    # H' is equals to H//p_h = number of patches along height
    x = x.unfold(dimension=2, size=p_h, step=p_h) # B x C x H' x W x p_h

    # same for width
    x = x.unfold(dimension=3, size=p_w, step=p_w) # B x C x H' x W' x p_h x p_w
    
    # permute to bring channels to the front
    x = x.permute(0, 2, 3, 1, 4, 5)  # B x H' x W' x C x p_h x p_w


    x = x.contiguous().view(B, -1, C, p_h, p_w) # B x (H'*W') x C x p_h x p_w
    
    return x

def patchify_3d(x, p_d, p_h, p_w):
    """(B, C, D, H, W) to (B, N, C, p_d, p, p) , patches are in (depth, row, column) order."""

    B, C = x.size(0), x.size(1)
    x = x.unfold(2, p_d, p_d)  # B x C x D' x H x W x p_d
    x = x.unfold(3, p_h, p_h)  # B x C x D' x H' x W x p_d x p_h
    x = x.unfold(4, p_w, p_w)  # B x C x D' x H' x W' x p_d x p_h x p_w
    x = x.permute(0, 2, 3, 4, 1, 5, 6, 7)  # B x D' x H' x W' x C x p_d x p_h x p_w
    x = x.contiguous().view(B, -1, C, p_d, p_h, p_w)  # B x (D'*H'*W') x C x p_d x p_h x p_w

    # print(x.shape)
    
    return x

def multiscale_patches_2d(images, patch_size, scales):
    img_low, img_mid, img_high = copy_multiscale_2d(images, scales)
    patches_low = patchify_2d(img_low, patch_size, patch_size)
    patches_mid = patchify_2d(img_mid, patch_size, patch_size)
    patches_high = patchify_2d(img_high, patch_size, patch_size)
    return patches_low, patches_mid, patches_high


def multiscale_patches_3d(volumes, patch_size, patch_depth, scales):
    vol_low, vol_high = copy_multiscale_3d(volumes, scales)
    patches_low = patchify_3d(vol_low, p_d=patch_depth, p_h=patch_size, p_w=patch_size)
    patches_high = patchify_3d(vol_high, p_d=patch_depth, p_h=patch_size, p_w=patch_size)
    return patches_low, patches_high

def copy_multiscale_2d(images, scales=[0.25, 0.5, 1.0]):
    img_low = F.interpolate(images, scale_factor=scales[0], mode="bilinear")
    img_mid = F.interpolate(images, scale_factor=scales[1], mode="bilinear")
    if scales[2] == 1.0:
        img_high = images
    else:
        img_high = F.interpolate(images, scale_factor=scales[2], mode="bilinear")
    return img_low, img_mid, img_high

def copy_multiscale_3d(volumes, scales=[0.5, 1.0]):
    volumes = volumes.unsqueeze(1)
    vol_low = _resize_oct(volumes, scales[0])
    if scales[1] == 1.0:
        vol_high = volumes
    else:
        vol_high = _resize_oct(volumes, scales[1])

    # print(vol_high.shape, vol_low.shape) # (B, C, D, H, W)

    # out_dir = Path("debug_oct")
    # out_dir.mkdir(exist_ok=True)
    # for b in range(vol_high.shape[0]):
    #     slices = vol_high[b].permute(1, 0, 2, 3)  # (D, 1, H, W)
    #     vutils.save_image(slices, out_dir / f"vol_high_b{b}.png", normalize=True, nrow=slices.shape[0])
    # for b in range(vol_low.shape[0]):
    #     slices = vol_low[b].permute(1, 0, 2, 3)  # (D, 1, H, W)
    #     vutils.save_image(slices, out_dir / f"vol_low_b{b}.png", normalize=True, nrow=slices.shape[0])
    # stop

    return vol_low, vol_high

def _resize_oct(volumes, scale):
    B, C, _, H, W = volumes.shape
    step = round(1 / scale)

    volumes = volumes[:, :, ::step, :, :]
    _, _, D_new, _, _ = volumes.shape

    flat = volumes.reshape(B * C * D_new, 1, H, W)
    flat = F.interpolate(flat, scale_factor=scale, 
                         mode="bilinear", 
                         align_corners=False)
    _, _, H_new, W_new = flat.shape

    return flat.view(B, C, D_new, H_new, W_new)

class PatchEncoder(nn.Module):
    """We use the ResNet34, applied to every patch, when OCT as input, 
    we use patch depth = 3 B-scans, and since they are grayscale (C=1), we squeeze and 
    no change is required to the resnet."""

    def __init__(self):
        super().__init__()
        self.resnet = resnet34(weights=None)
        self.resnet.fc = nn.Identity()

    def forward(self, x):
        B, N = x.shape[:2]
        x = x.reshape(B * N, -1, *x.shape[-2:])
        return self.resnet(x).view(B, N, -1)
###############################

###############################
### Re-ordering to make sure the children are contiguous

def block_reorder_2d(patches, scale_factor):
    if scale_factor == 1:
        return patches  
    
    B, N, C = patches.shape

    H_patches = W_patches = int(N**0.5)
    x = patches.view(B, H_patches, W_patches, C)
    
    x = x.view(B, H_patches // scale_factor, scale_factor,
                W_patches // scale_factor, scale_factor,
                C)
    x = x.permute(0, 1, 3, 2, 4, 5)
    x = x.contiguous().view(B, -1, C)
    
    return x

def block_reorder_3d(patches, scale_factor, D_p, H_p, W_p):

    if scale_factor == 1:
        return patches

    # patches is an input of shape (B, N, C) with N = D_p * H_p * W_p
    B, _, C = patches.shape

    x = patches.view(B, D_p, H_p, W_p, C)

    x = x.view(B, D_p // scale_factor, scale_factor,
                H_p // scale_factor, scale_factor,
                W_p // scale_factor, scale_factor,
                C)
    x = x.permute(0, 1, 3, 5, 2, 4, 6, 7)
    x = x.contiguous().view(B, -1, C)

    return x

def reorder_subimages_blockwise(x, scale_factor_1, scale_factor_2):
    B, N, C = x.shape
    side, k = int(scale_factor_1 ** 0.5), int(scale_factor_2 ** 0.5)
    x = x.view(B, N // scale_factor_1, side // k, k, side // k, k, C).permute(0, 1, 2, 4, 3, 5, 6)
    return x.reshape(B, N, C)
###############################
