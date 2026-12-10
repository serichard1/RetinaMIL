import albumentations as A
import cv2
from albumentations.pytorch import ToTensorV2

from .. import preprocessing as prep


def tta_transform(modality, crop_scale):
    if modality == "cfp":
        return prep.transform("cfp", 
                              augment=True, 
                              crop_scale=crop_scale)
    else:
        return oct_tta_transform(crop_scale)


def oct_tta_transform(crop_scale):
    steps = [
        A.PadIfNeeded(prep.OCT_SIZE, prep.OCT_SIZE, border_mode=cv2.BORDER_CONSTANT, fill=0),
        A.RandomResizedCrop(size=(prep.OCT_SIZE, prep.OCT_SIZE),
                            scale=(crop_scale, 1.0),
                            interpolation=cv2.INTER_LINEAR),
        A.CoarseDropout(p=0.3),
        A.OneOf([A.RandomBrightnessContrast(),
                 A.RandomGamma(gamma_limit=(50, 100))], p=0.4),
        A.OneOf([A.MultiplicativeNoise(multiplier=(0.8, 1.2)),
                 A.AdvancedBlur(),
                 A.Sharpen()], p=0.4),
        A.Normalize(mean=prep.OCT_MEAN, std=prep.OCT_STD),
        ToTensorV2(),
    ]
    return A.Compose(steps)
