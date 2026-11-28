import config

MODELS = [
    {
        "name": "cfp_drusen",
        "modality": "cfp",
        "weights": "cfp_drusen.pt",
        "labels": ["DSINT", "DSD", "DSIND", "DRET", "SURFD"],
        "softmax": False,
        "zoom": {"k_low": config.CFP_K_LOW, "k_mid": config.CFP_K_MID},
        "tta_crop_scale": 0.8,
    },
    {
        "name": "cfp_pigm",
        "modality": "cfp",
        "weights": "cfp_pigm.pt",
        "labels": ["HYPER", "HYPO"],
        "softmax": False,
        "zoom": {"k_low": config.CFP_K_LOW, "k_mid": config.CFP_K_MID},
        "tta_crop_scale": 0.5,
    },
    {
        "name": "cfp_amd",
        "modality": "cfp",
        "weights": "cfp_amd.pt",
        "labels": ["NO_LATE_AMD_CFP", "STADE_ATRO_CFP", "STADE_NEO_CFP"],
        "softmax": True,
        "zoom": {"k_low": config.CFP_K_LOW, "k_mid": config.CFP_K_MID},
        "tta_crop_scale": 0.5,
    },
    {
        "name": "oct_drusen",
        "modality": "oct",
        "weights": "oct_drusen.pt",
        "labels": ["DCLA", "DPOIN"],
        "softmax": False,
        "zoom": {"k_sample": config.OCT_DRUSEN_K},
    },
    {
        "name": "oct_amd",
        "modality": "oct",
        "weights": "oct_amd.pt",
        "labels": ["NO_LATE_AMD_OCT", "STADE_ATRO_OCT", "STADE_NEO_OCT"],
        "softmax": True,
        "zoom": {"k_sample": config.OCT_AMD_K},
    },
]

def shown_labels(model):
    if model["softmax"]:
        return model["labels"][1:]
    else:
        return model["labels"]
