import config

#### UNIMODAL == RETINAMIL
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

#### BIMODAL == SHARED RETINAMIL
SHARED_MODEL = {
    "name": "shared_retinamil",
    "modality": "cfp/oct",
    "weights": "shared_retinamil.pt",
    "labels": ["DCLA", "DPOIN", "DSINT", "DSD", "DSIND", "DRET", "SURFD", "STADE_ATRO", "STADE_NEO", "HYPER", "HYPO"],
    "softmax": False,
    "branches": {
        "cfp": ["cfp_drusen", "cfp_amd", "cfp_pigm"],
        "oct": ["oct_drusen", "oct_amd"],
    },
    "zoom": {
        "cfp": {"k_low": config.CFP_K_LOW, "k_mid": config.CFP_K_MID},
        "oct": {"k_sample": config.SHARED_OCT_K},
    },
    "tta_crop_scale": {"cfp": 0.8, "oct": 0.5},
    # Used to scale the output logits so it is more understandable and not too close around the same values,
    # it has no impact on results, it simply helps for the probability bars to display meaningful output probabilities scores
    "train_prevalence": {
        "DCLA": 0.3994, "DPOIN": 0.1424, "DSINT": 0.4983, "DSD": 0.1092, "DSIND": 0.0430, "DRET": 0.0460,
        "SURFD": 0.0769, "STADE_ATRO": 0.0288, "STADE_NEO": 0.0464, "HYPER": 0.1894, "HYPO": 0.2006,
    },
}


def model_by_name(name):
    for model in MODELS:
        if model["name"] == name:
            return model
    raise KeyError(name)


def shown_labels(model):
    if model["softmax"]:
        return model["labels"][1:]
    else:
        return model["labels"]
