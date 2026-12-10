import numpy as np

from ..predictor import attention_maps
from ..registry import model_by_name


def branch_maps(branch_outputs):
    maps = {}
    for name, (logits, attention) in branch_outputs.items():
        model = model_by_name(name)
        logits = logits[0].float().cpu().numpy()
        for label, item in attention_maps(model, logits, attention).items():
            # STADE_ATRO_CFP ou STADE_ATRO_OCT -> STADE_ATRO (car ces deux signes sont communs aux 2 modalités)
            sign = label.replace("_CFP", "").replace("_OCT", "")
            if sign not in maps:
                maps[sign] = []
            maps[sign].append(item)
    return maps


def level_maps(maps, logits):
    leveled = {}
    for sign, items in maps.items():
        values = [item["values"] for item in items]
            
            # sum to 1 over all the patches
        weights = [item["weights"] / len(items) for item in items]
        total = sum(np.nansum(v) for v in values)
        leveled[sign] = {"values": values, 
                         "weights": weights, 
                         "offset": total - logits[sign]}
    return leveled
