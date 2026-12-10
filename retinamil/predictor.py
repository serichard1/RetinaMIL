from contextlib import nullcontext
from pathlib import Path

import numpy as np
import torch

import config

from . import preprocessing as prep
from .registry import MODELS, shown_labels
from .retinamil_2d import GRID as CFP_GRID, RetinaMIL2D
from .retinamil_3d import GRID as OCT_GRID, RetinaMIL3D


def load_model(model, weights_dir, device):
    if model["modality"] == "cfp":
        network_class = RetinaMIL2D
    else:
        network_class = RetinaMIL3D
    network = network_class(len(model["labels"]), **model["zoom"])


    state = torch.load(Path(weights_dir) / model["weights"], 
                       map_location="cpu", 
                       weights_only=True)
    
    network.load_state_dict(state, strict=True)
    return network.to(device).eval()


def attention_maps(model, logits, attention):
    if model["modality"] == "cfp":
        grid = CFP_GRID
    else:
        grid = OCT_GRID
    patches = attention["patches"][0].cpu().numpy()
    patch_logits = attention["instance_logits"][0].float().cpu().numpy()
    n_cells = int(np.prod(grid))
    weights = np.zeros(n_cells)
    weights[patches] = 1.0 / len(patches)
    maps = {}
    for c, label in enumerate(model["labels"]):
        if label not in shown_labels(model):
            continue
        values, offset = patch_logits[:, c], 0.0
        if model["softmax"]:
            values = values - patch_logits[:, 0]
            others = [j for j in range(1, len(model["labels"])) if j != c]
            offset = float(np.log1p(np.exp(logits[others] - logits[0]).sum()))
        cells = np.full(n_cells, np.nan)
        cells[patches] = values
        maps[label] = {"values": cells.reshape(grid), "weights": weights.reshape(grid), "offset": offset}
    return maps

class _Accumulator:
    """ used when using test-time augmentations"""
    def __init__(self, model):
        self.model = model
        self.count = 0
        self.logits = np.zeros(len(model["labels"]))

    def add(self, logits):
        self.logits += logits.float().sum(dim=0).cpu().numpy()
        self.count += len(logits)

    def probabilities(self):
        z = torch.tensor(self.logits / self.count)
        if self.model["softmax"]:
            probs = torch.softmax(z, dim=0)
        else:
            probs = torch.sigmoid(z)
        return {label: p
                for label, p in zip(self.model["labels"], probs.tolist())
                if label in shown_labels(self.model)}


def load_images(inputs):
    images = {}
    if inputs.get("fundus_path"):
        images["cfp"] = prep.load_cfp(inputs["fundus_path"])
    if inputs.get("oct_images"):
        images["oct"] = prep.load_oct(inputs["oct_images"])
    return images


class RetinaMIL:
    def __init__(self, 
                 weights_dir=None, 
                 device=None, 
                 tta_rounds=None, 
                 seed=None):
        
        self._set_options(device, tta_rounds, seed)
        weights_dir = weights_dir or config.WEIGHTS_DIR
        self.networks = {m["name"]: load_model(m, weights_dir, self.device) for m in MODELS}

    def _set_options(self, device, tta_rounds, seed):
        device = device or config.DEVICE
        if not device:
            if torch.cuda.is_available():
                device = "cuda"
            else:
                device = "cpu"
        self.device = torch.device(device)

        if tta_rounds is None:
            self.tta_rounds = config.TTA_ROUNDS
        else:
            self.tta_rounds = tta_rounds

        if seed is None:
            self.seed = config.TTA_SEED
        else:
            self.seed = seed

    def __call__(self, inputs):
        images = load_images(inputs)
        on_progress = inputs.get("on_progress") or (lambda result: None)
        total = self.tta_rounds * len(images)

        # we display as soon as we get the results
        quick, maps = {}, {}
        for modality, image in images.items():
            x = prep.to_tensor(modality, image, prep.transform(modality)).unsqueeze(0).to(self.device)
            for model in self._models(modality):
                with torch.no_grad(), self._precision(modality):
                    logits, attention = self.networks[model["name"]](x, return_attention=True)
                quick[model["name"]] = _Accumulator(model)
                quick[model["name"]].add(logits)
                maps.update(attention_maps(model, logits[0].float().cpu().numpy(), attention))
        result = self._result(quick, maps, (0, total))
        if not total:
            return result
        on_progress(result)

        # if enabled, then we accumulate the test-time aug. copies
        refined = dict(quick)
        done = 0
        for modality, image in images.items():
            models = self._models(modality)
            accumulators = {m["name"]: _Accumulator(m) for m in models}
            transforms = {}
            for scale in dict.fromkeys(m.get("tta_crop_scale") for m in models):
                transforms[scale] = prep.transform(modality, augment=True, crop_scale=scale)
                transforms[scale].set_random_seed(self.seed)
            for start in range(0, self.tta_rounds, config.TTA_BATCH_SIZE):
                n = min(config.TTA_BATCH_SIZE, self.tta_rounds - start)
                for scale, transform in transforms.items():
                    copies = [prep.to_tensor(modality, image, transform) for _ in range(n)]
                    batch = torch.stack(copies).to(self.device)
                    for m in models:
                        if m.get("tta_crop_scale") == scale:
                            with torch.no_grad(), self._precision(modality):
                                accumulators[m["name"]].add(self.networks[m["name"]](batch))
                refined.update(accumulators)
                done += n
                result = self._result(refined, maps, (done, total))
                on_progress(result)
        return result

    @staticmethod
    def _models(modality):
        return [m for m in MODELS if m["modality"] == modality]

    @staticmethod
    def _result(accumulators, maps, progress):
        probabilities = {}
        for accumulator in accumulators.values():
            probabilities.update(accumulator.probabilities())
        return {"probabilities": probabilities, "attention": maps, "progress": progress}

    def _precision(self, modality):
        """WE USED HALF PRECISION DURING TRAINING"""
        if self.device.type == "cuda":
            return torch.autocast("cuda", dtype=torch.float16)
        if modality == "oct":
            return torch.autocast("cpu", dtype=torch.float16)
        return nullcontext()
