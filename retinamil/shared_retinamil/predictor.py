from pathlib import Path

import torch

import config

from .. import preprocessing as prep
from ..predictor import RetinaMIL, _Accumulator, load_images
from ..registry import SHARED_MODEL, model_by_name
from .contribution_maps import branch_maps, level_maps
from .preprocessing import tta_transform
from .shared_retinamil import SharedRetinaMILNetwork

ENCODER = "feature_extractor."


def load_shared_model(weights_dir, device):
    network = SharedRetinaMILNetwork()

    for name, branch in network.branches.items():
        state = torch.load(Path(weights_dir) / model_by_name(name)["weights"],
                           map_location="cpu",
                           weights_only=True)
        encoder = {k[len(ENCODER):]: v for k, v in state.items() if k.startswith(ENCODER)}
        branch.feature_extractor.load_state_dict(encoder, strict=True)

    state = torch.load(Path(weights_dir) / SHARED_MODEL["weights"],
                       map_location="cpu",
                       weights_only=True)
    missing, unexpected = network.load_state_dict(state, strict=False)
    not_encoders = [k for k in missing if ENCODER not in k]
    if not_encoders or unexpected:
        raise RuntimeError(f"{SHARED_MODEL['weights']}: missing {not_encoders}, unexpected {unexpected}")
    return network.to(device).eval()


def prevalence_logits(device):
    prevalence = torch.tensor([SHARED_MODEL["train_prevalence"][label] for label in SHARED_MODEL["labels"]])
    return torch.log(prevalence / (1 - prevalence)).to(device)

class SharedRetinaMIL(RetinaMIL):
    def __init__(self, weights_dir=None, device=None, tta_rounds=None, seed=None):
        self._set_options(device, tta_rounds, seed)
        weights_dir = weights_dir or config.WEIGHTS_DIR
        self.network = load_shared_model(weights_dir, self.device)
        self.prevalence_logits = prevalence_logits(self.device)

    def __call__(self, inputs):
        images = load_images(inputs)
        on_progress = inputs.get("on_progress") or (lambda result: None)
        total = self.tta_rounds

        # we display as soon as we get the results
        quick = _Accumulator(SHARED_MODEL)
        logits, branch_outputs = self._predict(self._batch(images, n=1), return_branches=True)
        quick.add(logits)
        maps = branch_maps(branch_outputs)
        result = self._shared_result(quick, maps, (0, total))
        if not total:
            return result
        on_progress(result)

        # if enabled, then we accumulate the test-time aug. copies
        refined = _Accumulator(SHARED_MODEL)
        transforms = {}
        for modality in images:
            transforms[modality] = tta_transform(modality, SHARED_MODEL["tta_crop_scale"][modality])
            transforms[modality].set_random_seed(self.seed)
        for start in range(0, self.tta_rounds, config.TTA_BATCH_SIZE):
            n = min(config.TTA_BATCH_SIZE, self.tta_rounds - start)
            refined.add(self._predict(self._batch(images, n, transforms)))
            result = self._shared_result(refined, maps, (start + n, total))
            on_progress(result)
        return result

    def _batch(self, images, n, transforms=None):
        batch = {}
        for modality, image in images.items():
            if transforms:
                transform = transforms[modality]
            else:
                transform = prep.transform(modality)
            copies = [prep.to_tensor(modality, image, transform) for _ in range(n)]
            batch[modality] = torch.stack(copies).to(self.device)
        return batch

    def _predict(self, batch, return_branches=False):
        if "cfp" in batch:
            precision = self._precision("cfp")
        else:
            precision = self._precision("oct")
        with torch.no_grad(), precision:
            outputs = self.network(batch, return_branches=return_branches)
        if return_branches:
            logits, branch_outputs = outputs
            return logits - self.prevalence_logits, branch_outputs
        return outputs - self.prevalence_logits

    def _shared_result(self, accumulator, maps, progress):
        mean_logits = accumulator.logits / accumulator.count
        logits = dict(zip(SHARED_MODEL["labels"], mean_logits))
        return self._result({"shared": accumulator}, level_maps(maps, logits), progress)
