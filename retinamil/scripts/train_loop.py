import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.metrics import roc_auc_score
from torchvision.models import ResNet34_Weights, resnet34

from ..retinamil_2d import RetinaMIL2D
from ..retinamil_3d import RetinaMIL3D


###############################
### Model and loss

def build_network(model):
    if model["modality"] == "cfp":
        network = RetinaMIL2D(len(model["labels"]), **model["zoom"])
    else:
        network = RetinaMIL3D(len(model["labels"]), **model["zoom"])

    imagenet = resnet34(weights=ResNet34_Weights.IMAGENET1K_V1)
    imagenet.fc = nn.Identity()
    network.feature_extractor.resnet.load_state_dict(imagenet.state_dict())
    nn.init.trunc_normal_(network.pos_emb_high, std=0.02)
    return network


def class_weights(dataset):
    targets = np.array(dataset.targets)
    if dataset.model["softmax"]:
        counts = np.bincount(targets, minlength=len(dataset.model["labels"]))
        weights = len(targets) / (len(counts) * np.maximum(counts, 1))
    else:
        positives = (targets == 1).sum(axis=0)
        negatives = (targets == 0).sum(axis=0)
        weights = negatives / np.maximum(positives, 1)
    return torch.tensor(weights, dtype=torch.float32)


def make_loss(model, weights, label_smoothing):
    if model["softmax"]:
        return nn.CrossEntropyLoss(weight=weights, label_smoothing=label_smoothing)

    def masked_bce(logits, targets):
        # the signs that are not graded (-1) are ignored
        graded = targets != -1
        loss = F.binary_cross_entropy_with_logits(logits, targets.clamp(min=0),
                                                  pos_weight=weights, reduction="none")
        return loss[graded].mean()

    return masked_bce


###############################
### Training

def train_one_epoch(network, ema, loader, loss_fn, optimizer, scaler, device, max_grad_norm):
    network.train()
    total = 0.0
    for i, (x, targets) in enumerate(loader):
        x = x.to(device)
        targets = targets.to(device)
        with torch.autocast(device.type, dtype=torch.float16, enabled=device.type == "cuda"):
            logits = network(x)
        loss = loss_fn(logits.float(), targets)

        optimizer.zero_grad()
        scaler.scale(loss).backward()
        scaler.unscale_(optimizer)
        nn.utils.clip_grad_norm_(network.parameters(), max_grad_norm)
        scaler.step(optimizer)
        scaler.update()
        ema.update_parameters(network)

        total += loss.item()
        print(f"\r  batch {i + 1}/{len(loader)}, loss {total / (i + 1):.4f}", end="", flush=True)
    print()
    return total / len(loader)


def validate(network, loader, model, device):
    network.eval()
    all_logits = []
    all_targets = []
    with torch.no_grad():
        for x, targets in loader:
            with torch.autocast(device.type, dtype=torch.float16, enabled=device.type == "cuda"):
                logits = network(x.to(device))
            all_logits.append(logits.float().cpu())
            all_targets.append(targets)
    logits = torch.cat(all_logits)
    targets = torch.cat(all_targets).numpy()

    aucs = {}
    if model["softmax"]:
        probs = torch.softmax(logits, dim=1).numpy()
        for c, label in enumerate(model["labels"]):
            if c > 0:
                aucs[label] = auc(targets == c, probs[:, c])
    else:
        probs = torch.sigmoid(logits).numpy()
        for c, label in enumerate(model["labels"]):
            graded = targets[:, c] != -1
            aucs[label] = auc(targets[graded, c], probs[graded, c])
    return aucs


def auc(y, p):
    # handle undefined auc
    if len(np.unique(y)) < 2:
        return float("nan")
    return roc_auc_score(y, p)
