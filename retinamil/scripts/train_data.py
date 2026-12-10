from pathlib import Path

import torch
from torch.utils.data import Dataset, get_worker_info

from .. import preprocessing as prep
from .evaluate import IMAGE_EXTS, ground_truth, read_csv
from ..registry import shown_labels


class ExamDataset(Dataset):
    def __init__(self, csv_path, model, augment):
        self.model = model
        self.modality = model["modality"]
        self.root = Path(csv_path).resolve().parent
        self.transform = prep.transform(self.modality, 
                                        augment=augment,
                                        crop_scale=model.get("tta_crop_scale", 0.5))
        self.paths = []
        self.targets = []
        for exam in read_csv(csv_path):
            path = (exam.get(f"{self.modality}_path") or "").strip()
            target = exam_target(exam, model)
            if path and target is not None:
                self.paths.append(self.root / path)
                self.targets.append(target)

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, i):
        if self.modality == "cfp":
            image = prep.load_cfp(self.paths[i])
        else:
            scans = [p for p in self.paths[i].rglob("*") if p.suffix.lower() in IMAGE_EXTS]
            image = prep.load_oct(scans)
        x = prep.to_tensor(self.modality, 
                           image, 
                           self.transform)
        
        if self.model["softmax"]:
            target = torch.tensor(self.targets[i], dtype=torch.long)
        else:
            target = torch.tensor(self.targets[i], dtype=torch.float32)
        return x, target
    


def exam_target(exam, model):
    truths = [ground_truth(exam, label) for label in shown_labels(model)]
    if model["softmax"]:
        if None in truths:
            return None
        if 1 in truths:
            return truths.index(1) + 1  # class 0 = none of the signs (e.g. NO_LATE_AMD_CFP)
        return 0
    
    if all(t is None for t in truths):
        return None
    targets = []

    for t in truths:
        if t is None:
            targets.append(-1)
        else:
            targets.append(t)
    return targets

def seed_worker(worker_id):
    dataset = get_worker_info().dataset
    dataset.transform.set_random_seed(torch.initial_seed() % 2**32)

