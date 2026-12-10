"""Training RetinaMIL model
    usage = python -m retinamil.scripts.train cfp_drusen train.csv val.csv --out trained/
"""
import argparse
from pathlib import Path

import numpy as np
import torch
from torch.optim.swa_utils import AveragedModel, get_ema_multi_avg_fn
from torch.utils.data import DataLoader

from ..registry import model_by_name
from .train_data import ExamDataset, seed_worker
from .train_loop import build_network, class_weights, make_loss, train_one_epoch, validate

EPOCHS = 100
BATCH_SIZE = 4
LR = 5e-6
WEIGHT_DECAY = 1e-4
EMA_DECAY = 0.995
MAX_GRAD_NORM = 2.0
LABEL_SMOOTHING = 0.1
NUM_WORKERS = 4
SEED = 0


def main():
    parser = argparse.ArgumentParser(description="Trains one RetinaMIL model (see registry.py).")
    parser.add_argument("model", help="cfp_drusen, cfp_pigm, cfp_amd, oct_drusen or oct_amd")
    parser.add_argument("train_csv")
    parser.add_argument("val_csv")
    parser.add_argument("--out", default="trained", help="folder of the trained weights")
    parser.add_argument("--epochs", type=int, default=EPOCHS)
    parser.add_argument("--batch-size", type=int, default=BATCH_SIZE)
    args = parser.parse_args()

    torch.manual_seed(SEED)
    if torch.cuda.is_available():
        device = torch.device("cuda")
    else:
        device = torch.device("cpu")
    model = model_by_name(args.model)

    train_set = ExamDataset(args.train_csv, model, augment=True)
    val_set = ExamDataset(args.val_csv, model, augment=False)
    print(f"{model['name']}: {len(train_set)} training exams, {len(val_set)} validation exams")

    train_loader = DataLoader(train_set, 
                              batch_size=args.batch_size, 
                              shuffle=True, 
                              drop_last=True,
                              num_workers=NUM_WORKERS, 
                              worker_init_fn=seed_worker, 
                              pin_memory=True)
    val_loader = DataLoader(val_set, 
                            batch_size=args.batch_size,
                            num_workers=NUM_WORKERS, 
                            pin_memory=True)

    network = build_network(model).to(device)

    ema = AveragedModel(network, 
                        multi_avg_fn=get_ema_multi_avg_fn(EMA_DECAY), 
                        use_buffers=True)
    
    weights = class_weights(train_set)
    print(f"class weights: {weights.tolist()}")


    loss_fn = make_loss(model, 
                        weights.to(device), 
                        LABEL_SMOOTHING)
    
    optimizer = torch.optim.AdamW(network.parameters(), 
                                  lr=LR, 
                                  weight_decay=WEIGHT_DECAY)
    
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, 
                                                           T_max=args.epochs)
    
    scaler = torch.amp.GradScaler(device.type, enabled=device.type == "cuda")

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    best_auc = -1.0
    for epoch in range(args.epochs):
        print(f"epoch {epoch + 1}/{args.epochs} (lr {scheduler.get_last_lr()[0]:.2e})")
        train_one_epoch(network, 
                        ema, 
                        train_loader, 
                        loss_fn, 
                        optimizer, 
                        scaler, 
                        device, 
                        MAX_GRAD_NORM)
        
        scheduler.step()

        aucs = validate(ema.module, 
                        val_loader, 
                        model, 
                        device)
        
        mean_auc = float(np.nanmean(list(aucs.values())))
        print("  validation AUC: " + ", ".join(f"{label} {value:.4f}" for label, value in aucs.items())
              + f" | mean {mean_auc:.4f}")
        
        if mean_auc > best_auc:
            best_auc = mean_auc
            torch.save(ema.module.state_dict(), 
                       out / model["weights"])
            print(f"  best so far: saved in {out / model['weights']}")
    print(f"done, best validation mean AUC: {best_auc:.4f}")


if __name__ == "__main__":
    main()
