"""Batch mode = allows to run model and evaluate on all examinations from a CSV file
    usage = python -m retinamil.scripts.evaluate sample_img/csv_example.csv --out predictions.csv
"""
import argparse
import csv
from pathlib import Path

import numpy as np
from sklearn.metrics import accuracy_score, precision_score, recall_score, roc_auc_score

import config

from ..predictor import RetinaMIL
from ..shared_retinamil import SharedRetinaMIL

IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff"}
MODALITY_SUFFIXES = ("_CFP", "_OCT")
METRICS = ["n", "positives", "AUC", "sensitivity", "specificity", "PPV", "NPV", "accuracy"]

def load_model(tta_rounds):
    if config.MODEL == "shared_retinamil":
        return SharedRetinaMIL(tta_rounds=tta_rounds)
    elif config.MODEL == "retinamil":
        return RetinaMIL(tta_rounds=tta_rounds)
    else:
        raise ValueError(f"Unknown model in config.py (MODEL): {config.MODEL}")


def read_csv(path):
    with open(path, newline="", encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


def exam_id(exam, i):
    name = (exam.get("image_id") or "").strip()
    if name:
        return name
    return str(i)


###############################
### Predictions

def exam_inputs(exam, root):
    inputs = {}
    cfp_path = (exam.get("cfp_path") or "").strip()
    if cfp_path:
        inputs["fundus_path"] = str(root / cfp_path)
    oct_path = (exam.get("oct_path") or "").strip()
    if oct_path:
        folder = root / oct_path
        scans = [str(p) for p in folder.rglob("*") if p.suffix.lower() in IMAGE_EXTS]
        inputs["oct_images"] = scans
    return inputs


def predict(model, exams, root):
    predictions = []
    for i, exam in enumerate(exams):
        result = model(exam_inputs(exam, root))
        predictions.append(result["probabilities"])
        print(f"\r{i + 1}/{len(exams)} exams", end="", flush=True)
    print()
    return predictions


def predicted_labels(predictions, thresholds):
    predicted = {}
    for probabilities in predictions:
        for label in probabilities:
            predicted[label] = True
    labels = [label for label in thresholds if label in predicted]
    for label in predicted:
        if label not in labels:
            labels.append(label)
    return labels


def save_predictions(path, exams, predictions, labels):
    with open(path, "w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(["image_id"] + [f"prob_{label}" for label in labels])
        for i, (exam, probabilities) in enumerate(zip(exams, predictions)):
            row = [exam_id(exam, i)]
            for label in labels:
                if label in probabilities:
                    row.append(f"{probabilities[label]:.6f}")
                else:
                    row.append("")
            writer.writerow(row)


###############################
### Metrics

def read_thresholds():
    thresholds = {}
    for row in read_csv(config.THRESHOLDS_FILE):
        thresholds[row["label"]] = float(row["best_t"])
    return thresholds


def ground_truth(exam, label):
    value = exam.get(label)
    if value is None:
        for suffix in MODALITY_SUFFIXES:
            if label.endswith(suffix):
                value = exam.get(label[:-len(suffix)])
    if value is None or value.strip() in ("", "-1"):
        return None
    return int(float(value))


def auc(y, p):
    if len(np.unique(y)) < 2:
        return float("nan")
    return roc_auc_score(y, p)


def metrics(y, p, positive):
    positive = positive.astype(int)
    return {
        "n": len(y),
        "positives": int(np.sum(y)),
        "AUC": auc(y, p),
        "sensitivity": recall_score(y, positive, pos_label=1, zero_division=np.nan),
        "specificity": recall_score(y, positive, pos_label=0, zero_division=np.nan),
        "PPV": precision_score(y, positive, pos_label=1, zero_division=np.nan),
        "NPV": precision_score(y, positive, pos_label=0, zero_division=np.nan),
        "accuracy": accuracy_score(y, positive),
    }


def evaluate(exams, predictions, labels, thresholds):
    results = {}
    pooled = {"y": [], "p": [], "positive": []}
    for label in labels:
        y, p = [], []
        for exam, probabilities in zip(exams, predictions):
            truth = ground_truth(exam, label)
            if truth is not None and label in probabilities:
                y.append(truth)
                p.append(probabilities[label])
        if not y:
            continue
        y = np.array(y)
        p = np.array(p)
        positive = p >= thresholds.get(label, 0.5)
        results[label] = metrics(y, p, positive)
        pooled["y"].append(y)
        pooled["p"].append(p)
        pooled["positive"].append(positive)
    if not results:
        return results

    mean = {}
    for name in METRICS:
        values = [row[name] for row in results.values()]
        if name in ("n", "positives"):
            mean[name] = int(np.sum(values))
        else:
            mean[name] = float(np.nanmean(values))
    results["MEAN"] = mean
    results["POOLED"] = metrics(np.concatenate(pooled["y"]),
                                np.concatenate(pooled["p"]),
                                np.concatenate(pooled["positive"]))
    return results


def print_results(results):
    print(f"{'':16}" + "".join(f"{name:>12}" for name in METRICS))
    for label, row in results.items():
        if label == "MEAN":
            print("-" * (16 + 12 * len(METRICS)))
        line = f"{label:16}"
        for name in METRICS:
            if name in ("n", "positives"):
                line += f"{row[name]:>12d}"
            else:
                line += f"{row[name]:>12.4f}"
        print(line)
    print("MEAN: mean of the signs (n and positives: sums). POOLED: all the signs evaluated together.")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("csv")
    parser.add_argument("--out")
    parser.add_argument("--tta", type=int, default=config.TTA_ROUNDS)
    args = parser.parse_args()

    exams = read_csv(args.csv)
    root = Path(args.csv).resolve().parent
    print(f"{config.MODEL}: {len(exams)} exams")
    model = load_model(args.tta)
    predictions = predict(model, exams, root)
    thresholds = read_thresholds()
    labels = predicted_labels(predictions, thresholds)
    if args.out:
        save_predictions(args.out, exams, predictions, labels)
        print(f"probabilities saved in {args.out}")

    results = evaluate(exams, predictions, labels, thresholds)
    if results:
        print_results(results)
    else:
        print("No ground truth in the CSV: no metrics.")

if __name__ == "__main__":
    main()