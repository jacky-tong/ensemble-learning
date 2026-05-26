"""Bootstrap Bagging (Random Forest style) for VisDrone → Bootstrap Ensemble.

Random Forest core ideas applied to object detection:
  1. Bootstrap sampling: sample 70% of training images WITH replacement
  2. Train multiple models on different bootstrap samples
  3. Weighted Box Fusion for final prediction

Outputs: models_visdrone/bootstrap_0.pt, bootstrap_1.pt
"""
import os
import random
import shutil
from pathlib import Path

import numpy as np
from ultralytics import YOLO

from config import (
    MODELS_DIR, DATA_DIR, DATASET_YAML, MODEL_NAME, IMG_SIZE, BATCH_SIZE,
    EPOCHS, WORKERS, DEVICE, BOOTSTRAP_RATIO, BOOTSTRAP_RUNS
)

VISDRONE_ROOT = "E:/transformer/dataset--visdrone"

BOOTSTRAP_YAML = """path: {visdrone_path}
train: {train_txt}
val: {val_dir}
test: {test_dir}

names:
  0: pedestrian
  1: people
  2: bicycle
  3: car
  4: van
  5: truck
  6: tricycle
  7: awning-tricycle
  8: bus
  9: motor
"""


def train_one_bootstrap(run_idx):
    img_dir = Path(VISDRONE_ROOT) / "train2017"
    all_stems = sorted([p.stem for p in img_dir.glob("*.jpg")])
    n_total = len(all_stems)
    n_sample = int(n_total * BOOTSTRAP_RATIO)

    # Bootstrap: sample WITH replacement (Random Forest core)
    rng = np.random.RandomState(run_idx * 42)
    sampled_indices = rng.choice(n_total, size=n_sample, replace=True)
    sampled_stems = [all_stems[i] for i in sampled_indices]

    # Count duplicates (bootstrap characteristic)
    unique_ratio = len(set(sampled_stems)) / n_sample
    print(f"  Sampled {n_sample}/{n_total} images ({unique_ratio:.0%} unique)")

    # Write train file list
    train_txt = Path(DATA_DIR) / f"bootstrap_{run_idx}_train.txt"
    with open(train_txt, "w") as f:
        for s in sampled_stems:
            f.write(str(img_dir / f"{s}.jpg") + "\n")

    # Create YAML
    yaml_path = Path(DATA_DIR) / f"visdrone_bootstrap{run_idx}.yaml"
    content = BOOTSTRAP_YAML.format(
        visdrone_path=VISDRONE_ROOT.replace("\\", "/"),
        train_txt=str(train_txt).replace("\\", "/"),
        val_dir="val2017",
        test_dir="test2017",
    )
    with open(yaml_path, "w") as f:
        f.write(content)

    # Train
    model = YOLO(MODEL_NAME)
    model.train(
        data=str(yaml_path), epochs=EPOCHS, imgsz=IMG_SIZE, batch=BATCH_SIZE,
        workers=WORKERS, device=DEVICE, patience=10, lr0=0.01, lrf=0.01,
        warmup_epochs=3, weight_decay=0.0005, amp=False, cos_lr=True,
        close_mosaic=5, project=MODELS_DIR, name=f"bootstrap_{run_idx}",
        exist_ok=True, verbose=True,
    )

    best_src = Path(MODELS_DIR) / f"bootstrap_{run_idx}" / "weights" / "best.pt"
    best_dst = Path(MODELS_DIR) / f"bootstrap_{run_idx}.pt"
    if best_src.exists():
        shutil.copy(best_src, best_dst)
        print(f"Bootstrap {run_idx}: {best_dst}")


if __name__ == "__main__":
    for run_idx in range(BOOTSTRAP_RUNS):
        print(f"\n{'='*50}\nBootstrap Bagging {run_idx+1}/{BOOTSTRAP_RUNS}\n{'='*50}")
        train_one_bootstrap(run_idx)
    print(f"\nAll {BOOTSTRAP_RUNS} bootstrap models done!")
