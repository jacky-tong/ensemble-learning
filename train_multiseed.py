"""Train YOLOv8n with 2 random seeds → Multi-Seed WBF Ensemble."""
import os
import random
import shutil
from pathlib import Path

import numpy as np
import torch
from ultralytics import YOLO

from config import (
    MODELS_DIR, DATASET_YAML, MODEL_NAME, IMG_SIZE, BATCH_SIZE,
    EPOCHS, WORKERS, DEVICE, SEEDS
)


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def train_one_seed(seed):
    set_seed(seed)
    model = YOLO(MODEL_NAME)
    model.train(
        data=DATASET_YAML, epochs=EPOCHS, imgsz=IMG_SIZE, batch=BATCH_SIZE,
        workers=WORKERS, device=DEVICE, patience=10, lr0=0.01, lrf=0.01,
        warmup_epochs=3, weight_decay=0.0005, amp=False, cos_lr=True,
        close_mosaic=5, project=MODELS_DIR, name=f"multiseed_{seed}",
        exist_ok=True, seed=seed, verbose=True,
    )
    best_src = Path(MODELS_DIR) / f"multiseed_{seed}" / "weights" / "best.pt"
    best_dst = Path(MODELS_DIR) / f"multiseed_seed{seed}.pt"
    if best_src.exists():
        shutil.copy(best_src, best_dst)
        print(f"Multi-seed {seed}: {best_dst}")


if __name__ == "__main__":
    for seed in SEEDS:
        print(f"\n{'='*50}\nMulti-seed training: seed={seed}\n{'='*50}")
        train_one_seed(seed)
    print(f"\nAll {len(SEEDS)} multi-seed models done!")
