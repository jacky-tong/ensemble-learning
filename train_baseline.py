"""Train baseline YOLOv8n on VisDrone + save snapshot checkpoints.

Outputs:
  - models_visdrone/baseline_best.pt
  - models_visdrone/snapshot_epoch20.pt, epoch30.pt, epoch40.pt
"""
import os
import shutil
from pathlib import Path

from ultralytics import YOLO

from config import (
    MODELS_DIR, DATASET_YAML, MODEL_NAME, IMG_SIZE, BATCH_SIZE,
    EPOCHS, WORKERS, DEVICE, SNAPSHOT_EPOCHS
)


def snapshot_callback(trainer):
    import shutil as _shutil
    epoch = trainer.epoch + 1
    if epoch in SNAPSHOT_EPOCHS:
        ckpt_path = Path(MODELS_DIR) / f"snapshot_epoch{epoch}.pt"
        last_path = Path(trainer.save_dir) / "weights" / "last.pt"
        if last_path.exists():
            _shutil.copy(last_path, ckpt_path)
            print(f"  [Snapshot] Saved epoch {epoch} → {ckpt_path}")


def train_baseline():
    if not os.path.exists(DATASET_YAML):
        raise FileNotFoundError(f"{DATASET_YAML} not found. Run preprocess_visdrone.py first.")

    model = YOLO(MODEL_NAME)
    model.add_callback("on_train_epoch_end", snapshot_callback)

    model.train(
        data=DATASET_YAML, epochs=EPOCHS, imgsz=IMG_SIZE, batch=BATCH_SIZE,
        workers=WORKERS, device=DEVICE, patience=10, lr0=0.01, lrf=0.01,
        warmup_epochs=3, weight_decay=0.0005, amp=False, cos_lr=True,
        close_mosaic=5, project=MODELS_DIR, name="baseline", exist_ok=True, verbose=True,
    )

    best_src = Path(MODELS_DIR) / "baseline" / "weights" / "best.pt"
    best_dst = Path(MODELS_DIR) / "baseline_best.pt"
    if best_src.exists():
        shutil.copy(best_src, best_dst)
        print(f"Baseline: {best_dst}")

    # Ensure final snapshot
    ckpt_last = Path(MODELS_DIR) / f"snapshot_epoch{EPOCHS}.pt"
    if not ckpt_last.exists():
        last_src = Path(MODELS_DIR) / "baseline" / "weights" / "last.pt"
        if last_src.exists():
            shutil.copy(last_src, ckpt_last)
            print(f"Snapshot final: {ckpt_last}")


if __name__ == "__main__":
    train_baseline()
