"""3-Fold cross-validation for VisDrone → K-Fold WBF Ensemble."""
import os
import json
import shutil
from pathlib import Path

from sklearn.model_selection import KFold
from ultralytics import YOLO

from config import (
    MODELS_DIR, DATA_DIR, DATASET_YAML, MODEL_NAME, IMG_SIZE, BATCH_SIZE,
    EPOCHS, WORKERS, DEVICE, K_FOLDS
)

KFOLD_YAML = """path: {visdrone_path}
train: {train_txt}
val: {val_txt}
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

VISDRONE_ROOT = "E:/transformer/dataset--visdrone"


def get_stems():
    img_dir = Path(VISDRONE_ROOT) / "train2017"
    return sorted([p.stem for p in img_dir.glob("*.jpg")])


def train_fold(fold_idx):
    yaml_path = Path(DATA_DIR) / f"visdrone_fold{fold_idx}.yaml"
    model = YOLO(MODEL_NAME)
    model.train(
        data=str(yaml_path), epochs=EPOCHS, imgsz=IMG_SIZE, batch=BATCH_SIZE,
        workers=WORKERS, device=DEVICE, patience=10, lr0=0.01, lrf=0.01,
        warmup_epochs=3, weight_decay=0.0005, amp=False, cos_lr=True,
        close_mosaic=5, project=MODELS_DIR, name=f"kfold_{fold_idx}",
        exist_ok=True, verbose=True,
    )
    best_src = Path(MODELS_DIR) / f"kfold_{fold_idx}" / "weights" / "best.pt"
    best_dst = Path(MODELS_DIR) / f"kfold_{fold_idx}.pt"
    if best_src.exists():
        shutil.copy(best_src, best_dst)
        print(f"K-Fold {fold_idx}: {best_dst}")


if __name__ == "__main__":
    stems = get_stems()
    print(f"Training images: {len(stems)}")

    kf = KFold(n_splits=K_FOLDS, shuffle=True, random_state=42)
    splits = list(kf.split(stems))
    img_dir = Path(VISDRONE_ROOT) / "train2017"

    for fold_idx, (train_idx, val_idx) in enumerate(splits):
        train_txt = Path(DATA_DIR) / f"fold{fold_idx}_train.txt"
        val_txt = Path(DATA_DIR) / f"fold{fold_idx}_val.txt"
        with open(train_txt, "w") as f:
            for i in train_idx:
                f.write(str(img_dir / f"{stems[i]}.jpg") + "\n")
        with open(val_txt, "w") as f:
            for i in val_idx:
                f.write(str(img_dir / f"{stems[i]}.jpg") + "\n")

        yaml = KFOLD_YAML.format(
            visdrone_path=VISDRONE_ROOT.replace("\\", "/"),
            train_txt=str(train_txt).replace("\\", "/"),
            val_txt=str(val_txt).replace("\\", "/"),
            test_dir="test2017",
        )
        with open(Path(DATA_DIR) / f"visdrone_fold{fold_idx}.yaml", "w") as f:
            f.write(yaml)
        print(f"  Fold {fold_idx}: train={len(train_idx)}, val={len(val_idx)}")

    for fold_idx in range(K_FOLDS):
        print(f"\n{'='*50}\nK-Fold {fold_idx+1}/{K_FOLDS}\n{'='*50}")
        train_fold(fold_idx)

    print(f"\nAll {K_FOLDS} folds done!")
