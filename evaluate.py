"""Unified evaluation: VisDrone test2017, 6 methods including Bootstrap Bagging."""
import json
import time
from pathlib import Path
from collections import defaultdict

import numpy as np
from ultralytics import YOLO

from config import (
    MODELS_DIR, DATA_DIR, DATASET_YAML, RESULTS_DIR,
    WBF_IOU_THR, WBF_SKIP_BOX_THR, CONF_THRES, IOU_THRES,
    IMG_SIZE, DEVICE, SEEDS, K_FOLDS, SNAPSHOT_EPOCHS, BOOTSTRAP_RUNS,
)
from ensemble import wbf_predict

VISDRONE_ROOT = "E:/transformer/dataset--visdrone"
LABEL_DIR = Path(DATA_DIR) / "labels" / "test2017"
TEST_IMG_DIR = Path(VISDRONE_ROOT) / "test2017"


def load_gt():
    gt = {}
    for lb_file in sorted(LABEL_DIR.glob("*.txt")):
        boxes = []
        with open(lb_file) as f:
            for line in f:
                parts = line.strip().split()
                if len(parts) == 5:
                    cls_id, cx, cy, w, h = map(float, parts)
                    boxes.append({"class_id": int(cls_id), "bbox": [cx, cy, w, h]})
        gt[lb_file.stem] = boxes
    return gt


def model_predict_single(model, img_path):
    results = model.predict(str(img_path), conf=CONF_THRES, iou=IOU_THRES,
                            imgsz=IMG_SIZE, verbose=False)
    boxes_list, scores_list, labels_list = [], [], []
    for r in results:
        if r.boxes is not None and len(r.boxes) > 0:
            boxes_list.append(r.boxes.xyxyn.cpu().numpy())
            scores_list.append(r.boxes.conf.cpu().numpy())
            labels_list.append(r.boxes.cls.cpu().numpy().astype(int))
    if boxes_list:
        return np.concatenate(boxes_list), np.concatenate(scores_list), np.concatenate(labels_list)
    return np.empty((0, 4)), np.empty(0), np.empty(0, dtype=int)


def load_predictions(models, image_dir, label=""):
    image_files = sorted(image_dir.glob("*.jpg"))
    preds = {}
    t0 = time.perf_counter()

    for img_path in image_files:
        img_id = img_path.stem
        all_preds = []
        for m in models:
            boxes, scores, labels = model_predict_single(m, img_path)
            all_preds.append((boxes, scores, labels))

        if len(models) > 1:
            boxes_px = []
            for b, _, _ in all_preds:
                if len(b) > 0:
                    boxes_px.append(b * 640.0)  # denormalize for WBF
                else:
                    boxes_px.append(b)
            wbf_input = [(bpx, s, l) for (_, s, l), bpx in zip(all_preds, boxes_px)]
            boxes_fused, scores, labels = wbf_predict(wbf_input, iou_thr=WBF_IOU_THR, skip_box_thr=WBF_SKIP_BOX_THR)
            if len(boxes_fused) > 0:
                boxes = boxes_fused.astype(float) / 640.0
            else:
                boxes = np.empty((0, 4))
        else:
            boxes, scores, labels = all_preds[0]

        img_preds = [{"bbox": boxes[i].tolist(), "score": float(scores[i]), "class_id": int(labels[i])}
                     for i in range(len(boxes))]
        preds[img_id] = img_preds

    elapsed = time.perf_counter() - t0
    n = len(image_files)
    print(f"  {label}: {elapsed:.1f}s for {n} images ({elapsed/n*1000:.1f} ms/image)")
    return preds, elapsed


def load_predictions_tta(model, image_dir):
    """TTA: original + horizontal flip, merge via per-class NMS."""
    import cv2
    import torch
    from torchvision.ops import nms

    image_files = sorted(image_dir.glob("*.jpg"))
    preds = {}
    t0 = time.perf_counter()

    for img_path in image_files:
        img_id = img_path.stem
        img = cv2.imread(str(img_path))
        h, w = img.shape[:2]
        # YOLO resizes to 640, predictions are in 640x640 space
        r1 = model.predict(img, conf=CONF_THRES, iou=IOU_THRES, imgsz=IMG_SIZE, verbose=False)
        img_f = cv2.flip(img, 1)
        r2 = model.predict(img_f, conf=CONF_THRES, iou=IOU_THRES, imgsz=IMG_SIZE, verbose=False)

        all_boxes, all_scores, all_labels = [], [], []
        for r, is_flipped in [(r1, False), (r2, True)]:
            for res in r:
                if res.boxes is not None and len(res.boxes) > 0:
                    boxes = res.boxes.xyxy.cpu().numpy()
                    if is_flipped:
                        boxes[:, [0, 2]] = IMG_SIZE - boxes[:, [2, 0]]
                        boxes = np.clip(boxes, 0, IMG_SIZE)
                    all_boxes.append(boxes)
                    all_scores.append(res.boxes.conf.cpu().numpy())
                    all_labels.append(res.boxes.cls.cpu().numpy().astype(int))

        if not all_boxes:
            img_preds = []
        else:
            boxes_t = np.concatenate(all_boxes)
            scores_t = np.concatenate(all_scores)
            labels_t = np.concatenate(all_labels)

            bt = torch.from_numpy(boxes_t); st = torch.from_numpy(scores_t); lt = torch.from_numpy(labels_t)
            keep = []
            for c in lt.unique():
                mask = lt == c; idx = mask.nonzero(as_tuple=True)[0]
                k = nms(bt[mask], st[mask], 0.5)
                if len(k) > 0: keep.append(idx[k])
            if keep:
                keep = torch.cat(keep)
                keep = keep[torch.argsort(st[keep], descending=True)]
                boxes = boxes_t[keep.numpy()].astype(float) / 640.0
                scores = scores_t[keep.numpy()]
                labels = labels_t[keep.numpy()]
            else:
                boxes = np.empty((0, 4)); scores = np.empty(0); labels = np.empty(0, dtype=int)

        img_preds = [{"bbox": boxes[i].tolist(), "score": float(scores[i]), "class_id": int(labels[i])}
                     for i in range(len(boxes))]
        preds[img_id] = img_preds

    elapsed = time.perf_counter() - t0
    n = len(image_files)
    print(f"  TTA: {elapsed:.1f}s ({elapsed/n*1000:.1f} ms/image)")
    return preds, elapsed


# ---- mAP computation (same as before) ----
def compute_iou(b1, b2):
    x1, y1 = max(b1[0], b2[0]), max(b1[1], b2[1])
    x2, y2 = min(b1[2], b2[2]), min(b1[3], b2[3])
    inter = max(0, x2 - x1) * max(0, y2 - y1)
    a1 = (b1[2] - b1[0]) * (b1[3] - b1[1])
    a2 = (b2[2] - b2[0]) * (b2[3] - b2[1])
    return inter / (a1 + a2 - inter) if (a1 + a2 - inter) > 0 else 0


def yolo2xyxy(cx, cy, w, h):
    return [cx - w/2, cy - h/2, cx + w/2, cy + h/2]


def compute_ap(gt_all, pred_all, cls_id, iou_thr=0.5):
    all_preds = []
    gt_counts = defaultdict(int)
    for img_id, gts in gt_all.items():
        gt_counts[img_id] = sum(1 for g in gts if g["class_id"] == cls_id)
    for img_id, preds in pred_all.items():
        for p in preds:
            if p["class_id"] == cls_id:
                all_preds.append((img_id, p["score"], p["bbox"]))

    total_gt = sum(gt_counts.values())
    if total_gt == 0:
        return 0.0

    all_preds.sort(key=lambda x: x[1], reverse=True)
    matched = defaultdict(set)
    tp, fp = np.zeros(len(all_preds)), np.zeros(len(all_preds))

    for i, (img_id, score, pb) in enumerate(all_preds):
        gts = [g for g in gt_all.get(img_id, []) if g["class_id"] == cls_id]
        best_iou, best_j = 0, -1
        for j, gt in enumerate(gts):
            if j in matched[img_id]:
                continue
            iou = compute_iou(pb, yolo2xyxy(*gt["bbox"]))
            if iou > best_iou:
                best_iou, best_j = iou, j
        if best_iou >= iou_thr and best_j >= 0:
            tp[i] = 1
            matched[img_id].add(best_j)
        else:
            fp[i] = 1

    tp_cum, fp_cum = np.cumsum(tp), np.cumsum(fp)
    eps = 1e-16
    recalls = tp_cum / total_gt
    precisions = tp_cum / (tp_cum + fp_cum + eps)
    ap = sum(np.max(precisions[recalls >= r]) if np.any(recalls >= r) else 0 for r in np.linspace(0, 1, 11)) / 11.0
    return ap


def compute_map(gt, preds):
    classes = set()
    for gts in gt.values():
        for g in gts:
            classes.add(g["class_id"])
    aps = {c: compute_ap(gt, preds, c) for c in sorted(classes)}
    return np.mean(list(aps.values())) if aps else 0, aps


def main():
    print("=" * 60 + "\nVisDrone Ensemble Evaluation\n" + "=" * 60)

    gt = load_gt()
    print(f"Loaded {len(gt)} test images with GT")

    results = []

    # A: Baseline
    print("\n[A] Baseline")
    bm = YOLO(str(Path(MODELS_DIR) / "baseline_best.pt"))
    preds, t = load_predictions([bm], TEST_IMG_DIR, "Baseline")
    m, _ = compute_map(gt, preds)
    results.append({"method": "A_SingleModel", "map50_custom": round(m, 4),
                    "inference_time_s": round(t, 1), "inference_ms_per_image": round(t/len(gt)*1000, 1)})

    # B: TTA
    print("\n[B] TTA")
    preds, t = load_predictions_tta(bm, TEST_IMG_DIR)
    m, _ = compute_map(gt, preds)
    results.append({"method": "B_TTA", "map50_custom": round(m, 4),
                    "inference_time_s": round(t, 1), "inference_ms_per_image": round(t/len(gt)*1000, 1)})

    # C: Multi-Seed WBF
    print("\n[C] Multi-Seed WBF")
    ms_models = []
    for s in SEEDS:
        ckpt = Path(MODELS_DIR) / f"multiseed_seed{s}.pt"
        if ckpt.exists():
            ms_models.append(YOLO(str(ckpt)))
    if ms_models:
        preds, t = load_predictions(ms_models, TEST_IMG_DIR, f"Multi-Seed x{len(ms_models)}")
        m, _ = compute_map(gt, preds)
        results.append({"method": "C_MultiSeed_WBF", "num_models": len(ms_models),
                        "map50_custom": round(m, 4), "inference_time_s": round(t, 1),
                        "inference_ms_per_image": round(t/len(gt)*1000, 1)})

    # D: K-Fold WBF
    print("\n[D] K-Fold WBF")
    kf_models = []
    for i in range(K_FOLDS):
        ckpt = Path(MODELS_DIR) / f"kfold_{i}.pt"
        if ckpt.exists():
            kf_models.append(YOLO(str(ckpt)))
    if kf_models:
        preds, t = load_predictions(kf_models, TEST_IMG_DIR, f"K-Fold x{len(kf_models)}")
        m, _ = compute_map(gt, preds)
        results.append({"method": "D_KFold_WBF", "num_models": len(kf_models),
                        "map50_custom": round(m, 4), "inference_time_s": round(t, 1),
                        "inference_ms_per_image": round(t/len(gt)*1000, 1)})

    # E: Snapshot WBF
    print("\n[E] Snapshot WBF")
    sn_models = []
    for ep in SNAPSHOT_EPOCHS:
        ckpt = Path(MODELS_DIR) / f"snapshot_epoch{ep}.pt"
        if ckpt.exists():
            sn_models.append(YOLO(str(ckpt)))
    if sn_models:
        preds, t = load_predictions(sn_models, TEST_IMG_DIR, f"Snapshot x{len(sn_models)}")
        m, _ = compute_map(gt, preds)
        results.append({"method": "E_Snapshot_WBF", "num_checkpoints": len(sn_models),
                        "map50_custom": round(m, 4), "inference_time_s": round(t, 1),
                        "inference_ms_per_image": round(t/len(gt)*1000, 1)})

    # F: Bootstrap Bagging (Random Forest style)
    print("\n[F] Bootstrap Bagging (Random Forest)")
    bs_models = []
    for i in range(BOOTSTRAP_RUNS):
        ckpt = Path(MODELS_DIR) / f"bootstrap_{i}.pt"
        if ckpt.exists():
            bs_models.append(YOLO(str(ckpt)))
    if bs_models:
        preds, t = load_predictions(bs_models, TEST_IMG_DIR, f"Bootstrap x{len(bs_models)}")
        m, _ = compute_map(gt, preds)
        results.append({"method": "F_Bootstrap_WBF", "num_models": len(bs_models),
                        "map50_custom": round(m, 4), "inference_time_s": round(t, 1),
                        "inference_ms_per_image": round(t/len(gt)*1000, 1)})

    # Output
    print("\n" + "=" * 60 + "\nRESULTS SUMMARY\n" + "=" * 60)
    print(f"\n{'Method':<25} {'mAP@0.5':>10} {'ms/img':>10}")
    print("-" * 47)
    for r in results:
        print(f"{r['method']:<25} {r['map50_custom']:>10.4f} {r['inference_ms_per_image']:>10.1f}")

    output = {
        "ensemble_comparison": results,
        "config": {"model": "YOLOv8n (scratch)", "dataset": "VisDrone 2019 (10 classes)",
                   "test_images": len(gt), "epochs": 40}
    }
    with open(Path(RESULTS_DIR) / "metrics.json", "w", encoding="utf-8") as f:
        json.dump(output, f, indent=2, ensure_ascii=False)
    print(f"\nSaved: {Path(RESULTS_DIR) / 'metrics.json'}")


if __name__ == "__main__":
    main()
