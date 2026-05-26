"""Ensemble methods for YOLO object detection: TTA and Weighted Boxes Fusion."""
import numpy as np


def tta_predict(model, image, scales=None, flip=True, conf=0.001, iou=0.6):
    """Test-Time Augmentation: flip + multi-scale inference, merge via NMS.

    Args:
        model: YOLO model
        image: single image path or array
        scales: list of scale factors, default [1.0, 1.5]
        flip: whether to apply horizontal flip
        conf: confidence threshold
        iou: IoU threshold for NMS

    Returns:
        xyxy boxes, confidences, class_ids
    """
    import torch
    from torchvision.ops import nms

    if scales is None:
        scales = [1.0, 1.5]

    all_boxes = []
    all_scores = []
    all_cls = []

    original_size = None
    if isinstance(image, str):
        import cv2
        img = cv2.imread(image)
        original_size = img.shape[:2]  # H, W
    elif isinstance(image, np.ndarray):
        original_size = image.shape[:2]

    for scale in scales:
        results = model.predict(image, imgsz=int(640 * scale), conf=conf, iou=iou, verbose=False)

        for r in results:
            if r.boxes is not None and len(r.boxes) > 0:
                boxes = r.boxes.xyxy.cpu().numpy()
                scores = r.boxes.conf.cpu().numpy()
                cls_ids = r.boxes.cls.cpu().numpy().astype(int)

                all_boxes.append(boxes)
                all_scores.append(scores)
                all_cls.append(cls_ids)

        if flip:
            if isinstance(image, str):
                import cv2
                flipped = cv2.flip(img, 1)
            else:
                import cv2
                flipped = cv2.flip(image, 1)

            results_f = model.predict(flipped, imgsz=int(640 * scale), conf=conf, iou=iou, verbose=False)

            for r in results_f:
                if r.boxes is not None and len(r.boxes) > 0:
                    boxes = r.boxes.xyxy.cpu().numpy()
                    # Flip boxes back
                    w = original_size[1] if original_size else 640
                    boxes[:, [0, 2]] = w - boxes[:, [2, 0]]

                    all_boxes.append(boxes)
                    all_scores.append(r.boxes.conf.cpu().numpy())
                    all_cls.append(r.boxes.cls.cpu().numpy().astype(int))

    if not all_boxes:
        return np.empty((0, 4)), np.empty(0), np.empty(0, dtype=int)

    boxes = np.concatenate(all_boxes)
    scores = np.concatenate(all_scores)
    cls_ids = np.concatenate(all_cls)

    # Apply NMS to merge overlapping predictions (per-class)
    boxes_t = torch.from_numpy(boxes)
    scores_t = torch.from_numpy(scores)
    cls_t = torch.from_numpy(cls_ids)

    # NMS per class
    keep_all = []
    for c in cls_t.unique():
        mask = cls_t == c
        idxs = mask.nonzero(as_tuple=True)[0]
        nms_idx = nms(boxes_t[mask], scores_t[mask], iou)
        keep_all.append(idxs[nms_idx])

    if not keep_all:
        return np.empty((0, 4)), np.empty(0), np.empty(0, dtype=int)

    keep = torch.cat(keep_all)
    keep = keep[torch.argsort(scores_t[keep], descending=True)]  # sort by confidence
    return boxes_t[keep].numpy(), scores_t[keep].numpy(), cls_t[keep].numpy().astype(int)


def wbf_predict(model_predictions, iou_thr=0.55, skip_box_thr=0.001):
    """Weighted Boxes Fusion: merge predictions from multiple models.

    Args:
        model_predictions: list of (boxes_list, scores_list, labels_list)
            Each tuple = predictions from one model on one image
            boxes_list: np.array (N, 4) xyxy format
            scores_list: np.array (N,)
            labels_list: np.array (N,)
        iou_thr: IoU threshold for WBF
        skip_box_thr: skip boxes with score below this

    Returns:
        fused boxes (N, 4), scores (N,), labels (N,)
    """
    from ensemble_boxes import weighted_boxes_fusion

    if not model_predictions:
        return np.empty((0, 4)), np.empty(0), np.empty(0, dtype=int)

    # Filter empty predictions
    valid_boxes = []
    valid_scores = []
    valid_labels = []

    for boxes, scores, labels in model_predictions:
        if len(boxes) > 0:
            # Normalize boxes to [0, 1] for WBF
            boxes_norm = boxes.astype(float) / 640.0  # all 4 coordinates divided by 640
            valid_boxes.append(boxes_norm)
            valid_scores.append(scores)
            valid_labels.append(labels)

    if not valid_boxes:
        return np.empty((0, 4)), np.empty(0), np.empty(0, dtype=int)

    boxes_fused, scores_fused, labels_fused = weighted_boxes_fusion(
        valid_boxes, valid_scores, valid_labels,
        weights=None,  # equal weights
        iou_thr=iou_thr,
        skip_box_thr=skip_box_thr,
    )

    # Denormalize
    boxes_fused = np.array(boxes_fused) * 640.0

    return boxes_fused, np.array(scores_fused), np.array(labels_fused, dtype=int)


def ensemble_predict(models, image_path, method="wbf", conf=0.001, iou_thr=0.55):
    """Predict with ensemble of models.

    Args:
        models: list of YOLO model objects
        image_path: path to image
        method: "wbf" or "nms"
        conf: confidence threshold for individual models
        iou_thr: IoU threshold for fusion

    Returns:
        boxes (N, 4), scores (N,), labels (N,)
    """
    all_preds = []

    for model in models:
        results = model.predict(image_path, conf=conf, iou=0.6, verbose=False)
        for r in results:
            if r.boxes is not None and len(r.boxes) > 0:
                boxes = r.boxes.xyxy.cpu().numpy()
                scores = r.boxes.conf.cpu().numpy()
                labels = r.boxes.cls.cpu().numpy().astype(int)
            else:
                boxes = np.empty((0, 4))
                scores = np.empty(0)
                labels = np.empty(0, dtype=int)
            all_preds.append((boxes, scores, labels))

    if method == "wbf":
        return wbf_predict(all_preds, iou_thr=iou_thr)
    else:
        # Simple NMS merge
        all_boxes = np.concatenate([p[0] for p in all_preds if len(p[0]) > 0])
        all_scores = np.concatenate([p[1] for p in all_preds if len(p[0]) > 0])
        all_labels = np.concatenate([p[2] for p in all_preds if len(p[0]) > 0])

        if len(all_boxes) == 0:
            return np.empty((0, 4)), np.empty(0), np.empty(0, dtype=int)

        import torch
        from torchvision.ops import nms

        boxes_t = torch.from_numpy(all_boxes)
        scores_t = torch.from_numpy(all_scores)
        cls_t = torch.from_numpy(all_labels)

        keep_all = []
        for c in cls_t.unique():
            mask = cls_t == c
            idxs = mask.nonzero(as_tuple=True)[0]
            nms_idx = nms(boxes_t[mask], scores_t[mask], iou_thr)
            keep_all.append(idxs[nms_idx])

        if not keep_all:
            return np.empty((0, 4)), np.empty(0), np.empty(0, dtype=int)

        keep = torch.cat(keep_all)
        keep = keep[torch.argsort(scores_t[keep], descending=True)]
        return boxes_t[keep].numpy(), scores_t[keep].numpy(), cls_t[keep].numpy().astype(int)
