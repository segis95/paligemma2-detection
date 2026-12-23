"""
Detection metrics on any set of COCO images.

- mAP, AR100: same definitions as in COCOeval
- precision, recall, F1: IoU 0.5, no score cutoff
  - micro: all the boxes are pooled, so frequent classes dominate
  - macro: F1 of each class, averaged over the classes present on the images

Boxes are matched once; metrics can then be calculated with any image weights,
which makes bootstrap cheap.
"""

import contextlib
import io

import numpy as np
from pycocotools.cocoeval import COCOeval

METRICS = (
    "mAP",
    "AR100",
    "precision",
    "recall",
    "micro_F1",
    "macro_F1",
    "boxes_per_image",
)
RECALL_THRESHOLDS = np.linspace(0, 1, 101)


class MatchedDetections:
    def __init__(self, coco_gt, predictions: list[dict], images_ids: list[int]):
        """predictions: benchmark format, after NMS. Other images are ignored."""
        self.images_ids = np.array(sorted(set(images_ids)))
        wanted = set(self.images_ids.tolist())
        # loadRes adds fields to what it is given
        predictions = [dict(p) for p in predictions if p["image_id"] in wanted]

        classes_number = len(coco_gt.getCatIds())
        self.gt_count = np.zeros((classes_number, len(self.images_ids)))
        image_pos, class_pos, scores, matched, ignored = [], [], [], [], []

        with contextlib.redirect_stdout(io.StringIO()):
            coco_pred = coco_gt.loadRes(predictions) if predictions else type(coco_gt)()
            coco_eval = COCOeval(coco_gt, coco_pred, iouType="bbox")
            coco_eval.params.imgIds = self.images_ids.tolist()
            coco_eval.params.areaRng = [[0, 1e10]]
            coco_eval.params.areaRngLbl = ["all"]
            coco_eval.params.maxDets = [100]
            coco_eval.evaluate()

        self.iou_number = len(coco_eval.params.iouThrs)
        for i, result in enumerate(coco_eval.evalImgs):  # classes, then images
            if result is None:
                continue
            class_, image = divmod(i, len(self.images_ids))
            self.gt_count[class_, image] = np.sum(np.array(result["gtIgnore"]) == 0)
            detections_number = len(result["dtScores"])
            image_pos += [image] * detections_number
            class_pos += [class_] * detections_number
            scores += result["dtScores"]
            matched.append(result["dtMatches"].T > 0)
            ignored.append(result["dtIgnore"].T.astype(bool))

        empty = np.zeros((0, self.iou_number), dtype=bool)
        matched = np.concatenate([empty, *matched])
        ignored = np.concatenate([empty, *ignored])
        class_pos = np.array(class_pos, dtype=int)
        # by class, then by score; ties keep the order of images, as in COCOeval
        order = np.lexsort((-np.array(scores, dtype=float), class_pos))

        self.image_pos = np.array(image_pos, dtype=int)[order]
        self.class_pos = class_pos[order]
        self.true_positive = (matched & ~ignored)[order]
        self.false_positive = (~matched & ~ignored)[order]
        self.class_borders = np.searchsorted(
            self.class_pos, np.arange(classes_number + 1)
        )

    def weights(self, images_ids):
        """Weights that select the given images."""
        return np.isin(self.images_ids, list(images_ids)).astype(float)

    def metrics(self, image_weights: np.ndarray | None = None):
        if image_weights is None:
            image_weights = np.ones(len(self.images_ids))

        detection_weights = image_weights[self.image_pos]
        gt = self.gt_count @ image_weights
        present = np.flatnonzero(gt > 0)

        average_precisions, max_recalls = [], []
        for class_ in present:
            detections = slice(*self.class_borders[class_ : class_ + 2])
            weights = detection_weights[detections]
            chosen = weights > 0
            weights = weights[chosen, None]
            tp = np.cumsum(weights * self.true_positive[detections][chosen], axis=0)
            fp = np.cumsum(weights * self.false_positive[detections][chosen], axis=0)
            if not len(tp):
                average_precisions.append(0.0)
                max_recalls.append(0.0)
                continue

            recall = tp / gt[class_]
            precision = tp / np.maximum(tp + fp, 1e-12)
            precision = np.maximum.accumulate(precision[::-1], axis=0)[::-1]
            interpolated = 0.0
            for iou in range(self.iou_number):
                points = np.searchsorted(recall[:, iou], RECALL_THRESHOLDS, side="left")
                interpolated += precision[points[points < len(precision)], iou].sum()
            average_precisions.append(
                interpolated / len(RECALL_THRESHOLDS) / self.iou_number
            )
            max_recalls.append(recall[-1].mean())

        def per_class(values):
            return np.bincount(self.class_pos, detection_weights * values, len(gt))

        tp = per_class(self.true_positive[:, 0])  # IoU 0.5
        fp = per_class(self.false_positive[:, 0])
        counted = tp.sum() + fp.sum()

        return {
            "mAP": float(np.mean(average_precisions)),
            "AR100": float(np.mean(max_recalls)),
            "precision": float(tp.sum() / counted) if counted else 0.0,
            "recall": float(tp.sum() / gt.sum()),
            "micro_F1": float(2 * tp.sum() / (counted + gt.sum())),
            "macro_F1": float(
                np.mean((2 * tp / np.maximum(tp + fp + gt, 1e-12))[present])
            ),
            "boxes_per_image": float(detection_weights.sum() / image_weights.sum()),
        }


def evaluate_detections(coco_gt, predictions: list[dict], images_ids: list[int]):
    metrics = MatchedDetections(coco_gt, predictions, images_ids).metrics()
    return {"images_number": len(set(images_ids)), **metrics}


def format_metrics(metrics: dict):
    lines = [f"Metrics on {metrics['images_number']} images (F1, P, R: IoU=0.50):"]
    lines += [f" {name:<16} = {metrics[name]:.3f}" for name in METRICS]
    return "\n".join(lines)
