"""
Compares two runs on the same images and projects the new one to the full COCO val2017.

A few hundred images give a biased mAP (it is higher on small samples) and may favour
one of the models. The change between two runs on the same images is much more reliable,
so if the old run covers all the images, the new full result is estimated as

    old on all images + (new - old) on the sample

Example:
    python inference/compare_runs.py \
        --annotations assets/instances_val2017.json \
        --images_ids assets/image_lists/val2017_500_seed0.json \
        --old assets/predictions/paligemma2-3b-pt-448_classes_per_call_1.json \
        --new /path/to/predictions/all_predictions.json
"""

import argparse
import contextlib
import io
import json
import sys
from pathlib import Path

import numpy as np
from pycocotools.coco import COCO

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from inference.detection_metrics import METRICS, MatchedDetections


def bootstrap_margin(old, new, draws: int, seed: int = 0):
    """
    95% margin of new - old, resampling the same images for both runs.
    The spread is used, not the quantiles: mAP itself shifts on resampled images.
    """
    rng = np.random.default_rng(seed)
    images_number = len(new.images_ids)
    changes = []
    for _ in range(draws):
        weights = np.bincount(
            rng.integers(images_number, size=images_number), minlength=images_number
        ).astype(float)
        old_metrics, new_metrics = old.metrics(weights), new.metrics(weights)
        changes.append([new_metrics[name] - old_metrics[name] for name in METRICS])

    return dict(zip(METRICS, (1.96 * np.std(changes, axis=0)).tolist()))


def compare(coco_gt, old_predictions, new_predictions, images_ids, draws=500):
    """Images outside images_ids are ignored: any of the runs may cover more."""
    sample = set(images_ids)
    old_sample = MatchedDetections(coco_gt, old_predictions, images_ids)
    new_sample = MatchedDetections(coco_gt, new_predictions, images_ids)
    old_metrics, new_metrics = old_sample.metrics(), new_sample.metrics()
    margins = bootstrap_margin(old_sample, new_sample, draws)

    # Images without a single detection are absent from the predictions file,
    # so a full run is recognised by covering most of the annotated images.
    annotated_ids = {a["image_id"] for a in coco_gt.dataset["annotations"]}
    old_ids = {p["image_id"] for p in old_predictions}
    old_is_full = len(old_ids & annotated_ids) > 0.5 * len(annotated_ids)
    old_full = None
    if old_is_full and len(sample) < len(annotated_ids):
        old_full = MatchedDetections(coco_gt, old_predictions, annotated_ids).metrics()

    report = {}
    for name in METRICS:
        change = new_metrics[name] - old_metrics[name]
        margin = margins[name]
        report[name] = {
            "old_sample": old_metrics[name],
            "new_sample": new_metrics[name],
            "change": change,
            "change_95": [change - margin, change + margin],
        }
        if old_full:
            report[name]["old_full"] = old_full[name]
            report[name]["new_full_projected"] = old_full[name] + change
            report[name]["new_full_projected_95"] = [
                old_full[name] + change - margin,
                old_full[name] + change + margin,
            ]

    return report


def format_report(report: dict, images_number: int):
    has_full = "old_full" in report["mAP"]
    header = f"{'':<16}{'old':>8}{'new':>8}{'change (95%)':>27}"
    if has_full:
        header += f"{'old, full':>11}{'new, full, projected (95%)':>28}"
    lines = [f"Same {images_number} images for both runs", header]
    for name, r in report.items():
        low, high = r["change_95"]
        line = f"{name:<16}{r['old_sample']:>8.3f}{r['new_sample']:>8.3f}"
        line += f"{r['change']:>+9.3f} ({low:+.3f}, {high:+.3f})"
        if has_full:
            low, high = r["new_full_projected_95"]
            line += f"{r['old_full']:>11.3f}"
            line += f"{r['new_full_projected']:>12.3f} ({low:.3f}, {high:.3f})"
        lines.append(line)
    return "\n".join(lines)


def load_predictions(path, conf_threshold=0.001, iou_threshold=0.7):
    # imported here: needs torch, the rest of this file does not
    from inference.paligemma_coco_benchmark import PaliGemmaCocoPredictor

    return PaliGemmaCocoPredictor._appply_nms_benchmark_format(
        path,
        lambda detections: PaliGemmaCocoPredictor.apply_nms_to_predictions(
            detections, iou_threshold=iou_threshold, conf_threshold=conf_threshold
        ),
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--annotations", required=True)
    parser.add_argument("--images_ids", required=True, help="JSON list of image ids")
    parser.add_argument("--old", required=True, help="predictions JSON, before NMS")
    parser.add_argument("--new", required=True, help="predictions JSON, before NMS")
    parser.add_argument("--draws", type=int, default=500, help="bootstrap draws")
    parser.add_argument("--save", help="where to save the report as JSON")
    args = parser.parse_args()

    with contextlib.redirect_stdout(io.StringIO()):
        coco_gt = COCO(args.annotations)
    images_ids = json.loads(Path(args.images_ids).read_text())
    report = compare(
        coco_gt,
        load_predictions(args.old),
        load_predictions(args.new),
        images_ids,
        args.draws,
    )
    print(format_report(report, len(images_ids)))
    if args.save:
        Path(args.save).write_text(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
