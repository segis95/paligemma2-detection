"""
Compares any number of runs on the same images.

Prints the metrics of every run and its difference from the reference run.
The +- is the 95% margin of the difference: a smaller one is a tie.
If the reference covers all of COCO val2017, the last columns estimate the full result:

    reference on all images + (run - reference) on the sample

Example:
    python inference/summarize_runs.py --runs /path/to/runs/*448* \
        --images_ids assets/image_lists/val2017_500_seed0.json \
        --reference paligemma2-10b-mix-448_classes_per_call_10

A run is an output folder of the benchmark or a predictions JSON of a finished run.
"""

import argparse
import contextlib
import io
import json
import sys
from pathlib import Path

from pycocotools.coco import COCO

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from inference.compare_runs import bootstrap_margin, load_predictions
from inference.detection_metrics import MatchedDetections

DIFFERENCES = ("mAP", "macro_F1")


def run_name(path):
    """Folder name, or file name with .json: old and new runs differ by it."""
    return Path(path).name


def processed_images(path):
    """Images the run covers, including the ones without detections; None: unknown."""
    path = Path(path)
    if not path.is_dir():
        return None
    images_ids = set()
    for rank_file in path.glob("predictions_rank_*.jsonl"):
        for line in rank_file.read_text().splitlines():
            with contextlib.suppress(json.JSONDecodeError):
                images_ids.add(json.loads(line)["image_id"])
    return images_ids


def load_run(path):
    path = Path(path)
    return load_predictions(path / "all_predictions.json" if path.is_dir() else path)


def is_full(path, predictions, annotated_ids):
    images_ids = processed_images(path)
    if images_ids is not None:
        return annotated_ids <= images_ids
    # A predictions file does not list images without detections.
    found = {p["image_id"] for p in predictions} & annotated_ids
    return len(found) > 0.5 * len(annotated_ids)


def load_annotations(path):
    with contextlib.redirect_stdout(io.StringIO()):
        coco_gt = COCO(str(path))
    return coco_gt, {a["image_id"] for a in coco_gt.dataset["annotations"]}


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--runs", nargs="+", required=True)
    parser.add_argument("--images_ids", help="JSON list; default: all annotated images")
    parser.add_argument("--reference", help="name of one of the runs")
    parser.add_argument(
        "--annotations", default=REPO_ROOT / "assets/instances_val2017.json"
    )
    parser.add_argument("--draws", type=int, default=200, help="bootstrap draws")
    args = parser.parse_args()

    coco_gt, annotated_ids = load_annotations(args.annotations)
    images_ids = annotated_ids
    if args.images_ids:
        images_ids = set(json.loads(Path(args.images_ids).read_text()))

    runs, full = {}, {}
    for path in args.runs:
        name = run_name(path)
        finished = not Path(path).is_dir() or (Path(path) / "metrics.json").exists()
        covered = processed_images(path)
        if not finished or (covered is not None and not images_ids <= covered):
            print(f"Skipped, not finished on these images: {name}", file=sys.stderr)
            continue
        predictions = load_run(path)
        runs[name] = MatchedDetections(coco_gt, predictions, images_ids)
        if name == args.reference and is_full(path, predictions, annotated_ids):
            full = MatchedDetections(coco_gt, predictions, annotated_ids).metrics()
    if args.reference and args.reference not in runs:
        sys.exit(f"No finished run {args.reference}, there are: {', '.join(runs)}")

    # On all the images the full result is known, there is nothing to estimate.
    has_estimate = bool(full) and images_ids != annotated_ids
    columns = ["mAP", "P", "R", "micro F1", "macro F1", "boxes"]
    if args.reference:
        columns += [f"{name} - reference" for name in DIFFERENCES]
        if has_estimate:
            columns += [f"{name}, full (estimate)" for name in DIFFERENCES]
    print(f"{len(images_ids)} images\n\n| run | {' | '.join(columns)} |")
    print("|---" * (len(columns) + 1) + "|")

    reference = runs.get(args.reference)
    for name, run in runs.items():
        metrics = run.metrics()
        row = [
            f"{metrics[key]:.3f}"
            for key in ("mAP", "precision", "recall", "micro_F1", "macro_F1")
        ]
        row.append(f"{metrics['boxes_per_image']:.1f}")
        if reference is run:
            row += ["reference"] * len(DIFFERENCES)
            if has_estimate:
                row += [f"{full[key]:.3f} (measured)" for key in DIFFERENCES]
        elif reference:
            margins = bootstrap_margin(reference, run, args.draws)
            base = reference.metrics()
            changes = {key: metrics[key] - base[key] for key in DIFFERENCES}
            row += [f"{changes[key]:+.3f} ± {margins[key]:.3f}" for key in DIFFERENCES]
            if has_estimate:
                row += [
                    f"{full[key] + changes[key]:.3f} ± {margins[key]:.3f}"
                    for key in DIFFERENCES
                ]
        print(f"| {name} | {' | '.join(row)} |", flush=True)


if __name__ == "__main__":
    main()
