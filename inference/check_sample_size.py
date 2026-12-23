"""
Shows how far results on 500 or 1000 images are from the full COCO val2017.

Needs at least two finished full runs. Draws many random sets of images and compares
the difference between two runs on them with the same difference on all the images.
"margin" is the error that 95% of the sets do not exceed: on that many images,
a difference between two runs below it is a tie.

Example:
    python inference/check_sample_size.py --runs \
        /path/to/runs/paligemma2-10b-mix-448_classes_per_call_10 \
        /path/to/runs/paligemma2-10b-pt-448_classes_per_call_10
"""

import argparse
import itertools
import json
import sys
from pathlib import Path

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from inference.detection_metrics import MatchedDetections
from inference.summarize_runs import is_full, load_annotations, load_run, run_name

METRICS = ("mAP", "macro_F1", "micro_F1")
IMAGE_LISTS = {
    size: REPO_ROOT / f"assets/image_lists/val2017_{size}_seed0.json"
    for size in (500, 1000)
}


def values(run, weights=None):
    metrics = run.metrics(weights)
    return np.array([metrics[name] for name in METRICS])


def sample_values(runs, size, draws, seed=0):
    """Metrics of all the runs on the same random sets: (draws, runs, metrics)."""
    rng = np.random.default_rng(seed)
    images_number = len(runs[0].images_ids)
    result = []
    for _ in range(draws):
        weights = np.zeros(images_number)
        weights[rng.choice(images_number, size, replace=False)] = 1
        result.append([values(run, weights) for run in runs])
    return np.array(result)


def difference_errors(sampled, full, a, b):
    """Returns 95% margin and the share of sets with the right winner, per metric."""
    true = full[a] - full[b]
    found = sampled[:, a] - sampled[:, b]
    margin = np.quantile(np.abs(found - true), 0.95, axis=0)
    right_winner = np.mean(np.sign(found) == np.sign(true), axis=0)
    return true, margin, right_winner


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--runs", nargs="+", required=True, help="full runs, 2 or more")
    parser.add_argument("--sizes", type=int, nargs="+", default=[500, 1000])
    parser.add_argument("--draws", type=int, default=200)
    parser.add_argument(
        "--annotations", default=REPO_ROOT / "assets/instances_val2017.json"
    )
    args = parser.parse_args()
    if len(args.runs) < 2:
        sys.exit("At least two full runs are needed.")

    coco_gt, annotated_ids = load_annotations(args.annotations)
    names, runs = [], []
    for path in args.runs:
        predictions = load_run(path)
        if not is_full(path, predictions, annotated_ids):
            sys.exit(f"Not a full run: {path}")
        names.append(run_name(path))
        runs.append(MatchedDetections(coco_gt, predictions, annotated_ids))

    full = np.array([values(run) for run in runs])
    print("All images")
    for i, name in enumerate(names):
        row = ", ".join(f"{m} {v:.3f}" for m, v in zip(METRICS, full[i]))
        print(f"  [{i + 1}] {name}: {row}")

    for size in args.sizes:
        sampled = sample_values(runs, size, args.draws)
        fixed = None
        if size in IMAGE_LISTS:
            images_ids = json.loads(IMAGE_LISTS[size].read_text())
            fixed = np.array([values(run, run.weights(images_ids)) for run in runs])

        print(f"\n{size} images, {args.draws} random sets")
        header = f"{'':<18}{'all images':>11}{'margin':>8}{'right winner':>14}"
        print(header + f"{'our list':>10}{'its error':>11}")
        largest = np.zeros(len(METRICS))
        for a, b in itertools.combinations(range(len(runs)), 2):
            true, margin, winner = difference_errors(sampled, full, a, b)
            largest = np.maximum(largest, margin)
            for i, metric in enumerate(METRICS):
                line = f"[{a + 1}]-[{b + 1}] {metric:<10}{true[i]:>+11.3f}"
                line += f"{margin[i]:>8.3f}{winner[i]:>14.0%}"
                if fixed is not None:
                    found = fixed[a, i] - fixed[b, i]
                    line += f"{found:>+10.3f}{found - true[i]:>+11.3f}"
                print(line)
        summary = ", ".join(f"{m} {v:.3f}" for m, v in zip(METRICS, largest))
        print(f"Largest margin on {size} images: {summary}", flush=True)


if __name__ == "__main__":
    main()
