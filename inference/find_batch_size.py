"""
Finds the largest batch size that fits into GPU memory and measures the speed.
Uses one GPU.

1. For each batch size runs the most expensive batch possible: all 80 classes in the
   prompt and max_new_tokens generated for every prompt. Stops when memory runs out.
2. With the chosen batch size measures real seconds per image for each classes_per_call.

Example:
    python inference/find_batch_size.py --model /path/to/paligemma2-10b-pt-448 \
        --images /path/to/val2017 --classes_per_call 1 4 10 20 40 80
"""

import argparse
import gc
import json
import math
import sys
import time
from pathlib import Path

import torch
from accelerate import PartialState
from PIL import Image

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from inference.paligemma_coco_benchmark import PaliGemmaCocoPredictor

CLASSES_NUMBER = 80


def load_images(folder, images_ids, number):
    images = []
    for image_id in images_ids[:number]:
        with Image.open(Path(folder) / f"{image_id:012d}.jpg") as image:
            images.append(image.convert("RGB"))
    return images


def timed(function, *args):
    torch.cuda.synchronize()
    start = time.perf_counter()
    function(*args)
    torch.cuda.synchronize()
    return time.perf_counter() - start


def find_batch_size(predictor, images, batch_sizes, max_memory_share):
    """Returns the largest batch size whose peak memory is within the limit."""
    total = torch.cuda.get_device_properties(0).total_memory
    generation_config = predictor.model.generation_config
    generation_config.min_new_tokens = predictor.max_new_tokens
    predictor.classes_per_call = CLASSES_NUMBER  # one prompt per image
    best = None

    print(f"\n{'batch':>6}{'peak, GB':>10}{'of GPU':>8}{'s/prompt':>10}")
    for batch_size in sorted(batch_sizes):
        predictor.batch_size = batch_size
        batch = [images[i % len(images)] for i in range(batch_size)]
        gc.collect()
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()
        try:
            seconds = timed(predictor.detect_batch, batch, predictor.coco_classes)
        except torch.cuda.OutOfMemoryError:
            print(f"{batch_size:>6}   out of memory")
            break
        peak = torch.cuda.max_memory_reserved()
        print(
            f"{batch_size:>6}{peak / 1e9:>10.1f}{peak / total:>8.0%}"
            f"{seconds / batch_size:>10.2f}",
            flush=True,
        )
        if peak > max_memory_share * total:
            break
        best = batch_size

    generation_config.min_new_tokens = None
    gc.collect()
    torch.cuda.empty_cache()
    return best


def measure_speed(predictor, images, classes_per_call, batch_size):
    """Returns seconds per image for a real run."""
    predictor.classes_per_call = classes_per_call
    predictor.batch_size = batch_size
    prompts_per_image = math.ceil(CLASSES_NUMBER / classes_per_call)
    images_per_step = max(1, batch_size // prompts_per_image)
    steps = math.ceil(4 / images_per_step)  # at least 4 images
    images = images[: images_per_step * steps]
    seconds = sum(
        timed(
            predictor.detect_batch,
            images[i : i + images_per_step],
            predictor.coco_classes,
        )
        for i in range(0, len(images), images_per_step)
    )
    return seconds / len(images)


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--model", required=True)
    parser.add_argument("--images", required=True, help="folder with val2017 images")
    parser.add_argument(
        "--batch_sizes", type=int, nargs="+", default=[8, 16, 20, 40, 80, 160]
    )
    parser.add_argument("--classes_per_call", type=int, nargs="+", default=[1, 10, 80])
    parser.add_argument("--max_new_tokens", type=int, default=256)
    parser.add_argument("--max_memory_share", type=float, default=0.9)
    args = parser.parse_args()

    images_list = REPO_ROOT / "assets/image_lists/val2017_500_seed0.json"
    images = load_images(
        args.images, json.loads(images_list.read_text()), max(args.batch_sizes)
    )
    predictor = PaliGemmaCocoPredictor(
        Path(args.model), PartialState(), max_new_tokens=args.max_new_tokens
    )
    predictor.detect_batch(images[:1], predictor.coco_classes)  # warm-up

    batch_size = find_batch_size(
        predictor, images, args.batch_sizes, args.max_memory_share
    )
    if batch_size is None:
        sys.exit("Even the smallest batch does not fit, pass smaller --batch_sizes.")
    print(f"\nBATCH_SIZE={batch_size} for {Path(args.model).name}")

    print(f"\n{'classes':>8}{'prompts':>9}{'s/image':>9}", end="")
    print("".join(f"{f'h, {n}':>9}" for n in (500, 1000, 4952)))
    for classes_per_call in args.classes_per_call:
        seconds = measure_speed(predictor, images, classes_per_call, batch_size)
        prompts = math.ceil(CLASSES_NUMBER / classes_per_call)
        print(f"{classes_per_call:>8}{prompts:>9}{seconds:>9.2f}", end="")
        print(
            "".join(f"{seconds * n / 3600:>9.2f}" for n in (500, 1000, 4952)),
            flush=True,
        )


if __name__ == "__main__":
    main()
