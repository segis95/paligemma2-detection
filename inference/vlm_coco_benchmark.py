"""
Open-class detection on COCO val2017 with Gemma 4 and Qwen 3.5 / 3.8 / 4 on vLLM.

Example:
    python inference/vlm_coco_benchmark.py --model /models/gemma-4-31B-it \
        --images /coco/val2017 --output /runs --classes_per_call 80 10

Every point gets a folder <model>_t<image tokens>_classes_per_call_<n> with the same
files as the PaliGemma benchmark, so summarize_runs.py and compare_runs.py work on it.
Run the same command again to continue; a longer image list extends a finished run.
"""

import argparse
import contextlib
import io
import json
import subprocess
import sys
import time
from importlib.metadata import version
from pathlib import Path

import yaml
from PIL import Image

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from inference.vlm_protocol import (
    GEMMA,
    TokenSpans,
    build_prompt,
    family_of,
    nms,
    parse_answer,
    size_for_tokens,
    split_classes,
)


def git_commit():
    result = subprocess.run(
        ["git", "describe", "--always", "--dirty", "--abbrev=40"],
        cwd=REPO_ROOT,
        capture_output=True,
        text=True,
    )
    return result.stdout.strip() or None


def read_finished(folder: Path):
    """{image_id: line}. A line cut short by an interruption is ignored."""
    finished = {}
    for path in sorted(folder.glob("predictions_rank_*.jsonl")):
        for line in path.read_text().splitlines():
            with contextlib.suppress(json.JSONDecodeError):
                item = json.loads(line)
                finished[item["image_id"]] = item
    return finished


def save_or_check_config(config: dict, info: dict, folder: Path):
    path = folder / "run_config.json"
    if path.exists():
        saved = json.loads(path.read_text())
        changed = {k: (saved.get(k), v) for k, v in config.items() if saved.get(k) != v}
        if changed:
            sys.exit(
                f"{folder} holds a run with other settings (saved, requested): {changed}"
            )
        return
    temporary = path.with_suffix(".tmp" + info["shard"].replace("/", "_"))
    temporary.write_text(json.dumps(config | info, indent=2))
    temporary.replace(path)


class VLMDetector:
    def __init__(self, args):
        from vllm import LLM, SamplingParams

        self.args = args
        config = json.loads((Path(args.model) / "config.json").read_text())
        self.family = family_of(config["model_type"])
        processor = {}
        if self.family is GEMMA:
            processor["max_soft_tokens"] = args.image_tokens
        self.llm = LLM(
            model=str(args.model),
            dtype=args.dtype,
            seed=0,
            max_model_len=args.max_model_len,
            max_num_seqs=args.max_num_seqs,
            gpu_memory_utilization=args.gpu_memory,
            tensor_parallel_size=args.gpus,
            limit_mm_per_prompt={"image": 1, "video": 0}
            | ({"audio": 0} if self.family is GEMMA else {}),
            mm_processor_kwargs=processor or None,
            trust_remote_code=config["model_type"].startswith("qwen4"),
        )
        self.sampling = SamplingParams(
            temperature=0.0,
            max_tokens=args.max_tokens,
            logprobs=0,  # only the chosen token
            skip_special_tokens=False,  # the end of thinking is a special token
        )

    def prepare_image(self, image):
        """Gemma's processor scales to the token budget itself, Qwen's does not."""
        if self.family is GEMMA:
            return image
        size = size_for_tokens(*image.size, self.args.image_tokens)
        return image.resize(size, Image.Resampling.BICUBIC)

    def detect(self, images: list, calls: list[list[str]]):
        """Returns for each image the list of the answers to its calls."""
        messages = []
        for image in images:
            prepared = self.prepare_image(image)
            for classes in calls:
                prompt = build_prompt(self.family, classes, self.args.prompt)
                content = [
                    {"type": "image_pil", "image_pil": prepared},
                    {"type": "text", "text": prompt},
                ]
                messages.append([{"role": "user", "content": content}])
        outputs = self.llm.chat(
            messages,
            self.sampling,
            use_tqdm=False,
            chat_template_kwargs={"enable_thinking": self.args.thinking},
        )

        answers = []
        for i, output in enumerate(outputs):
            image, classes = images[i // len(calls)], calls[i % len(calls)]
            answer = output.outputs[0]
            chosen = [
                step[token] for token, step in zip(answer.token_ids, answer.logprobs)
            ]
            spans = TokenSpans(
                answer.text,
                [c.decoded_token or "" for c in chosen],
                [c.logprob for c in chosen],
            )
            # The stop token is counted but is not a part of the text.
            if not spans.aligned and answer.finish_reason == "stop":
                spans = TokenSpans(
                    answer.text,
                    [c.decoded_token or "" for c in chosen[:-1]],
                    [c.logprob for c in chosen[:-1]],
                )
            boxes, problems = parse_answer(
                answer.text, self.family, classes, image.size, spans
            )
            answers.append(
                {
                    "boxes": boxes,
                    "problems": problems,
                    "cut": answer.finish_reason != "stop",
                    "prompt_tokens": len(output.prompt_token_ids),
                    "tokens": len(answer.token_ids),
                    "text": answer.text,
                }
            )
        n = len(calls)
        return [answers[i : i + n] for i in range(0, len(answers), n)]


def to_predictions(image_id, answers, class_ids):
    """The order of the boxes is kept as order_score: earlier boxes score higher."""
    return [
        {
            "image_id": image_id,
            "file_name": f"{image_id:012d}.jpg",
            "category_id": class_ids[box["label"]],
            "bbox": box["bbox"],
            "score": box["score"] if box["score"] is not None else 0.5,
            "box_score": box["box_score"],
            "order_score": 1 / (1 + place),
        }
        for answer in answers
        for place, box in enumerate(answer["boxes"])
    ]


def summarize(lines: list[dict], seconds: float | None):
    """Health of a run: answers that failed, hit the limit or looped."""
    answers = [a for line in lines for a in line["answers"]]
    total = {k: sum(a["problems"][k] for a in answers) for k in answers[0]["problems"]}
    return {
        "answers": len(answers),
        "cut_answers": sum(a["cut"] for a in answers),
        **total,
        "prompt_tokens_per_answer": sum(a["prompt_tokens"] for a in answers)
        / len(answers),
        "tokens_per_answer": sum(a["tokens"] for a in answers) / len(answers),
        "seconds_per_image_last_start": seconds,
    }


def finish_run(folder: Path, images_ids, coco_gt, seconds):
    """Writes predictions, the same with order scores, metrics and health."""
    from inference.detection_metrics import evaluate_detections, format_metrics

    finished = read_finished(folder)
    lines = [finished[i] for i in images_ids]
    predictions = [p for line in lines for p in line["predictions"]]
    by_order = [p | {"score": p["order_score"]} for p in predictions]
    (folder / "all_predictions_order.json").write_text(json.dumps(by_order))
    (folder / "all_predictions.json").write_text(json.dumps(predictions))

    metrics = evaluate_detections(coco_gt, nms(predictions), images_ids)
    ordered = evaluate_detections(coco_gt, nms(by_order), images_ids)
    health = summarize(lines, seconds)
    result = metrics | {"mAP_by_order": ordered["mAP"], "health": health}
    # Written last: its presence means that the run is finished.
    (folder / "metrics.json").write_text(json.dumps(result, indent=2))
    print(f"\n{folder.name}\n{format_metrics(metrics)}")
    print(f" {'mAP by order':<16} = {ordered['mAP']:.3f}\n {health}", flush=True)


def run_point(detector, args, classes_per_call, images_ids, coco_gt):
    class_ids = {c["name"]: c["id"] for c in coco_gt.dataset["categories"]}
    names = yaml.safe_load((REPO_ROOT / "assets/coco_id2class.yaml").read_text())
    classes = [names["classes"][i] for i in range(len(names["classes"]))]
    if set(classes) != set(class_ids):
        sys.exit("Class names differ between the annotations and coco_id2class.yaml")
    calls = split_classes(classes, classes_per_call)

    name = f"{Path(args.model).name}_t{args.image_tokens}"
    name += "" if args.prompt == "uniform" else f"_{args.prompt}"
    name += "_thinking" if args.thinking else ""
    folder = Path(args.output) / f"{name}_classes_per_call_{classes_per_call}"
    folder.mkdir(parents=True, exist_ok=True)

    config = {
        "model": Path(args.model).name,
        "classes_per_call": classes_per_call,
        "image_tokens": args.image_tokens,
        "first_prompt": build_prompt(detector.family, calls[0], args.prompt),
        "thinking": args.thinking,
        "max_tokens": args.max_tokens,
        "temperature": 0.0,
        "dtype": args.dtype,
    }
    info = {p: version(p) for p in ("vllm", "torch", "transformers")}
    info |= {
        "git_commit": git_commit(),
        "shard": args.shard,
        "max_num_seqs": args.max_num_seqs,
        "gpus": args.gpus,
    }
    save_or_check_config(config, info, folder)

    finished = read_finished(folder)
    if set(finished) - set(images_ids):
        sys.exit(f"{folder} holds other images. A run can only be extended.")
    left = [i for i in images_ids if i not in finished]
    index, shards = map(int, args.shard.split("/"))
    mine = [i for i in left if images_ids.index(i) % shards == index]
    print(f"{folder.name}: {len(mine)} of {len(images_ids)} images to do", flush=True)

    if mine:
        (folder / "metrics.json").unlink(missing_ok=True)
    # vLLM batches by itself, a step only limits what is lost by an interruption.
    step = max(1, args.answers_per_step // len(calls))
    start = time.time()
    with open(folder / f"predictions_rank_{index}.jsonl", "a") as rank_file:
        if rank_file.tell():
            rank_file.write("\n")
        for i in range(0, len(mine), step):
            ids = mine[i : i + step]
            images = []
            for image_id in ids:
                with Image.open(Path(args.images) / f"{image_id:012d}.jpg") as image:
                    images.append(image.convert("RGB"))
            for image_id, answers in zip(ids, detector.detect(images, calls)):
                line = {
                    "image_id": image_id,
                    "predictions": to_predictions(image_id, answers, class_ids),
                    "answers": [
                        {k: v for k, v in a.items() if k != "boxes"} for a in answers
                    ],
                }
                rank_file.write(json.dumps(line) + "\n")
            rank_file.flush()
            done = i + len(ids)
            speed = (time.time() - start) / done
            print(
                f"{done}/{len(mine)} images, {speed:.2f} s per image, "
                f"{speed * (len(mine) - done) / 60:.0f} min left",
                flush=True,
            )

    if set(images_ids) <= set(read_finished(folder)):
        seconds = (time.time() - start) / len(mine) if mine else None
        finish_run(folder, images_ids, coco_gt, seconds)
    else:
        print("Other shards are not finished yet: the last one writes the metrics.")


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--model", required=True, help="local folder of the model")
    parser.add_argument("--images", required=True, help="folder with val2017 images")
    parser.add_argument("--output", required=True)
    parser.add_argument("--classes_per_call", type=int, nargs="+", default=[80])
    parser.add_argument("--images_ids", help="JSON list; default: all annotated images")
    parser.add_argument(
        "--image_tokens", type=int, default=1120, choices=(70, 140, 280, 560, 1120)
    )
    parser.add_argument("--prompt", default="uniform", choices=("uniform", "native"))
    parser.add_argument("--thinking", action="store_true")
    parser.add_argument("--max_tokens", type=int, default=4096)
    parser.add_argument("--max_model_len", type=int, default=8192)
    parser.add_argument("--max_num_seqs", type=int, default=64)
    parser.add_argument("--gpu_memory", type=float, default=0.9)
    parser.add_argument("--gpus", type=int, default=1, help="GPUs for one model")
    parser.add_argument("--dtype", default="auto")
    parser.add_argument("--answers_per_step", type=int, default=512)
    parser.add_argument("--shard", default="0/1", help="0/2 and 1/2: two processes")
    parser.add_argument(
        "--annotations", default=REPO_ROOT / "assets/instances_val2017.json"
    )
    return parser.parse_args()


def main():
    from pycocotools.coco import COCO

    args = parse_args()
    with contextlib.redirect_stdout(io.StringIO()):
        coco_gt = COCO(str(args.annotations))
    images_ids = sorted({a["image_id"] for a in coco_gt.dataset["annotations"]})
    if args.images_ids:
        wanted = set(json.loads(Path(args.images_ids).read_text()))
        if wanted - set(coco_gt.getImgIds()):
            sys.exit("The list has images that are not in COCO val2017")
        images_ids = sorted(wanted)

    detector = VLMDetector(args)
    for classes_per_call in args.classes_per_call:
        run_point(detector, args, classes_per_call, images_ids, coco_gt)


if __name__ == "__main__":
    main()
