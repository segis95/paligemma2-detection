"""
Extends finished runs from the 4,952 annotated images of COCO val2017 to all 5,000.

Takes the runs from assets/runs_to_complete.csv, which goes from the lightest model to
the heaviest; --reverse starts from the heaviest. Every run is copied to --output and
only the 48 missing images are processed, with the settings saved in its run_config.json.
The originals are not changed. Start again to continue: completed runs are skipped.

Example:
    python inference/complete_runs.py --originals /runs /runs_vlm_4952 --output /runs_5000 \
        --models /models --images /coco/val2017 --reverse
"""

import argparse
import csv
import itertools
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
RUNS = REPO_ROOT / "assets/runs_to_complete.csv"
ANNOTATIONS = REPO_ROOT / "assets/instances_val2017.json"
ALL_IMAGES = REPO_ROOT / "assets/image_lists/val2017_all_5000.json"
OLD, ALL = 4952, 5000


def read_lines(folder: Path):
    """{image_id: line}. Cut lines are ignored, as in the benchmarks."""
    lines = {}
    for path in sorted(folder.glob("predictions_rank_*.jsonl")):
        for text in path.read_text().splitlines():
            try:
                item = json.loads(text)
            except json.JSONDecodeError:
                continue
            lines[item["image_id"]] = item
    return lines


def images_number(folder: Path):
    path = folder / "metrics.json"
    return json.loads(path.read_text())["images_number"] if path.exists() else None


def find_originals(roots):
    """{run name: folder} of the runs finished on the annotated images."""
    found = {}
    for root in roots:
        for config in sorted(Path(root).rglob("run_config.json")):
            if images_number(config.parent) == OLD:
                found.setdefault(config.parent.name, config.parent)
    return found


def find_model(name: str, args):
    for folder in args.models:
        if (Path(folder) / name / "config.json").exists():
            return Path(folder) / name
    return None


def prepare(row, original: Path, args):
    """Copies the run and adapts what may differ on this machine."""
    folder = Path(args.output) / row["run"]
    if not folder.exists():
        temporary = folder.with_name(folder.name + ".copying")
        shutil.rmtree(temporary, ignore_errors=True)
        shutil.copytree(original, temporary)
        temporary.rename(folder)
    if row["benchmark"] == "paligemma":
        path = folder / "run_config.json"
        config = json.loads(path.read_text())
        source = json.loads((original / "run_config.json").read_text())
        used = {
            "model_path": str(find_model(row["model"], args)),
            "batch_size": min(source["batch_size"], args.batch_size or 10**6),
        }
        # the settings of the first 4,952 images stay on record
        before = {k: source[k] for k in used if source[k] != used[k]}
        if before:
            config |= used | {"first_4952_images": before}
            path.write_text(json.dumps(config, indent=2))
    return folder


def commands(rows, args):
    """One command per PaliGemma run, one per model and prompt for the others."""
    first = rows[0]
    model = find_model(first["model"], args)
    folders = [Path(args.output) / row["run"] for row in rows]
    configs = [json.loads((f / "run_config.json").read_text()) for f in folders]
    if first["benchmark"] == "paligemma":
        for row, folder, config in zip(rows, folders, configs):
            yield [
                args.paligemma_python,
                "inference/paligemma_coco_benchmark.py",
                f"model.path={model}",
                f"generation.batch_size={config['batch_size']}",
                f"coco.classes_per_call={row['classes_per_call']}",
                f"coco.path_to_images={args.images}",
                f"coco.json_annotations={ANNOTATIONS}",
                f"coco.images_ids_file={ALL_IMAGES}",
                f"output.predictions_folder={folder}",
            ]
        return

    config = configs[0]
    two_gpus = first["gpus"] != "1"
    # fmt: off
    command = [
        args.vlm_python,
        args.two_gpu_script if two_gpus and args.two_gpu_script
        else "inference/vlm_coco_benchmark.py",
        "--model", model, "--images", args.images, "--images_ids", ALL_IMAGES,
        "--output", args.output,
        "--classes_per_call", *(row["classes_per_call"] for row in rows),
        "--prompt", first["prompt"],
        "--image_tokens", config["image_tokens"],
        "--max_tokens", config["max_tokens"],
        "--max_model_len", first["max_model_len"],
        "--max_num_seqs", min(config["max_num_seqs"], args.max_num_seqs or 10**6),
        "--dtype", config["dtype"],
        "--gpus", first["gpus"],
        "--gpu_memory", args.gpu_memory,
    ]
    # fmt: on
    yield command + (["--thinking"] if first["thinking"] else [])


def check(row, original: Path, args):
    """Returns what is wrong with a run; packs the new images if nothing is."""
    folder = Path(args.output) / row["run"]
    old, new = read_lines(original), read_lines(folder)
    added = sorted(set(new) - set(old))
    if len(old) != OLD or len(new) != ALL or len(added) != ALL - OLD:
        return f"{len(new)} images, {len(added)} of them new"
    if any(new[image_id] != line for image_id, line in old.items()):
        return "the old predictions changed"
    if images_number(folder) != ALL:
        return "no metrics on 5,000 images"
    pack = Path(args.output) / "extra48" / row["run"]
    pack.mkdir(parents=True, exist_ok=True)
    lines = [json.dumps(new[image_id]) + "\n" for image_id in added]
    (pack / "extra48.jsonl").write_text("".join(lines))
    for name in ("metrics.json", "run_config.json"):
        shutil.copyfile(folder / name, pack / name)
    return None


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--originals", nargs="+", required=True, help="finished runs")
    parser.add_argument("--output", required=True, help="new folder for the copies")
    parser.add_argument("--models", nargs="+", required=True, help="their folders")
    parser.add_argument("--images", required=True, help="folder with val2017 images")
    parser.add_argument("--reverse", action="store_true", help="heaviest model first")
    parser.add_argument("--min_gb", type=float, default=0, help="skip lighter models")
    parser.add_argument(
        "--max_gb", type=float, default=1000, help="skip heavier models"
    )
    parser.add_argument(
        "--paligemma_python", default=sys.executable, help="its environment"
    )
    parser.add_argument("--vlm_python", default=sys.executable, help="its environment")
    parser.add_argument("--two_gpu_script", help="own benchmark script for two GPUs")
    parser.add_argument(
        "--batch_size", type=int, help="PaliGemma: limit for a small GPU"
    )
    parser.add_argument("--max_num_seqs", type=int, help="vLLM: limit for a small GPU")
    parser.add_argument("--gpu_memory", type=float, default=0.9)
    parser.add_argument("--dry_run", action="store_true", help="only show the list")
    args = parser.parse_args()
    # the benchmarks are started from the repo root
    for name in ("output", "images", "two_gpu_script"):
        if getattr(args, name):
            setattr(args, name, str(Path(getattr(args, name)).resolve()))
    args.models = [str(Path(folder).resolve()) for folder in args.models]
    return args


def main():
    args = parse_args()
    with open(RUNS) as f:
        rows = list(csv.DictReader(f))
    rows = [r for r in rows if args.min_gb <= float(r["memory_gb"]) <= args.max_gb]
    if args.reverse:
        rows.reverse()
    originals = find_originals(args.originals)

    todo, skipped = [], {}
    for row in rows:
        if images_number(Path(args.output) / row["run"]) == ALL:
            state = "done"
        elif row["run"] not in originals:
            state = skipped[row["run"]] = "no original run"
        elif find_model(row["model"], args) is None:
            state = skipped[row["run"]] = "no model"
        else:
            state = "to do"
            todo.append(row)
        print(f"{row['order']:>3} {row['memory_gb']:>6} GB  {row['run']}: {state}")
    print(f"{len(todo)} to do, {len(skipped)} cannot be run here", flush=True)
    if args.dry_run:
        return

    failed = {}
    keys = ("model", "prompt", "thinking")
    for _, group in itertools.groupby(todo, lambda row: [row[k] for k in keys]):
        group = list(group)
        for row in group:
            prepare(row, originals[row["run"]], args)
        for command in commands(group, args):
            print("\n$", *command, flush=True)
            tools = f"{Path(command[0]).parent}{os.pathsep}{os.environ['PATH']}"
            subprocess.run(
                [str(part) for part in command],
                cwd=REPO_ROOT,
                env=os.environ | {"PATH": tools},
            )
        for row in group:
            problem = check(row, originals[row["run"]], args)
            print(f"{row['run']}: {problem or 'completed'}", flush=True)
            if problem:
                failed[row["run"]] = problem

    print(f"\n{len(todo) - len(failed)} completed, {len(failed)} failed")
    for name, problem in failed.items():
        print(f"  {name}: {problem}")
    sys.exit(bool(failed))


if __name__ == "__main__":
    main()
