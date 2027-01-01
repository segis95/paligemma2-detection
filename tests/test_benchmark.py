"""Run from the repo root: python -m unittest discover tests"""

import contextlib
import io
import json
import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch
from accelerate import PartialState
from PIL import Image
from pycocotools.coco import COCO
from pycocotools.cocoeval import COCOeval
from transformers import BatchFeature

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))

from inference.check_sample_size import difference_errors, sample_values, values
from inference.compare_runs import compare
from inference.detection_metrics import MatchedDetections, evaluate_detections
from inference.paligemma_coco_benchmark import PaliGemmaCocoPredictor

SIZES = {1: (100, 100), 2: (200, 50), 3: (64, 128), 4: (100, 100)}


TWO_RANKS_SCRIPT = f"""
import sys
sys.path[:0] = [{str(REPO_ROOT)!r}, {str(REPO_ROOT / "tests")!r}]
from accelerate import PartialState
from test_benchmark import make_predictor
images, annotations, output = sys.argv[1:]
predictor = make_predictor()
assert PartialState().num_processes == 2, PartialState()
predictor.process_directory(images, annotations, predictions_folder=output)
"""


def quiet(function, *args, **kwargs):
    with contextlib.redirect_stdout(io.StringIO()):
        return function(*args, **kwargs)


def make_coco(images_number=60, classes_number=5, seed=0):
    """Random annotations and imperfect predictions for them."""
    rng = np.random.default_rng(seed)
    annotations, predictions = [], []
    for image_id in range(1, images_number + 1):
        for _ in range(rng.integers(1, 6)):
            box = [*rng.uniform(0, 300, 2), *rng.uniform(20, 200, 2)]
            category = int(rng.integers(1, classes_number + 1))
            annotations.append(
                {
                    "id": len(annotations) + 1,
                    "image_id": image_id,
                    "category_id": category,
                    "bbox": box,
                    "area": box[2] * box[3],
                    "iscrowd": int(rng.random() < 0.05),
                }
            )
            for _ in range(rng.integers(0, 3)):
                right_class = rng.random() < 0.8
                predictions.append(
                    {
                        "image_id": image_id,
                        "category_id": category if right_class else 1,
                        "bbox": (np.array(box) + rng.normal(0, 8, 4)).tolist(),
                        "score": float(rng.choice([1.0, rng.random()])),
                    }
                )
    coco = COCO()
    coco.dataset = {
        "info": {},
        "images": [
            {"id": i, "width": 640, "height": 640} for i in range(1, images_number + 1)
        ],
        "categories": [{"id": c, "name": str(c)} for c in range(1, classes_number + 1)],
        "annotations": annotations,
    }
    quiet(coco.createIndex)
    return coco, predictions


class FakePredictor(PaliGemmaCocoPredictor):
    """Finds one box per prompt; its class is the first one in the prompt."""

    failing_sizes = ()

    def _load_model(self, model_path, use_flash_attention=False):
        self.batches = []
        return None, None

    def _execute_batch(self, batch_images, batch_prompts, original_image_shapes):
        self.batches.append(len(batch_images))
        if any(image.size in self.failing_sizes for image in batch_images):
            raise RuntimeError("out of memory")
        assert [image.size for image in batch_images] == original_image_shapes
        return [
            [
                [
                    0.0,
                    0.0,
                    h / 2,
                    w / 2,
                    0.9,
                    prompt.removeprefix("<image>detect ").split(" ; ")[0],
                ]
            ]
            for prompt, (w, h) in zip(batch_prompts, original_image_shapes)
        ]


def make_predictor(cls=FakePredictor, **kwargs):
    kwargs = {"classes_per_call": 40, "batch_size": 6} | kwargs
    return cls(Path("model"), PartialState(cpu=True), **kwargs)


class PromptTest(unittest.TestCase):
    def test_prompt_has_no_newline(self):
        prompt = PaliGemmaCocoPredictor._build_prompt(["cat", "dog"])
        self.assertEqual(prompt, "<image>detect cat ; dog")

    def run_model(self, last_token):
        """The model outputs a box of a cat; every token has its own probability."""
        words = ["<loc0000>", "<loc0000>", "<loc0512>", "<loc1023>", " cat", ""]
        chosen = [0.5, 0.6, 0.7, 0.8, 0.9, 1.0]
        prompt_ids = torch.tensor([[2, last_token]] * 2)

        def generate(input_ids, logits_processor, output_scores, **_):
            self.assertFalse(output_scores)
            for token, p in enumerate(chosen):
                rest = (1 - p) / len(words)
                scores = torch.full((2, len(words) + 1), max(rest, 1e-9)).log()
                scores[:, token] = np.log(p)
                logits_processor(input_ids, scores)
            new = torch.arange(len(words), device=input_ids.device).repeat(2, 1)
            return SimpleNamespace(sequences=torch.cat([input_ids, new], dim=1))

        class Processor:
            def __call__(self, **_):
                return BatchFeature({"input_ids": prompt_ids})

            def decode(self, tokens, skip_special_tokens):
                return "".join(words[t] for t in tokens)

        predictor = make_predictor()
        predictor.processor = Processor()
        predictor.model = SimpleNamespace(generate=generate)
        return PaliGemmaCocoPredictor._execute_batch(
            predictor, [None] * 2, ["", ""], [(100, 200), (1024, 1024)]
        )

    def test_scores_from_full_distributions(self):
        """The Gradio demo passes a distribution for every token."""
        words = ["<loc0000>", "<loc0000>", "<loc0512>", "<loc0512>", " cat"]
        predictor = make_predictor()
        predictor.processor = SimpleNamespace(
            decode=lambda tokens, skip_special_tokens: "".join(words[t] for t in tokens)
        )
        chosen = np.array([0.5, 0.6, 0.7, 0.8, 0.9])
        args = list(range(len(words))), np.diag(chosen), (100, 100)
        expected = [[0.0, 0.0, 50.0, 50.0, 0.9, "cat"]]
        self.assertEqual(predictor._parse_predictions(*args), expected)
        self.assertEqual(
            predictor._parse_predictions(args[0], chosen, args[2]), expected
        )

    def test_double_newline_is_rejected(self):
        with self.assertRaisesRegex(ValueError, "single newline"):
            self.run_model(last_token=109)

    def test_boxes_and_scores(self):
        first, second = self.run_model(last_token=108)
        y1, x1, y2, x2, score, label = first[0]
        self.assertEqual((y1, x1, y2, label), (0, 0, 100, "cat"))
        self.assertAlmostEqual(x2, 100 * 1023 / 1024)
        self.assertAlmostEqual(score, 0.9 / (0.9 + 6 * 0.1 / 6), places=4)
        self.assertEqual(second[0][2], 512)  # scaled to the size of its own image


class RunTest(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.root = Path(folder.name)
        self.output = self.root / "predictions"
        self.annotations = self.root / "annotations.json"
        annotations = []
        for image_id, size in SIZES.items():
            Image.new("L", size).save(self.root / f"{image_id:012d}.jpg")  # grayscale
            w, h = size
            annotations.append(
                {
                    "id": image_id,
                    "image_id": image_id,
                    "category_id": 1,
                    "bbox": [0, 0, w / 2, h / 2],
                    "area": w * h / 4,
                    "iscrowd": 0,
                }
            )
        dataset = {
            "info": {},
            "images": [
                {"id": i, "width": s[0], "height": s[1]} for i, s in SIZES.items()
            ],
            "categories": [{"id": 1, "name": "person"}],
            "annotations": annotations,
        }
        self.annotations.write_text(json.dumps(dataset))

    def run_benchmark(self, predictor, **kwargs):
        quiet(
            predictor.process_directory,
            self.root,
            self.annotations,
            predictions_folder=self.output,
            **kwargs,
        )
        return json.loads((self.output / "metrics.json").read_text())

    def test_batches_span_images(self):
        predictor = make_predictor()  # 2 prompts per image, 6 per batch
        metrics = self.run_benchmark(predictor)
        self.assertEqual(predictor.batches, [6, 2])
        self.assertEqual(metrics["images_number"], 4)
        self.assertAlmostEqual(metrics["mAP"], 1.0)
        self.assertEqual(
            metrics["boxes_per_image"], 1.0
        )  # the other class has no GT here

    def test_images_with_many_prompts(self):
        predictor = make_predictor(classes_per_call=10)  # 8 prompts per image
        self.run_benchmark(predictor)
        self.assertEqual(predictor.batches, [6, 2] * 4)

    def test_images_list(self):
        metrics = self.run_benchmark(make_predictor(), images_ids=[3, 1])
        self.assertEqual(metrics["images_number"], 2)
        predictions = json.loads((self.output / "all_predictions.json").read_text())
        self.assertEqual({p["image_id"] for p in predictions}, {1, 3})
        with self.assertRaisesRegex(ValueError, "not in COCO"):
            self.run_benchmark(make_predictor(), images_ids=[5])

    def test_extension_to_images_without_annotations(self):
        dataset = json.loads(self.annotations.read_text())
        dataset["annotations"] = [
            a for a in dataset["annotations"] if a["image_id"] != 2
        ]
        self.annotations.write_text(json.dumps(dataset))
        metrics = self.run_benchmark(make_predictor())  # only the annotated ones
        self.assertEqual((metrics["images_number"], metrics["precision"]), (3, 1.0))
        predictor = make_predictor()
        metrics = self.run_benchmark(predictor, images_ids=[1, 2, 3, 4])
        self.assertEqual(predictor.batches, [2])  # only the new image
        self.assertEqual(metrics["images_number"], 4)
        self.assertAlmostEqual(metrics["precision"], 3 / 4)  # a box there is an error
        self.assertEqual(metrics["recall"], 1.0)

    def test_failed_images_block_metrics_and_are_resumed(self):
        predictor = make_predictor(batch_size=2)
        predictor.failing_sizes = (SIZES[2],)
        with (
            self.assertRaisesRegex(RuntimeError, "1 image"),
            self.assertLogs(level="ERROR"),
        ):
            self.run_benchmark(predictor)
        self.assertFalse((self.output / "metrics.json").exists())

        predictor = make_predictor(batch_size=2)
        self.assertAlmostEqual(self.run_benchmark(predictor)["mAP"], 1.0)
        self.assertEqual(predictor.batches, [2])  # only the failed image

    def test_resume_after_a_cut_line(self):
        self.run_benchmark(make_predictor())
        rank_file = self.output / "predictions_rank_0.jsonl"
        rank_file.write_text(rank_file.read_text().rstrip()[:-20])  # last image is lost
        predictor = make_predictor()
        self.assertAlmostEqual(self.run_benchmark(predictor)["mAP"], 1.0)
        self.assertEqual(predictor.batches, [2])

    def test_other_settings_are_not_mixed(self):
        self.run_benchmark(make_predictor())
        with self.assertRaisesRegex(ValueError, "classes_per_call"):
            self.run_benchmark(make_predictor(classes_per_call=20))
        with self.assertRaisesRegex(ValueError, "batch_size"):
            self.run_benchmark(make_predictor(batch_size=4))

    def test_run_is_extended_to_more_images(self):
        self.run_benchmark(make_predictor(), images_ids=[1, 3])
        predictor = make_predictor()
        metrics = self.run_benchmark(predictor, images_ids=[1, 2, 3, 4])
        self.assertEqual(predictor.batches, [4])  # only the two new images
        self.assertEqual(metrics["images_number"], 4)
        self.assertAlmostEqual(metrics["mAP"], 1.0)
        with self.assertRaisesRegex(ValueError, "only be extended"):
            self.run_benchmark(make_predictor(), images_ids=[1, 3])

    def test_interrupted_extension_leaves_no_old_results(self):
        self.run_benchmark(make_predictor(), images_ids=[1, 3])
        predictor = make_predictor()
        predictor.failing_sizes = (SIZES[2],)
        with self.assertRaises(RuntimeError), self.assertLogs(level="ERROR"):
            self.run_benchmark(predictor)
        self.assertFalse((self.output / "metrics.json").exists())
        self.assertFalse((self.output / "all_predictions.json").exists())

    def test_two_processes(self):
        """Each rank takes a half of the images, one of them writes the results."""
        script = self.root / "run.py"
        script.write_text(TWO_RANKS_SCRIPT)
        command = [sys.executable, "-m", "torch.distributed.run", "--standalone"]
        command += ["--nproc_per_node", "2", str(script)]
        command += [str(self.root), str(self.annotations), str(self.output)]
        env = os.environ | {"ACCELERATE_USE_CPU": "true", "CUDA_VISIBLE_DEVICES": ""}
        env.pop("RUN_TIMESTAMP", None)
        result = subprocess.run(command, capture_output=True, text=True, env=env)
        self.assertEqual(result.returncode, 0, result.stderr)
        for rank in range(2):
            lines = (self.output / f"predictions_rank_{rank}.jsonl").read_text()
            self.assertEqual(len(lines.splitlines()), 2)
        metrics = json.loads((self.output / "metrics.json").read_text())
        self.assertEqual(metrics["images_number"], 4)
        self.assertAlmostEqual(metrics["mAP"], 1.0)

        predictor = make_predictor()  # the finished run is read by a single process
        self.assertEqual(self.run_benchmark(predictor), metrics)
        self.assertEqual(predictor.batches, [])


class MetricsTest(unittest.TestCase):
    def test_same_as_cocoeval(self):
        coco, predictions = make_coco()
        for images_ids in (list(range(1, 61)), list(range(10, 40))):
            metrics = evaluate_detections(coco, predictions, images_ids)

            coco_eval = COCOeval(
                coco, quiet(coco.loadRes, [dict(p) for p in predictions]), "bbox"
            )
            coco_eval.params.imgIds = images_ids
            for step in (coco_eval.evaluate, coco_eval.accumulate, coco_eval.summarize):
                quiet(step)
            self.assertAlmostEqual(metrics["mAP"], coco_eval.stats[0], places=9)
            self.assertAlmostEqual(metrics["AR100"], coco_eval.stats[8], places=9)

    def test_weights_select_images(self):
        coco, predictions = make_coco()
        subset = list(range(5, 25))
        matched = MatchedDetections(coco, predictions, range(1, 61))
        expected = MatchedDetections(coco, predictions, subset).metrics()
        for name, value in matched.metrics(matched.weights(subset)).items():
            self.assertAlmostEqual(value, expected[name], places=9)

    def test_micro_and_macro_f1(self):
        box, far = [0, 0, 10, 10], [50, 50, 10, 10]
        gt = [(1, 1, box), (1, 2, box), (2, 1, box)]  # image, class, box
        coco = COCO()
        coco.dataset = {
            "info": {},
            "images": [{"id": 1}, {"id": 2}],
            "categories": [{"id": c, "name": str(c)} for c in (1, 2, 3)],
            "annotations": [
                {
                    "id": n + 1,
                    "image_id": i,
                    "category_id": c,
                    "bbox": b,
                    "area": 100,
                    "iscrowd": 0,
                }
                for n, (i, c, b) in enumerate(gt)
            ],
        }
        quiet(coco.createIndex)
        # class 1: 2 correct; class 2: 1 wrong place; class 3: not in GT
        found = [(1, 1, box), (2, 1, box), (1, 2, far), (1, 3, box)]
        predictions = [
            {"image_id": i, "category_id": c, "bbox": b, "score": 1.0}
            for i, c, b in found
        ]
        metrics = evaluate_detections(coco, predictions, [1, 2])
        self.assertAlmostEqual(metrics["precision"], 2 / 4)
        self.assertAlmostEqual(metrics["recall"], 2 / 3)
        self.assertAlmostEqual(metrics["micro_F1"], 4 / 7)
        self.assertAlmostEqual(metrics["macro_F1"], (1 + 0) / 2)
        self.assertAlmostEqual(metrics["boxes_per_image"], 2)

    def test_no_predictions(self):
        coco, _ = make_coco()
        self.assertEqual(evaluate_detections(coco, [], [1, 2])["mAP"], 0)


class CompareTest(unittest.TestCase):
    def test_projection(self):
        coco, old = make_coco()
        sample = list(range(1, 21))
        new = [p for p in old if p["image_id"] in sample and p["score"] > 0.5]
        report = compare(coco, old, new, sample, draws=20)
        full = evaluate_detections(coco, old, range(1, 61))
        for name, r in report.items():
            self.assertAlmostEqual(r["old_full"], full[name])
            self.assertAlmostEqual(
                r["new_full_projected"], full[name] + r["new_sample"] - r["old_sample"]
            )

    def test_no_projection_without_a_full_run(self):
        coco, old = make_coco()
        sample = list(range(1, 21))
        old = [p for p in old if p["image_id"] in sample]
        report = compare(coco, old, old, sample, draws=20)
        self.assertNotIn("old_full", report["mAP"])
        self.assertEqual(report["mAP"]["change_95"], [0, 0])

    def test_sample_size_check(self):
        coco, first = make_coco()
        second = [p for p in first if p["score"] > 0.5]
        runs = [MatchedDetections(coco, p, range(1, 61)) for p in (first, second)]
        full = np.array([values(run) for run in runs])
        everything = sample_values(runs, size=60, draws=2)
        true, margin, winner = difference_errors(everything, full, 0, 1)
        self.assertTrue((np.abs(true) > 0).any())
        np.testing.assert_allclose(margin, 0, atol=1e-12)
        self.assertTrue((winner == 1).all())
        part = sample_values(runs, size=20, draws=50)
        self.assertTrue((difference_errors(part, full, 0, 1)[1] > 0).all())


if __name__ == "__main__":
    unittest.main()
