"""Tests of the Gemma / Qwen protocol. Neither a GPU nor vLLM is needed."""

import contextlib
import io
import json
import math
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

import numpy as np
from PIL import Image
from pycocotools.coco import COCO

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))

from inference import vlm_coco_benchmark as benchmark
from inference.vlm_protocol import (
    GEMMA,
    QWEN,
    TokenSpans,
    build_prompt,
    family_of,
    nms,
    parse_answer,
    size_for_tokens,
    split_classes,
)

CLASSES = ["dog", "wine glass"]
ANNOTATIONS = REPO_ROOT / "assets/instances_val2017.json"


class TestParsing(unittest.TestCase):
    def boxes(self, text, family=QWEN, **kwargs):
        return parse_answer(text, family, CLASSES, (200, 100), **kwargs)

    def test_coordinate_order(self):
        for family, values in (
            (QWEN, [100, 200, 500, 800]),
            (GEMMA, [200, 100, 800, 500]),
        ):
            text = json.dumps([{family.key: values, "label": "dog"}])
            (box,), _ = self.boxes(text, family)
            np.testing.assert_allclose(box["bbox"], [20, 20, 80, 60])

    def test_key_of_the_other_family_is_an_error(self):
        boxes, problems = self.boxes('[{"box_2d": [1, 2, 3, 4], "label": "dog"}]')
        self.assertEqual((boxes, problems["bad_items"]), ([], 1))

    def test_cut_answer_with_a_loop(self):
        item = '{"bbox_2d": [1, 2, 30, 40], "label": "Wine Glass"}'
        text = f'```json\n[{item}, {item}, {item}, {{"bbox_2d": [1, 2'
        boxes, problems = self.boxes(text)
        self.assertEqual([b["label"] for b in boxes], ["wine glass"])
        self.assertEqual((problems["repeats"], problems["no_json"]), (2, 0))

    def test_wrong_items(self):
        items = [
            {"bbox_2d": [1, 2, 3], "label": "dog"},
            {"bbox_2d": [1, 2, 3, 4, 5], "label": "dog"},
            {"bbox_2d": [5, 2, 5, 4], "label": "dog"},
            {"bbox_2d": [1, 2, 3, 4]},
            {"bbox_2d": "1 2 3 4", "label": "dog"},
            {"bbox_2d": [1, 2, 3, 4], "label": "cat"},
        ]
        boxes, problems = self.boxes(json.dumps(items))
        self.assertEqual(boxes, [])
        self.assertEqual((problems["bad_items"], problems["unknown_labels"]), (5, 1))

    def test_empty_answers(self):
        self.assertEqual(self.boxes("[]")[1]["no_json"], 0)
        self.assertEqual(self.boxes("There is no object.")[1]["said_none"], 1)
        self.assertEqual(self.boxes("A cute dog")[1]["no_json"], 1)

    def test_thinking_is_ignored(self):
        text = (
            '{"bbox_2d": [0, 0, 9, 9], "label": "dog"}</think>'
            '[{"bbox_2d": [0, 0, 500, 500], "label": "dog"}]'
        )
        (box,), _ = self.boxes(text)
        self.assertEqual(box["bbox"], [0, 0, 100, 50])

    def test_scores(self):
        # the second token holds the end of the box and the quote before the label
        tokens = ['[{"bbox_2d": [1, 2, 3, 4', '], "label": "', "wine", " glass", '"}]']
        logprobs = np.log([0.9, 0.8, 0.5, 0.2, 0.7])
        for pieces in (tokens, [t.strip() for t in tokens]):  # spaces may be lost
            spans = TokenSpans("".join(tokens), pieces, logprobs)
            (box,), problems = self.boxes("".join(tokens), spans=spans)
            self.assertAlmostEqual(box["score"], math.sqrt(0.5 * 0.2))
            self.assertAlmostEqual(
                box["box_score"], (0.9 * 0.8 * 0.5 * 0.2 * 0.7) ** (1 / 5)
            )
            self.assertEqual(problems["no_scores"], 0)

    def test_misaligned_tokens_are_reported(self):
        text = '[{"bbox_2d": [1, 2, 3, 4], "label": "dog"}]'
        (box,), problems = self.boxes(text, spans=TokenSpans(text, ["?"], [0.0]))
        self.assertEqual((box["score"], problems["no_scores"]), (None, 1))


class TestProtocol(unittest.TestCase):
    def test_families(self):
        for name in ("gemma4", "gemma4_unified"):
            self.assertIs(family_of(name), GEMMA)
        for name in ("qwen3_5", "qwen3_5_moe", "qwen4_moe"):
            self.assertIs(family_of(name), QWEN)
        self.assertRaises(ValueError, family_of, "paligemma")

    def test_prompts(self):
        self.assertIn('{"box_2d": [y1, x1, y2, x2]', build_prompt(GEMMA, CLASSES))
        self.assertIn('{"bbox_2d": [x1, y1, x2, y2]', build_prompt(QWEN, CLASSES))
        for family in (GEMMA, QWEN):
            self.assertIn("dog, wine glass", build_prompt(family, CLASSES, "native"))

    def test_calls_cover_all_classes(self):
        for n in (1, 7, 10, 80):
            calls = split_classes(list(range(80)), n)
            self.assertEqual(sum(calls, []), list(range(80)))

    def test_image_size(self):
        for shape in ((640, 480), (425, 640), (640, 111), (33, 640)):
            for tokens in (280, 1120):
                w, h = size_for_tokens(*shape, tokens)
                self.assertEqual((w % 32, h % 32), (0, 0))
                self.assertLessEqual(w * h / 1024, tokens)
                self.assertGreater(w * h / 1024, 0.85 * tokens)

    def test_nms_is_the_same_as_for_paligemma(self):
        from inference.paligemma_coco_benchmark import PaliGemmaCocoPredictor

        rng = np.random.default_rng(0)
        corners = rng.integers(0, 12, (400, 2)) * 5
        sizes = rng.integers(8, 14, (400, 2)) * 5
        scores = rng.permutation(400) / 400
        predictions = [
            {
                "image_id": 1,
                "category_id": int(i % 3),
                "bbox": [*map(float, corner), *map(float, size)],
                "score": float(score),
            }
            for i, (corner, size, score) in enumerate(zip(corners, sizes, scores))
        ]
        old = PaliGemmaCocoPredictor.apply_nms_to_predictions(
            [
                [x, y, x + w, y + h, p["score"], p["category_id"]]
                for p in predictions
                for x, y, w, h in [p["bbox"]]
            ]
        )
        new = nms(predictions)
        self.assertLess(len(new), 390)
        self.assertEqual({d[4] for d in old}, {p["score"] for p in new})


class FakeDetector:
    """Answers with the annotations, written the way a model writes them."""

    def __init__(self, family, coco):
        self.family, self.coco, self.calls, self.queue = family, coco, 0, []

    def detect(self, images, calls):
        result = []
        for image in images:
            image_id = self.queue.pop(0)
            self.calls += 1
            answers = []
            for classes in calls:
                items = []
                for a in self.coco.loadAnns(self.coco.getAnnIds(image_id, iscrowd=0)):
                    label = self.coco.cats[a["category_id"]]["name"]
                    if label not in classes:
                        continue
                    x, y, w, h = a["bbox"]
                    corners = np.array([x, y, x + w, y + h]) * 1000
                    corners = (corners / np.tile(image.size, 2)).round().astype(int)
                    values = [0] * 4
                    for corner, place in zip(corners.tolist(), self.family.order):
                        values[place] = corner
                    items.append({self.family.key: values, "label": label})
                text = json.dumps(items)
                spans = TokenSpans(text, [text], [-0.1])
                boxes, problems = parse_answer(
                    text, self.family, classes, image.size, spans
                )
                answers.append(
                    dict(boxes=boxes, problems=problems, cut=False, text=text)
                    | dict(prompt_tokens=1, tokens=1)
                )
            result.append(answers)
        return result


class TestRun(unittest.TestCase):
    """From annotations to a JSON answer, files, resume and metrics."""

    def test_annotations_give_a_nearly_perfect_result(self):
        with contextlib.redirect_stdout(io.StringIO()):
            coco = COCO(str(ANNOTATIONS))
        ids = json.loads(
            (REPO_ROOT / "assets/image_lists/val2017_500_seed0.json").read_text()
        )[:60]
        for family in (GEMMA, QWEN):
            with (
                tempfile.TemporaryDirectory() as folder,
                contextlib.redirect_stdout(io.StringIO()),
            ):
                folder = Path(folder)
                for i in ids:
                    size = coco.imgs[i]["width"], coco.imgs[i]["height"]
                    Image.new("RGB", size).save(folder / f"{i:012d}.jpg")
                args = SimpleNamespace(
                    model="fake", image_tokens=280, prompt="uniform", thinking=False,
                    output=folder / "runs", images=folder, max_tokens=1, dtype="auto",
                    max_num_seqs=1, gpus=1, shard="0/1", answers_per_step=70,
                )  # fmt: skip
                detector = FakeDetector(family, coco)
                original, benchmark.version = benchmark.version, lambda name: "test"
                run = folder / "runs/fake_t280_classes_per_call_10"
                # interrupted, then extended, the rest by two processes
                steps = ((ids[:25], "0/1"), (ids, "0/2"), (ids, "1/2"))
                try:
                    for part, args.shard in steps:
                        done = benchmark.read_finished(run)
                        index, shards = map(int, args.shard.split("/"))
                        detector.queue = [
                            i
                            for place, i in enumerate(part)
                            if i not in done and place % shards == index
                        ]
                        self.assertTrue(detector.queue)
                        benchmark.run_point(detector, args, 10, part, coco)
                        self.assertEqual(detector.queue, [])
                        finished = len(benchmark.read_finished(run)) == len(part)
                        self.assertEqual((run / "metrics.json").exists(), finished)
                finally:
                    benchmark.version = original
                self.assertEqual(detector.calls, len(ids))  # nothing is done twice
                metrics = json.loads((run / "metrics.json").read_text())
                self.assertEqual(metrics["images_number"], len(ids))
                self.assertGreater(metrics["recall"], 0.97)
                self.assertGreater(metrics["precision"], 0.98)
                self.assertGreater(metrics["mAP"], 0.9)


if __name__ == "__main__":
    unittest.main()
