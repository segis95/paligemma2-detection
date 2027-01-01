"""
Tests of the list of runs and of the check after an extension. No model or GPU needed.

python tests/test_complete_runs.py
"""

import csv
import json
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from inference.complete_runs import ALL_IMAGES, ANNOTATIONS, RUNS, check, find_originals


def save(folder: Path, lines: dict, images_number: int):
    folder.mkdir(parents=True)
    text = "".join(json.dumps(line) + "\n" for line in lines.values())
    (folder / "predictions_rank_0.jsonl").write_text(text)
    (folder / "metrics.json").write_text(json.dumps({"images_number": images_number}))
    (folder / "run_config.json").write_text("{}")


class CompleteRunsTest(unittest.TestCase):
    def test_list_goes_from_light_to_heavy(self):
        with open(RUNS) as f:
            rows = list(csv.DictReader(f))
        sizes = [float(row["memory_gb"]) for row in rows]
        self.assertEqual(sizes, sorted(sizes))
        self.assertEqual(len({row["run"] for row in rows}), 96)

    def test_images_list(self):
        images = json.loads(ANNOTATIONS.read_text())["images"]
        self.assertEqual(
            json.loads(ALL_IMAGES.read_text()), sorted(i["id"] for i in images)
        )

    def test_check(self):
        with tempfile.TemporaryDirectory() as root:
            root = Path(root)
            lines = {i: {"image_id": i, "predictions": [i]} for i in range(5000)}
            old = {i: lines[i] for i in range(4952)}
            save(root / "old/run", old, 4952)
            save(root / "new/run", lines, 5000)
            save(root / "new/changed", lines | {0: lines[0] | {"x": 1}}, 5000)
            save(root / "new/short", old, 4952)
            args = SimpleNamespace(output=root / "new")
            original = find_originals([root / "old"])["run"]

            self.assertIsNone(check({"run": "run"}, original, args))
            extra = (root / "new/extra48/run/extra48.jsonl").read_text().splitlines()
            self.assertEqual(
                [json.loads(line)["image_id"] for line in extra],
                list(range(4952, 5000)),
            )
            self.assertIn("changed", check({"run": "changed"}, original, args))
            self.assertIn("4952 images", check({"run": "short"}, original, args))


if __name__ == "__main__":
    unittest.main()
