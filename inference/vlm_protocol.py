"""
Detection protocol for general vision-language models: Gemma 4, Qwen 3.5 / 3.8 / 4.

These models have no location tokens. They write boxes as JSON, with coordinates
from 0 to 1000 relative to the image. The families differ only in the key and the
order of the coordinates, and each one is asked for its own native format:

    Gemma: "box_2d":  [y1, x1, y2, x2]
    Qwen:  "bbox_2d": [x1, y1, x2, y2]

This file needs neither torch nor vLLM.
"""

import json
import math
import re
from dataclasses import dataclass

import numpy as np

GRID = 1000


@dataclass(frozen=True)
class Family:
    name: str
    key: str
    order: tuple  # positions of x1, y1, x2, y2 in the model's list
    order_text: str
    native_prompt: str  # wording of the official examples
    thinking_end: str


GEMMA = Family(
    name="gemma",
    key="box_2d",
    order=(1, 0, 3, 2),
    order_text="[y1, x1, y2, x2]",
    native_prompt="detect {classes}, output only ```json",
    thinking_end="<channel|>",
)
QWEN = Family(
    name="qwen",
    key="bbox_2d",
    order=(0, 1, 2, 3),
    order_text="[x1, y1, x2, y2]",
    native_prompt=(
        'Locate every instance that belongs to the following categories: "{classes}". '
        "Report bbox coordinates in JSON format."
    ),
    thinking_end="</think>",
)

UNIFORM_PROMPT = (
    "Detect every instance of the following categories in the image: {classes}.\n"
    "Output only a JSON list with one item per instance, in the form "
    '{{"{key}": {order_text}, "label": "category"}}. '
    "Coordinates are integers from 0 to 1000 relative to the image size. "
    "Use the category names exactly as given. "
    "Skip the categories that are not in the image. If there are none, output []."
)


def family_of(model_type: str) -> Family:
    """model_type of config.json."""
    for family in (GEMMA, QWEN):
        if model_type.startswith(family.name):
            return family
    raise ValueError(f"No detection protocol for model type {model_type}")


def build_prompt(family: Family, classes: list[str], style: str = "uniform"):
    template = {"uniform": UNIFORM_PROMPT, "native": family.native_prompt}[style]
    return template.format(
        classes=", ".join(classes), key=family.key, order_text=family.order_text
    )


def split_classes(classes: list[str], classes_per_call: int):
    return [
        classes[i : i + classes_per_call]
        for i in range(0, len(classes), classes_per_call)
    ]


# --- answer -> boxes -------------------------------------------------------------

ITEM = re.compile(r"\{[^{}]*\}")
NOTHING = re.compile(r"\b(no|none|nothing|not)\b", re.IGNORECASE)
LABEL = re.compile(r'"label"\s*:\s*"((?:[^"\\]|\\.)*)"')


class TokenSpans:
    """
    Maps characters of the answer to its tokens.

    Tokens decoded one by one may lose spaces, so positions are counted without them.
    """

    def __init__(self, text: str, tokens: list[str], logprobs: list[float]):
        self.position = np.cumsum([0] + [not c.isspace() for c in text])
        pieces = ["".join(t.split()) for t in tokens]
        self.ends = np.cumsum([len(p) for p in pieces]) if pieces else np.zeros(0, int)
        self.logprobs = np.array(logprobs, dtype=float)
        self.aligned = "".join(pieces) == "".join(text.split())

    def probability(self, start: int, end: int):
        """Geometric mean of the probabilities of the tokens that cover text[start:end]."""
        if not self.aligned:
            return None
        first = np.searchsorted(self.ends, self.position[start], side="right")
        last = np.searchsorted(self.ends, self.position[end], side="left")
        return float(math.exp(self.logprobs[first : last + 1].mean()))


def parse_answer(
    text: str,
    family: Family,
    classes: list[str],
    size: tuple[int, int],
    spans: TokenSpans | None = None,
):
    """
    Returns (boxes, problems). Boxes: label, bbox [x, y, w, h] in pixels, score, box_score.

    score: probability of the label tokens, the same rule as for PaliGemma.
    box_score: probability of all the tokens of the item.
    Complete items of an answer that was cut short are kept. Exact repeats are dropped:
    a model that loops writes the same box until the token limit.
    """
    problems = dict.fromkeys(
        ("bad_items", "unknown_labels", "repeats", "said_none", "no_json", "no_scores"),
        0,
    )
    begin = max(0, text.rfind(family.thinking_end))
    known = {name.lower(): name for name in classes}
    width, height = size
    boxes, seen = [], set()

    for match in ITEM.finditer(text, begin):
        try:
            item = json.loads(match.group())
            values = [float(v) for v in item[family.key]]
            label = item["label"].strip().lower()
            x1, y1, x2, y2 = (min(max(values[i], 0), GRID) / GRID for i in family.order)
            if len(values) != 4 or x2 <= x1 or y2 <= y1:
                raise ValueError
        except (ValueError, KeyError, TypeError, AttributeError, IndexError):
            problems["bad_items"] += 1
            continue
        if label not in known:
            problems["unknown_labels"] += 1
            continue
        if (label, *values) in seen:
            problems["repeats"] += 1
            continue
        seen.add((label, *values))

        score = box_score = None
        label_match = LABEL.search(match.group())
        if spans is not None and label_match:
            score = spans.probability(
                match.start() + label_match.start(1), match.start() + label_match.end(1)
            )
            box_score = spans.probability(*match.span())
        problems["no_scores"] += spans is not None and score is None
        boxes.append(
            {
                "label": known[label],
                "bbox": [
                    x1 * width,
                    y1 * height,
                    (x2 - x1) * width,
                    (y2 - y1) * height,
                ],
                "score": score,
                "box_score": box_score,
            }
        )

    if not boxes and "[" not in text[begin:]:
        # "There is no object of these categories" is a valid answer in words.
        said_none = NOTHING.search(text, begin)
        problems["said_none" if said_none else "no_json"] = 1
    return boxes, problems


# --- image size and duplicates ---------------------------------------------------


def size_for_tokens(width: int, height: int, tokens: int, cell: int = 32):
    """Closest size with the same proportions and at most `tokens` cells of cell x cell."""
    scale = math.sqrt(tokens * cell * cell / (width * height))
    columns = max(1, round(width * scale / cell))
    rows = max(1, round(height * scale / cell))
    while columns * rows > tokens and max(columns, rows) > 1:
        if columns >= rows:
            columns -= 1
        else:
            rows -= 1
    return columns * cell, rows * cell


def nms(predictions: list[dict], iou_threshold=0.7, conf_threshold=0.001):
    """Per image and class, the same rule as for the PaliGemma runs."""
    groups: dict[tuple, list] = {}
    for p in predictions:
        if p["score"] > conf_threshold:
            groups.setdefault((p["image_id"], p["category_id"]), []).append(p)

    kept = []
    for group in groups.values():
        group = sorted(group, key=lambda p: -p["score"])
        boxes = np.array([p["bbox"] for p in group], dtype=float)
        low, high = boxes[:, :2], boxes[:, :2] + boxes[:, 2:]
        area = boxes[:, 2] * boxes[:, 3]
        alive = np.ones(len(group), dtype=bool)
        for i, prediction in enumerate(group):
            if not alive[i]:
                continue
            kept.append(prediction)
            side = np.minimum(high[i], high) - np.maximum(low[i], low)
            common = side.clip(min=0).prod(axis=1)
            alive &= common / (area[i] + area - common) <= iou_threshold
    return kept
