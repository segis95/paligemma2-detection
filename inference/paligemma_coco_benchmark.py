import json
import re
from pathlib import Path
import traceback
import os
import datetime
import warnings
from functools import partial
from typing import Callable
import subprocess
import sys

import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn.functional as F
import transformers
import yaml
from PIL import Image
from tqdm import tqdm
from transformers import (
    LogitsProcessor,
    LogitsProcessorList,
    PaliGemmaForConditionalGeneration,
    PaliGemmaProcessor,
)
from accelerate import PartialState
from accelerate.logging import get_logger
from accelerate.utils import broadcast_object_list
import hydra
from hydra.utils import to_absolute_path
from omegaconf import DictConfig, OmegaConf

from ultralytics.data.converter import coco80_to_coco91_class
from ultralytics.utils.ops import xyxy2ltwh, ltwh2xyxy
from ultralytics.utils.plotting import Annotator
from ultralytics.utils.nms import TorchNMS
from pycocotools.coco import COCO
from pycocotools.cocoeval import COCOeval

# The scripts are launched by path, so the repo root has to be importable.
REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from inference.detection_metrics import evaluate_detections, format_metrics

logger = get_logger(__name__)

# PaliGemma prompts end with exactly one newline. PaliGemmaProcessor appends it,
# so a prompt that already ends with "\n" would end with the "\n\n" token (109).
NEWLINE_TOKEN_ID = 108


def get_synced_timestamp():
    """Generate timestamp on main process and broadcast to all ranks."""
    distributed_state = PartialState(timeout=datetime.timedelta(minutes=600))

    if distributed_state.is_main_process:
        timestamp = datetime.datetime.now().strftime("%Y-%m-%d/%H-%M-%S")
    else:
        timestamp = None

    # Broadcast from rank 0 to all ranks
    timestamp_list = [timestamp]
    broadcast_object_list(timestamp_list, from_process=0)

    return timestamp_list[0]


if "RUN_TIMESTAMP" not in os.environ:
    os.environ["RUN_TIMESTAMP"] = get_synced_timestamp()
    os.environ["TORCH_NCCL_BLOCKING_WAIT"] = "1"


class GreedyProbabilityRecorder(LogitsProcessor):
    """
    Keeps only the probability of each greedily chosen token. Storing the scores of
    the whole 257k vocabulary for every step takes several GB for large batches.
    """

    def __init__(self):
        self.probabilities = []

    def __call__(self, input_ids, scores):
        self.probabilities.append(torch.softmax(scores.float(), dim=-1).amax(dim=-1))
        return scores


class PaliGemmaCocoPredictor:
    def __init__(
        self,
        model_path: Path,
        distributed_state: PartialState,
        max_new_tokens=256,
        do_sample=False,
        classes_per_call=5,
        batch_size=80,
        debug_verbose=False,
        score_aggregation_mode="product_norm",
        max_input_length=None,
        use_flash_attention=False,
    ):
        self.distributed_state = distributed_state
        self.model_path = model_path
        self.model, self.processor = self._load_model(model_path, use_flash_attention)
        self.max_new_tokens = max_new_tokens
        self.do_sample = do_sample
        self.classes_per_call = classes_per_call
        self.batch_size = batch_size
        self.verbose = debug_verbose
        self.score_aggregation_mode = score_aggregation_mode
        self.pattern = r"<loc(\d{4})><loc(\d{4})><loc(\d{4})><loc(\d{4})>([^;<]+)"
        self.loc_tokens_expected_number = 4

        with open(to_absolute_path("assets/coco_classes2id.yaml"), "r") as file:
            data = yaml.safe_load(file)

        self.coco_class2id = data["classes"]
        self.coco_classes = list(self.coco_class2id.keys())
        self.max_input_length = max_input_length

    def _load_model(self, model_path: Path | str, use_flash_attention=False):
        logger.info(f"Loading model from {model_path}.", main_process_only=True)
        attn_implementation_ = "flash_attention_2" if use_flash_attention else "sdpa"
        logger.info(
            f"Using {attn_implementation_} as attention implementation.",
            main_process_only=True,
        )
        model = PaliGemmaForConditionalGeneration.from_pretrained(
            model_path, dtype=torch.bfloat16, attn_implementation=attn_implementation_
        ).to(self.distributed_state.device)
        logger.info("Compiling model with torch.compile.", main_process_only=True)
        model = torch.compile(model, dynamic=True)
        model.eval()
        processor = PaliGemmaProcessor.from_pretrained(model_path, use_fast=True)

        return model, processor

    @staticmethod
    def _extract_validate_bbox(
        y1: str, x1: str, y2: str, x2: str, original_image_shapes: tuple
    ):
        width, height = original_image_shapes
        y1, x1, y2, x2 = map(lambda x: int(x) / 1024.0, [y1, x1, y2, x2])
        y1, y2 = y1 * height, y2 * height
        x1, x2 = x1 * width, x2 * width
        is_valid_bbox = True

        if (y1 >= y2) or (x1 >= x2):
            is_valid_bbox = False

        return (y1, x1, y2, x2), is_valid_bbox

    @staticmethod
    def _parse_label(label: str):
        label_clean = label.strip().lower()
        label_clean = re.sub(r"[^a-z]", " ", label_clean)
        label_clean = list(
            filter(lambda x: len(x) > 0, label_clean.split(" "))
        )  # additional spaces are tolerated
        label_clean = " ".join(label_clean)
        return label_clean

    def _decode_string_extract_scores(
        self, new_tokens_generated: np.array, probabilities: np.array
    ):
        """
        probabilities: for each generated token either the whole distribution
        or just the probability of that token.
        """
        probabilities = np.asarray(probabilities)
        has_distributions = probabilities.ndim == 2

        decoded_strings = []
        decoded_scores = []
        string_position = 0
        kept_token_id = 0
        string_pos2kept_token_id = {}

        if (
            self.verbose
            and has_distributions
            and not all(
                np.allclose(np.max(probas), probas[token])
                for token, probas in zip(new_tokens_generated, probabilities)
            )
        ):
            logger.debug(
                "Non argmax generation detected\n"
                f"Generated tokens: {new_tokens_generated}\n"
                f"Argmax values: {np.argmax(probabilities, axis=-1)}"
            )

        for token, probas in zip(new_tokens_generated, probabilities):

            s = self.processor.decode([token], skip_special_tokens=True)
            if not s:
                continue

            decoded_strings.append(s)
            probability = probas[token] if has_distributions else probas
            decoded_scores.append(probability.item())

            for sp in range(string_position, string_position + len(s)):
                string_pos2kept_token_id[sp] = kept_token_id

            kept_token_id += 1
            string_position += len(s)

        decoded_string = "".join(decoded_strings)

        return decoded_string, decoded_scores, string_pos2kept_token_id

    @staticmethod
    def annotate_bbox(item: dict):
        item["annotator"].box_label(
            (item["x1"], item["y1"], item["x2"], item["y2"]),
            item["label"] + f"_{item['score']:.3f}",
            color=(255, 0, 0),
            txt_color=(0, 0, 0),
        )

    def _aggregate_scores(self, scores: np.array):
        match self.score_aggregation_mode:
            case "first":
                return scores[0]
            case "average":
                return np.mean(scores).item()
            case "product":
                return np.prod(scores).item()
            case "product_norm":
                return np.pow(np.prod(scores), 1.0 / len(scores)).item()
            case "max":
                return np.max(scores).item()
            case "min":
                return np.min(scores).item()
            case _:
                raise NotImplementedError(
                    f"Unknown aggregation mode: {self.score_aggregation_mode}"
                )

    def _parse_predictions(
        self,
        new_tokens_generated: np.ndarray,
        prob_distribution_generated: np.ndarray,
        original_image_shapes: tuple,
    ):
        """
        Parses bboxes, labels and scores from the model.generate() output.

        Args:
            new_tokens_generated (np.ndarray): Generated tokens excluding context.
            prob_distribution_generated (np.ndarray): For each token, its distribution
                (2D) or the probability of the generated token (1D).
            original_image_shapes (tuple): Original image shapes.

        Returns list of parsed bboxes, labels and scores.
        """

        assert len(new_tokens_generated) == len(
            prob_distribution_generated
        ), "Numbers of generated tokens and logit vectors must be the same."

        if not self.processor.decode(new_tokens_generated, skip_special_tokens=True):
            return []

        decoded_string, decoded_scores, string_pos2kept_token_id = (
            self._decode_string_extract_scores(
                new_tokens_generated, prob_distribution_generated
            )
        )
        pattern = re.compile(self.pattern)

        results = []
        for match in pattern.finditer(decoded_string):
            fr, to = match.span()

            token_from = string_pos2kept_token_id[fr]

            if self.verbose:
                tt = string_pos2kept_token_id[to] if to < len(decoded_string) else ""
                logger.debug(
                    f"fr: {fr}, to: {to}, len: {len(decoded_string)} {decoded_string} "
                    f"token_from: {token_from} "
                    f"token_to: {tt}; max_token: {max(string_pos2kept_token_id.values())}; "
                    f"{match.groups()}"
                )
            if to < len(decoded_string):
                label_probabilities = decoded_scores[
                    token_from
                    + self.loc_tokens_expected_number : string_pos2kept_token_id[to]
                ]
            else:
                label_probabilities = decoded_scores[
                    token_from + self.loc_tokens_expected_number :
                ]

            if not label_probabilities:
                continue

            y1, x1, y2, x2, label = match.groups()
            (y1, x1, y2, x2), is_valid_bbox = (
                PaliGemmaCocoPredictor._extract_validate_bbox(
                    y1, x1, y2, x2, original_image_shapes
                )
            )

            if not is_valid_bbox:
                continue

            label_clean = PaliGemmaCocoPredictor._parse_label(label)

            label_score = self._aggregate_scores(label_probabilities)

            results.append([y1, x1, y2, x2, label_score, label_clean])

        return results

    def _execute_batch(
        self,
        batch_images: list,
        batch_prompts: list,
        original_image_shapes: list[tuple],
    ):
        """
        Runs generation on batch. Returns a list of parsed bboxes, labels and scores
        for each (image, prompt) pair.
        """

        model_inputs = (
            self.processor(
                text=batch_prompts,
                images=batch_images,
                return_tensors="pt",
                truncation=False,
                padding="longest" if not self.max_input_length else "max_length",
                max_length=self.max_input_length,
            )
            .to(torch.bfloat16)
            .to(self.distributed_state.device)
        )

        last_tokens = model_inputs["input_ids"][:, -1]
        if not (last_tokens == NEWLINE_TOKEN_ID).all():
            raise ValueError(
                "Every prompt must end with a single newline token "
                f"({NEWLINE_TOKEN_ID}), got {last_tokens.unique().tolist()}."
            )

        input_len = model_inputs["input_ids"].shape[-1]
        recorder = GreedyProbabilityRecorder()

        with torch.inference_mode():
            generation = self.model.generate(
                **model_inputs,
                max_new_tokens=self.max_new_tokens,
                do_sample=self.do_sample,
                return_dict_in_generate=True,
                output_scores=self.do_sample,
                logits_processor=(
                    None if self.do_sample else LogitsProcessorList([recorder])
                ),
            )

        new_tokens = generation.sequences[:, input_len:]
        if self.do_sample:
            probabilities = torch.stack(
                [
                    F.softmax(step, dim=-1).gather(1, new_tokens[:, [i]]).squeeze(1)
                    for i, step in enumerate(generation.scores)
                ],
                dim=1,
            )
        else:
            probabilities = torch.stack(recorder.probabilities, dim=1)

        return [
            self._parse_predictions(tokens, probas, shape)
            for tokens, probas, shape in zip(
                new_tokens.cpu().tolist(),
                probabilities.float().cpu().numpy(),
                original_image_shapes,
            )
        ]

    @staticmethod
    def _build_prompt(classes: list[str]):
        """No trailing newline: PaliGemmaProcessor appends it."""
        return "<image>detect " + " ; ".join(classes)

    def _split_classes(self, classes: list[str]):
        return [
            classes[i : i + self.classes_per_call]
            for i in range(0, len(classes), self.classes_per_call)
        ]

    def detect_batch(self, images: list[Image.Image], classes: list[str]):
        """
        Forms all prompts for all images and processes them in batches,
        which may span several images. Returns a list of predictions per image.
        """
        prompts = [self._build_prompt(split) for split in self._split_classes(classes)]
        requests = [
            (image_pos, prompt)
            for image_pos in range(len(images))
            for prompt in prompts
        ]

        results = [[] for _ in images]
        for i in range(0, len(requests), self.batch_size):
            batch = requests[i : i + self.batch_size]
            batch_results = self._execute_batch(
                [images[image_pos] for image_pos, _ in batch],
                [prompt for _, prompt in batch],
                [images[image_pos].size for image_pos, _ in batch],
            )
            for (image_pos, _), predictions in zip(batch, batch_results):
                results[image_pos].extend(predictions)

        return results

    def detect(
        self,
        original_image: Image.Image,
        custom_classes: list[str] | None = None,
        filter_coco_classes=True,
    ):
        """
        original_image: RGB image

        Forms all prompts for a given image w.r.t. self.classes_per_call or
        custom_classes (if nonempty) and processes them in batches.
        Extracts predictions for all COCO or custom_classes for the image .
        """

        if custom_classes and filter_coco_classes:
            warnings.warn(
                "filter_coco_classes=True by default. "
                "Make sure it's expected behavior when using custom classes "
                "or set filter_coco_classes=False.",
                UserWarning,
            )
        classes_to_detect = custom_classes if custom_classes else self.coco_classes

        results = self.detect_batch([original_image], classes_to_detect)[0]

        if not filter_coco_classes:
            return results

        return self._keep_coco_classes(results)

    def _keep_coco_classes(self, predictions: list):
        return [p for p in predictions if p[-1] in self.coco_class2id]

    def _extract_detection_results_in_benchmark_format(
        self, predictions: list, image_id: int
    ):
        """
        Prepares output to the benchmark format: xyxy instead of yxyx.
        Also maps classes to native coco class ids (0-90).
        """

        if not predictions:
            return []

        results = []
        cat_ids = [
            coco80_to_coco91_class()[self.coco_class2id[x[5]]] for x in predictions
        ]
        boxes = xyxy2ltwh(np.array([[x[1], x[0], x[3], x[2]] for x in predictions]))
        scores = [x[4] for x in predictions]

        for bbox, cat, score in zip(boxes, cat_ids, scores):
            results.append(
                {
                    "image_id": image_id,
                    "file_name": f"{image_id:012d}.jpg",
                    "category_id": cat,
                    "bbox": bbox.tolist(),
                    "score": score,
                }
            )

        return results

    @staticmethod
    def _parse_valid_image_ids(json_annotations: Path | str):
        """
        Not all coco val2017 are annotated but 4952.
        The rest are skipped internally by the benchmark.
        Extracts the annotated image_ids.
        """

        with open(json_annotations, "r") as f:
            data = json.load(f)

        i2gt: dict[int, list] = {}
        for item in data["annotations"]:
            if item["image_id"] not in i2gt:
                i2gt[item["image_id"]] = []

            item = {x: item[x] for x in ["image_id", "bbox", "category_id"]}
            i2gt[item["image_id"]].append(item)

        return sorted(i2gt.keys())

    @staticmethod
    def _parse_all_image_ids(json_annotations: Path | str):
        """All the 5000 images, also the 48 without annotations."""
        with open(json_annotations, "r") as f:
            return sorted(item["id"] for item in json.load(f)["images"])

    def _run_config(self):
        """
        Everything that affects predictions. A run is resumed only if it matches.
        The images are not a part of it: a run can be extended to more images.
        """
        return {
            "model_path": str(self.model_path),
            "classes_per_call": self.classes_per_call,
            "first_prompt": self._build_prompt(
                self._split_classes(self.coco_classes)[0]
            ),
            "last_prompt_token_id": NEWLINE_TOKEN_ID,
            "max_new_tokens": self.max_new_tokens,
            "do_sample": self.do_sample,
            "score_aggregation_mode": self.score_aggregation_mode,
            "batch_size": self.batch_size,  # bf16 rounding depends on it
        }

    def _save_or_check_run_config(self, config: dict, predictions_folder: Path):
        config_path = predictions_folder / "run_config.json"

        if config_path.exists():
            saved = json.loads(config_path.read_text())
            changed = {
                key: (saved.get(key), value)
                for key, value in config.items()
                if saved.get(key) != value
            }
            if changed:
                raise ValueError(
                    f"{predictions_folder} holds a run with other settings "
                    f"(saved, requested): {changed}. Use another output folder."
                )
            return

        if self.distributed_state.is_main_process:
            extra = {
                "torch": torch.__version__,
                "transformers": transformers.__version__,
                "git_commit": _git_commit(),
            }
            # Other ranks may be looking for this file: it must appear complete.
            temporary_path = config_path.with_suffix(".tmp")
            temporary_path.write_text(json.dumps(config | extra, indent=2))
            temporary_path.replace(config_path)

    @staticmethod
    def _load_rank_predictions(predictions_folder: Path):
        """
        Returns {image_id: predictions} from all ranks.
        A line cut short by an interrupted run is ignored: its image is processed again.
        """
        predictions = {}
        for path in sorted(predictions_folder.glob("predictions_rank_*.jsonl")):
            for line in path.read_text().splitlines():
                try:
                    item = json.loads(line)
                except json.JSONDecodeError:
                    continue
                predictions[item["image_id"]] = item["predictions"]

        return predictions

    def _process_images(self, images_ids: list[int], path_to_images: Path):
        """Returns {image_id: predictions in the benchmark format}."""
        images = []
        for image_id in images_ids:
            with Image.open(path_to_images / f"{image_id:012d}.jpg") as image:
                images.append(image.convert("RGB"))

        return {
            image_id: self._extract_detection_results_in_benchmark_format(
                self._keep_coco_classes(predictions), image_id
            )
            for image_id, predictions in zip(
                images_ids, self.detect_batch(images, self.coco_classes)
            )
        }

    def process_directory(
        self,
        path_to_images: Path | str,
        json_annotations: Path | str,
        predictions_folder=Path("predictions"),
        predictions_filename="all_predictions.json",
        images_ids: list[int] | None = None,
    ):
        """
        Splits images between ranks, runs predictions and calculates metrics.
        Processes images_ids if given, otherwise all the annotated images.
        Finished images are saved as the run goes and are skipped
        when the run is restarted with the same predictions_folder,
        also with a longer list of images.
        """

        path_to_images = Path(path_to_images)
        predictions_folder = Path(predictions_folder)

        if images_ids is None:
            images_ids = self._parse_valid_image_ids(json_annotations)
        images_ids = sorted(set(images_ids))
        unknown_ids = set(images_ids) - set(self._parse_all_image_ids(json_annotations))
        if unknown_ids:
            raise ValueError(f"Images not in COCO val2017: {sorted(unknown_ids)[:10]}")

        predictions_folder.mkdir(parents=True, exist_ok=True)
        self._save_or_check_run_config(self._run_config(), predictions_folder)

        finished = self._load_rank_predictions(predictions_folder)
        self.distributed_state.wait_for_everyone()  # nobody writes before all have read
        if set(finished) - set(images_ids):
            raise ValueError(
                f"{predictions_folder} holds {len(finished)} images, some of them are "
                "not in the requested list. A run can only be extended."
            )
        remaining = [image_id for image_id in images_ids if image_id not in finished]
        logger.info(f"{len(remaining)} of {len(images_ids)} images left to process.")

        predictions_path = predictions_folder / predictions_filename
        metrics_path = predictions_folder / "metrics.json"
        if remaining and self.distributed_state.is_main_process:
            # results of the shorter run that is being extended
            predictions_path.unlink(missing_ok=True)
            metrics_path.unlink(missing_ok=True)

        calls_per_image = len(self._split_classes(self.coco_classes))
        images_per_step = max(1, self.batch_size // calls_per_image)
        # Not split_between_processes: it repeats an item when ranks outnumber images.
        images_ids_rank = remaining[
            self.distributed_state.process_index :: self.distributed_state.num_processes
        ]
        rank_file_path = (
            predictions_folder
            / f"predictions_rank_{self.distributed_state.process_index}.jsonl"
        )

        with open(rank_file_path, "a") as rank_file:
            if rank_file.tell():
                rank_file.write("\n")  # ends a line cut short by an interrupted run

            for i in tqdm(
                range(0, len(images_ids_rank), images_per_step),
                "Processing images...",
                disable=not self.distributed_state.is_main_process,
            ):
                step_ids = images_ids_rank[i : i + images_per_step]
                try:
                    results = self._process_images(step_ids, path_to_images)
                except Exception:
                    logger.error(
                        f"Error processing images {step_ids}\n{traceback.format_exc()}",
                        main_process_only=False,
                    )
                    continue

                for image_id, predictions in results.items():
                    line = {"image_id": image_id, "predictions": predictions}
                    rank_file.write(json.dumps(line) + "\n")
                rank_file.flush()

        self.distributed_state.wait_for_everyone()

        finished = self._load_rank_predictions(predictions_folder)
        missing = [image_id for image_id in images_ids if image_id not in finished]
        if missing:
            raise RuntimeError(
                f"{len(missing)} image(s) failed, no metrics calculated: {missing[:10]}. "
                "Restart with the same output folder to process only these."
            )

        if self.distributed_state.is_main_process:
            with open(predictions_path, "w") as f:
                json.dump([p for image_id in images_ids for p in finished[image_id]], f)

            metrics = self.calculate_coco_metrics(
                json_annotations, predictions_path, images_ids=images_ids
            )
            with open(metrics_path, "w") as f:
                json.dump(metrics, f, indent=2)

        self.distributed_state.wait_for_everyone()

    @staticmethod
    def _appply_nms_benchmark_format(
        json_predictions: Path | str, nms_callable: Callable
    ):
        with open(json_predictions, "r") as f:
            data = json.load(f)

        i2gt: dict[int, list] = {}
        for item in data:
            if item["image_id"] not in i2gt:
                i2gt[item["image_id"]] = []
            i2gt[item["image_id"]].append(item)

        results = []
        for image_id, group in i2gt.items():
            bboxes_scores_labels = []
            for item in group:
                box_array_ltwh = np.array([*item["bbox"]])
                box_list_xyxy = ltwh2xyxy(box_array_ltwh).tolist()
                box_list = [*box_list_xyxy, item["score"], item["category_id"]]
                bboxes_scores_labels.append(box_list)

            nms_result = nms_callable(bboxes_scores_labels)

            for x1, y1, x2, y2, score, category_id in nms_result:

                results.append(
                    {
                        "image_id": image_id,
                        "file_name": f"{image_id:012d}.jpg",
                        "category_id": category_id,
                        "bbox": xyxy2ltwh(np.array([x1, y1, x2, y2])).tolist(),
                        "score": score,
                    }
                )

        return results

    @staticmethod
    def apply_nms_to_predictions(
        detections, iou_threshold=0.7, conf_threshold=0.001, class_agnostic=False
    ):

        detections = [det for det in detections if det[4] > conf_threshold]
        if not detections:
            return []

        categories = set(det[-1] for det in detections)
        category2id = {cat: i for i, cat in enumerate(categories)}

        boxes = []
        scores = []
        idxs = []

        for det in detections:
            boxes.append([*det[:4]])
            scores.append(det[4])

            if class_agnostic:
                idxs.append(0)
            else:
                idxs.append(category2id[det[5]])

        boxes = torch.tensor(boxes)
        scores = torch.tensor(scores)
        idxs = torch.tensor(idxs)

        result_idx = (
            TorchNMS.batched_nms(boxes, scores, idxs, iou_threshold=iou_threshold)
            .numpy()
            .tolist()
        )

        return [detections[i] for i in result_idx]

    @staticmethod
    def calculate_coco_metrics(
        json_annotations: Path | str,
        json_predictions: Path | str,
        nms_callable: Callable | None = partial(
            apply_nms_to_predictions,
            conf_threshold=0.001,
            iou_threshold=0.7,
            class_agnostic=False,
        ),
        images_ids: list[int] | None = None,
    ):
        """
        Prints COCO metrics and the ones from detection_metrics, returns the latter.
        images_ids: images to evaluate on, all the annotated ones by default.
        """
        logger.info(
            f"Calculating COCO metrics. NMS: {nms_callable.keywords if nms_callable else ''}"
        )

        coco_gt = COCO(str(json_annotations))

        if images_ids is None:
            images_ids = PaliGemmaCocoPredictor._parse_valid_image_ids(json_annotations)

        if nms_callable is not None:
            predictions = PaliGemmaCocoPredictor._appply_nms_benchmark_format(
                json_predictions, nms_callable
            )
        else:
            with open(json_predictions, "r") as f:
                predictions = json.load(f)

        metrics_extra = evaluate_detections(coco_gt, predictions, images_ids)
        coco_pred = coco_gt.loadRes(predictions)

        coco_eval = COCOeval(coco_gt, coco_pred, iouType="bbox")
        coco_eval.params.imgIds = sorted(images_ids)
        coco_eval.evaluate()
        coco_eval.accumulate()
        coco_eval.summarize()

        stats = coco_eval.stats

        # fmt: off
        metrics = [
            ('Average Precision  (AP) @[ IoU=0.50:0.95 | area=   all | maxDets=100 ]', stats[0]),
            ('Average Precision  (AP) @[ IoU=0.50      | area=   all | maxDets=100 ]', stats[1]),
            ('Average Precision  (AP) @[ IoU=0.75      | area=   all | maxDets=100 ]', stats[2]),
            ('Average Precision  (AP) @[ IoU=0.50:0.95 | area= small | maxDets=100 ]', stats[3]),
            ('Average Precision  (AP) @[ IoU=0.50:0.95 | area=medium | maxDets=100 ]', stats[4]),
            ('Average Precision  (AP) @[ IoU=0.50:0.95 | area= large | maxDets=100 ]', stats[5]),
            ('Average Recall     (AR) @[ IoU=0.50:0.95 | area=   all | maxDets=  1 ]', stats[6]),
            ('Average Recall     (AR) @[ IoU=0.50:0.95 | area=   all | maxDets= 10 ]', stats[7]),
            ('Average Recall     (AR) @[ IoU=0.50:0.95 | area=   all | maxDets=100 ]', stats[8]),
            ('Average Recall     (AR) @[ IoU=0.50:0.95 | area= small | maxDets=100 ]', stats[9]),
            ('Average Recall     (AR) @[ IoU=0.50:0.95 | area=medium | maxDets=100 ]', stats[10]),
            ('Average Recall     (AR) @[ IoU=0.50:0.95 | area= large | maxDets=100 ]', stats[11]),
        ]
        # fmt: on

        result = []
        for metric_name, value in metrics:
            result.append(f" {metric_name} = {value:.3f}")

        logger.info("\n".join(result))
        logger.info(format_metrics(metrics_extra))

        return metrics_extra


def _git_commit():
    result = subprocess.run(
        ["git", "describe", "--always", "--dirty", "--abbrev=40"],
        cwd=REPO_ROOT,
        capture_output=True,
        text=True,
    )
    return result.stdout.strip() or None


def run_detection(
    paligemma_predictor: PaliGemmaCocoPredictor,
    path_to_image: Path,
    classes: list[str] | None = None,
    save_path: Path | str | None = None,
    line_width: int = 1,
    font_size: int = 11,
    nms_callable: Callable | None = partial(
        PaliGemmaCocoPredictor.apply_nms_to_predictions,
        conf_threshold=0.25,
        iou_threshold=0.7,
        class_agnostic=False,
    ),
):
    """
    Runs detection with paligemma_predictor on image at path_to_image.
    Detects classes from classes list if nonempty, otherwise detects coco classes (80).
    Optionally saves the image to save_path.
    Returns detections in xyxy format.
    """
    original_image = Image.open(path_to_image)
    if original_image.mode != "RGB":
        tmp_image = original_image.convert("RGB")
        original_image.close()
        original_image = tmp_image

    annotator = Annotator(
        original_image, line_width=line_width, font_size=font_size, pil=True
    )
    results = paligemma_predictor.detect(
        original_image,
        custom_classes=classes,
        filter_coco_classes=not bool(classes),
    )

    if nms_callable is not None:
        results = nms_callable(results)

    for x1, y1, x2, y2, score, label in results:
        PaliGemmaCocoPredictor.annotate_bbox(
            {
                "annotator": annotator,
                "x1": y1,
                "y1": x1,
                "x2": y2,
                "y2": x2,
                "label": label,
                "score": score,
            }
        )

    annotated_img = annotator.result()

    if save_path:
        plt.imsave(save_path, annotated_img)

    plt.close()
    original_image.close()

    return results, annotated_img


@hydra.main(
    version_base=None,
    config_path="../configs",
    config_name="paligemma_coco_benchmark",
)
def main(cfg: DictConfig):
    distributed_state = PartialState()

    logger.info(OmegaConf.to_yaml(cfg))

    try:
        pg_predictor = PaliGemmaCocoPredictor(
            Path(cfg.model.path),
            distributed_state,
            use_flash_attention=cfg.model.use_flash_attention,
            max_new_tokens=cfg.generation.max_new_tokens,
            do_sample=cfg.generation.do_sample,
            classes_per_call=cfg.coco.classes_per_call,
            batch_size=cfg.generation.batch_size,
            score_aggregation_mode=cfg.coco.score_aggregation_mode,
            max_input_length=cfg.generation.max_input_length,
        )

        path_to_images = Path(cfg.coco.path_to_images)
        json_annotations = Path(cfg.coco.json_annotations)
        images_ids = None
        if cfg.coco.images_ids_file:
            with open(to_absolute_path(cfg.coco.images_ids_file), "r") as f:
                images_ids = json.load(f)

        pg_predictor.process_directory(
            path_to_images,
            json_annotations,
            predictions_folder=Path(cfg.output.predictions_folder),
            images_ids=images_ids,
        )

        # coco_img_example = "000000398742.jpg"
        # results, _ = run_detection(
        #     pg_predictor,
        #     Path(cfg.coco.path_to_images) / coco_img_example,
        #     save_path="test_predictions.jpg"
        # )
        # print(results)
    finally:
        distributed_state.wait_for_everyone()
        distributed_state.destroy_process_group()


if __name__ == "__main__":
    main()
