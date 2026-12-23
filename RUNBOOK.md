# Runbook: re-evaluation with the fixed prompt

Instructions for an agent working on a Linux machine with one or two H100 GPUs.
Everything needed is in this file and this repository.

## 1. Goal

The published open-class results were made with a wrong prompt: it ended with two newlines instead of one.
On 3B-pt with 1 class per call the fix raised macro F1 from 0.33 to 0.42 on the same 500 images.
Re-run a reduced grid of 27 points with the fixed prompt and decide which published conclusions still hold.

**Do not re-run** YOLO or the closed-set (fine-tuned) model. The adapter was trained with the old prompt, so its result is valid.

### Rules

- Go through the stages in order. At a **STOP**, report to the owner and wait for an answer.
- Do not commit, push or upload anything. Never print the Hugging Face token or write it to a file in the repo.
- Do not change the code in the middle of a series. If a fix is needed, stop and report it.
- Never compare results on different sets of images. mAP on 500 images is about 0.035 higher than on all of them.
- Use one batch size for all runs of a model. Rounding depends on it.
- Report what failed or was skipped. Do not fill gaps with guesses.

## 2. What you need

| | Size | Access |
|---|---|---|
| Code, annotations, old predictions (Git LFS) | 0.3 GB | public |
| Python environment | 9 GB, plus about 5 GB of downloads | public |
| COCO val2017 images | 0.8 GB zip + 0.8 GB unpacked | public |
| `paligemma2-3b-pt-448`, `3b-mix-448` | 6.1 GB each | gated |
| `paligemma2-10b-pt-448`, `10b-mix-448`, `10b-pt-224`, `10b-pt-896` | 19.4 GB each | gated |
| `paligemma2-28b-pt-448` | 55.3 GB | gated |

- **Disk:** 180 GB free, or 120 GB without the 28B model. Results take less than 1 GB.
- **RAM:** the weights go through RAM. 64 GB is enough for one process, 128 GB for two processes with 28B.
- **Not needed:** COCO train images, the COCO annotations zip (the file is in the repo), the adapter, Ray, Triton.

**From the owner:** a Hugging Face read token. Its account must have accepted the license on the page of
each of the 7 models. A fine-grained token also needs access to public gated repositories.

## 3. Setup

### 3.1 Check the server and get the code

**No root is needed. Do not use `sudo`** and do not install system packages: the server may be shared.

```bash
nvidia-smi                           # which GPUs are free? do not use GPUs with other people's processes
df -h $HOME; quota -s; free -g       # home directories often have a quota below 180 GB
command -v git git-lfs curl tmux sinfo
```

- **`sinfo` is found:** the server uses Slurm. GPU jobs must go through it. **STOP** and ask the owner how to get a GPU.
- **Not enough space at home:** ask the owner for another folder, such as a data or scratch disk, and use it as `WORK` below.
- **`git` or `curl` is missing:** **STOP** and ask the owner.
- **`tmux` is missing:** see "Long runs" in section 4.

```bash
export WORK=$HOME/paligemma          # or a folder on a bigger disk
export UV_CACHE_DIR=$WORK/cache/uv HF_XET_CACHE=$WORK/cache/xet
export PATH=$HOME/.local/bin:$PATH
mkdir -p $WORK $HOME/.local/bin && cd $WORK
```

Only if `git-lfs` is missing, put it into the home directory:

```bash
curl -L -o git-lfs.tar.gz https://github.com/git-lfs/git-lfs/releases/download/v3.8.1/git-lfs-linux-amd64-v3.8.1.tar.gz
echo "e72cf723a4a660438862282e8aecf3885fc8123e88bfcad534cf6b941a354b75  git-lfs.tar.gz" | sha256sum -c
tar xzf git-lfs.tar.gz && cp git-lfs-3.8.1/git-lfs $HOME/.local/bin/
```

```bash
git lfs install                      # changes only ~/.gitconfig
git clone -b fix/open-class-prompt https://github.com/segis95/paligemma2-detection.git
cd paligemma2-detection
git lfs pull
sha256sum assets/instances_val2017.json
# e8c7f7908f1d7278341fae127d0da654f102f11bd7b21d8aeefa635b8c810b6f
```

If the branch does not exist, **STOP**: `main` has the old prompt.

### 3.2 Python environment

```bash
curl -LsSf https://astral.sh/uv/install.sh | sh && source $HOME/.local/bin/env
uv sync --frozen --python 3.12       # exact versions from uv.lock: torch 2.9.1, transformers 4.57.1
source .venv/bin/activate
python -c "import cv2"               # if libGL.so.1 is missing, see section 8
python -c "import torch; print(torch.__version__, torch.cuda.device_count(), torch.cuda.get_device_name(0), torch.cuda.is_bf16_supported())"
python -m unittest discover tests    # must end with OK
```

Do not upgrade packages: the prompt bug depended on how `transformers` builds the prompt.
Flash Attention is not needed. `accelerate config` is not needed either, the script passes the number of GPUs.

### 3.3 Environment file

Every new shell must start with `source $WORK/env.sh`, with the full path instead of `$WORK`.

```bash
cat > $WORK/env.sh <<EOF
export WORK=$WORK
export REPO=$WORK/paligemma2-detection
export IMAGES=$WORK/coco/val2017
export MODELS=$WORK/models
export RUNS=$WORK/runs
export LOGS=$WORK/logs
export UV_CACHE_DIR=$WORK/cache/uv
export HF_XET_CACHE=$WORK/cache/xet
export PATH=$HOME/.local/bin:\$PATH
export TOKENIZERS_PARALLELISM=false
export LIST500=assets/image_lists/val2017_500_seed0.json
export LIST1000=assets/image_lists/val2017_1000_seed0.json
source $WORK/paligemma2-detection/.venv/bin/activate
cd $WORK/paligemma2-detection
EOF
source $WORK/env.sh && mkdir -p $MODELS $RUNS $LOGS $WORK/coco
```

All commands below are run from the repo root.

### 3.4 Validation images

```bash
curl -L -C - -o $WORK/coco/val2017.zip http://images.cocodataset.org/zips/val2017.zip
stat -c %s $WORK/coco/val2017.zip    # 815585330
python -m zipfile -e $WORK/coco/val2017.zip $WORK/coco
ls $IMAGES | wc -l                   # 5000
```

Of the 5,000 images, 4,952 have annotations. "All images" below means these 4,952.

### 3.5 Models

The owner should run `hf auth login` or set `HF_TOKEN` in the shell. Check the access to all models first:

```bash
hf auth whoami
for m in 3b-pt-448 3b-mix-448 10b-pt-448 10b-mix-448 10b-pt-224 10b-pt-896 28b-pt-448; do
    hf download google/paligemma2-$m config.json --local-dir $WORK/access_check/$m > /dev/null 2>&1 \
        && echo "ok      $m" || echo "DENIED  $m"
done
```

Denied: the owner has to accept the license at `https://huggingface.co/google/paligemma2-<model>`.
Carry on with the models that work.

The revisions are fixed so that the results can be reproduced. A download that breaks continues when started again.

```bash
get() { hf download google/paligemma2-$1 --revision $2 --local-dir $MODELS/paligemma2-$1; }
get 3b-pt-448   bd60523c1ff2b0020c11e68affe65ef0b2379cab
get 10b-pt-448  fee66d71a20d902a2e6263660f104a1c236ca6ab
get 10b-mix-448 b26d16fb4251090ba4a4aa5af9fca1f8248ed5b6
# later, for series B, C and D
get 3b-mix-448  1406c92ec87d32cc6b983239278901b904ba7a51
get 10b-pt-224  86f23f048669c9479367fcbf06c76727c2f7dc6f
get 10b-pt-896  f3377450c11d5c68284036efe49eb09a954bd867
get 28b-pt-448  dc3e6addabdb5541104827a9c93ed522ebd5bb82
```

Keep the folder names: the names of the results are made from them.

## 4. How to run

One command runs one model with several values of `classes_per_call` (cpc), one after another:

```bash
MODEL=$MODELS/paligemma2-10b-pt-448 OUTPUT=$RUNS BATCH_SIZE=40 GPUS=1 IMAGES_IDS=$LIST500 \
    bash run_multiple_inference.sh 80 40 20 2>&1 | tee -a $LOGS/10b-pt-448.log
```

| Variable | Meaning |
|---|---|
| `IMAGES_IDS` | `$LIST500` (default), `$LIST1000`, or `null` for all 4,952 images |
| `BATCH_SIZE` | number of prompts in a batch, see section 5 |
| `GPUS` | how many GPUs share one run |

**Long runs.** A series takes hours and must survive a lost connection, so run it inside `tmux`.
Without `tmux`, put the variables and the command into a script and start it with `nohup bash series.sh > $LOGS/series.log 2>&1 &`.
Watch it with `tail -f` on the log and `nvidia-smi`.

**Shared server.** Before each series check `nvidia-smi` and choose free GPUs by their numbers, for example
`export CUDA_VISIBLE_DEVICES=5` for one GPU or `CUDA_VISIBLE_DEVICES=5,6` with `GPUS=2`. The examples below use GPUs 0 and 1.
Never stop processes of other users.

### Where the results are

Each point has its own folder, `$RUNS/<model>_classes_per_call_<cpc>/`:

| File | Content |
|---|---|
| `metrics.json` | mAP, AR100, precision, recall, micro and macro F1, boxes per image. **Exists only when the run is finished** |
| `all_predictions.json` | all boxes before NMS |
| `run_config.json` | prompt, batch size, versions, git commit |
| `predictions_rank_<n>.jsonl` | finished images, one per line; used to continue the run |

F1, precision and recall are at IoU 0.5 without a score cutoff. Macro F1 is averaged over classes, micro F1 pools all boxes.

Table of many runs on the same images (a few seconds to a few minutes):

```bash
python inference/summarize_runs.py --runs $RUNS/paligemma2-10b-pt-448_* --images_ids $LIST500 \
    --reference paligemma2-10b-pt-448_classes_per_call_10
```

### If something fails

Start **exactly the same command** again. Finished images are not repeated, and finished runs only recompute their metrics.
You may change the number of GPUs or use a longer image list (500 → 1000 → `null`): only the missing images are processed.
A shorter list in the same folder is refused.
You may not change the batch size, the model or cpc in the same folder: the run stops with an error.

### One GPU or two

**One GPU:** `GPUS=1`, run the series one after another.

**Two GPUs, many points (best for a series):** two independent processes, for example pt on one and mix on the other.
Never let two processes work on the same model and cpc.

```bash
# tmux window 1
CUDA_VISIBLE_DEVICES=0 GPUS=1 MODEL=$MODELS/paligemma2-10b-pt-448  OUTPUT=$RUNS BATCH_SIZE=$BS \
    bash run_multiple_inference.sh 80 40 20 4 1 2>&1 | tee -a $LOGS/10b-pt-448.log
# tmux window 2
CUDA_VISIBLE_DEVICES=1 GPUS=1 MODEL=$MODELS/paligemma2-10b-mix-448 OUTPUT=$RUNS BATCH_SIZE=$BS \
    bash run_multiple_inference.sh 80 40 20 4 1 2>&1 | tee -a $LOGS/10b-mix-448.log
```

**Two GPUs, one long run:** `GPUS=2`. Each GPU gets half of the images and the metrics are calculated once at the end.
This mode was tested only with two CPU processes, so check it first in stage 0.

## 5. Batch size

`BATCH_SIZE` counts prompts, not images. An image needs `80 / cpc` prompts, and a batch may contain several images:

| cpc | 1 | 4 | 10 | 20 | 40 | 80 |
|---|---|---|---|---|---|---|
| Prompts per image | 80 | 20 | 8 | 4 | 2 | 1 |
| Images in a batch of 80 | 1 | 4 | 10 | 20 | 40 | 80 |
| Images in a batch of 40 | half | 2 | 5 | 10 | 20 | 40 |

So the batch size does **not** need tuning for each cpc. Memory depends on the number of prompts in the batch, and
cpc 80 has the longest ones. Find the largest batch that fits at cpc 80 and use it for every cpc of that model:

```bash
CUDA_VISIBLE_DEVICES=0 python inference/find_batch_size.py --model $MODELS/paligemma2-10b-pt-448 \
    --images $IMAGES --batch_sizes 20 40 80 160 --classes_per_call 1 4 10 20 40 80 2>&1 | tee $LOGS/batch_10b-pt-448.log
```

It tests the worst case, prints `BATCH_SIZE=...` (at most 90% of the memory), then the real seconds per image for each cpc
and the hours for 500, 1000 and 4,952 images. If the seconds per prompt stop falling between two sizes, take the smaller one.

| Model | `--batch_sizes` to try | `--classes_per_call` |
|---|---|---|
| 3B-448 | 40 80 160 | 1 10 40 80 |
| 10B-448 | 20 40 80 160 | 1 4 10 20 40 80 |
| 10B-224 | 40 80 160 | 1 4 10 |
| 10B-896 | 4 8 16 20 40 | 1 4 10 |
| 28B-448 | 4 8 16 20 40 | 4 |

pt and mix of the same size need the same memory: test pt, use the result for both.
Write the chosen sizes to `$WORK/batch_sizes.txt` and do not change them afterwards.

Known speed for orientation, 3B on an RTX 3090: 10 s per image at cpc 1, 2.4 s at cpc 20, 0.64 s at cpc 80. H100 was not measured.

## 6. What is calculated

27 points. pt and mix, all sizes and all resolutions share cpc values, so they can be compared directly.

| Series | Model | cpc | Points |
|---|---|---|---|
| A | 10B-pt-448, 10B-mix-448 | 1, 4, 10, 20, 40, 80 | 12 |
| B | 3B-pt-448, 3B-mix-448 | 1, 10, 40, 80 | 8 |
| C | 10B-pt-224, 10B-pt-896 | 1, 4, 10 | 6 |
| D | 28B-pt-448 | 4 | 1 |

Four of them are run on all images whatever the sample size. They are the **reference runs**:
10B-pt@10, 10B-mix@10, 3B-pt@10, 3B-mix@10.

### Why reference runs

The full result of any other point is estimated from its family's reference:

    reference on all images + (point - reference on the same 500 images)

It matters because the 500-image list favours the mix models. With the old prompt, 10B-mix@10 minus 10B-pt@1
was −0.003 mAP on all images, but +0.024 on our 500 and +0.020 on our 1000.
So compare **mix with pt only through the `full (estimate)` columns**, each estimated from its own family's reference.
Within one model (different cpc), the difference on the sample can be used directly.

### Expected precision

Measured on the old full runs, 95% margin of a difference between two runs:

| | 500 images | 1000 images |
|---|---|---|
| Same model, different cpc: mAP | ±0.015 | ±0.010 |
| Different models: mAP | ±0.020 | ±0.013 |
| Same model, different cpc: macro F1 | ±0.018 | ±0.012 |
| Different models: macro F1 | ±0.025 | ±0.016 |

**A difference below its margin is a tie.** Write "tie", not "slightly better".

## 7. Stages

### Stage 0. Smoke test (first, on 3B-pt)

```bash
python -c "import json, os; ids = json.load(open(os.environ['LIST500'])); json.dump(ids[:20], open(os.environ['WORK'] + '/ids20.json', 'w'))"
MODEL=$MODELS/paligemma2-3b-pt-448 OUTPUT=$WORK/smoke1 BATCH_SIZE=20 IMAGES_IDS=$WORK/ids20.json bash run_multiple_inference.sh 80
# only with two GPUs:
MODEL=$MODELS/paligemma2-3b-pt-448 OUTPUT=$WORK/smoke2 BATCH_SIZE=20 IMAGES_IDS=$WORK/ids20.json GPUS=2 bash run_multiple_inference.sh 80
cat $WORK/smoke*/*/metrics.json
```

- `run_config.json` must contain `"last_prompt_token_id": 108`.
- With two GPUs there must be `predictions_rank_0.jsonl` and `predictions_rank_1.jsonl` with 10 images each, and the metrics
  must be close to the ones from one GPU (rounding changes a few boxes). If `GPUS=2` fails, use one process per GPU everywhere.

### Stage 1. Reproduce a known result

Find the batch size for 3B (section 5), then run 3B-pt@1 on the 500 images:

```bash
MODEL=$MODELS/paligemma2-3b-pt-448 OUTPUT=$RUNS BATCH_SIZE=$BS bash run_multiple_inference.sh 1 2>&1 | tee -a $LOGS/3b-pt-448.log
python inference/compare_runs.py --annotations assets/instances_val2017.json --images_ids $LIST500 \
    --old assets/predictions/paligemma2-3b-pt-448_classes_per_call_1.json \
    --new $RUNS/paligemma2-3b-pt-448_classes_per_call_1/all_predictions.json
```

| 500 images | mAP | Precision | Recall | micro F1 | macro F1 | Boxes per image |
|---|---|---|---|---|---|---|
| Old prompt | 0.263 | 0.316 | 0.414 | 0.358 | 0.332 | 9.0 |
| **Fixed prompt, expected** | **0.270** | 0.471 | 0.382 | 0.422 | 0.422 | 5.6 |

The old row must match exactly: it is only a recalculation. The new one must be within ±0.01 (boxes: ±0.3).
**STOP** if it is not: the setup is different and all later numbers would be wrong.

### Stage 2. Time estimate and two full runs

1. Find the batch size and the speed for 10B-pt-448.
2. Run the two 10B reference points on **all** images. They have a middle cpc, so they are much cheaper than cpc 1.

```bash
for m in 10b-mix-448 10b-pt-448; do
    MODEL=$MODELS/paligemma2-$m OUTPUT=$RUNS BATCH_SIZE=$BS IMAGES_IDS=null bash run_multiple_inference.sh 10 2>&1 | tee -a $LOGS/$m.log
done
```

With two GPUs give each GPU one model, as in section 4.

3. First conclusion, the effect of the prompt on a full run:

```bash
python inference/summarize_runs.py --reference paligemma2-10b-mix-448_classes_per_call_10.json --runs \
    assets/predictions/paligemma2-10b-mix-448_classes_per_call_10.json $RUNS/paligemma2-10b-mix-448_classes_per_call_10
```

The `.json` row is the old prompt (published mAP 0.220), the other row is the new one.

### Stage 3. 500, 1000 or all images?

```bash
python inference/check_sample_size.py --runs $RUNS/paligemma2-10b-mix-448_classes_per_call_10 $RUNS/paligemma2-10b-pt-448_classes_per_call_10
```

It draws 200 random sets of 500 and of 1000 images from the full runs and shows how far the difference between
the two models on a set is from the difference on all images.

Decide in this order:

1. **All images**, if the owner's GPU time allows it. Hours for the grid = sum over the 27 points of
   `seconds per image × 4952 / 3600`, divided by the number of GPUs. Nothing has to be estimated then.
2. **500 images**, if the largest margin is at most 0.025 for mAP and 0.030 for macro F1.
   The old runs gave 0.020 and 0.026.
3. **1000 images** otherwise.

Starting with 500 is never wasted: any run can be extended to 1000 or to all images later.
After each series, extend only the points whose difference matters for a conclusion and is below the margin.
If it is still below the margin on 1000 images, call it a tie.

**STOP.** Send the owner the table of seconds per image, the hours for 500, 1000 and all images, the output of the check, and your choice.
Speeds of models that are not downloaded yet can be measured now or marked as unknown.

### Stage 4. Series, in this order

Within a series, start with large cpc values: they are the fastest and show problems early.
After each series, make the table, write down the conclusions and send a short report. Do not wait for an answer unless something is wrong.

| Order | Series | Commands: model, then cpc | Images |
|---|---|---|---|
| 1 | **A. 10B, pt and mix** | `10b-pt-448`: 80 40 20 4 1; `10b-mix-448`: 80 40 20 4 1 | chosen size |
| 2 | **B. 3B, pt and mix** | `3b-pt-448`: 10; `3b-mix-448`: 10 | `null` |
| | | `3b-pt-448`: 80 40 1; `3b-mix-448`: 80 40 1 | chosen size |
| 3 | **C. Resolution** | `10b-pt-224`: 10 4 1; then `10b-pt-896`: 10 4 1 | chosen size |
| 4 | **D. 28B** | `28b-pt-448`: 4 on `$WORK/ids20.json`, then more | 20, then chosen size |
| 5 | **E. Final numbers** | the best pt and the best mix point of 10B, and of 3B if it is not worse | `null` |

If time runs out, stop after a finished series. A alone covers the main plot, A and B the main conclusions.

**Tables.** One command per family, each with its own reference:

```bash
table() { python inference/summarize_runs.py --images_ids $LIST500 --reference paligemma2-$1_classes_per_call_10 --runs "${@:2}"; }
table 10b-pt-448  $RUNS/paligemma2-10b-pt-*       # series A and C
table 10b-mix-448 $RUNS/paligemma2-10b-mix-448_*
table 3b-pt-448   $RUNS/paligemma2-3b-pt-448_*
table 3b-mix-448  $RUNS/paligemma2-3b-mix-448_*
```

With 1000 images use `$LIST1000`. If all runs are full, drop `--images_ids`.

**Series D.** After the 20 images, look at the boxes. In the old run, 28B found nothing on 1,555 of 4,952 images and 34% of its boxes
covered the whole image. Count both again:

```bash
python - $RUNS/paligemma2-28b-pt-448_classes_per_call_4 <<'PY'
import json, sys
from pathlib import Path
sizes = {i["id"]: (i["width"], i["height"]) for i in json.load(open("assets/instances_val2017.json"))["images"]}
done = {}
for file in Path(sys.argv[1]).glob("predictions_rank_*.jsonl"):
    for line in file.read_text().splitlines():
        if line:
            item = json.loads(line)
            done[item["image_id"]] = item["predictions"]
boxes = [p for found in done.values() for p in found]
whole = sum(p["bbox"][2] * p["bbox"][3] > 0.95 * sizes[p["image_id"]][0] * sizes[p["image_id"]][1] for p in boxes)
print(f"{len(done)} images, {sum(not found for found in done.values())} without boxes, {len(boxes)} boxes, {whole} cover the whole image")
PY
```

If most images have no boxes or most boxes cover the whole image, the model still fails: run the 500 images to have a number,
do not extend further, and report it as "does not work out of the box", without claiming a reason.

**Series E.** Take the points with the highest `mAP, full (estimate)`. If two are tied, take the cheaper one (larger cpc) and say so.
Extend them with `IMAGES_IDS=null`. Only these measured full numbers go to the README, never an estimate.

### Stage 5. Conclusions

For each question give the answer, the numbers with margins, and whether the published statement holds, changes or is a tie.

| # | Question | Published statement | Compare | Needs |
|---|---|---|---|---|
| 1 | What did the prompt bug change? | – | old and new run of the same point, see below | stages 1–2, A, C, D |
| 2 | Which cpc is best? | pt: 1, mix: 10 | cpc within one model, mAP and macro F1 separately | A, B |
| 3 | Is mix better than pt? | best mix 0.220 vs best pt 0.223 at 10B | `full (estimate)` at the same cpc and best against best | A, B |
| 4 | Is 10B better than 3B? | "10B is slightly better" (but at cpc 1 it was 0.223 vs 0.239 for 3B) | `full (estimate)` at the same cpc | A, B |
| 5 | Does resolution help? | 224 is worse, 896 no better than 448 | 224 and 896 against 10B-pt-448 at the same cpc | A, C |
| 6 | Does 28B fail? | mAP 0.009 | against 10B-pt@4 | A, D |
| 7 | Does the number of boxes grow with cpc? | yes, and mix gives more boxes than pt | boxes per image, precision, recall | A, B |
| 8 | What is the best open-class result? | 0.239 (3B-pt@1) | full runs only | E |

- **Holds:** the difference has the same sign and is above its margin. **Changed:** the opposite sign and above the margin. **Tie:** otherwise.
- For two `full (estimate)` values with different references, the margin of their difference is `sqrt(margin1² + margin2²)`.
- mAP and macro F1 can disagree: with the old prompt, 10B-pt was best at cpc 1 by mAP and at cpc 8–10 by macro F1. Report both.
- Do not explain results by architecture or training: these runs cannot show that.

**Question 1.** Old predictions exist in `assets/predictions/` for 10B-pt@1, 10B-pt@40, 10B-mix@10, 3B-pt@1, 224@1, 896@1 and 28B@4.
Compare each with the new run by `compare_runs.py`, as in stage 1, with the image list used for the series.
For two runs on all images use `summarize_runs.py`, as in stage 2.

### What to hand over

1. `report.md`: the tables of all series, the answers to the 8 questions, deviations from this plan, total GPU hours.
2. `paligemma_results.tar.gz` with all runs and logs:

```bash
tar czf $WORK/paligemma_results.tar.gz -C $WORK runs logs batch_sizes.txt report.md
```

## 8. Troubleshooting

| Problem | What to do |
|---|---|
| Process killed, machine restarted | Same command again |
| `N image(s) failed, no metrics calculated` | Find the reason in the log, then the same command: only these images are processed |
| `CUDA out of memory` | Check with `nvidia-smi` that nothing else uses the GPU. If the batch is too large, take a smaller one and re-run **all** points of this model with a new `OUTPUT` folder |
| `A run can only be extended` | The folder already has more images. Use the longer list; tables can still be made for the shorter one |
| `holds a run with other settings` | The batch size, model or cpc differs from the saved run. Use the old values or a new `OUTPUT` folder |
| `Every prompt must end with a single newline token` | Wrong version of `transformers`: `uv sync --frozen --python 3.12` |
| `ModuleNotFoundError` | The environment is not active: `source $WORK/env.sh` |
| `libGL.so.1: cannot open shared object file` | `uv pip uninstall opencv-python opencv-python-headless && uv pip install opencv-python-headless==4.11.0.86` |
| JSON error in `assets/` | Git LFS files were not downloaded: `git lfs pull` |
| `Cannot access gated repo` | The token is missing or expired, or the license is not accepted |
| `torch.cuda.is_available()` is `False` | The NVIDIA driver is too old for CUDA 12.8. Ask the owner, do not reinstall the driver |
| `GPUS=2` hangs or fails | Stop it and run one process per GPU (section 4) |

## Appendix. Old results on all images (wrong prompt)

mAP / macro F1, for orientation only.

| cpc | 10B-pt-448 | 10B-mix-448 | 3B-pt-448 | 3B-mix-448 | 10B-pt-224 | 10B-pt-896 | 28B-pt-448 |
|---|---|---|---|---|---|---|---|
| 1 | 0.223 / 0.407 | 0.176 / 0.463 | 0.239 / 0.332 | 0.103 / 0.345 | 0.192 / 0.417 | 0.218 / 0.389 | |
| 4 | 0.215 / 0.431 | 0.205 / 0.470 | | | 0.173 / 0.243 | 0.193 / 0.392 | 0.009 / 0.051 |
| 8 | 0.213 / 0.435 | | 0.199 / 0.340 | 0.210 / 0.467 | 0.077 / 0.128 | | |
| 10 | 0.210 / 0.435 | 0.220 / 0.478 | | | | | |
| 20 | 0.205 / 0.431 | 0.198 / 0.427 | | | | | |
| 40 | 0.186 / 0.397 | 0.158 / 0.347 | | | | | |
| 80 | 0.167 / 0.358 | 0.128 / 0.282 | | | | | |
