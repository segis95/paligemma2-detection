#!/bin/bash
# Runs the open class benchmark for several values of classes_per_call.
# An interrupted run continues where it stopped when started again.
# A finished run is extended when started again with a longer list of images.
#
# MODEL=/path/to/paligemma2-10b-pt-448 IMAGES=/path/to/val2017 OUTPUT=/path/to/runs \
#     bash run_multiple_inference.sh 1 4 10 20 40 80
#
# Optional: GPUS (1), BATCH_SIZE (40), IMAGES_IDS (the 500 images list; "null" for all).
set -euo pipefail

: "${MODEL:?path to the model}" "${IMAGES:?path to COCO val2017 images}" "${OUTPUT:?output folder}"
[ $# -gt 0 ] || { echo "Usage: $0 classes_per_call..." >&2; exit 1; }

cd "$(dirname "$0")"
images_ids=${IMAGES_IDS:-assets/image_lists/val2017_500_seed0.json}
output=$(realpath -m "$OUTPUT")

failed=()
for value in "$@"; do
    accelerate launch --num_processes "${GPUS:-1}" inference/paligemma_coco_benchmark.py \
        model.path="$MODEL" \
        generation.batch_size="${BATCH_SIZE:-40}" \
        coco.classes_per_call="$value" \
        coco.path_to_images="$IMAGES" \
        coco.json_annotations="$PWD/assets/instances_val2017.json" \
        coco.images_ids_file="$images_ids" \
        output.predictions_folder="$output/$(basename "$MODEL")_classes_per_call_$value" \
        || failed+=("$value")
done

if [ ${#failed[@]} -gt 0 ]; then
    echo "FAILED classes_per_call: ${failed[*]}. Start again to continue them." >&2
    exit 1
fi
