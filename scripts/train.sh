#!/usr/bin/env bash
# Train BeamFormer: all three stages, in order, on every visible GPU.
#
#   bash scripts/train.sh                                      # synthesized (OTF) scenes, no dataset needed
#   bash scripts/train.sh --data csi --csi-root /path/to/csi   # simulated CSI
#
# Describe your antenna array in configs/array.py first; for CSI, the array the files were generated with.
#
# Optional environment variables:
#   CUDA_VISIBLE_DEVICES   GPUs to use (default: all)
#   BATCH_SIZE             per-GPU batch of stages 1 and 2 (default: training.batch_size, 120)
#
# Run the same command again after an interruption: finished stages are skipped, and stages 1 and 2
# continue from their latest checkpoint.

set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."

data=otf
csi_root="${BF_CSI_ROOT:-}"
while [[ $# -gt 0 ]]; do
    case "$1" in
        --data) data="${2:?--data needs otf or csi}"; shift 2 ;;
        --csi-root) csi_root="${2:?--csi-root needs a directory}"; shift 2 ;;
        -h|--help) sed -n '2,/^$/s/^# \{0,1\}//p' scripts/train.sh; exit 0 ;;
        *) echo "Unknown option: $1 (see --help)" >&2; exit 2 ;;
    esac
done

data_args=(--data "$data")
case "$data" in
    otf) ;;
    csi) [[ -d "$csi_root" ]] || { echo "--data csi needs a dataset: pass --csi-root or set BF_CSI_ROOT" >&2; exit 2; }
         data_args+=(--csi-root "$csi_root") ;;
    *) echo "--data must be otf or csi, not $data" >&2; exit 2 ;;
esac

gpus="$(python -W ignore -c 'import torch; print(torch.cuda.device_count())')"
[[ "$gpus" -gt 0 ]] || { echo "No GPU is visible to PyTorch" >&2; exit 1; }
# Explicit, so a personal Accelerate config cannot change the run. Precision is training.precision.
launch=(accelerate launch --num_processes "$gpus" --num_machines 1 --mixed_precision no --dynamo_backend no)
if [[ "$gpus" -gt 1 ]]; then
    # A free port, so several runs can share a machine.
    port="$(python -c 'import socket; s = socket.socket(); s.bind(("", 0)); print(s.getsockname()[1])')"
    launch+=(--multi_gpu --main_process_port "$port")
fi
batch_args=()
[[ -n "${BATCH_SIZE:-}" ]] && batch_args=(--batch-size "$BATCH_SIZE")

run_stage() {  # number, config
    local folder="saved_models/$data/$2"
    echo "== Stage $1/3: $2 ($data, $gpus GPU) =="
    # A finished stage returns at once, after checking that it used the current settings.
    "${launch[@]}" -m beamformer.train --config "$2" "${data_args[@]}" ${batch_args[@]+"${batch_args[@]}"}
    [[ -f "$folder/FINISHED.json" ]] || { echo "$2 stopped early; run the same command to continue" >&2; exit 3; }
}

run_stage 1 pre_train
run_stage 2 co_train

echo "== Stage 3/3: arn ($data, $gpus GPU) =="
model="saved_models/$data/co_train"
arn="ARN_saved_models/$data/arn"
if [[ -f "$arn/model_epoch_final.pth" && "$arn/model_epoch_final.pth" -nt "$model/generator_epoch_final.pth" ]]; then
    echo "$arn already finished"
elif compgen -G "$arn/*.pth" > /dev/null; then
    echo "$arn holds an unfinished or outdated ARN, which cannot be resumed. Move it away and run the same command." >&2
    exit 1
else
    "${launch[@]}" -m beamformer.train_ARN --config arn "${data_args[@]}"
fi

echo "Done. Use the model with:"
echo "    from beamformer import BeamFormer"
echo "    model = BeamFormer.from_pretrained(\"$model\", arn=\"$arn\")"
