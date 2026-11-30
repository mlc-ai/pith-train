#!/bin/bash
# Prepare paired text, image, audio and video data for Omni training.
#
# Usage:
#   bash examples/prepare_omni_data/launch.sh qwen3-omni

set -euo pipefail
export PYTHONUNBUFFERED=1

# Launch the preparation.
SCRIPT=examples/prepare_omni_data/$1/script.py
OUTPUT=logging/prepare_omni_data/${1}.log

mkdir -p $(dirname $OUTPUT) && exec > >(tee $OUTPUT) 2>&1
python3 $SCRIPT
