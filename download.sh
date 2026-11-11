#!/bin/bash

# Download auraface-onnx model weights from GitHub releases
# Usage: ./download.sh

BASE_URL="https://github.com/yakhyo/auraface-onnx/releases/download/weights"

WEIGHTS_DIR="weights"
mkdir -p ${WEIGHTS_DIR}

echo "Downloading model weights..."

echo "Downloading AuraFace ResNet100 (auraface_r100.onnx)..."
curl -L "${BASE_URL}/auraface_r100.onnx" -o "${WEIGHTS_DIR}/auraface_r100.onnx"

echo "Done! Weights saved to ${WEIGHTS_DIR}/"
ls -lh ${WEIGHTS_DIR}/
