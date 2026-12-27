#!/usr/bin/env bash
set -euo pipefail

DEST="${1:?usage: download_models.sh <dest-dir>}"
mkdir -p "${DEST}"

BASE="https://github.com/KeeE-dor/manga-remake-ui/releases/download/models-v1"
for f in matcher_resnet50.onnx ctd.onnx dinov2_vits14.onnx xfeat_backbone.onnx xfeat_backbone.onnx.data; do
  curl -fL --connect-timeout 30 --retry 5 --retry-delay 3 -o "${DEST}/${f}" "${BASE}/${f}"
done
curl -fL --connect-timeout 30 --retry 5 --retry-delay 3 -o "${DEST}/koharu.safetensors" \
  "https://huggingface.co/mayocream/koharu-layout-highres/resolve/main/model.safetensors"
curl -fL --connect-timeout 30 --retry 5 --retry-delay 3 -o "${DEST}/roma.pt" \
  "https://github.com/Parskatt/RoMaV2/releases/download/v2.0.1/romav2.0.1.pt"
