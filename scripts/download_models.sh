#!/usr/bin/env bash
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
TARGET="${REPO_ROOT}/checkpoints"
mkdir -p "${TARGET}"

usage() {
    echo "Usage: $0 --link-existing DIR"
    echo "       $0 --accept-mast3r-license"
}

if [[ "${1:-}" == "--link-existing" ]]; then
    [[ $# -eq 2 ]] || { usage; exit 2; }
    SOURCE="$(realpath "$2")"
    for name in \
        sam_vit_h_4b8939.pth \
        MASt3R_ViTLarge_BaseDecoder_512_catmlpdpt_metric.pth \
        MASt3R_ViTLarge_BaseDecoder_512_catmlpdpt_metric_retrieval_trainingfree.pth \
        MASt3R_ViTLarge_BaseDecoder_512_catmlpdpt_metric_retrieval_codebook.pkl; do
        [[ -f "${SOURCE}/${name}" ]] && ln -sfn "${SOURCE}/${name}" "${TARGET}/${name}"
    done
    exit 0
fi

if [[ "${1:-}" != "--accept-mast3r-license" ]]; then
    usage
    echo "Read third_party/mast3r/CHECKPOINTS_NOTICE before downloading MASt3R weights." >&2
    exit 2
fi

wget -c -P "${TARGET}" https://dl.fbaipublicfiles.com/segment_anything/sam_vit_h_4b8939.pth
wget -c -P "${TARGET}" https://download.europe.naverlabs.com/ComputerVision/MASt3R/MASt3R_ViTLarge_BaseDecoder_512_catmlpdpt_metric.pth
wget -c -P "${TARGET}" https://download.europe.naverlabs.com/ComputerVision/MASt3R/MASt3R_ViTLarge_BaseDecoder_512_catmlpdpt_metric_retrieval_trainingfree.pth
wget -c -P "${TARGET}" https://download.europe.naverlabs.com/ComputerVision/MASt3R/MASt3R_ViTLarge_BaseDecoder_512_catmlpdpt_metric_retrieval_codebook.pkl
