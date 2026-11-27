#!/usr/bin/env bash
set -euo pipefail

PROJECT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"

check_model() {
    local path="$1"
    local expected_bytes="$2"
    local expected_sha256="$3"

    if [[ ! -f "$path" ]]; then
        echo "Required model file is missing: $path" >&2
        exit 1
    fi

    local actual_bytes
    actual_bytes="$(stat -c '%s' "$path")"
    if [[ "$actual_bytes" != "$expected_bytes" ]]; then
        echo "Unexpected file size for $path: expected $expected_bytes, got $actual_bytes" >&2
        exit 1
    fi

    local actual_sha256
    actual_sha256="$(sha256sum "$path" | cut -d ' ' -f 1)"
    if [[ "$actual_sha256" != "$expected_sha256" ]]; then
        echo "SHA-256 mismatch for $path; re-transfer this file." >&2
        exit 1
    fi
}

check_model \
    "$PROJECT_DIR/audio-deepfake-detection/model/cnn_ast_final.pth" \
    2617240 \
    "98fec46466292d83b269568833f6adc7547b268bf1a037dcf35011a108626362"
check_model \
    "$PROJECT_DIR/audio-deepfake-detection/model/best_threshold.npy" \
    136 \
    "2403688fdab18322e9277df1bc2e2f71c9093b98ce74ef855204a37005354b6e"
check_model \
    "$PROJECT_DIR/deep 1st code and out/fusion_model.h5" \
    1197322264 \
    "848d24a8bbcf96340070b1461924f13f2216076c035cb15161e2bdc3558960b4"

echo "All required detection models are present and verified."
