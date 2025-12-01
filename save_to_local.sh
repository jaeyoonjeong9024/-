#!/usr/bin/env bash
set -euo pipefail

# Usage: ./save_to_local.sh /desired/path
# Copies the repository contents (excluding .git) into the target directory.

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
TARGET_DIR="${1:-$HOME/gachon_recommender}"

mkdir -p "$TARGET_DIR"

rsync -av --exclude '.git' --exclude '__pycache__' --exclude '*.pyc' "$SCRIPT_DIR"/ "$TARGET_DIR"/

echo "Project copied to $TARGET_DIR"
