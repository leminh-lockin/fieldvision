#!/usr/bin/env bash
# Download the raw NFL Kaggle data into data/raw/.
#
# BEFORE RUNNING: open each competition page on kaggle.com while logged in and click
# "Join Competition" / accept the rules:
#   https://www.kaggle.com/competitions/nfl-impact-detection/rules
#   https://www.kaggle.com/competitions/nfl-player-contact-detection/rules
# Without that, `kaggle competitions download` fails with a bare "403 Forbidden" and no
# explanation (listing files still works, which makes it look like an auth problem).
#
# Credentials: either export KAGGLE_API_TOKEN=KGAT_... (new-style token) or put a legacy
# kaggle.json in ~/.kaggle/. Never commit the token.
#
# What you get:
#   nfl-impact-detection/       image_labels.csv (9,947 labelled stills in images/),
#                               train_labels.csv (a.k.a. "video labels": 120 train videos
#                               in train/, per-frame helmet boxes + impact flags)
#   nfl-player-contact-detection/  train_labels.csv (frame-level contact labels),
#                               train_player_tracking.csv (10 Hz tracking),
#                               train_video_metadata.csv
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
RAW="${RAW_DIR:-$ROOT/data/raw}"
KAGGLE="${KAGGLE:-$ROOT/.venv/bin/kaggle}"
command -v "$KAGGLE" >/dev/null || KAGGLE=kaggle

mkdir -p "$RAW"

# --- nfl-impact-detection: full competition archive (~3 GB) ---
IMPACT="$RAW/nfl-impact-detection"
if [[ -f "$IMPACT/image_labels.csv" && -f "$IMPACT/train_labels.csv" ]]; then
    echo "[skip] $IMPACT already extracted"
else
    mkdir -p "$IMPACT"
    "$KAGGLE" competitions download -c nfl-impact-detection -p "$IMPACT"
    unzip -q -o "$IMPACT/nfl-impact-detection.zip" -d "$IMPACT"
    rm -f "$IMPACT/nfl-impact-detection.zip"
fi

# --- nfl-player-contact-detection: only the CSVs (the videos are ~30 GB we don't need yet) ---
CONTACT="$RAW/nfl-player-contact-detection"
mkdir -p "$CONTACT"
for f in train_labels.csv train_player_tracking.csv train_video_metadata.csv; do
    if [[ -f "$CONTACT/$f" ]]; then
        echo "[skip] $CONTACT/$f"
        continue
    fi
    "$KAGGLE" competitions download -c nfl-player-contact-detection -f "$f" -p "$CONTACT"
    # Kaggle zips large single files; small ones arrive as-is.
    if [[ -f "$CONTACT/$f.zip" ]]; then
        unzip -q -o "$CONTACT/$f.zip" -d "$CONTACT"
        rm -f "$CONTACT/$f.zip"
    fi
done

echo "Done. Contents of $RAW:"
du -sh "$RAW"/*
