#!/usr/bin/env bash
set -euo pipefail

# Builds the real GameTiger C++ OS into public/gametiger/gametiger.{js,wasm}.
# Usage: ./scripts/gametiger-wasm/build.sh [/path/to/GameTiger]

SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
REPO_ROOT="$(cd "$SCRIPT_DIR/../.." && pwd)"
GT_DIR="${1:-/Users/codetiger/.gemini/antigravity-cli/brain/7cea4e40-4d13-499c-bdee-fb4bf9214497/scratch/GameTiger}"
OUT_DIR="$REPO_ROOT/public/gametiger"

mkdir -p "$OUT_DIR"

em++ -O2 -std=c++14 \
  -I"$SCRIPT_DIR/pico_stubs" \
  -I"$GT_DIR" \
  -Wno-write-strings -Wno-narrowing -Wno-unused-value -Wno-switch \
  "$SCRIPT_DIR/wasm_main.cpp" \
  "$GT_DIR/core/image.cpp" \
  "$GT_DIR/core/intmath.cpp" \
  "$GT_DIR/core/tilemap.cpp" \
  "$GT_DIR/core/level.cpp" \
  "$GT_DIR/screens/splashscreen.cpp" \
  "$GT_DIR/screens/menuscreen.cpp" \
  "$GT_DIR/screens/snakescreen.cpp" \
  "$GT_DIR/screens/gameboyscreen.cpp" \
  "$GT_DIR/screens/g2048screen.cpp" \
  "$GT_DIR/screens/tetrisscreen.cpp" \
  "$GT_DIR/screens/minescreen.cpp" \
  "$GT_DIR/screens/ticscreen.cpp" \
  "$GT_DIR/screens/pa2screen.cpp" \
  "$GT_DIR/screens/aboutscreen.cpp" \
  "$GT_DIR/screens/settingsscreen.cpp" \
  -s MODULARIZE=1 \
  -s EXPORT_ES6=1 \
  -s EXPORT_NAME=createGameTiger \
  -s ENVIRONMENT=web \
  -s ALLOW_MEMORY_GROWTH=1 \
  -s INITIAL_MEMORY=16777216 \
  -s EXPORTED_FUNCTIONS='["_gt_init","_gt_reset","_gt_set_key","_gt_tick","_gt_get_rgba","_gt_get_screen_id","_gt_set_highscore","_gt_get_highscore","_gt_consume_score_dirty"]' \
  -s EXPORTED_RUNTIME_METHODS='["HEAPU8"]' \
  -o "$OUT_DIR/gametiger.js"

ls -lh "$OUT_DIR/gametiger.js" "$OUT_DIR/gametiger.wasm"
