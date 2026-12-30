#!/usr/bin/env bash
# Builds the whole site into ./dist:
#
#   /                this repo: the 3D room (Vite, base "/"); public/ adds /projects/ and /design-system/
#   /blog/           projects/blog         Astro, base "/blog"
#   /avarta/         projects/avarta       Rust wasm -> Vite, relative base
#   /resume/         projects/resume       Vite (game + static résumé), base "/resume/"
#   /tamil/          projects/tamil        Rust wasm, static (no bundler)
#   /earth/          projects/vishwakarma  Vite viewer, tiles + labels streamed from R2
#   /gametiger/      projects/gametiger    Zola static site (coexists with public/gametiger/*.wasm)
#
# Needs node + npm, rust + wasm-pack, zola. MINIFY=0 skips the minify pass.
# GTM_ID=GTM-XXXXXXX adds that Google Tag Manager container to every page (scripts/analytics.mjs);
# unset (the default outside the deploy) adds none.
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
DIST="$ROOT/dist"
# the shared CSS every page links at /design-system/; the sub-projects' dev servers read this
export DESIGN_SYSTEM_DIR="$ROOT/public/design-system"
cd "$ROOT"

# Only when one is missing, so a modified submodule working tree is never clobbered.
if [ ! -f projects/blog/package.json ] \
  || [ ! -f projects/avarta/web/package.json ] \
  || [ ! -f projects/resume/package.json ] \
  || [ ! -f projects/tamil/wasm/Cargo.toml ] \
  || [ ! -f projects/vishwakarma/web/package.json ] \
  || [ ! -f projects/gametiger/config.toml ]; then
  echo "==> Initializing submodules"
  git submodule update --init --recursive
fi

echo "==> room (Vite) -> /"
# First: vite build empties dist/. The lighting is pre-baked (public/room-bake.bin), so no bake here.
rm -rf "$DIST"
npm ci
npm run build

echo "==> blog (Astro) -> /blog/"
(cd projects/blog && npm ci && npm run build)
mkdir -p "$DIST/blog"
cp -R projects/blog/dist/. "$DIST/blog/"

echo "==> avarta (Rust wasm + Vite) -> /avarta/"
(
  cd projects/avarta
  # --out-dir is relative to the crate, so this lands in web/pkg
  wasm-pack build crates/avarta-wasm --target web --release --out-dir ../../web/pkg
  cd web && npm ci && npm run build
)
mkdir -p "$DIST/avarta"
cp -R projects/avarta/web/dist/. "$DIST/avarta/"

echo "==> resume (Vite) -> /resume/"
(cd projects/resume && npm ci && npm run build)
mkdir -p "$DIST/resume"
cp -R projects/resume/dist/. "$DIST/resume/"

echo "==> tamil (Rust wasm, static) -> /tamil/"
(cd projects/tamil && wasm-pack build wasm --target web --release --out-dir pkg)
mkdir -p "$DIST/tamil/pkg"
cp projects/tamil/web/index.html "$DIST/tamil/"
cp -R projects/tamil/web/css projects/tamil/web/js "$DIST/tamil/"
cp projects/tamil/wasm/pkg/tamil_yaappu_wasm.js projects/tamil/wasm/pkg/tamil_yaappu_wasm_bg.wasm "$DIST/tamil/pkg/"

echo "==> earth (Vite) -> /earth/"
# Tiles (~3.2 GB) and labels (~0.4 GB) are never bundled: the viewer streams them from R2.
# Both bases must end in "/", and VITE_LABELS_BASE must be set or every label tile 404s.
: "${VISHWAKARMA_TILE_BASE:=https://voxel-data.codetiger.in/pyramid_v2/}"
: "${VISHWAKARMA_LABELS_BASE:=https://voxel-data.codetiger.in/labels/}"
(
  cd projects/vishwakarma/web
  # a local checkout may have the generated pyramids in public/: move them aside for the build
  for d in pyramid pyramid_v2 labels; do
    if [ -d "public/$d" ]; then mv "public/$d" "../$d.aside"; fi
  done
  trap 'for a in "$ROOT/projects/vishwakarma"/*.aside; do [ -e "$a" ] && mv "$a" "$ROOT/projects/vishwakarma/web/public/$(basename "${a%.aside}")"; done' EXIT
  npm ci
  VITE_TILE_BASE="$VISHWAKARMA_TILE_BASE" VITE_LABELS_BASE="$VISHWAKARMA_LABELS_BASE" npm run build
)
mkdir -p "$DIST/earth"
cp -R projects/vishwakarma/web/dist/. "$DIST/earth/"

echo "==> gametiger (Zola) -> /gametiger/"
: "${GAMETIGER_BASE_URL:=https://codetiger.in/gametiger}"
(cd projects/gametiger && zola build --base-url "$GAMETIGER_BASE_URL" --output-dir public --force)
mkdir -p "$DIST/gametiger"
# Coexists with public/gametiger/{gametiger.js,gametiger.wasm} copied by the room build.
cp -R projects/gametiger/public/. "$DIST/gametiger/"
rm -f "$DIST/gametiger/robots.txt"
# Markdown content in projects/gametiger uses root-relative /apps/, /img/, /demos/, etc.
# Rewrite those to /gametiger/... so all links and images resolve under the subpath mount.
node --input-type=module -e '
  import fs from "node:fs";
  import path from "node:path";
  const root = process.argv[1];
  const walk = (d) => fs.readdirSync(d, { withFileTypes: true }).flatMap((e) => {
    const p = path.join(d, e.name);
    return e.isDirectory() ? walk(p) : e.name.endsWith(".html") ? [p] : [];
  });
  for (const file of walk(root)) {
    const src = fs.readFileSync(file, "utf8");
    const out = src.replace(/\b(href|src)=("|\x27)\/(?!\/|gametiger(?:\/|\2))/g, "$1=$2/gametiger/");
    if (out !== src) fs.writeFileSync(file, out);
  }
' "$DIST/gametiger"

echo "==> Analytics"
node scripts/analytics.mjs

if [ "${MINIFY:-1}" != "0" ]; then
  echo "==> Minifying"
  node scripts/minify.mjs
fi

echo "==> Done: $DIST"
