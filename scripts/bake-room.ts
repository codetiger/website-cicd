/**
 * Offline high-resolution raytraced lighting baker.
 *
 * Builds the room in Node and bakes, in parallel on worker_threads
 * (src/viewer/lighting/bakeJobs.ts; same output for any thread count), high-res:
 *   - 3D Volume AO (24x18x30, 32 rays) for dynamic/movable meshes
 *   - 3D Volume GI (16x12x24, 64 rays) for switchable per-circuit bounce lighting
 *   - UV2 Surface AO + Bent Normals + Per-Circuit Soft Shadowmasks (1024x1024, 64 rays)
 *   - Per-vertex BVH AO for curved static meshes (32 rays)
 *   - The bounced-light atlas (giAtlas.ts: 256x256, 256 gather rays a texel, 4 bounces)
 * and writes a gzip-compressed binary cache to `public/room-bake.bin`.
 *
 * Usage:
 *   npm run bake
 *   npm run bake -- --atlas 1024 --rays 64
 *   npm run bake -- --atlas 2048 --rays 64   (ultra)
 *   npm run bake -- --threads 1              (single-threaded; default: all cores)
 *   npm run bake -- --out /tmp/bake.bin      (write elsewhere, e.g. to compare bakes)
 */
import { mkdirSync, readdirSync, readFileSync, writeFileSync } from 'node:fs';
import { availableParallelism } from 'node:os';
import { join, relative, resolve } from 'node:path';
import { fileURLToPath } from 'node:url';
import { gzipSync } from 'node:zlib';
import { Worker } from 'node:worker_threads';
import * as THREE from 'three';
import { loadRoom } from '../src/room/loader';
import { optimizeStaticMeshes } from '../src/builder/optimize';
import { collectBakeBuffers } from '../src/viewer/lighting/volumeBake';
import { collectGiLightGroups } from '../src/viewer/lighting/volumeGi';
import { prepareSurfaceAtlas, serializeLightGroups } from '../src/viewer/lighting/surfaceBake';
import { sunSite } from '../src/viewer/lighting/giAtlas';
import { runBake, type BakeInputs, type Endpoint } from '../src/viewer/lighting/bakeJobs';
import {
  encodeBakeFile,
  BAKE_CODE_FILES,
  hashBakeCode,
  hashBakeInputs,
  packBakePayload,
} from '../src/viewer/lighting/bakeCache';

function numArg(flag: string, fallback: number): number {
  const idx = process.argv.indexOf(flag);
  if (idx >= 0 && idx + 1 < process.argv.length) {
    const v = Number(process.argv[idx + 1]);
    if (Number.isFinite(v) && v > 0) return v;
  }
  return fallback;
}

const atlasSize = numArg('--atlas', 1024);
const aoRays = numArg('--rays', 64);
const curvedRays = numArg('--curved-rays', 32);
const giRays = numArg('--gi-rays', 64);
const bounceRays = numArg('--bounce-rays', 256);
const rectShadowSamples = numArg('--rect-samples', 8);
const spotShadowSamples = numArg('--spot-samples', 7);
const threads = numArg('--threads', availableParallelism());
const outIdx = process.argv.indexOf('--out');

const rootDir = fileURLToPath(new URL('..', import.meta.url));
const roomDir = join(rootDir, 'room');
const outPath = outIdx >= 0 ? resolve(process.argv[outIdx + 1]) : join(rootDir, 'public', 'room-bake.bin');
const outDir = join(outPath, '..');

const tStart = performance.now();

// 1. Load all room YAML files (same glob filter as src/room/files.ts).
const files: Record<string, string> = {};
for (const f of readdirSync(roomDir, { recursive: true }) as string[]) {
  if (/\.yaml$/.test(f)) {
    const rel = relative(roomDir, join(roomDir, f)).split('\\').join('/');
    files[rel] = readFileSync(join(roomDir, f), 'utf8');
  }
}

console.log(`[bake] ${Object.keys(files).length} YAML files`);
console.log(
  `[bake] quality: atlas=${atlasSize}x${atlasSize}, aoRays=${aoRays}, curvedRays=${curvedRays}, ` +
    `giRays=${giRays}, shadowSamples=${rectShadowSamples}r/${spotShadowSamples}s`,
);

const { room, diagnostics } = loadRoom('room.yaml', files);
for (const d of diagnostics) {
  if (d.level === 'error') console.error(`[bake] error: ${d.where}: ${d.message}`);
}
if (!room || diagnostics.some((d) => d.level === 'error')) {
  process.exit(1);
}

// 2. Match viewer.ts scene preparation exactly so UV2 charts and curved vertices align 1:1.
optimizeStaticMeshes(room.root);
const box = new THREE.Box3().setFromObject(room.root);
const innerBox = box.clone();
const boxSize = box.getSize(new THREE.Vector3());
if (boxSize.x > 1.5 && boxSize.z > 1.5) {
  innerBox.min.x += 0.15;
  innerBox.max.x -= 0.15;
  innerBox.min.z += 0.15;
  innerBox.max.z -= 0.15;
}

const giGroups = collectGiLightGroups(room.root);
const lightGroups = serializeLightGroups(giGroups);
const atlasPrep = prepareSurfaceAtlas(room.root, atlasSize);
const bakeBuffers = collectBakeBuffers(room.root);
if (!bakeBuffers) {
  console.error('[bake] no static shadow-casting geometry found');
  process.exit(1);
}

console.log(
  `[bake] geometry: ${(bakeBuffers.positions.length / 9).toLocaleString()} tris, ` +
    `${atlasPrep.chartCount} charts (${atlasPrep.texelsPerMeter.toFixed(1)} px/m; bounced light ${atlasPrep.giAtlasSize}px, ${atlasPrep.giTexelsPerMeter.toFixed(1)} px/m), ` +
    `${(atlasPrep.curvedPositions.length / 3).toLocaleString()} curved verts ` +
    `(${(atlasPrep.giSamplePositions.length / 3).toLocaleString()} bounced-light points), ` +
    `${giGroups.length} light groups`,
);

// 3. Bake, in parallel.
const tBake = performance.now();
let lastPct = -1;
const spawn = (): Endpoint => {
  // tsx's loader isn't active in worker threads by default (Node would load the .ts file
  // with its own type stripping and fail on extensionless imports): register it first.
  const entry = new URL('./bake-chunk-worker.ts', import.meta.url).href;
  const w = new Worker(`import('tsx/esm/api').then(({ register }) => { register(); return import(${JSON.stringify(entry)}); })`, {
    eval: true,
  });
  return {
    post: (msg, transfer = []) => w.postMessage(msg, transfer),
    onMessage: (cb) => w.on('message', cb),
    onError: (cb) => w.on('error', cb),
    terminate: () => void w.terminate(),
  };
};
const inputs = {
  positions: bakeBuffers.positions,
  albedo: bakeBuffers.albedo,
  boundsMin: [innerBox.min.x, innerBox.min.y, innerBox.min.z],
  boundsMax: [innerBox.max.x, innerBox.max.y, innerBox.max.z],
  atlasSize,
  rasterTris: atlasPrep.rasterTris,
  giAtlasSize: atlasPrep.giAtlasSize,
  giRasterTris: atlasPrep.giRasterTris,
  giSamplePositions: atlasPrep.giSamplePositions,
  giSampleNormals: atlasPrep.giSampleNormals,
  curvedPositions: atlasPrep.curvedPositions,
  curvedNormals: atlasPrep.curvedNormals,
  lightGroups,
  skyColor: room.def.environment?.background ?? '#a9cdee',
  sun: sunSite(room.def.environment),
} satisfies Omit<BakeInputs, 'quality'>;
// The viewer accepts the file only for a room with the same inputs and bake code.
const inputsHash = hashBakeInputs(inputs, hashBakeCode(BAKE_CODE_FILES.map((f) => readFileSync(join(rootDir, f), 'utf8'))));
console.log(`[bake] inputs hash: ${inputsHash}`);
const data = await runBake(
  {
    ...inputs,
    quality: {
      aoVolDims: [24, 18, 30],
      aoVolRays: 32,
      giVolDims: [16, 12, 24],
      giRays,
      aoRays,
      aoDist: 0.65,
      curvedRays,
      rectShadowSamples,
      spotShadowSamples,
      giAtlas: { rays: bounceRays, curvedRays: Math.max(8, bounceRays / 4), bounces: 4 },
    },
  },
  {
    spawn: threads > 1 ? spawn : undefined,
    workers: threads,
    onProgress: (done, total) => {
      const pct = Math.floor((done / total) * 100);
      if (pct >= lastPct + 5 || done === total) {
        lastPct = pct;
        process.stdout.write(`\r[bake] ${String(pct).padStart(3)}% (${((performance.now() - tBake) / 1000).toFixed(1)}s)   `);
      }
    },
  },
);
process.stdout.write('\n');
console.log(`[bake] traced on ${threads > 1 ? `${threads} threads` : 'one thread'} in ${((performance.now() - tBake) / 1000).toFixed(1)}s`);
room.dispose();

const totalMs = performance.now() - tStart;
const { meta, payload } = packBakePayload({ ...data, totalMs });

const compressed = gzipSync(payload, { level: 9 });
const fileBytes = encodeBakeFile(inputsHash, meta, new Uint8Array(compressed.buffer, compressed.byteOffset, compressed.byteLength), true);

mkdirSync(outDir, { recursive: true });
writeFileSync(outPath, fileBytes);

const rawMB = (payload.byteLength / (1024 * 1024)).toFixed(2);
const gzMB = (fileBytes.byteLength / (1024 * 1024)).toFixed(2);
console.log(
  `[bake] wrote ${relative(rootDir, outPath)} (${gzMB} MB compressed, ${rawMB} MB raw, ${(data.activeTexels / 1000).toFixed(0)}k active texels) in ${(totalMs / 1000).toFixed(1)}s`,
);
