/**
 * Web Worker for the live bake (when no pre-baked file matches). It coordinates
 * the parallel bake (bakeJobs.ts) over chunk workers (bakeChunkWorker.ts), or
 * bakes alone where workers can't start workers. It bakes:
 *  1. 3D Volume AO (for dynamic/movable meshes like the ceiling fan & keyboard drawer).
 *  2. 3D Volume GI (sky L1 + per-switch-group L0 bounce with shadow-ray occlusion).
 *  3. High-resolution UV2 Surface AO + Bent Normals + Per-Circuit Soft Shadowmasks
 *     + Per-vertex AO for small curved static meshes.
 *  4. The bounced-light atlas (giAtlas.ts).
 */
import { runBake, type BakeData, type BakeQuality, type Endpoint } from './bakeJobs';
import type { SerializedLight } from './surfaceBake';
import type { SunSite } from './giAtlas';
import type { BakeTexture } from './bakeAlbedo';

export interface BakeWorkerRequest {
  jobId: number;
  positions: Float32Array;
  albedo: Float32Array;
  uv: Float32Array;
  textureId: Float32Array;
  textures: BakeTexture[];
  boundsMin: [number, number, number];
  boundsMax: [number, number, number];
  atlasSize: number;
  rasterTris: Float32Array;
  giAtlasSize: number;
  giRasterTris: Float32Array;
  giSamplePositions: Float32Array;
  giSampleNormals: Float32Array;
  curvedPositions: Float32Array;
  curvedNormals: Float32Array;
  lightGroups: SerializedLight[][];
  skyColor: string;
  sun: SunSite | null;
}

export interface BakeWorkerResponse extends BakeData {
  jobId: number;
  totalMs: number;
}

export interface BakeWorkerError {
  jobId: number;
  error: string;
}

export type BakeWorkerMessage = BakeWorkerResponse | BakeWorkerError;

/** Browser live-bake quality (lower than `npm run bake`, which writes the shipped file). */
const LIVE_QUALITY: BakeQuality = {
  aoVolDims: [16, 12, 20],
  aoVolRays: 20,
  giVolDims: [12, 8, 16],
  giRays: 32,
  aoRays: 32,
  aoDist: 0.65,
  curvedRays: 16,
  giAtlas: { rays: 48, curvedRays: 12, bounces: 3 },
};

/** Chunk workers for the parallel bake, if this browser allows workers inside a worker. */
function spawnChunkWorker(): Endpoint {
  const w = new Worker(new URL('./bakeChunkWorker.ts', import.meta.url), { type: 'module' });
  return {
    post: (msg, transfer = []) => w.postMessage(msg, transfer),
    onMessage: (cb) => (w.onmessage = (e) => cb(e.data)),
    onError: (cb) => (w.onerror = (e) => cb(e.message || e)),
    terminate: () => w.terminate(),
  };
}

self.onmessage = async (e: MessageEvent<BakeWorkerRequest>) => {
  const req = e.data;
  const t0 = performance.now();
  const canNest = typeof Worker !== 'undefined';
  try {
    const data = await runBake(
      { ...req, quality: LIVE_QUALITY },
      {
        spawn: canNest ? spawnChunkWorker : undefined,
        workers: Math.max(1, Math.min(8, (navigator.hardwareConcurrency || 4) - 1)),
      },
    );
    const resp: BakeWorkerResponse = { jobId: req.jobId, ...data, totalMs: performance.now() - t0 };
    console.info(`[room] live bake in ${resp.totalMs.toFixed(0)} ms (${canNest ? 'parallel' : 'one worker'})`);
    (self as unknown as Worker).postMessage(resp, [
      resp.aoVolData.buffer,
      resp.giVolData.buffer,
      resp.aoBentData.buffer,
      resp.shadowMask0.buffer,
      resp.shadowMask1.buffer,
      resp.curvedAo.buffer,
      resp.giAtlasData.buffer as ArrayBuffer,
    ]);
  } catch (err) {
    const msg: BakeWorkerError = { jobId: req.jobId, error: err instanceof Error ? err.message : String(err) };
    (self as unknown as Worker).postMessage(msg);
  }
};
