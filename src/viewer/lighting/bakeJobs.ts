/**
 * The lighting bake as independent tasks, run in parallel on a pool of workers
 * (worker_threads for `npm run bake`, Web Workers for the browser's live bake)
 * or serially when there is no pool. Each worker builds its own BVH and atlas
 * G-buffer from the same inputs (both deterministic and cheap), traces the
 * ranges it is given, and the coordinator concatenates the ranges in order and
 * runs the serial finishing passes (blur, smoothing, packing, dilation).
 *
 * Every voxel, texel and vertex is computed exactly as in a single-threaded
 * bake (deterministic sample sets, no shared state), so the result is the same
 * byte for byte whatever the number of workers.
 *
 * Environment-neutral: no DOM, no Node APIs. Pools are built on `Endpoint`s.
 */
import * as THREE from 'three';
import { MeshBVH } from 'three-mesh-bvh';
import { finishVolumeAo, traceVolumeAo } from './volumeAo';
import { finishVolumeGi, traceVolumeGi, type GiTrace } from './volumeGi';
import {
  MAX_SHADOW_GROUPS,
  finishAtlas,
  rasterizeAtlas,
  traceAtlasTexels,
  traceCurvedAo,
  type AtlasGBuffer,
  type AtlasTrace,
  type SerializedLight,
  type SurfaceBakeOptions,
} from './surfaceBake';

export interface BakeQuality extends SurfaceBakeOptions {
  aoVolDims: [number, number, number];
  aoVolRays: number;
  giVolDims: [number, number, number];
  giRays: number;
}

/** Everything the bake reads (plain data, so it can be posted to workers). */
export interface BakeInputs {
  positions: Float32Array;
  albedo: Float32Array;
  boundsMin: [number, number, number];
  boundsMax: [number, number, number];
  atlasSize: number;
  rasterTris: Float32Array;
  curvedPositions: Float32Array;
  curvedNormals: Float32Array;
  lightGroups: SerializedLight[][];
  skyColor: string;
  quality: BakeQuality;
}

/** The baked lighting (what packBakePayload / applyBakeResponse take, without timings). */
export interface BakeData {
  aoVolData: Uint8Array;
  aoVolDims: [number, number, number];
  aoVolNormalBias: number;
  giVolData: Uint16Array;
  giVolDims: [number, number, number];
  giVolDepth: number;
  giVolNormalBias: number;
  giBoxMin: [number, number, number];
  giBoxMax: [number, number, number];
  atlasSize: number;
  aoBentData: Uint8Array;
  shadowMask0: Uint8Array;
  shadowMask1: Uint8Array;
  curvedAo: Float32Array;
  activeTexels: number;
}

export type BakeTask =
  | { kind: 'aoVol'; from: number; to: number }
  | { kind: 'giVol'; from: number; to: number }
  | { kind: 'atlas'; from: number; to: number }
  | { kind: 'curved'; from: number; to: number };

export type BakeTaskResult = Float32Array | GiTrace | AtlasTrace;

const GI_OPTS = (q: BakeQuality, skyColor: string) => ({
  dims: q.giVolDims,
  rays: q.giRays,
  skyColor,
  skyIntensity: 1,
  interiorBoost: 1,
});

const boundsOf = (inputs: BakeInputs) =>
  new THREE.Box3(new THREE.Vector3(...inputs.boundsMin), new THREE.Vector3(...inputs.boundsMax));

/** One worker's view of the bake: its own BVH and atlas G-buffer, built on demand. */
export class BakeContext {
  private bvh: MeshBVH;
  private geometry: THREE.BufferGeometry;
  private gbuf: AtlasGBuffer | null = null;
  private bounds: THREE.Box3;

  constructor(private inputs: BakeInputs) {
    this.geometry = new THREE.BufferGeometry();
    this.geometry.setAttribute('position', new THREE.BufferAttribute(inputs.positions, 3));
    this.bvh = new MeshBVH(this.geometry);
    this.bounds = boundsOf(inputs);
  }

  run(task: BakeTask): BakeTaskResult {
    const { inputs } = this;
    const q = inputs.quality;
    switch (task.kind) {
      case 'aoVol':
        return traceVolumeAo(this.bvh, this.bounds, q.aoVolDims, q.aoVolRays, task.from, task.to);
      case 'giVol':
        return traceVolumeGi({ bvh: this.bvh, albedo: inputs.albedo }, this.bounds, inputs.lightGroups, GI_OPTS(q, inputs.skyColor), task.from, task.to);
      case 'atlas':
        this.gbuf ??= rasterizeAtlas(inputs.atlasSize, inputs.rasterTris);
        return traceAtlasTexels(this.bvh, this.gbuf, inputs.lightGroups, q, task.from, task.to);
      case 'curved':
        return traceCurvedAo(this.bvh, inputs.curvedPositions, inputs.curvedNormals, q, task.from, task.to);
    }
  }

  dispose() {
    this.geometry.dispose();
  }
}

/** Buffers in a task result, to transfer rather than copy back from a worker. */
export function resultTransferables(r: BakeTaskResult): ArrayBuffer[] {
  if (r instanceof Float32Array) return [r.buffer as ArrayBuffer];
  if ('sky' in r) return [r.sky.buffer as ArrayBuffer, ...r.interior.map((a) => a.buffer as ArrayBuffer)];
  return [r.ao.buffer as ArrayBuffer, r.bent.buffer as ArrayBuffer, r.shadow.buffer as ArrayBuffer];
}

// ---------------------------------------------------------------- tasks

/** Splits the bake into tasks, most expensive first so the pool stays balanced. */
function planTasks(inputs: BakeInputs): BakeTask[] {
  const N = inputs.atlasSize;
  const tasks: BakeTask[] = [];
  const ROWS = 16; // atlas rows per task (64 tasks at 1024 px)
  for (let y = 0; y < N; y += ROWS) tasks.push({ kind: 'atlas', from: y * N, to: Math.min(N, y + ROWS) * N });
  for (let z = 0; z < inputs.quality.giVolDims[2]; z++) tasks.push({ kind: 'giVol', from: z, to: z + 1 });
  const curvedCount = inputs.curvedPositions.length / 3;
  const VERTS = 2048;
  for (let i = 0; i < curvedCount; i += VERTS) tasks.push({ kind: 'curved', from: i, to: Math.min(curvedCount, i + VERTS) });
  for (let z = 0; z < inputs.quality.aoVolDims[2]; z++) tasks.push({ kind: 'aoVol', from: z, to: z + 1 });
  return tasks;
}

function concatFloat(parts: Float32Array[]): Float32Array {
  const out = new Float32Array(parts.reduce((s, p) => s + p.length, 0));
  let o = 0;
  for (const p of parts) {
    out.set(p, o);
    o += p.length;
  }
  return out;
}

// ---------------------------------------------------------------- pool

/** A worker as the pool sees it (wraps worker_threads or a Web Worker). */
export interface Endpoint {
  post(msg: unknown, transfer?: ArrayBuffer[]): void;
  onMessage(cb: (msg: unknown) => void): void;
  onError(cb: (err: unknown) => void): void;
  terminate(): void;
}

export type WorkerMessage = { type: 'init'; inputs: BakeInputs } | { type: 'task'; id: number; task: BakeTask };
export type WorkerReply = { id: number; result?: BakeTaskResult; error?: string };

/** Handles one worker's messages (used by both worker entry points). */
export function workerHandler(reply: (msg: WorkerReply, transfer: ArrayBuffer[]) => void) {
  let ctx: BakeContext | null = null;
  return (msg: WorkerMessage) => {
    if (msg.type === 'init') {
      ctx?.dispose();
      ctx = new BakeContext(msg.inputs);
      return;
    }
    try {
      const result = ctx!.run(msg.task);
      reply({ id: msg.id, result }, resultTransferables(result));
    } catch (err) {
      reply({ id: msg.id, error: String(err) }, []);
    }
  };
}

/**
 * Runs tasks on `size` workers made by `spawn`; each is sent the inputs once.
 * If a worker fails (e.g. its script can't load), the remaining and in-flight
 * tasks run on the calling thread instead.
 */
async function runOnPool(
  inputs: BakeInputs,
  tasks: BakeTask[],
  spawn: () => Endpoint,
  size: number,
  onDone: (task: BakeTask, result: BakeTaskResult) => void,
): Promise<void> {
  const workers: Endpoint[] = [];
  let next = 0;
  let failed = false;
  const inFlight = new Map<Endpoint, BakeTask>();
  await new Promise<void>((resolve, reject) => {
    let finished = 0;
    const complete = (task: BakeTask, result: BakeTaskResult) => {
      onDone(task, result);
      if (++finished === tasks.length) resolve();
    };
    const fallback = (err: unknown) => {
      if (failed) return;
      failed = true;
      console.warn('[bake] worker failed; finishing the bake on this thread', err);
      for (const w of workers) w.terminate();
      const rest = [...inFlight.values(), ...tasks.slice(next)];
      next = tasks.length;
      inFlight.clear();
      try {
        const ctx = new BakeContext(inputs);
        for (const t of rest) complete(t, ctx.run(t));
        ctx.dispose();
      } catch (e) {
        reject(e);
      }
    };
    const feed = (w: Endpoint) => {
      if (failed) return;
      if (next >= tasks.length) return;
      const task = tasks[next++];
      inFlight.set(w, task);
      w.post({ type: 'task', id: next - 1, task } satisfies WorkerMessage);
    };
    for (let i = 0; i < Math.min(size, tasks.length); i++) {
      let w: Endpoint;
      try {
        w = spawn();
      } catch (err) {
        if (workers.length === 0) return fallback(err);
        break; // fewer workers is fine
      }
      workers.push(w);
      w.onMessage((m) => {
        if (failed) return;
        const reply = m as WorkerReply;
        const task = inFlight.get(w)!;
        inFlight.delete(w);
        if (reply.error !== undefined) return fallback(new Error(reply.error));
        feed(w);
        complete(task, reply.result!);
      });
      w.onError((err) => fallback(err));
      w.post({ type: 'init', inputs } satisfies WorkerMessage);
      feed(w);
    }
  }).finally(() => {
    for (const w of workers) w.terminate();
  });
}

// ---------------------------------------------------------------- bake

export interface RunBakeOptions {
  /** Makes one worker; omit to bake on the calling thread. */
  spawn?: () => Endpoint;
  workers?: number;
  /** Called after each task with the number done and the total. */
  onProgress?: (done: number, total: number) => void;
}

export async function runBake(inputs: BakeInputs, opts: RunBakeOptions = {}): Promise<BakeData> {
  const q = inputs.quality;
  const tasks = planTasks(inputs);
  const results = new Map<BakeTask, BakeTaskResult>();
  let done = 0;
  const onDone = (task: BakeTask, result: BakeTaskResult) => {
    results.set(task, result);
    opts.onProgress?.(++done, tasks.length);
  };

  const tTrace = performance.now();
  if (opts.spawn && (opts.workers ?? 1) > 0) {
    await runOnPool(inputs, tasks, opts.spawn, opts.workers ?? 1, onDone);
  } else {
    const ctx = new BakeContext(inputs);
    for (const t of tasks) onDone(t, ctx.run(t));
    ctx.dispose();
  }
  const traceMs = performance.now() - tTrace;

  // Concatenate each kind's ranges in order, then the serial finishing passes.
  const ofKind = <R extends BakeTaskResult>(kind: BakeTask['kind']) =>
    tasks.filter((t) => t.kind === kind).map((t) => results.get(t) as R);
  const bounds = boundsOf(inputs);

  const volAo = finishVolumeAo(concatFloat(ofKind<Float32Array>('aoVol')), bounds, q.aoVolDims);

  const giParts = ofKind<GiTrace>('giVol');
  const gi: GiTrace = {
    sky: concatFloat(giParts.map((p) => p.sky)),
    interior: inputs.lightGroups.map((_, g) => concatFloat(giParts.map((p) => p.interior[g]))),
  };
  const volGi = finishVolumeGi(gi, bounds, inputs.lightGroups.length, GI_OPTS(q, inputs.skyColor), traceMs);

  const atlasParts = ofKind<AtlasTrace>('atlas');
  const { chartBuf } = rasterizeAtlas(inputs.atlasSize, inputs.rasterTris);
  const atlas = finishAtlas(
    inputs.atlasSize,
    chartBuf,
    concatFloat(atlasParts.map((p) => p.ao)),
    concatFloat(atlasParts.map((p) => p.bent)),
    concatFloat(atlasParts.map((p) => p.shadow)),
    Math.min(MAX_SHADOW_GROUPS, inputs.lightGroups.length),
  );

  return {
    aoVolData: volAo.texture.image.data as Uint8Array,
    aoVolDims: q.aoVolDims,
    aoVolNormalBias: volAo.normalBias,
    giVolData: volGi.texture.image.data as Uint16Array,
    giVolDims: q.giVolDims,
    giVolDepth: volGi.texture.image.depth as number,
    giVolNormalBias: volGi.normalBias,
    giBoxMin: [volGi.boxMin.x, volGi.boxMin.y, volGi.boxMin.z],
    giBoxMax: [volGi.boxMax.x, volGi.boxMax.y, volGi.boxMax.z],
    atlasSize: inputs.atlasSize,
    aoBentData: atlas.aoBentData,
    shadowMask0: atlas.shadowMask0,
    shadowMask1: atlas.shadowMask1,
    curvedAo: concatFloat(ofKind<Float32Array>('curved')),
    activeTexels: atlas.activeTexels,
  };
}
