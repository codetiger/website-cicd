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
import type { BakeTexture } from './bakeAlbedo';
import { finishVolumeAo, traceVolumeAo } from './volumeAo';
import { finishVolumeGi, gatherVolumeGi, traceVolumeHits } from './volumeGi';
import {
  GiNodeHash,
  buildGiNodes,
  hitOffset,
  solveGiAtlas,
  sunGridDirs,
  traceGiNodes,
  type GiAtlasOptions,
  type GiNodeTrace,
  type GiNodes,
  type SunSite,
} from './giAtlas';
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
  /** The bounced-light atlas (giAtlas.ts). */
  giAtlas: GiAtlasOptions;
}

/** Everything the bake reads (plain data, so it can be posted to workers). */
export interface BakeInputs {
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
  /** Where the room is, for the sun's grid of directions; null: no sun. */
  sun: SunSite | null;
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
  giAtlasSize: number;
  giAtlasLayers: number;
  /** RGB half floats, layer-major (giAtlas.ts). */
  giAtlasData: Uint16Array;
}

export type BakeTask =
  | { kind: 'aoVol'; from: number; to: number }
  | { kind: 'giVol'; from: number; to: number }
  | { kind: 'atlas'; from: number; to: number }
  | { kind: 'curved'; from: number; to: number }
  | { kind: 'giNodes'; from: number; to: number };

export type BakeTaskResult = Float32Array | Int32Array | AtlasTrace | GiNodeTrace;

const GI_OPTS = (q: BakeQuality) => ({ dims: q.giVolDims, rays: q.giRays });

const boundsOf = (inputs: BakeInputs) =>
  new THREE.Box3(new THREE.Vector3(...inputs.boundsMin), new THREE.Vector3(...inputs.boundsMax));

/** One worker's view of the bake: its own BVH and atlas G-buffer, built on demand. */
export class BakeContext {
  private bvh: MeshBVH;
  private geometry: THREE.BufferGeometry;
  private gbuf: AtlasGBuffer | null = null;
  private giNodes: { nodes: GiNodes; hash: GiNodeHash; sunDirs: Float32Array } | null = null;
  private bounds: THREE.Box3;

  constructor(private inputs: BakeInputs) {
    this.geometry = new THREE.BufferGeometry();
    this.geometry.setAttribute('position', new THREE.BufferAttribute(inputs.positions, 3));
    this.geometry.setAttribute('uv', new THREE.BufferAttribute(inputs.uv, 2));
    this.geometry.setAttribute('textureId', new THREE.BufferAttribute(inputs.textureId, 1));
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
        this.giNodes ??= giNodesOf(inputs);
        return traceVolumeHits(this.bvh, this.giNodes.hash, this.bounds, GI_OPTS(q), task.from, task.to);
      case 'atlas':
        this.gbuf ??= rasterizeAtlas(inputs.atlasSize, inputs.rasterTris);
        return traceAtlasTexels(this.bvh, this.gbuf, inputs.lightGroups, q, task.from, task.to);
      case 'curved':
        return traceCurvedAo(this.bvh, inputs.curvedPositions, inputs.curvedNormals, q, task.from, task.to);
      case 'giNodes': {
        this.giNodes ??= giNodesOf(inputs);
        const { nodes, hash, sunDirs } = this.giNodes;
        return traceGiNodes(this.bvh, inputs.albedo, inputs.textureId, inputs.textures, nodes, hash, inputs.lightGroups, sunDirs, skyRadiance(inputs), q.giAtlas, task.from, task.to);
      }
    }
  }

  dispose() {
    this.geometry.dispose();
  }
}

/** Linear RGB of the light coming in through the windows and the door. */
function skyRadiance(inputs: BakeInputs): [number, number, number] {
  const sky = new THREE.Color(inputs.skyColor);
  return [sky.r, sky.g, sky.b];
}

/** The bounced-light atlas's nodes, their hash and the sun's directions (deterministic, so every worker builds the same). */
function giNodesOf(inputs: BakeInputs) {
  const gbuf = rasterizeAtlas(inputs.giAtlasSize, inputs.giRasterTris);
  const nodes = buildGiNodes(gbuf, inputs.giSamplePositions, inputs.giSampleNormals);
  return { nodes, hash: new GiNodeHash(nodes), sunDirs: inputs.sun ? sunGridDirs(inputs.sun) : new Float32Array(0), chartBuf: gbuf.chartBuf };
}

/** Buffers in a task result, to transfer rather than copy back from a worker. */
export function resultTransferables(r: BakeTaskResult): ArrayBuffer[] {
  if (r instanceof Float32Array || r instanceof Int32Array) return [r.buffer as ArrayBuffer];
  if ('hits' in r) return [r.albedo.buffer, r.direct.buffer, r.hits.buffer, r.buried.buffer] as ArrayBuffer[];
  return [r.ao.buffer as ArrayBuffer, r.bent.buffer as ArrayBuffer, r.shadow.buffer as ArrayBuffer];
}

// ---------------------------------------------------------------- tasks

/** Splits the bake into tasks, most expensive first so the pool stays balanced. */
function planTasks(inputs: BakeInputs): BakeTask[] {
  const N = inputs.atlasSize;
  const tasks: BakeTask[] = [];
  // bounced-light nodes: atlas texels, then curved vertices (cheaper: fewer rays)
  const giGbuf = rasterizeAtlas(inputs.giAtlasSize, inputs.giRasterTris);
  let texels = 0;
  for (const c of giGbuf.chartBuf) if (c !== 0) texels++;
  const nodeCount = texels + inputs.giSamplePositions.length / 3;
  const NODES = 512;
  for (let i = 0; i < nodeCount; i += NODES) tasks.push({ kind: 'giNodes', from: i, to: Math.min(nodeCount, i + NODES) });
  const ROWS = 16; // atlas rows per task (64 tasks at 1024 px)
  for (let y = 0; y < N; y += ROWS) tasks.push({ kind: 'atlas', from: y * N, to: Math.min(N, y + ROWS) * N });
  for (let z = 0; z < inputs.quality.giVolDims[2]; z++) tasks.push({ kind: 'giVol', from: z, to: z + 1 });
  const curvedCount = inputs.curvedPositions.length / 3;
  const VERTS = 2048;
  for (let i = 0; i < curvedCount; i += VERTS) tasks.push({ kind: 'curved', from: i, to: Math.min(curvedCount, i + VERTS) });
  for (let z = 0; z < inputs.quality.aoVolDims[2]; z++) tasks.push({ kind: 'aoVol', from: z, to: z + 1 });
  return tasks;
}

function concatTyped<T extends Int32Array | Uint8Array>(parts: T[], Ctor: { new (n: number): T }): T {
  const out = new Ctor(parts.reduce((s, p) => s + p.length, 0));
  let o = 0;
  for (const p of parts) {
    out.set(p, o);
    o += p.length;
  }
  return out;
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

  const giParts = ofKind<GiNodeTrace>('giNodes');
  const { nodes, chartBuf: giChartBuf } = giNodesOf(inputs);
  const giTrace: GiNodeTrace = {
    albedo: concatFloat(giParts.map((p) => p.albedo)),
    direct: concatFloat(giParts.map((p) => p.direct)),
    hits: concatTyped(giParts.map((p) => p.hits), Int32Array),
    buried: concatTyped(giParts.map((p) => p.buried), Uint8Array),
  };
  if (giTrace.hits.length !== hitOffset(nodes, q.giAtlas, nodes.count)) throw new Error('[bake] bounced-light records out of step');
  const suns = inputs.sun ? sunGridDirs(inputs.sun).length / 3 : 0;
  const giAtlas = solveGiAtlas(inputs.giAtlasSize, giChartBuf, nodes, giTrace, inputs.lightGroups.length, suns, q.giAtlas);

  // the GI volume, from the same solution: sky L1, then the light groups and the sun grid as L0
  const volHits = concatTyped(ofKind<Int32Array>('giVol'), Int32Array);
  const volTrace = gatherVolumeGi(volHits, giAtlas.radiosity, giAtlas.layers, skyRadiance(inputs), GI_OPTS(q));
  const volGi = finishVolumeGi(volTrace, bounds, giAtlas.layers - 1, GI_OPTS(q), traceMs);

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
    giAtlasSize: inputs.giAtlasSize,
    giAtlasLayers: giAtlas.layers,
    giAtlasData: giAtlas.data,
  };
}
