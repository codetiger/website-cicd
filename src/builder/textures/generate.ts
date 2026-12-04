/**
 * Browser-side generation of the noise-based procedural textures (wood, marble,
 * leather, stripes, fabric, noise, branches). The per-pixel work runs in a pool
 * of workers, in bands of rows, while the main thread carries on building,
 * merging and compiling; MaterialLibrary.ready() resolves once every texture
 * has its pixels. Without workers the same jobs run on the main thread.
 *
 * Output is texel for texel what the old canvas code drew (checked over all
 * 40.9M bytes in Chrome): same maths (pixels.ts), grout filled as Chrome's
 * canvas filled it, the branch mask still drawn on a canvas. Rows are flipped
 * once at the end because DataTextures upload bottom row first (CanvasTexture
 * used flipY).
 */
import {
  BRANCHES_NORMAL,
  BRANCHES_SIZE,
  patternNormal,
  patternSize,
  runPixelJob,
  type PatternProc,
  type PixelJob,
  type PixelResult,
  type Rgb,
  type ShadedBand,
} from './pixels';

/** Rows per job: 8 jobs for a 512 px texture, 16 for 1024 px. */
const BAND = 64;
/** Workers are kept this long after the last job (live reload reuses them). */
const IDLE_MS = 10_000;

export interface PixelMaps {
  size: number;
  /** RGBA, bottom row first (ready for a DataTexture). */
  albedo: Uint8ClampedArray;
  roughness: Uint8ClampedArray;
  normal: Uint8ClampedArray;
  normalScale: number;
}

export interface Grout {
  /** Joint width in pixels. */
  width: number;
  /** Joint colour in the albedo, sRGB bytes. */
  color: [number, number, number];
}

// ---------------------------------------------------------------- worker pool

/**
 * Builds a job and the buffers to transfer with it. A factory, not a job: input
 * buffers are detached once sent, so a job a failed worker had taken is built
 * again for the main-thread fallback.
 */
type MakeJob = () => [PixelJob, Transferable[]];

interface Task {
  id: number;
  make: MakeJob;
  resolve: (r: PixelResult) => void;
  reject: (e: unknown) => void;
}

class PixelPool {
  private workers: Worker[] = [];
  private idle: Worker[] = [];
  private queue: Task[] = [];
  private running = new Map<Worker, Task>();
  private nextId = 0;
  private idleTimer: ReturnType<typeof setTimeout> | undefined;
  private broken = typeof Worker === 'undefined';
  private readonly size = Math.max(1, Math.min(8, (navigator.hardwareConcurrency || 4) - 1));

  run(make: MakeJob): Promise<PixelResult> {
    if (this.broken) return inline(make);
    clearTimeout(this.idleTimer);
    return new Promise((resolve, reject) => {
      this.queue.push({ id: this.nextId++, make, resolve, reject });
      this.pump();
    });
  }

  private pump() {
    while (this.queue.length > 0) {
      let w = this.idle.pop();
      if (!w && this.workers.length < this.size) w = this.spawn();
      if (!w) return;
      const task = this.queue.shift()!;
      this.running.set(w, task);
      const [job, transfer] = task.make();
      w.postMessage({ id: task.id, job }, transfer);
    }
    if (this.running.size === 0) this.idleTimer = setTimeout(() => this.stop(), IDLE_MS);
  }

  private spawn(): Worker {
    const w = new Worker(new URL('./textureWorker.ts', import.meta.url), { type: 'module' });
    w.onmessage = (e: MessageEvent<{ id: number; result?: PixelResult; error?: string }>) => {
      const task = this.running.get(w);
      this.running.delete(w);
      this.idle.push(w);
      if (task) {
        if (e.data.error !== undefined) task.reject(new Error(e.data.error));
        else task.resolve(e.data.result!);
      }
      this.pump();
    };
    w.onerror = (err) => {
      // e.g. the worker script failed to load: run everything on the main thread
      if (this.broken) return; // the other workers fail the same way; already handled
      console.warn('[room] texture worker failed; generating textures on the main thread', err.message);
      this.broken = true;
      const pending = [...this.running.values(), ...this.queue];
      this.queue = [];
      this.stop();
      for (const t of pending) inline(t.make).then(t.resolve, t.reject);
    };
    this.workers.push(w);
    return w;
  }

  private stop() {
    for (const w of this.workers) w.terminate();
    this.workers = [];
    this.idle = [];
    this.running.clear();
  }
}

async function inline(make: MakeJob): Promise<PixelResult> {
  await Promise.resolve(); // run after the caller, like a worker would
  return runPixelJob(make()[0]);
}

let pool: PixelPool | null = null;
const getPool = () => (pool ??= new PixelPool());

// ---------------------------------------------------------------- generation

function bands(n: number): [number, number][] {
  const out: [number, number][] = [];
  for (let y = 0; y < n; y += BAND) out.push([y, Math.min(n, y + BAND)]);
  return out;
}

function concat<T extends Uint8ClampedArray | Float64Array>(parts: T[], make: (len: number) => T): T {
  const out = make(parts.reduce((s, p) => s + p.length, 0));
  let o = 0;
  for (const p of parts) {
    out.set(p as never, o);
    o += p.length;
  }
  return out;
}

/** Generates textures for one MaterialLibrary; shares noise fields between its materials. */
export class TextureGenerator {
  private fields = new Map<string, Promise<Float64Array>>();

  /** The pattern value field for proc at size n (colour independent, so shared). */
  private field(proc: PatternProc, n: number): Promise<Float64Array> {
    const key = `${proc}:${n}`;
    let f = this.fields.get(key);
    if (!f) {
      const pool = getPool();
      f = Promise.all(bands(n).map(([y0, y1]) => pool.run(() => [{ op: 'field', proc, size: n, y0, y1 }, []]) as Promise<Float64Array>)).then(
        (parts) => concat(parts, (len) => new Float64Array(len)),
      );
      this.fields.set(key, f);
    }
    return f;
  }

  async pattern(proc: PatternProc, A: Rgb, B: Rgb, baseRough: number, grout?: Grout): Promise<PixelMaps> {
    const n = patternSize(proc);
    const field = await this.field(proc, n);
    const pool = getPool();
    const shaded = await Promise.all(
      bands(n).map(
        ([y0, y1]) =>
          pool.run(() => {
            const part = field.slice(y0 * n, y1 * n);
            return [{ op: 'shade', proc, field: part, A, B, baseRough }, [part.buffer]];
          }) as Promise<ShadedBand>,
      ),
    );
    const { strength, scale } = patternNormal(proc);
    return this.finish(n, shaded, strength, scale, grout);
  }

  async branches(A: Rgb, B: Rgb, baseRough: number): Promise<PixelMaps> {
    const n = BRANCHES_SIZE;
    const mask = drawBranchMask(n);
    const pool = getPool();
    const shaded = await Promise.all(
      bands(n).map(
        ([y0, y1]) =>
          pool.run(() => {
            const part = mask.slice(y0 * n, y1 * n);
            return [{ op: 'branches', mask: part, y0, y1, A, B, baseRough }, [part.buffer]];
          }) as Promise<ShadedBand>,
      ),
    );
    return this.finish(n, shaded, BRANCHES_NORMAL.strength, BRANCHES_NORMAL.scale);
  }

  private async finish(n: number, shaded: ShadedBand[], strength: number, normalScale: number, grout?: Grout): Promise<PixelMaps> {
    const make = (len: number) => new Uint8ClampedArray(len);
    const albedo = concat(shaded.map((b) => b.albedo), make);
    const roughness = concat(shaded.map((b) => b.rough), make);
    const bump = concat(shaded.map((b) => b.bump), make);
    if (grout) {
      drawGrout(albedo, n, grout.width, grout.color);
      drawGrout(roughness, n, grout.width, [225, 225, 225]); // matte grout (~0.88)
      drawGrout(bump, n, grout.width, [25, 25, 25]); // recessed grout joint
    }

    // Sobel normal map from the (grouted) heights, in bands with one wrapped row each side
    const height = new Uint8Array(n * n);
    for (let p = 0; p < n * n; p++) height[p] = bump[p * 4];
    const pool = getPool();
    const normalBands = await Promise.all(
      bands(n).map(
        ([y0, y1]) =>
          pool.run(() => {
            const above = (y0 - 1 + n) % n, below = y1 % n;
            const rows = new Uint8Array((y1 - y0 + 2) * n);
            rows.set(height.subarray(above * n, above * n + n), 0);
            rows.set(height.subarray(y0 * n, y1 * n), n);
            rows.set(height.subarray(below * n, below * n + n), (y1 - y0 + 1) * n);
            return [{ op: 'normal', rows, n, y0, y1, strength }, [rows.buffer]];
          }) as Promise<Uint8ClampedArray>,
      ),
    );
    const normal = concat(normalBands, make);

    flipRows(albedo, n);
    flipRows(roughness, n);
    flipRows(normal, n);
    return { size: n, albedo, roughness, normal, normalScale };
  }
}

/** Swaps rows top to bottom, in place (RGBA, n x n). */
function flipRows(img: Uint8ClampedArray, n: number) {
  const stride = n * 4;
  const tmp = new Uint8ClampedArray(stride);
  for (let top = 0, bottom = n - 1; top < bottom; top++, bottom--) {
    const a = top * stride, b = bottom * stride;
    tmp.set(img.subarray(a, a + stride));
    img.copyWithin(a, b, b + stride);
    img.set(tmp, b);
  }
}

/**
 * Tile joints on the four tile edges, half on each side so repeats line up: the
 * four rects the old canvas code filled. A pixel is grout when its centre lies
 * in a rect, which is what Chrome's accelerated canvas did with these
 * axis-aligned fills (the floor's joint is 1.024 px per side: one full pixel,
 * the sliver dropped). Plain arithmetic, so no canvas readback, and the same
 * in every browser.
 */
function drawGrout(img: Uint8ClampedArray, n: number, width: number, fill: [number, number, number]) {
  const h = Math.max(1, width) / 2;
  // pixels whose centre p + 0.5 lies in [a, b)
  const span = (a: number, b: number): [number, number] => [Math.max(0, Math.ceil(a - 0.5)), Math.min(n, Math.ceil(b - 0.5))];
  const rects: [number, number, number, number][] = [
    [0, 0, h, n],
    [n - h, 0, n, n],
    [0, 0, n, h],
    [0, n - h, n, n],
  ];
  for (const [x0, y0, x1, y1] of rects) {
    const [xa, xb] = span(x0, x1), [ya, yb] = span(y0, y1);
    for (let y = ya; y < yb; y++) {
      for (let x = xa; x < xb; x++) {
        const i = (y * n + x) * 4;
        img[i] = fill[0];
        img[i + 1] = fill[1];
        img[i + 2] = fill[2];
      }
    }
  }
}

/**
 * Mask (one byte per pixel) of bare tree branches for the curtain fabric. A
 * 1024 px tile that repeats both ways: every stitch is drawn at the eight
 * neighbouring offsets too, so branches run on across the tile edges. Boughs
 * rise from the bottom (canvas bottom = -v) and fork into finer branches and
 * twigs, no leaves.
 */
function drawBranchMask(N: number): Uint8Array {
  const mask = document.createElement('canvas');
  mask.width = mask.height = N;
  const m = mask.getContext('2d')!;
  m.fillStyle = '#000';
  m.fillRect(0, 0, N, N);
  m.strokeStyle = '#fff';
  m.lineCap = m.lineJoin = 'round';

  let seed = 20261204;
  const rnd = () => ((seed = (seed * 16807) % 2147483647) / 2147483647);
  const seg = (x0: number, y0: number, x1: number, y1: number, w: number) => {
    m.lineWidth = w;
    for (const dx of [-N, 0, N])
      for (const dy of [-N, 0, N]) {
        m.beginPath();
        m.moveTo(x0 + dx, y0 + dy);
        m.lineTo(x1 + dx, y1 + dy);
        m.stroke();
      }
  };
  // A wandering, tapering branch that forks; angle 0 = up (canvas -y).
  const branch = (x: number, y: number, ang: number, len: number, w: number, depth: number) => {
    const steps = Math.max(3, Math.round(len / 7));
    const step = len / steps;
    const w1 = Math.max(1.8, w * 0.66);
    let bend = (rnd() - 0.5) * 0.04;
    for (let k = 0; k < steps; k++) {
      bend += (rnd() - 0.5) * 0.05;
      ang += bend + (rnd() - 0.5) * 0.12;
      const t = k / steps;
      const nx = x + Math.sin(ang) * step, ny = y - Math.cos(ang) * step;
      seg(x, y, nx, ny, w + (w1 - w) * t);
      x = nx;
      y = ny;
      // side twigs along the finer branches
      if (depth >= 2 && rnd() < 0.08) {
        const s = rnd() < 0.5 ? -1 : 1;
        branch(x, y, ang + s * (0.6 + rnd() * 0.5), len * (0.12 + rnd() * 0.12), Math.max(1.2, w1 * 0.6), 9);
      }
    }
    if (depth >= 5 || len < 14) return;
    const spread = 0.35 + rnd() * 0.35;
    const lean = (rnd() - 0.5) * 0.3;
    const kids = depth < 2 && rnd() < 0.35 ? 3 : 2;
    for (let c = 0; c < kids; c++) {
      const side = kids === 2 ? (c === 0 ? -1 : 1) : c - 1;
      const main = side === 0 || (c === 0) === rnd() < 0.5;
      branch(x, y, ang + lean + side * spread * (0.7 + rnd() * 0.6), len * (main ? 0.78 : 0.6) * (0.8 + rnd() * 0.35), w1 * (main ? 0.95 : 0.72), depth + 1);
    }
  };
  const boughs = 5;
  for (let k = 0; k < boughs; k++) {
    const x = ((k + 0.2 + rnd() * 0.6) / boughs) * N;
    branch(x, N * (0.55 + rnd() * 0.5), (rnd() - 0.5) * 0.7, 130 + rnd() * 60, 10 + rnd() * 4, 0);
  }
  const rgba = m.getImageData(0, 0, N, N).data;
  const out = new Uint8Array(N * N);
  for (let p = 0; p < N * N; p++) out[p] = rgba[p * 4];
  return out;
}
