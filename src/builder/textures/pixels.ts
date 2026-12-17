/**
 * Pixel generators for the procedural textures, as plain arrays (no three.js, no
 * DOM), so they run in the texture workers (textureWorker.ts) as well as on the
 * main thread. They work on bands of rows [y0, y1) so textures split across
 * workers. Rows are in canvas order (row 0 = top); generate.ts flips them for
 * upload. The maths is that of the old canvas version, value for value, so the
 * texels are the same.
 */

export type PatternProc = 'wood' | 'marble' | 'noise' | 'fabric' | 'leather' | 'stripes';
export const PATTERN_PROCS: ReadonlySet<string> = new Set<PatternProc>(['wood', 'marble', 'noise', 'fabric', 'leather', 'stripes']);

/** sRGB colour components, 0..1. */
export interface Rgb {
  r: number;
  g: number;
  b: number;
}

/** Edge length in pixels of a pattern texture. */
export function patternSize(proc: PatternProc): number {
  return proc === 'marble' ? 1024 : 512;
}

/** Sobel strength for the normal map, and the material's normalScale. */
export function patternNormal(proc: PatternProc): { strength: number; scale: number } {
  const strength = proc === 'wood' ? 0.35 : proc === 'marble' ? 1.0 : proc === 'leather' ? 2.0 : 1.4;
  const scale =
    proc === 'wood' ? 0.08 : proc === 'marble' ? 0.28 : proc === 'leather' ? 0.5 : proc === 'fabric' || proc === 'stripes' ? 0.4 : 0.3;
  return { strength, scale };
}

export const BRANCHES_SIZE = 1024;
export const BRANCHES_NORMAL = { strength: 1.2, scale: 0.45 };

// ---------------------------------------------------------------- noise

function hash(x: number, y: number) {
  const h = Math.sin(x * 127.1 + y * 311.7) * 43758.5453;
  return h - Math.floor(h);
}
function noise(x: number, y: number) {
  const xi = Math.floor(x), yi = Math.floor(y);
  const xf = x - xi, yf = y - yi;
  const u = xf * xf * (3 - 2 * xf), v = yf * yf * (3 - 2 * yf);
  const a = hash(xi, yi), b = hash(xi + 1, yi), c = hash(xi, yi + 1), d = hash(xi + 1, yi + 1);
  return a + (b - a) * u + (c - a) * v + (a - b - c + d) * u * v;
}
function fbm(x: number, y: number) {
  let v = 0, amp = 0.5, f = 1;
  for (let i = 0; i < 4; i++) { v += amp * noise(x * f, y * f); f *= 2; amp *= 0.5; }
  return v / 0.9375;
}

// ---------------------------------------------------------------- patterns

/**
 * The pattern value t (0..1) for rows [y0, y1). It depends only on the pattern
 * and size, not the colours, so materials sharing a pattern share the field.
 * Float64 on purpose: the shading must see exactly the same t as before.
 */
export function patternField(proc: PatternProc, SIZE: number, y0: number, y1: number): Float64Array {
  const out = new Float64Array((y1 - y0) * SIZE);
  let o = 0;
  for (let y = y0; y < y1; y++) {
    for (let x = 0; x < SIZE; x++) {
      out[o++] = patternValue(proc, SIZE, x, y);
    }
  }
  return out;
}

/** One source texel's blend factor, shared with the offline GI material sampler. */
export function patternValue(proc: PatternProc, SIZE: number, x: number, y: number): number {
  let t: number;
  if (proc === 'wood') {
    // fine, finished wood grain along x (u) with gentle warped rings
    const warp = fbm(x / 180, y / 28) * 3.0;
    const rings = Math.sin((y / SIZE) * Math.PI * 2 * 10 + warp);
    t = 0.5 + 0.28 * rings + 0.14 * (fbm(x / 12, y / 3.5) - 0.5);
  } else if (proc === 'marble') {
    // polished vitrified tile: soft clouding, faint warped veins, fine speck
    const cloud = fbm(x / 260, y / 260);
    const warp = fbm(x / 140 + 7.3, y / 140 + 2.1) * 7;
    const vein = Math.pow(1 - Math.abs(Math.sin(((x * 0.55 + y * 0.3) / SIZE) * Math.PI * 5 + warp)), 24);
    const speck = hash(x * 1.31, y * 0.77) > 0.975 ? 1 : 0;
    t = 0.08 + 0.3 * cloud + 0.4 * vein + 0.3 * speck + 0.15 * (fbm(x / 2.5, y / 2.5) - 0.5);
  } else if (proc === 'leather') {
    // fine pebbled grain
    t = 0.5 + 0.55 * (fbm(x / 1.6, y / 1.6) - 0.5) + 0.25 * (fbm(x / 14, y / 14) - 0.5);
  } else if (proc === 'stripes') {
    // two equal bands across u (soft-edged), with a faint weave
    const band = 0.5 + 0.5 * Math.tanh(12 * Math.sin(((x + 0.5) / SIZE) * Math.PI * 2));
    t = band + 0.25 * (fbm(x / 3, y / 3) - 0.5);
  } else if (proc === 'fabric') {
    const weave = ((x >> 1) + (y >> 1)) % 2 === 0 ? Math.sin(x * 0.9) : Math.sin(y * 0.9);
    t = 0.5 + 0.2 * weave + 0.35 * (fbm(x / 20, y / 20) - 0.5);
  } else {
    t = fbm(x / 48, y / 48);
  }
  return Math.min(1, Math.max(0, t));
}

export interface ShadedBand {
  albedo: Uint8ClampedArray;
  rough: Uint8ClampedArray;
  bump: Uint8ClampedArray;
}

/** Colour, roughness and height (RGBA) for the rows of `field`. */
export function shadePattern(proc: PatternProc, field: Float64Array, A: Rgb, B: Rgb, baseRough: number): ShadedBand {
  const n = field.length;
  const albedo = new Uint8ClampedArray(n * 4), rough = new Uint8ClampedArray(n * 4), bump = new Uint8ClampedArray(n * 4);
  const roughVar = proc === 'marble' ? 0.25 : 0.32;
  for (let p = 0; p < n; p++) {
    const t = field[p];
    const i = p * 4;
    albedo[i] = 255 * (A.r + (B.r - A.r) * t);
    albedo[i + 1] = 255 * (A.g + (B.g - A.g) * t);
    albedo[i + 2] = 255 * (A.b + (B.b - A.b) * t);
    albedo[i + 3] = 255;

    const rVal = Math.round(Math.min(1, Math.max(0.03, baseRough * (1 - roughVar * 0.5 + roughVar * t))) * 255);
    rough[i] = rough[i + 1] = rough[i + 2] = rVal;
    rough[i + 3] = 255;

    const bVal = proc === 'marble' ? Math.round((0.88 + 0.12 * t) * 255) : Math.round(t * 255);
    bump[i] = bump[i + 1] = bump[i + 2] = bVal;
    bump[i + 3] = 255;
  }
  return { albedo, rough, bump };
}

/**
 * Curtain fabric with embroidered branches, rows [y0, y1). `mask` holds the
 * branch mask (the red channel of the drawn mask canvas) for those rows.
 */
export function shadeBranches(mask: Uint8Array, y0: number, y1: number, A: Rgb, B: Rgb, baseRough: number): ShadedBand {
  const N = BRANCHES_SIZE;
  const n = (y1 - y0) * N;
  const img = new Uint8ClampedArray(n * 4), rImg = new Uint8ClampedArray(n * 4), bImg = new Uint8ClampedArray(n * 4);
  const threadRough = Math.max(0.35, baseRough * 0.6);
  for (let y = y0; y < y1; y++) {
    for (let x = 0; x < N; x++) {
      const p = (y - y0) * N + x;
      const i = p * 4;
      const t = mask[p] / 255;
      // plain weave: alternating warp/weft floats, with slubs
      const weave = ((x >> 1) + (y >> 1)) % 2 === 0 ? Math.sin(x * 1.6) : Math.sin(y * 1.6);
      const cloth = 1 + 0.02 * weave + 0.07 * (fbm(x / 30, y / 6) - 0.5);
      const stitch = 0.5 + 0.5 * Math.sin((x + y) * 1.9); // satin stitches on a diagonal
      const thread = 0.86 + 0.14 * stitch;
      for (let ch = 0; ch < 3; ch++) {
        const ca = (ch === 0 ? A.r : ch === 1 ? A.g : A.b) * cloth;
        const cb = (ch === 0 ? B.r : ch === 1 ? B.g : B.b) * thread;
        img[i + ch] = Math.min(255, 255 * (ca + (cb - ca) * t));
      }
      img[i + 3] = 255;
      const r = baseRough * (0.95 + 0.1 * (cloth - 1) * 5) * (1 - t) + threadRough * t;
      rImg[i] = rImg[i + 1] = rImg[i + 2] = Math.round(Math.min(1, Math.max(0.03, r)) * 255);
      rImg[i + 3] = 255;
      const h = 0.35 + 0.025 * weave + 0.55 * t * (0.75 + 0.25 * stitch);
      bImg[i] = bImg[i + 1] = bImg[i + 2] = Math.round(Math.min(1, h) * 255);
      bImg[i + 3] = 255;
    }
  }
  return { albedo: img, rough: rImg, bump: bImg };
}

/**
 * Tangent-space normal map (RGBA) for rows [y0, y1) of a tileable heightfield,
 * by a 3x3 Sobel filter. `rows` holds the height (one byte per pixel) of rows
 * y0 - 1 .. y1 (wrapped round the tile edges), i.e. one extra row each side.
 */
export function normalBand(rows: Uint8Array, n: number, y0: number, y1: number, strength: number): Uint8ClampedArray {
  const d = new Uint8ClampedArray((y1 - y0) * n * 4);
  const sample = (x: number, ly: number) => rows[ly * n + ((x + n) % n)] / 255;
  for (let y = y0; y < y1; y++) {
    const ly = y - y0 + 1;
    for (let x = 0; x < n; x++) {
      const tl = sample(x - 1, ly - 1), tc = sample(x, ly - 1), tr = sample(x + 1, ly - 1);
      const ml = sample(x - 1, ly),                             mr = sample(x + 1, ly);
      const bl = sample(x - 1, ly + 1), bc = sample(x, ly + 1), br = sample(x + 1, ly + 1);
      const dx = (tr + 2 * mr + br) - (tl + 2 * ml + bl);
      const dy = (bl + 2 * bc + br) - (tl + 2 * tc + tr);
      let nx = -dx * strength;
      let ny = -dy * strength;
      let nz = 1;
      const invLen = 1 / Math.hypot(nx, ny, nz);
      nx *= invLen; ny *= invLen; nz *= invLen;
      const i = ((y - y0) * n + x) * 4;
      d[i] = Math.round((nx * 0.5 + 0.5) * 255);
      d[i + 1] = Math.round((ny * 0.5 + 0.5) * 255);
      d[i + 2] = Math.round((nz * 0.5 + 0.5) * 255);
      d[i + 3] = 255;
    }
  }
  return d;
}

// ---------------------------------------------------------------- worker jobs

export type PixelJob =
  | { op: 'field'; proc: PatternProc; size: number; y0: number; y1: number }
  | { op: 'shade'; proc: PatternProc; field: Float64Array; A: Rgb; B: Rgb; baseRough: number }
  | { op: 'branches'; mask: Uint8Array; y0: number; y1: number; A: Rgb; B: Rgb; baseRough: number }
  | { op: 'normal'; rows: Uint8Array; n: number; y0: number; y1: number; strength: number };

export type PixelResult = Float64Array | ShadedBand | Uint8ClampedArray;

export function runPixelJob(job: PixelJob): PixelResult {
  switch (job.op) {
    case 'field':
      return patternField(job.proc, job.size, job.y0, job.y1);
    case 'shade':
      return shadePattern(job.proc, job.field, job.A, job.B, job.baseRough);
    case 'branches':
      return shadeBranches(job.mask, job.y0, job.y1, job.A, job.B, job.baseRough);
    case 'normal':
      return normalBand(job.rows, job.n, job.y0, job.y1, job.strength);
  }
}

/** Buffers in a result, to transfer rather than copy back from a worker. */
export function resultBuffers(r: PixelResult): ArrayBuffer[] {
  if (r instanceof Float64Array || r instanceof Uint8ClampedArray) return [r.buffer as ArrayBuffer];
  return [r.albedo.buffer as ArrayBuffer, r.rough.buffer as ArrayBuffer, r.bump.buffer as ArrayBuffer];
}
