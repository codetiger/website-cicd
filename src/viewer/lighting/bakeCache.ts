/**
 * Binary serialization and content-hashing for pre-baked room lighting
 * (`public/room-bake.bin`).
 *
 * File layout:
 *   Bytes  0..7   Magic ASCII "VRBAKE01"
 *   Bytes  8..11  uint32 format version (little-endian)
 *   Bytes 12..19  uint64 hash of the bake inputs and bake code (hashBakeInputs)
 *   Bytes 20..23  uint32 JSON header byte length (little-endian)
 *   Bytes 24..27  uint32 flags (bit 0 = gzip-compressed payload)
 *   Bytes 28..28+H  UTF-8 JSON metadata header (dimensions, byte lengths, stats)
 *   Remaining       Concatenated typed-array payload (optionally gzipped)
 *
 * The file is used only if its hash matches the room being shown: the same
 * static geometry, material colours, lightmap layout, lights, sky colour and
 * bake code (format 3; formats 1-2 hashed the YAML text instead, which kept
 * stale lighting after code changes and dropped good bakes after YAML edits
 * that cannot change the lighting).
 *
 * Format 4 adds the bounced-light atlas (giAtlas.ts), as 8 bits a channel: the cube
 * root of the value over its layer's largest (giAtlasScale), one plane per layer and
 * channel, each row stored as differences from the texel before (smooth light, so
 * mostly small numbers: gzip packs it ~8x smaller than the half floats it decodes to).
 *
 * Format 2+ stores the per-vertex curved AO as Uint8 quantized over
 * [curvedAoMin, curvedAoMax] (error under 0.002); it is decoded back to Float32.
 *
 * Works identically in Node (via `node:zlib` in `scripts/bake-room.ts`) and in
 * the browser (via native `DecompressionStream('gzip')`).
 */
import { DataUtils } from 'three';
import type { BakeWorkerResponse } from './bakeWorker';
import type { SerializedLight } from './surfaceBake';
import type { SunSite } from './giAtlas';
import type { BakeTexture } from './bakeAlbedo';

export const BAKE_MAGIC = 'VRBAKE01';
export const BAKE_FORMAT_VERSION = 4;
export const BAKE_FILE_URL = './room-bake.bin';

const FLAG_GZIP = 1;

export interface BakeMeta {
  atlasSize: number;
  aoVolDims: [number, number, number];
  aoVolNormalBias: number;
  giVolDims: [number, number, number];
  giVolDepth: number;
  giVolNormalBias: number;
  giBoxMin: [number, number, number];
  giBoxMax: [number, number, number];
  activeTexels: number;
  totalMs: number;
  /** Range the Uint8 curved AO is quantized over. */
  curvedAoMin: number;
  curvedAoMax: number;
  giAtlasSize: number;
  giAtlasLayers: number;
  /** Largest value of each layer of the bounced-light atlas (its 8-bit scale). */
  giAtlasScale: number[];
  /** Byte lengths of each concatenated typed array in the payload. */
  lengths: {
    aoVolData: number;
    giVolData: number;
    aoBentData: number;
    shadowMask0: number;
    shadowMask1: number;
    curvedAo: number;
    giAtlasData: number;
  };
}

export type PrebakedData = Omit<BakeWorkerResponse, 'jobId'> & {
  /** hashBakeInputs of the room it was baked for. */
  inputsHash: string;
};

/**
 * The bake algorithm's source files (paths from the repo root). Their text is
 * part of the hash, so changing how lighting is baked invalidates old bakes.
 * The browser gets the hash from the `virtual:bake-code-hash` module
 * (vite.config.ts); scripts/bake-room.ts reads the files itself.
 */
export const BAKE_CODE_FILES = [
  'src/viewer/lighting/volumeAo.ts',
  'src/viewer/lighting/volumeGi.ts',
  'src/viewer/lighting/volumeBake.ts',
  'src/viewer/lighting/bakeAlbedo.ts',
  'src/builder/textures/pixels.ts',
  'src/viewer/lighting/surfaceBake.ts',
  'src/viewer/lighting/giAtlas.ts',
];

/** What the bake reads, as hashed. */
export interface BakeHashInputs {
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

class Hash64 {
  private h1 = 0x811c9dc5;
  private h2 = 0x9e3779b9;
  word(w: number) {
    this.h1 = Math.imul(this.h1 ^ w, 0x01000193);
    this.h2 = Math.imul(this.h2 ^ w, 0x85ebca6b) ^ (this.h2 >>> 13);
  }
  text(s: string) {
    for (let i = 0; i < s.length; i++) this.word(s.charCodeAt(i));
    this.word(0);
  }
  hex() {
    return (this.h1 >>> 0).toString(16).padStart(8, '0') + (this.h2 >>> 0).toString(16).padStart(8, '0');
  }
}

/** Hash of the bake source files (line endings normalised). */
export function hashBakeCode(sources: string[]): string {
  const h = new Hash64();
  for (const src of sources) h.text(src.replace(/\r\n/g, '\n'));
  return h.hex();
}

/**
 * 64-bit hash of everything a bake depends on. Numbers are quantised to 1e-5
 * (0.01 mm, 0.01 atlas texel at 1024 px) before hashing, so last-bit
 * differences between JS engines (e.g. Math.sin in Safari vs V8) don't reject
 * a valid bake. About 20 ms for this room.
 */
export function hashBakeInputs(i: BakeHashInputs, codeHash: string): string {
  const h = new Hash64();
  const q = (v: number) => Math.round(v * 1e5) | 0;
  const json = (v: unknown) => JSON.stringify(v, (_k, x) => (typeof x === 'number' ? q(x) : x));
  h.text(`v${BAKE_FORMAT_VERSION}|${codeHash}|${i.atlasSize}|${i.giAtlasSize}|${i.skyColor}|${json(i.boundsMin)}|${json(i.boundsMax)}|${json(i.sun)}`);
  h.text(json(i.lightGroups));
  h.text(json(i.textures));
  for (const a of [i.positions, i.albedo, i.uv, i.textureId, i.rasterTris, i.giRasterTris, i.giSamplePositions, i.giSampleNormals, i.curvedPositions, i.curvedNormals]) {
    h.word(a.length);
    for (let k = 0; k < a.length; k++) h.word(q(a[k]));
  }
  return h.hex();
}

/** Concatenates all baked buffers into a single Uint8Array (4-byte aligned). */
export function packBakePayload(data: Omit<BakeWorkerResponse, 'jobId'>): {
  meta: BakeMeta;
  payload: Uint8Array;
} {
  const aoVolBytes = new Uint8Array(data.aoVolData.buffer, data.aoVolData.byteOffset, data.aoVolData.byteLength);
  const giVolBytes = new Uint8Array(data.giVolData.buffer, data.giVolData.byteOffset, data.giVolData.byteLength);
  const aoBentBytes = new Uint8Array(data.aoBentData.buffer, data.aoBentData.byteOffset, data.aoBentData.byteLength);
  const sm0Bytes = new Uint8Array(data.shadowMask0.buffer, data.shadowMask0.byteOffset, data.shadowMask0.byteLength);
  const sm1Bytes = new Uint8Array(data.shadowMask1.buffer, data.shadowMask1.byteOffset, data.shadowMask1.byteLength);
  const { bytes: curvedBytes, min: curvedAoMin, max: curvedAoMax } = quantizeUnit8(data.curvedAo);
  const { bytes: giAtlasBytes, scale: giAtlasScale } = encodeGiAtlas(data.giAtlasData, data.giAtlasSize, data.giAtlasLayers);

  const align4 = (n: number) => (n + 3) & ~3;
  const chunks = [aoVolBytes, giVolBytes, aoBentBytes, sm0Bytes, sm1Bytes, curvedBytes, giAtlasBytes];
  const totalBytes = chunks.reduce((sum, c) => sum + align4(c.byteLength), 0);
  const payload = new Uint8Array(totalBytes);

  let offset = 0;
  for (const c of chunks) {
    payload.set(c, offset);
    offset += align4(c.byteLength);
  }

  const meta: BakeMeta = {
    atlasSize: data.atlasSize,
    aoVolDims: data.aoVolDims,
    aoVolNormalBias: data.aoVolNormalBias,
    giVolDims: data.giVolDims,
    giVolDepth: data.giVolDepth,
    giVolNormalBias: data.giVolNormalBias,
    giBoxMin: data.giBoxMin,
    giBoxMax: data.giBoxMax,
    activeTexels: data.activeTexels,
    totalMs: data.totalMs,
    curvedAoMin,
    curvedAoMax,
    giAtlasSize: data.giAtlasSize,
    giAtlasLayers: data.giAtlasLayers,
    giAtlasScale,
    lengths: {
      aoVolData: aoVolBytes.byteLength,
      giVolData: giVolBytes.byteLength,
      aoBentData: aoBentBytes.byteLength,
      shadowMask0: sm0Bytes.byteLength,
      shadowMask1: sm1Bytes.byteLength,
      curvedAo: curvedBytes.byteLength,
      giAtlasData: giAtlasBytes.byteLength,
    },
  };

  return { meta, payload };
}

/** The bounced-light atlas (RGB half floats, layer-major) to its 8-bit file form (see the header). */
function encodeGiAtlas(data: Uint16Array, size: number, layers: number): { bytes: Uint8Array; scale: number[] } {
  const px = size * size;
  const out = new Uint8Array(layers * 3 * px);
  const scale: number[] = [];
  for (let l = 0; l < layers; l++) {
    let max = 0;
    for (let i = l * px * 3; i < (l + 1) * px * 3; i++) max = Math.max(max, DataUtils.fromHalfFloat(data[i]));
    scale.push(max);
    for (let c = 0; c < 3; c++) {
      const plane = (l * 3 + c) * px;
      for (let y = 0; y < size; y++) {
        let prev = 0;
        for (let x = 0; x < size; x++) {
          const p = y * size + x;
          const v = max > 0 ? DataUtils.fromHalfFloat(data[(l * px + p) * 3 + c]) / max : 0;
          const q = Math.round(255 * Math.cbrt(Math.min(1, Math.max(0, v))));
          out[plane + p] = (q - prev) & 255;
          prev = q;
        }
      }
    }
  }
  return { bytes: out, scale };
}

function decodeGiAtlas(bytes: Uint8Array, size: number, layers: number, scale: number[]): Uint16Array {
  const px = size * size;
  const out = new Uint16Array(layers * px * 3);
  const toHalf = new Uint16Array(256);
  for (let l = 0; l < layers; l++) {
    for (let q = 0; q < 256; q++) toHalf[q] = DataUtils.toHalfFloat(scale[l] * (q / 255) ** 3);
    for (let c = 0; c < 3; c++) {
      const plane = (l * 3 + c) * px;
      for (let y = 0; y < size; y++) {
        let q = 0;
        for (let x = 0; x < size; x++) {
          const p = y * size + x;
          q = (q + bytes[plane + p]) & 255;
          out[(l * px + p) * 3 + c] = toHalf[q];
        }
      }
    }
  }
  return out;
}

/** Quantizes values to Uint8 over their own [min, max] range (AO only needs 8 bits). */
function quantizeUnit8(values: Float32Array): { bytes: Uint8Array; min: number; max: number } {
  let min = Infinity;
  let max = -Infinity;
  for (const v of values) {
    if (v < min) min = v;
    if (v > max) max = v;
  }
  if (!(max > min)) max = min = Number.isFinite(min) ? min : 0;
  const scale = max > min ? 255 / (max - min) : 0;
  const bytes = new Uint8Array(values.length);
  for (let i = 0; i < values.length; i++) bytes[i] = Math.round((values[i] - min) * scale);
  return { bytes, min, max };
}

/** Wraps header + (optionally gzipped) payload into the final binary file bytes. */
export function encodeBakeFile(
  inputsHash: string,
  meta: BakeMeta,
  payload: Uint8Array,
  gzipped: boolean,
): Uint8Array {
  const encoder = new TextEncoder();
  const metaBytes = encoder.encode(JSON.stringify(meta));
  const out = new Uint8Array(28 + metaBytes.byteLength + payload.byteLength);
  const view = new DataView(out.buffer);

  for (let i = 0; i < 8; i++) out[i] = BAKE_MAGIC.charCodeAt(i);
  view.setUint32(8, BAKE_FORMAT_VERSION, true);
  view.setUint32(12, parseInt(inputsHash.slice(0, 8), 16) >>> 0, true);
  view.setUint32(16, parseInt(inputsHash.slice(8, 16), 16) >>> 0, true);
  view.setUint32(20, metaBytes.byteLength, true);
  view.setUint32(24, gzipped ? FLAG_GZIP : 0, true);

  out.set(metaBytes, 28);
  out.set(payload, 28 + metaBytes.byteLength);
  return out;
}

/**
 * Fetches and decodes `public/room-bake.bin`. Returns `null` on a missing file,
 * version mismatch or decode error. Whether it fits the room is decided after
 * the room is built (Viewer.setRoom compares `inputsHash`).
 */
export async function loadPrebakedFile(url = BAKE_FILE_URL): Promise<PrebakedData | null> {
  try {
    // Plain fetch matches <link rel="preload" as="fetch" crossorigin> in index.html;
    // Cloudflare Pages already revalidates room-bake.bin via ETag and inputsHash guards freshness.
    const res = await fetch(url);
    if (!res.ok) return null;
    const buf = await res.arrayBuffer();
    if (buf.byteLength < 28) return null;

    const bytes = new Uint8Array(buf);
    for (let i = 0; i < 8; i++) {
      if (bytes[i] !== BAKE_MAGIC.charCodeAt(i)) return null;
    }

    const view = new DataView(buf);
    const version = view.getUint32(8, true);
    if (version !== BAKE_FORMAT_VERSION) {
      console.info(`[room] pre-baked file is format ${version}, expected ${BAKE_FORMAT_VERSION}; run npm run bake`);
      return null;
    }

    const h1 = view.getUint32(12, true).toString(16).padStart(8, '0');
    const h2 = view.getUint32(16, true).toString(16).padStart(8, '0');
    const fileHash = h1 + h2;

    const metaLen = view.getUint32(20, true);
    const flags = view.getUint32(24, true);
    if (28 + metaLen > buf.byteLength) return null;

    const meta = JSON.parse(new TextDecoder().decode(bytes.subarray(28, 28 + metaLen))) as BakeMeta;
    const rawPayload = bytes.subarray(28 + metaLen);

    let payload: Uint8Array;
    if (flags & FLAG_GZIP) {
      if (typeof DecompressionStream === 'undefined') return null;
      const ds = new DecompressionStream('gzip');
      const stream = new Blob([rawPayload]).stream().pipeThrough(ds);
      payload = new Uint8Array(await new Response(stream).arrayBuffer());
    } else {
      payload = rawPayload;
    }

    const align4 = (n: number) => (n + 3) & ~3;
    const L = meta.lengths;
    let offset = 0;

    const slice = (len: number) => {
      const s = payload.slice(offset, offset + len);
      offset += align4(len);
      return s;
    };

    const aoVolData = slice(L.aoVolData);
    const giVolBytes = slice(L.giVolData);
    const aoBentData = slice(L.aoBentData);
    const shadowMask0 = slice(L.shadowMask0);
    const shadowMask1 = slice(L.shadowMask1);
    const curvedBytes = slice(L.curvedAo);
    const giAtlasBytes = slice(L.giAtlasData);

    const giVolData = new Uint16Array(giVolBytes.buffer, giVolBytes.byteOffset, giVolBytes.byteLength / 2);
    const curvedAo = new Float32Array(curvedBytes.length);
    const step = (meta.curvedAoMax - meta.curvedAoMin) / 255;
    for (let i = 0; i < curvedBytes.length; i++) curvedAo[i] = meta.curvedAoMin + curvedBytes[i] * step;

    return {
      inputsHash: fileHash,
      atlasSize: meta.atlasSize,
      aoVolData,
      aoVolDims: meta.aoVolDims,
      aoVolNormalBias: meta.aoVolNormalBias,
      giVolData,
      giVolDims: meta.giVolDims,
      giVolDepth: meta.giVolDepth,
      giVolNormalBias: meta.giVolNormalBias,
      giBoxMin: meta.giBoxMin,
      giBoxMax: meta.giBoxMax,
      aoBentData,
      shadowMask0,
      shadowMask1,
      curvedAo,
      activeTexels: meta.activeTexels,
      giAtlasSize: meta.giAtlasSize,
      giAtlasLayers: meta.giAtlasLayers,
      giAtlasData: decodeGiAtlas(giAtlasBytes, meta.giAtlasSize, meta.giAtlasLayers, meta.giAtlasScale),
      totalMs: meta.totalMs,
    };
  } catch (err) {
    console.warn('[room] failed to load pre-baked file:', err);
    return null;
  }
}
