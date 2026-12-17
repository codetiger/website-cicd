import * as THREE from 'three';
import type { MeshBVH } from 'three-mesh-bvh';
import type { AtlasGBuffer, SerializedLight } from './surfaceBake';
import { sampleBakeTexture, type BakeTexture } from './bakeAlbedo';

/**
 * Bounced light on the room's flat surfaces, in a coarse atlas of its own
 * (`aRoomGiUv`, the same charts as the surface atlas packed at ~9 px/m: bounced
 * light changes slowly across a surface; contact detail comes from the AO).
 *
 * It is radiosity over "nodes": the atlas texels plus points spread over the
 * curved meshes (which aren't in the atlas but light the room too: the cot, the
 * mattress). Each node:
 *  1. takes its direct light: each light group (one shadow ray a light), the
 *     sun from each direction of a grid (see sunGrid), and the sky, from its
 *     gather rays that leave through a window or door;
 *  2. casts a fixed set of gather rays (cosine-weighted) and records the node
 *     each one lands on (the nearest one facing it, from a spatial hash), or
 *     the sky.
 * Then the light is bounced between nodes along those records, several times,
 * for every layer at once (solveGiAtlas). The atlas keeps, per texel and layer:
 *  - the sky: what comes in through the openings plus its bounces,
 *  - each light group, and the sun from each grid direction: bounces only
 *    (their direct light is drawn live).
 *
 * The sun's path depends on the date (the room shows today's) as well as the
 * time, so the sun layers are a grid over hour angle and declination, and the
 * viewer blends the four around the sun's place (sunGridWeights). They are for
 * a white sun of irradiance 1, scaled by the sun's colour and intensity.
 *
 * The GI volume (volumeGi.ts), for what isn't in the atlas, gathers from the
 * same solution, so curved and moving things get the same light.
 *
 * Every node is traced from its own inputs (fixed sample sets, no shared
 * state), so the result does not depend on how the nodes are split between
 * workers.
 */

/** Size of the bounced-light atlas (texels a side). */
export const GI_ATLAS_SIZE = 256;

/** Declinations of the sun grid (degrees): the solstices and the equinox. */
export const SUN_DECLINATIONS = [-23.44, 0, 23.44];
/** Hour angles of the sun grid (degrees, 0 at solar noon): every 2 hours, sunrise to sunset. */
export const SUN_HOURS = [-105, -75, -45, -15, 15, 45, 75, 105];

export interface SunSite {
  lat: number;
  northOffsetDeg: number;
}

/** The room's sun site (as hashed and baked), or null without a sun. */
export function sunSite(env: { sun?: { lat: number; northOffsetDeg?: number } } | undefined): SunSite | null {
  return env?.sun ? { lat: env.sun.lat, northOffsetDeg: env.sun.northOffsetDeg ?? 0 } : null;
}

export interface GiAtlasOptions {
  /** Gather rays from an atlas texel. */
  rays: number;
  /** Gather rays from a curved-mesh vertex (they only pass light on). */
  curvedRays: number;
  /** Times the light is bounced. */
  bounces: number;
}

/** Layers: the sky, then each light group, then the sun grid (declination-major). */
export function giLayerCount(groups: number, sun: SunSite | null): number {
  return 1 + groups + (sun ? SUN_DECLINATIONS.length * SUN_HOURS.length : 0);
}

// ---------------------------------------------------------------- the sun grid

const D2R = Math.PI / 180;

/** Room-space direction to the sun at declination `dec` and hour angle `hour` (degrees). */
export function sunGridDir(site: SunSite, dec: number, hour: number, out = new THREE.Vector3()): THREE.Vector3 {
  const phi = site.lat * D2R, d = dec * D2R, h = hour * D2R, off = site.northOffsetDeg * D2R;
  const up = Math.sin(phi) * Math.sin(d) + Math.cos(phi) * Math.cos(d) * Math.cos(h);
  const north = Math.cos(phi) * Math.sin(d) - Math.sin(phi) * Math.cos(d) * Math.cos(h);
  const east = -Math.cos(d) * Math.sin(h);
  // as sunAt (sun.ts): bearing from north, less the room's north offset; +x east, -z north
  const c = Math.cos(off), s = Math.sin(off);
  return out.set(east * c - north * s, up, -(north * c + east * s)).normalize();
}

/** The sun grid's directions, layer order (declination-major), xyz each. */
export function sunGridDirs(site: SunSite): Float32Array {
  const out = new Float32Array(SUN_DECLINATIONS.length * SUN_HOURS.length * 3);
  const v = new THREE.Vector3();
  let k = 0;
  for (const dec of SUN_DECLINATIONS) {
    for (const hour of SUN_HOURS) {
      sunGridDir(site, dec, hour, v);
      out[k++] = v.x;
      out[k++] = v.y;
      out[k++] = v.z;
    }
  }
  return out;
}

/**
 * The four sun layers (offsets into the sun grid) around a sun direction and
 * their bilinear weights, from its declination and hour angle (clamped to the grid).
 */
export function sunGridWeights(site: SunSite, dir: THREE.Vector3): { layers: [number, number, number, number]; weights: [number, number, number, number] } {
  const phi = site.lat * D2R, off = site.northOffsetDeg * D2R;
  const c = Math.cos(off), s = Math.sin(off);
  const east = dir.x * c - dir.z * s;
  const north = -dir.z * c - dir.x * s;
  const up = dir.y;
  const dec = Math.asin(THREE.MathUtils.clamp(Math.sin(phi) * up + Math.cos(phi) * north, -1, 1)) / D2R;
  const hour = Math.atan2(-east, Math.cos(phi) * up - Math.sin(phi) * north) / D2R;
  const [d0, td] = gridPos(SUN_DECLINATIONS, dec);
  const [h0, th] = gridPos(SUN_HOURS, hour);
  const n = SUN_HOURS.length;
  const at = (di: number, hi: number) => di * n + hi;
  return {
    layers: [at(d0, h0), at(d0, h0 + 1), at(d0 + 1, h0), at(d0 + 1, h0 + 1)],
    weights: [(1 - td) * (1 - th), (1 - td) * th, td * (1 - th), td * th],
  };
}

/** Index of the grid cell holding x (clamped) and how far across it x is. */
function gridPos(grid: number[], x: number): [number, number] {
  const last = grid.length - 2;
  let i = 0;
  while (i < last && x > grid[i + 1]) i++;
  const t = (x - grid[i]) / (grid[i + 1] - grid[i]);
  return [i, Math.min(1, Math.max(0, t))];
}

// ---------------------------------------------------------------- nodes

export interface GiNodes {
  /** Atlas texels first (in texel order), then curved vertices. */
  count: number;
  texelCount: number;
  /** Atlas index of each texel node. */
  texel: Int32Array;
  pos: Float32Array;
  nor: Float32Array;
}

export function buildGiNodes(gbuf: AtlasGBuffer, curvedPositions: Float32Array, curvedNormals: Float32Array): GiNodes {
  // curved: the sample points on the curved meshes (SurfaceAtlasPrep.giSamplePositions)
  const { chartBuf, posBuf, norBuf } = gbuf;
  let texelCount = 0;
  for (let i = 0; i < chartBuf.length; i++) if (chartBuf[i] !== 0) texelCount++;
  const curved = curvedPositions.length / 3;
  const count = texelCount + curved;
  const texel = new Int32Array(texelCount);
  const pos = new Float32Array(count * 3);
  const nor = new Float32Array(count * 3);
  let k = 0;
  for (let i = 0; i < chartBuf.length; i++) {
    if (chartBuf[i] === 0) continue;
    texel[k] = i;
    pos.set(posBuf.subarray(i * 3, i * 3 + 3), k * 3);
    nor.set(norBuf.subarray(i * 3, i * 3 + 3), k * 3);
    k++;
  }
  pos.set(curvedPositions, texelCount * 3);
  nor.set(curvedNormals, texelCount * 3);
  return { count, texelCount, texel, pos, nor };
}

/** Where a node's gather records start (texels have `rays` each, curved vertices `curvedRays`). */
export function hitOffset(nodes: GiNodes, opts: GiAtlasOptions, node: number): number {
  return node < nodes.texelCount
    ? node * opts.rays
    : nodes.texelCount * opts.rays + (node - nodes.texelCount) * opts.curvedRays;
}

/**
 * Nodes bucketed in uniform grids, to find the one a gather ray lands on: atlas
 * texels in a fine grid (they are dense and lie on the surface), curved vertices
 * and the curved meshes' sample points (a looser fit to the surface they stand on).
 */
export class GiNodeHash {
  private texels: NodeGrid;
  private curved: NodeGrid;

  constructor(nodes: GiNodes) {
    this.texels = new NodeGrid(nodes, 0, nodes.texelCount, 0.1, 0.16, 0.03);
    this.curved = new NodeGrid(nodes, nodes.texelCount, nodes.count, 0.1, 0.16, 0.06);
  }

  /**
   * The node a ray travelling along d lands on at p: the nearest one that faces
   * the ray and lies on (texels) or near (curved vertices) the surface it hit;
   * -1 if none is within reach.
   */
  find(px: number, py: number, pz: number, dx: number, dy: number, dz: number): number {
    const t = this.texels.find(px, py, pz, dx, dy, dz);
    return t >= 0 ? t : this.curved.find(px, py, pz, dx, dy, dz);
  }
}

class NodeGrid {
  private min: [number, number, number] = [0, 0, 0];
  private dims: [number, number, number] = [1, 1, 1];
  private start: Int32Array;
  private items: Int32Array;

  constructor(
    private nodes: GiNodes,
    from: number,
    to: number,
    private cellSize: number,
    private reach: number,
    /** Farthest a node may be off the plane through the hit along its normal (m). */
    private offPlane: number,
  ) {
    const { pos } = nodes;
    const lo = [Infinity, Infinity, Infinity];
    const hi = [-Infinity, -Infinity, -Infinity];
    for (let i = from; i < to; i++) {
      for (let a = 0; a < 3; a++) {
        const v = pos[i * 3 + a];
        if (v < lo[a]) lo[a] = v;
        if (v > hi[a]) hi[a] = v;
      }
    }
    if (to > from) {
      this.min = [lo[0], lo[1], lo[2]];
      this.dims = [0, 1, 2].map((a) => Math.max(1, Math.floor((hi[a] - lo[a]) / cellSize) + 1)) as [number, number, number];
    }
    const cells = this.dims[0] * this.dims[1] * this.dims[2];
    const cellOf = new Int32Array(to - from);
    const counts = new Int32Array(cells + 1);
    for (let i = from; i < to; i++) {
      const c = this.cell(pos[i * 3], pos[i * 3 + 1], pos[i * 3 + 2]);
      cellOf[i - from] = c;
      counts[c + 1]++;
    }
    for (let c = 0; c < cells; c++) counts[c + 1] += counts[c];
    this.start = counts;
    this.items = new Int32Array(to - from);
    const fill = counts.slice(0, cells);
    for (let i = from; i < to; i++) this.items[fill[cellOf[i - from]]++] = i;
  }

  private cell(x: number, y: number, z: number): number {
    const [nx, ny, nz] = this.dims;
    const ix = Math.min(nx - 1, Math.max(0, Math.floor((x - this.min[0]) / this.cellSize)));
    const iy = Math.min(ny - 1, Math.max(0, Math.floor((y - this.min[1]) / this.cellSize)));
    const iz = Math.min(nz - 1, Math.max(0, Math.floor((z - this.min[2]) / this.cellSize)));
    return (iz * ny + iy) * nx + ix;
  }

  find(px: number, py: number, pz: number, dx: number, dy: number, dz: number): number {
    if (this.items.length === 0) return -1;
    const { pos, nor } = this.nodes;
    const [nx, ny, nz] = this.dims;
    const span = Math.ceil(this.reach / this.cellSize);
    const cx = Math.floor((px - this.min[0]) / this.cellSize);
    const cy = Math.floor((py - this.min[1]) / this.cellSize);
    const cz = Math.floor((pz - this.min[2]) / this.cellSize);
    let best = -1;
    let bestD2 = this.reach * this.reach;
    for (let z = Math.max(0, cz - span); z <= Math.min(nz - 1, cz + span); z++) {
      for (let y = Math.max(0, cy - span); y <= Math.min(ny - 1, cy + span); y++) {
        for (let x = Math.max(0, cx - span); x <= Math.min(nx - 1, cx + span); x++) {
          const c = (z * ny + y) * nx + x;
          for (let k = this.start[c]; k < this.start[c + 1]; k++) {
            const j = this.items[k];
            const j3 = j * 3;
            const vx = px - pos[j3], vy = py - pos[j3 + 1], vz = pz - pos[j3 + 2];
            const d2 = vx * vx + vy * vy + vz * vz;
            if (d2 >= bestD2) continue;
            const ox = nor[j3], oy = nor[j3 + 1], oz = nor[j3 + 2];
            if (ox * dx + oy * dy + oz * dz > -0.05) continue; // faces away from the ray
            if (Math.abs(ox * vx + oy * vy + oz * vz) > this.offPlane) continue; // another surface
            best = j;
            bestD2 = d2;
          }
        }
      }
    }
    return best;
  }
}

// ---------------------------------------------------------------- tracing

/** Gather record: the ray left the room (window, door). */
export const HIT_SKY = -1;
/**
 * What a ray leaving through a window or the door below the horizon sees, the ground
 * outside, as a share of the sky's radiance (so the ceiling doesn't see the sky).
 */
export const GROUND_SHARE = 0.25;
/** Gather record: it hit something no node stands for (taken as like the node itself). */
export const HIT_NONE = -2;

/** Traced data for nodes [from, to). */
export interface GiNodeTrace {
  /** Linear RGB albedo, 3 a node. */
  albedo: Float32Array;
  /** Direct irradiance, layers x RGB a node (the sky's from its gather rays). */
  direct: Float32Array;
  /** Gather records (node index, HIT_SKY or HIT_NONE), hitOffset order. */
  hits: Int32Array;
  /** 1 where a texel sits inside something (its rays mostly hit back faces). */
  buried: Uint8Array;
}

/** Cosine-weighted hemisphere directions (Fibonacci spiral), z up. */
function cosineHemisphere(n: number): Float32Array {
  const out = new Float32Array(n * 3);
  const golden = Math.PI * (3 - Math.sqrt(5));
  for (let i = 0; i < n; i++) {
    const u = (i + 0.5) / n;
    const r = Math.sqrt(u);
    out[i * 3] = r * Math.cos(golden * i);
    out[i * 3 + 1] = r * Math.sin(golden * i);
    out[i * 3 + 2] = Math.sqrt(Math.max(0, 1 - u));
  }
  return out;
}

/** Longest side of the patches a rect light is split into (m). */
const RECT_PATCH = 0.05;

/**
 * Irradiance at a point from one serialized light, with a shadow ray. A rect light
 * (an LED strip a centimetre off a wall) is split into patches of up to RECT_PATCH,
 * each a small disc: a cos cos / (d^2 + a / pi), which stays finite beside it
 * (a single point there would give the wall next to the strip an unbounded 1 / d^2).
 */
function lightIrradiance(
  L: SerializedLight,
  bvh: MeshBVH,
  ray: THREE.Ray,
  hx: number, hy: number, hz: number,
  nX: number, nY: number, nZ: number,
  out: Float32Array, o: number,
) {
  if (L.kind !== 'rect') {
    const k = L.intensity * pointIrradiance(L, bvh, ray, L.px, L.py, L.pz, 0, hx, hy, hz, nX, nY, nZ);
    out[o] += L.r * k;
    out[o + 1] += L.g * k;
    out[o + 2] += L.b * k;
    return;
  }
  // v = d x u: the rect's other side (its sign doesn't matter, the patches are symmetric)
  const vx = L.dy * L.uz - L.dz * L.uy, vy = L.dz * L.ux - L.dx * L.uz, vz = L.dx * L.uy - L.dy * L.ux;
  const nu = Math.min(48, Math.max(1, Math.ceil(L.width / RECT_PATCH)));
  const nv = Math.min(48, Math.max(1, Math.ceil(L.height / RECT_PATCH)));
  const a = L.area / (nu * nv);
  let e = 0;
  for (let i = 0; i < nu; i++) {
    const su = ((i + 0.5) / nu - 0.5) * L.width;
    for (let j = 0; j < nv; j++) {
      const sv = ((j + 0.5) / nv - 0.5) * L.height;
      e += pointIrradiance(L, bvh, ray, L.px + L.ux * su + vx * sv, L.py + L.uy * su + vy * sv, L.pz + L.uz * su + vz * sv, a, hx, hy, hz, nX, nY, nZ);
    }
  }
  const k = L.intensity * e;
  out[o] += L.r * k;
  out[o + 1] += L.g * k;
  out[o + 2] += L.b * k;
}

/**
 * Irradiance per unit intensity at a surface point from a light at (lx, ly, lz): a
 * point or spot light, or (area > 0) a patch of a rect light. One shadow ray.
 */
function pointIrradiance(
  L: SerializedLight,
  bvh: MeshBVH,
  ray: THREE.Ray,
  sx: number, sy: number, sz: number,
  area: number,
  hx: number, hy: number, hz: number,
  nX: number, nY: number, nZ: number,
): number {
  const dx = sx - hx, dy = sy - hy, dz = sz - hz;
  const d2 = dx * dx + dy * dy + dz * dz;
  if (d2 < 1e-6) return 0;
  const dist = Math.sqrt(d2);
  const lx = dx / dist, ly = dy / dist, lz = dz / dist;
  const cosSurface = nX * lx + nY * ly + nZ * lz;
  if (cosSurface <= 0) return 0;
  let att: number;
  if (area > 0) {
    const cosLight = -(L.dx * lx + L.dy * ly + L.dz * lz);
    if (cosLight <= 0) return 0;
    att = (area * cosLight) / (d2 + area / Math.PI);
  } else {
    att = L.decay === 2 ? 1 / d2 : L.decay === 0 ? 1 : Math.pow(d2, -L.decay * 0.5);
    if (L.distance > 0) {
      const t = Math.min(1, dist / L.distance);
      const f = 1 - t * t * t * t;
      att *= f * f;
    }
    if (L.kind === 'spot') {
      const cosLight = -(L.dx * lx + L.dy * ly + L.dz * lz);
      if (cosLight <= L.cosOuter) return 0;
      const t = Math.min(1, Math.max(0, (cosLight - L.cosOuter) / Math.max(1e-5, L.cosInner - L.cosOuter)));
      att *= t * t * (3 - 2 * t);
    }
  }
  const k = att * cosSurface;
  if (k * L.intensity < 1e-6) return 0;
  if (dist > 0.08) {
    ray.origin.set(hx + nX * 0.015, hy + nY * 0.015, hz + nZ * 0.015);
    ray.direction.set(lx, ly, lz);
    if (bvh.raycastFirst(ray, THREE.DoubleSide, 0.005, dist - 0.06)) return 0;
  }
  return k;
}

/** Traces nodes [from, to): albedo, direct light for every layer, gather records. */
export function traceGiNodes(
  bvh: MeshBVH,
  vertexAlbedo: Float32Array,
  textureId: Float32Array,
  textures: BakeTexture[],
  nodes: GiNodes,
  hash: GiNodeHash,
  lightGroups: SerializedLight[][],
  sunDirs: Float32Array,
  skyRadiance: [number, number, number],
  opts: GiAtlasOptions,
  from: number,
  to: number,
): GiNodeTrace {
  const groups = lightGroups.length;
  const suns = sunDirs.length / 3;
  const layers = 1 + groups + suns;
  const n = to - from;
  const albedo = new Float32Array(n * 3);
  const direct = new Float32Array(n * layers * 3);
  const hits = new Int32Array(hitOffset(nodes, opts, to) - hitOffset(nodes, opts, from));
  const buried = new Uint8Array(n);
  const texelDirs = cosineHemisphere(opts.rays);
  const curvedDirs = cosineHemisphere(opts.curvedRays);
  const ray = new THREE.Ray();
  const golden = (Math.sqrt(5) - 1) / 2;
  const { pos, nor } = nodes;
  let h = 0;

  for (let i = from; i < to; i++) {
    const q = i - from;
    const px = pos[i * 3], py = pos[i * 3 + 1], pz = pos[i * 3 + 2];
    const nx = nor[i * 3], ny = nor[i * 3 + 1], nz = nor[i * 3 + 2];
    const ox = px + nx * 0.012, oy = py + ny * 0.012, oz = pz + nz * 0.012;

    // albedo: the surface under the node
    let ar = 0.5, ag = 0.5, ab = 0.5;
    ray.origin.set(px + nx * 0.02, py + ny * 0.02, pz + nz * 0.02);
    ray.direction.set(-nx, -ny, -nz);
    const under = bvh.raycastFirst(ray, THREE.DoubleSide, 0, 0.06);
    if (under?.face) {
      const a = under.face.a * 3;
      if (a + 2 < vertexAlbedo.length) {
        ar = vertexAlbedo[a];
        ag = vertexAlbedo[a + 1];
        ab = vertexAlbedo[a + 2];
      }
      const id = textureId[under.face.a];
      if (id > 0 && under.uv) {
        const sampled = sampleBakeTexture(textures[id - 1], under.uv);
        ar = sampled.r;
        ag = sampled.g;
        ab = sampled.b;
      }
    }
    albedo[q * 3] = ar;
    albedo[q * 3 + 1] = ag;
    albedo[q * 3 + 2] = ab;

    const base = q * layers * 3;
    // light groups
    for (let g = 0; g < groups; g++) {
      for (const L of lightGroups[g]) lightIrradiance(L, bvh, ray, px, py, pz, nx, ny, nz, direct, base + (1 + g) * 3);
    }
    // the sun, from each grid direction (white, irradiance 1 square on)
    for (let s = 0; s < suns; s++) {
      const sx = sunDirs[s * 3], sy = sunDirs[s * 3 + 1], sz = sunDirs[s * 3 + 2];
      const cos = nx * sx + ny * sy + nz * sz;
      if (sy <= 0 || cos <= 0) continue;
      ray.origin.set(ox, oy, oz);
      ray.direction.set(sx, sy, sz);
      if (bvh.raycastFirst(ray, THREE.DoubleSide, 0.002, 40)) continue;
      const o = base + (1 + groups + s) * 3;
      direct[o] = direct[o + 1] = direct[o + 2] = cos;
    }

    // gather rays, turned about the normal by a per-node angle (no shared pattern)
    let tx = 0, ty = 1, tz = 0;
    if (Math.abs(ny) > 0.9) { ty = 0; tz = 1; }
    let ux = ty * nz - tz * ny, uy = tz * nx - tx * nz, uz = tx * ny - ty * nx;
    const ul = Math.hypot(ux, uy, uz) || 1;
    ux /= ul; uy /= ul; uz /= ul;
    const vx = ny * uz - nz * uy, vy = nz * ux - nx * uz, vz = nx * uy - ny * ux;
    const turn = 2 * Math.PI * ((i * golden) % 1);
    const ct = Math.cos(turn), st = Math.sin(turn);
    const dirs = i < nodes.texelCount ? texelDirs : curvedDirs;
    const rays = dirs.length / 3;
    let sky = 0;
    let back = 0;
    ray.origin.set(ox, oy, oz);
    for (let r = 0; r < rays; r++) {
      const a = dirs[r * 3], b = dirs[r * 3 + 1], c = dirs[r * 3 + 2];
      const sa = a * ct - b * st, sb = a * st + b * ct;
      const dx = ux * sa + vx * sb + nx * c;
      const dy = uy * sa + vy * sb + ny * c;
      const dz = uz * sa + vz * sb + nz * c;
      ray.direction.set(dx, dy, dz);
      const hit = bvh.raycastFirst(ray, THREE.DoubleSide, 0.002, 30);
      if (!hit) {
        hits[h++] = HIT_SKY;
        sky += dy >= 0 ? 1 : GROUND_SHARE;
        continue;
      }
      const fn = hit.face?.normal;
      if (fn && fn.x * dx + fn.y * dy + fn.z * dz > 0) back++;
      const hx = ox + dx * hit.distance, hy = oy + dy * hit.distance, hz = oz + dz * hit.distance;
      const j = hash.find(hx, hy, hz, dx, dy, dz);
      hits[h++] = j >= 0 ? j : HIT_NONE;
    }
    // cosine-weighted: E = pi / N * sum of radiance
    const e = (Math.PI * sky) / rays;
    direct[base] = skyRadiance[0] * e;
    direct[base + 1] = skyRadiance[1] * e;
    direct[base + 2] = skyRadiance[2] * e;
    if (i < nodes.texelCount && back > rays * 0.35) buried[q] = 1;
  }
  return { albedo, direct, hits, buried };
}

// ---------------------------------------------------------------- solving

export interface GiAtlasResult {
  size: number;
  layers: number;
  /** RGB half floats, layer-major, size x size each (empty texels filled from neighbours). */
  data: Uint16Array;
  /** Light leaving each node, layers x RGB (for the GI volume, gatherVolumeGi). */
  radiosity: Float32Array;
}

/**
 * Bounces the light between the nodes `bounces` times, for all layers at once,
 * and writes the atlas: smoothed within each chart, then grown into the gutters.
 */
export function solveGiAtlas(
  size: number,
  chartBuf: Uint32Array,
  nodes: GiNodes,
  trace: GiNodeTrace,
  groups: number,
  suns: number,
  opts: GiAtlasOptions,
): GiAtlasResult {
  const layers = 1 + groups + suns;
  const V = layers * 3;
  const N = nodes.count;
  const { albedo, direct, hits } = trace;
  let indirect = new Float32Array(N * V);
  const radiosity = new Float32Array(N * V);
  const acc = new Float64Array(V);

  for (let bounce = 0; bounce < opts.bounces; bounce++) {
    // light leaving each node: albedo x (direct + bounced so far)
    for (let i = 0; i < N; i++) {
      const ar = albedo[i * 3], ag = albedo[i * 3 + 1], ab = albedo[i * 3 + 2];
      for (let k = 0, o = i * V; k < V; k += 3, o += 3) {
        radiosity[o] = ar * (direct[o] + indirect[o]);
        radiosity[o + 1] = ag * (direct[o + 1] + indirect[o + 1]);
        radiosity[o + 2] = ab * (direct[o + 2] + indirect[o + 2]);
      }
    }
    // what each node gathers of it (cosine-weighted: the mean over its records)
    const next = new Float32Array(N * V);
    for (let i = 0; i < N; i++) {
      const r0 = hitOffset(nodes, opts, i);
      const r1 = hitOffset(nodes, opts, i + 1);
      acc.fill(0);
      for (let r = r0; r < r1; r++) {
        let j = hits[r];
        if (j === HIT_SKY) continue;
        if (j === HIT_NONE) j = i;
        const o = j * V;
        for (let k = 0; k < V; k++) acc[k] += radiosity[o + k];
      }
      const inv = 1 / (r1 - r0);
      const o = i * V;
      for (let k = 0; k < V; k++) next[o + k] = acc[k] * inv;
    }
    indirect = next;
  }
  for (let i = 0; i < N; i++) {
    const ar = albedo[i * 3], ag = albedo[i * 3 + 1], ab = albedo[i * 3 + 2];
    for (let k = 0, o = i * V; k < V; k += 3, o += 3) {
      radiosity[o] = ar * (direct[o] + indirect[o]);
      radiosity[o + 1] = ag * (direct[o + 1] + indirect[o + 1]);
      radiosity[o + 2] = ab * (direct[o + 2] + indirect[o + 2]);
    }
  }

  // the atlas: the sky with its direct part, everything else bounced only
  const pixels = size * size;
  const value = new Float32Array(pixels * V);
  const valid = new Uint8Array(pixels);
  for (let t = 0; t < nodes.texelCount; t++) {
    if (trace.buried[t]) continue;
    const p = nodes.texel[t];
    valid[p] = 1;
    const o = t * V;
    for (let k = 0; k < V; k++) value[p * V + k] = indirect[o + k] + (k < 3 ? direct[o + k] : 0);
  }
  smoothInCharts(value, valid, chartBuf, size, V);
  growInto(value, valid, chartBuf, size, V);

  const data = new Uint16Array(pixels * V);
  const toHalf = THREE.DataUtils.toHalfFloat;
  for (let l = 0; l < layers; l++) {
    for (let p = 0; p < pixels; p++) {
      for (let c = 0; c < 3; c++) data[(l * pixels + p) * 3 + c] = toHalf(Math.max(0, value[p * V + l * 3 + c]));
    }
  }

  return { size, layers, data, radiosity };
}

/** One 3x3 pass over the valid texels, within each chart. */
function smoothInCharts(value: Float32Array, valid: Uint8Array, chartBuf: Uint32Array, size: number, V: number) {
  const src = value.slice();
  const acc = new Float64Array(V);
  for (let y = 0; y < size; y++) {
    for (let x = 0; x < size; x++) {
      const p = y * size + x;
      if (!valid[p]) continue;
      const chart = chartBuf[p];
      acc.fill(0);
      let wSum = 0;
      for (let dy = -1; dy <= 1; dy++) {
        const yy = y + dy;
        if (yy < 0 || yy >= size) continue;
        for (let dx = -1; dx <= 1; dx++) {
          const xx = x + dx;
          if (xx < 0 || xx >= size) continue;
          const q = yy * size + xx;
          if (!valid[q] || chartBuf[q] !== chart) continue;
          const w = dx === 0 && dy === 0 ? 4 : dx === 0 || dy === 0 ? 2 : 1;
          wSum += w;
          for (let k = 0; k < V; k++) acc[k] += src[q * V + k] * w;
        }
      }
      for (let k = 0; k < V; k++) value[p * V + k] = acc[k] / wSum;
    }
  }
}

/**
 * Fills the texels without a value (buried, or in the gutter around a chart) from
 * their neighbours: first from the same chart, until it is full, then a few
 * texels out, so bilinear filtering never reads an empty one.
 */
function growInto(value: Float32Array, valid: Uint8Array, chartBuf: Uint32Array, size: number, V: number) {
  const acc = new Float64Array(V);
  const pass = (sameChart: boolean): boolean => {
    const next = valid.slice();
    let grew = false;
    for (let y = 0; y < size; y++) {
      for (let x = 0; x < size; x++) {
        const p = y * size + x;
        if (valid[p] || (sameChart && chartBuf[p] === 0)) continue;
        acc.fill(0);
        let n = 0;
        for (let dy = -1; dy <= 1; dy++) {
          const yy = y + dy;
          if (yy < 0 || yy >= size) continue;
          for (let dx = -1; dx <= 1; dx++) {
            const xx = x + dx;
            if (xx < 0 || xx >= size) continue;
            const q = yy * size + xx;
            if (!valid[q] || (sameChart && chartBuf[q] !== chartBuf[p])) continue;
            for (let k = 0; k < V; k++) acc[k] += value[q * V + k];
            n++;
          }
        }
        if (n === 0) continue;
        for (let k = 0; k < V; k++) value[p * V + k] = acc[k] / n;
        next[p] = 1;
        grew = true;
      }
    }
    valid.set(next);
    return grew;
  };
  for (let i = 0; i < size && pass(true); i++);
  for (let i = 0; i < 3; i++) pass(false);
}
