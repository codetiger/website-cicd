import * as THREE from 'three';
import type { MeshBVH } from 'three-mesh-bvh';
import { blurRgb3D, fibonacciSphere } from './volumeBake';
import { GROUND_SHARE, HIT_NONE, HIT_SKY, type GiNodeHash } from './giAtlas';

/** Runtime-switchable light group used by the GI bake and the shader weights. */
export interface GiLightGroup {
  name: string;
  lights: THREE.Light[];
  /** Sum of the configured intensities, used to turn a group's GI off/dim. */
  baseIntensity: number;
}

export interface VolumeGiResult {
  /** RGBA16F 3D texture: sky L1 (4 slices) followed by one L0 slice per group. */
  texture: THREE.Data3DTexture;
  boxMin: THREE.Vector3;
  boxMax: THREE.Vector3;
  normalBias: number;
  groups: string[];
  dims: [number, number, number];
}

export interface VolumeGiOptions {
  dims?: [number, number, number];
  rays?: number;
}

/** Keep in sync with the GLSL `ROOM_GI_MAX` define in roomShaders.ts. */
export const MAX_GI_GROUPS = 8;

const Y00 = 0.282095;
const Y1 = 0.488603;

/**
 * Collects the room's switchable lights into stable groups. A group's baked GI
 * is scaled at runtime by `currentIntensity / baseIntensity`, so turning a light
 * off (intensity 0 or `visible = false`) also removes its bounce contribution.
 */
export function collectGiLightGroups(root: THREE.Object3D): GiLightGroup[] {
  root.updateMatrixWorld(true);
  const byName = new Map<string, GiLightGroup>();
  root.traverse((o) => {
    const light = o as THREE.Light;
    if (!light.isLight || !light.userData?.isRoomLight) return;
    const name = (light.userData.giGroup as string | undefined) ?? 'interior';
    let group = byName.get(name);
    if (!group) {
      group = { name, lights: [], baseIntensity: 0 };
      byName.set(name, group);
    }
    group.lights.push(light);
    // the modelled intensity, not the current one (a switch may have it at 0)
    group.baseIntensity += (light.userData.baseIntensity as number | undefined) ?? light.intensity ?? 0;
  });

  const groups = [...byName.values()];
  if (groups.length > MAX_GI_GROUPS) {
    console.warn(
      `[room] ${groups.length} GI light groups exceed the shader maximum of ${MAX_GI_GROUPS}; ` +
        'merging the tail into "other". Raise MAX_GI_GROUPS in volumeGi.ts/roomShaders.ts if needed.',
    );
    const keep = groups.slice(0, MAX_GI_GROUPS - 1);
    const rest = groups.slice(MAX_GI_GROUPS - 1);
    const other: GiLightGroup = { name: 'other', lights: [], baseIntensity: 0 };
    for (const g of rest) {
      other.lights.push(...g.lights);
      other.baseIntensity += g.baseIntensity;
    }
    keep.push(other);
    return keep;
  }
  return groups;
}

/** Traced GI terms: sky L1 [cell][coefficient][rgb], then L0 [cell][rgb] for each other layer (light groups, the sun grid). */
export interface GiTrace {
  sky: Float32Array;
  interior: Float32Array[];
}

/**
 * The GI volume, for what isn't in the bounced-light atlas (curved and moving
 * things), gathered from the same solution (giAtlas.ts): each cell casts rays in
 * every direction and records the node each lands on (or the sky) here, in
 * parallel by z-slices; gatherVolumeGi then reads the solved light off them.
 */
export function traceVolumeHits(
  bvh: MeshBVH,
  hash: GiNodeHash,
  bounds: THREE.Box3,
  opts: VolumeGiOptions,
  z0: number,
  z1: number,
): Int32Array {
  const [nx, ny, nz] = opts.dims ?? [12, 8, 16];
  const dirs = fibonacciSphere(opts.rays ?? 48);
  const size = bounds.max.clone().sub(bounds.min);
  const hits = new Int32Array(nx * ny * (z1 - z0) * dirs.length);
  const ray = new THREE.Ray();
  let h = 0;
  for (let iz = z0; iz < z1; iz++) {
    for (let iy = 0; iy < ny; iy++) {
      for (let ix = 0; ix < nx; ix++) {
        ray.origin.set(
          bounds.min.x + ((ix + 0.5) / nx) * size.x,
          bounds.min.y + ((iy + 0.5) / ny) * size.y,
          bounds.min.z + ((iz + 0.5) / nz) * size.z,
        );
        for (const d of dirs) {
          ray.direction.copy(d);
          const hit = bvh.raycastFirst(ray, THREE.DoubleSide, 0.015, 30);
          if (!hit) {
            hits[h++] = HIT_SKY;
            continue;
          }
          const o = ray.origin;
          const j = hash.find(o.x + d.x * hit.distance, o.y + d.y * hit.distance, o.z + d.z * hit.distance, d.x, d.y, d.z);
          hits[h++] = j >= 0 ? j : HIT_NONE;
        }
      }
    }
  }
  return hits;
}

/**
 * Projects what each cell's rays see into the volume's terms: the sky layer (its
 * own light through the openings, and its bounces) as L1, every other layer as L0.
 * `radiosity` is the light leaving each node (layers x RGB, solveGiAtlas); rays
 * landing on nothing known are left out and the rest weighted up.
 */
export function gatherVolumeGi(
  hits: Int32Array,
  radiosity: Float32Array,
  layers: number,
  skyRadiance: [number, number, number],
  opts: VolumeGiOptions,
): GiTrace {
  const [nx, ny, nz] = opts.dims ?? [12, 8, 16];
  const dirs = fibonacciSphere(opts.rays ?? 48);
  const R = dirs.length;
  const cells = nx * ny * nz;
  const V = layers * 3;
  const sky = new Float32Array(cells * 12);
  const interior = Array.from({ length: layers - 1 }, () => new Float32Array(cells * 3));
  const acc = new Float64Array(V);
  const inv = 1 / Math.PI;
  for (let cell = 0; cell < cells; cell++) {
    acc.fill(0);
    const sh = new Float64Array(12);
    let seen = 0;
    for (let r = 0; r < R; r++) {
      const j = hits[cell * R + r];
      if (j === HIT_NONE) continue;
      seen++;
      const d = dirs[r];
      let lr: number, lg: number, lb: number;
      if (j === HIT_SKY) {
        const k = d.y >= 0 ? 1 : GROUND_SHARE;
        lr = skyRadiance[0] * k;
        lg = skyRadiance[1] * k;
        lb = skyRadiance[2] * k;
      } else {
        const o = j * V;
        lr = radiosity[o] * inv;
        lg = radiosity[o + 1] * inv;
        lb = radiosity[o + 2] * inv;
        for (let k = 3; k < V; k++) acc[k] += radiosity[o + k] * inv;
      }
      // sky L1 (Y00, then y, z, x)
      const basis = [Y00, Y1 * d.y, Y1 * d.z, Y1 * d.x];
      for (let c = 0; c < 4; c++) {
        sh[c * 3] += lr * basis[c];
        sh[c * 3 + 1] += lg * basis[c];
        sh[c * 3 + 2] += lb * basis[c];
      }
    }
    if (seen === 0) continue;
    const w = (4 * Math.PI) / seen;
    for (let k = 0; k < 12; k++) sky[cell * 12 + k] = sh[k] * w;
    for (let l = 1; l < layers; l++) {
      const arr = interior[l - 1];
      for (let c = 0; c < 3; c++) arr[cell * 3 + c] = acc[l * 3 + c] * w * Y00;
    }
  }
  return { sky, interior };
}

/** Blurs and packs the GI volume into its RGBA16F texture: 4 sky slices, then one a layer. */
export function finishVolumeGi(
  traced: GiTrace,
  bounds: THREE.Box3,
  groupCount: number,
  opts: VolumeGiOptions,
  traceMs = 0,
): VolumeGiResult {
  const t0 = performance.now() - traceMs;
  const [nx, ny, nz] = opts.dims ?? [12, 8, 16];
  const rayCount = opts.rays ?? 48;
  const boxMin = bounds.min.clone();
  const boxMax = bounds.max.clone();
  const size = boxMax.clone().sub(boxMin);
  const cells = nx * ny * nz;
  const skyData = traced.sky;
  const interior = traced.interior;

  // Smooth away ray noise and cell stairstepping before packing.
  for (let c = 0; c < 4; c++) {
    const tmp = new Float32Array(cells * 3);
    for (let i = 0; i < cells; i++) {
      tmp[i * 3] = skyData[i * 12 + c * 3];
      tmp[i * 3 + 1] = skyData[i * 12 + c * 3 + 1];
      tmp[i * 3 + 2] = skyData[i * 12 + c * 3 + 2];
    }
    blurRgb3D(tmp, nx, ny, nz);
    for (let i = 0; i < cells; i++) {
      skyData[i * 12 + c * 3] = tmp[i * 3];
      skyData[i * 12 + c * 3 + 1] = tmp[i * 3 + 1];
      skyData[i * 12 + c * 3 + 2] = tmp[i * 3 + 2];
    }
  }
  for (const arr of interior) blurRgb3D(arr, nx, ny, nz);

  // Pack: 4 sky coefficients, then one L0 slice per interior group.
  const blocks = 4 + groupCount; // groupCount: the L0 layers (light groups and the sun grid)
  const depth = nz * blocks;
  const data = new Uint16Array(nx * ny * depth * 4);
  const toHalf = THREE.DataUtils.toHalfFloat;
  const one = toHalf(1);

  for (let b = 0; b < blocks; b++) {
    const isSky = b < 4;
    const coeff = b;
    const group = b - 4;
    for (let iz = 0; iz < nz; iz++) {
      for (let iy = 0; iy < ny; iy++) {
        for (let ix = 0; ix < nx; ix++) {
          const cell = (iz * ny + iy) * nx + ix;
          let r: number, g: number, bl: number;
          if (isSky) {
            r = skyData[cell * 12 + coeff * 3];
            g = skyData[cell * 12 + coeff * 3 + 1];
            bl = skyData[cell * 12 + coeff * 3 + 2];
          } else {
            const arr = interior[group];
            r = arr[cell * 3]; g = arr[cell * 3 + 1]; bl = arr[cell * 3 + 2];
          }
          const dst = (((b * nz + iz) * ny + iy) * nx + ix) * 4;
          data[dst] = toHalf(Math.max(0, r));
          data[dst + 1] = toHalf(Math.max(0, g));
          data[dst + 2] = toHalf(Math.max(0, bl));
          data[dst + 3] = one;
        }
      }
    }
  }

  const texture = new THREE.Data3DTexture(data, nx, ny, depth);
  texture.format = THREE.RGBAFormat;
  texture.type = THREE.HalfFloatType;
  texture.minFilter = THREE.LinearFilter;
  texture.magFilter = THREE.LinearFilter;
  texture.wrapS = texture.wrapT = texture.wrapR = THREE.ClampToEdgeWrapping;
  texture.unpackAlignment = 1;
  texture.colorSpace = THREE.NoColorSpace;
  texture.needsUpdate = true;

  const voxelSize = Math.max(size.x / nx, size.y / ny, size.z / nz);
  console.info(
    `[room] GI volume ${nx}x${ny}x${nz} · ${groupCount} groups · ${rayCount} rays · ` +
      `${blocks} slices · ${(performance.now() - t0).toFixed(0)} ms`,
  );

  return {
    texture,
    boxMin,
    boxMax,
    normalBias: voxelSize * 0.5,
    groups: Array.from({ length: groupCount }, (_, i) => `group_${i}`),
    dims: [nx, ny, nz],
  };
}
