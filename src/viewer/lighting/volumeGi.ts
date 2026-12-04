import * as THREE from 'three';
import { blurRgb3D, fibonacciSphere, type BakeGeometry } from './volumeBake';
import { serializeLightGroups, type SerializedLight } from './surfaceBake';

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
  /** Linear or sRGB colour of the light entering through windows/doors. */
  skyColor?: THREE.ColorRepresentation;
  /** Multiplier applied to `skyColor` before baking. */
  skyIntensity?: number;
  /** Extra multiplier on the one-bounce interior term. */
  interiorBoost?: number;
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

/**
 * Bakes diffuse one-bounce GI and sky visibility into a compact 3D volume.
 *
 * - Sky term: rays that escape the room add the sky colour, so windows and door
 *   openings naturally shape the daylight gradient. Stored as L1 SH (4 slices).
 * - Interior term: for each switchable light group, rays that hit a surface add
 *   `albedo * directIrradiance / PI` as the single bounce. Stored as L0 (1
 *   slice per group), which keeps the per-fragment texture fetch count low.
 *
 * The sun stays live (its direct lighting already handles the moving shadows);
 * this volume only replaces the flat hemisphere/ambient fill and adds colour
 * bleeding from the room surfaces.
 */
export function bakeVolumeGi(
  geom: BakeGeometry,
  bounds: THREE.Box3,
  groups: GiLightGroup[],
  opts: VolumeGiOptions = {},
): VolumeGiResult {
  const res = bakeVolumeGiSerialized(geom, bounds, serializeLightGroups(groups), opts);
  res.groups = groups.map((g) => g.name);
  return res;
}

/** Pure-data GI volume baker safe to run inside a Web Worker (single-threaded). */
export function bakeVolumeGiSerialized(
  geom: BakeGeometry,
  bounds: THREE.Box3,
  groupLights: SerializedLight[][],
  opts: VolumeGiOptions = {},
): VolumeGiResult {
  const nz = (opts.dims ?? [12, 8, 16])[2];
  const traced = traceVolumeGi(geom, bounds, groupLights, opts, 0, nz);
  return finishVolumeGi(traced, bounds, groupLights.length, opts);
}

/** Traced GI terms for some z-slices: sky L1 [cell][coefficient][rgb], interior L0 per group [cell][rgb]. */
export interface GiTrace {
  sky: Float32Array;
  interior: Float32Array[];
}

/**
 * Traces z-slices [z0, z1) of the GI volume. Cells are independent, so the
 * parallel bake (bakeJobs.ts) splits the volume into slices; finishVolumeGi
 * takes all of them, in order.
 */
export function traceVolumeGi(
  geom: Pick<BakeGeometry, 'bvh' | 'albedo'>,
  bounds: THREE.Box3,
  groupLights: SerializedLight[][],
  opts: VolumeGiOptions,
  z0: number,
  z1: number,
): GiTrace {
  const [nx, ny, nz] = opts.dims ?? [12, 8, 16];
  const rayCount = opts.rays ?? 48;
  const dirs = fibonacciSphere(rayCount);
  const invN = (4 * Math.PI) / rayCount;

  const boxMin = bounds.min;
  const size = bounds.max.clone().sub(boxMin);
  const cells = nx * ny * (z1 - z0);

  // Sky L1: [cell][coefficient][rgb]
  const skyData = new Float32Array(cells * 4 * 3);
  // Interior L0 per group: [cell][rgb]
  const interior = groupLights.map(() => new Float32Array(cells * 3));

  const skyRadiance = new THREE.Color(opts.skyColor ?? '#a9cdee').multiplyScalar(opts.skyIntensity ?? 1);
  const interiorBoost = opts.interiorBoost ?? 1;

  const bvh = geom.bvh;
  const albedo = geom.albedo;
  const ray = new THREE.Ray();
  const shadowRay = new THREE.Ray();
  const hitNormal = new THREE.Vector3();
  const inv = 1 / Math.PI;
  const gr = new Float32Array(groupLights.length * 3);

  const k0 = invN * Y00;
  const k1 = invN * Y1;

  for (let iz = z0; iz < z1; iz++) {
    const cz = boxMin.z + ((iz + 0.5) / nz) * size.z;
    for (let iy = 0; iy < ny; iy++) {
      const cy = boxMin.y + ((iy + 0.5) / ny) * size.y;
      for (let ix = 0; ix < nx; ix++) {
        const cx = boxMin.x + ((ix + 0.5) / nx) * size.x;
        const cell = ((iz - z0) * ny + iy) * nx + ix;
        ray.origin.set(cx, cy, cz);

        let s0r = 0, s0g = 0, s0b = 0;
        let s1r = 0, s1g = 0, s1b = 0;
        let s2r = 0, s2g = 0, s2b = 0;
        let s3r = 0, s3g = 0, s3b = 0;
        gr.fill(0);

        for (let d = 0; d < rayCount; d++) {
          const dir = dirs[d];
          ray.direction.copy(dir);
          const hit = bvh.raycastFirst(ray, THREE.DoubleSide, 0.015);
          if (!hit) {
            // Sky seen through a window / door: L1 projection.
            s0r += skyRadiance.r * k0; s0g += skyRadiance.g * k0; s0b += skyRadiance.b * k0;
            const y = dir.y * k1, z = dir.z * k1, x = dir.x * k1;
            s1r += skyRadiance.r * y; s1g += skyRadiance.g * y; s1b += skyRadiance.b * y;
            s2r += skyRadiance.r * z; s2g += skyRadiance.g * z; s2b += skyRadiance.b * z;
            s3r += skyRadiance.r * x; s3g += skyRadiance.g * x; s3b += skyRadiance.b * x;
            continue;
          }

          const hx = ray.origin.x + dir.x * hit.distance;
          const hy = ray.origin.y + dir.y * hit.distance;
          const hz = ray.origin.z + dir.z * hit.distance;
          hitNormal.copy(hit.face?.normal ?? THREE.Object3D.DEFAULT_UP);
          if (hitNormal.dot(dir) > 0) hitNormal.negate();
          const nX = hitNormal.x, nY = hitNormal.y, nZ = hitNormal.z;

          const a = hit.face ? hit.face.a : -1;
          let ar = 0.8, ag = 0.8, ab = 0.8;
          if (a >= 0 && a * 3 + 2 < albedo.length) {
            ar = albedo[a * 3]; ag = albedo[a * 3 + 1]; ab = albedo[a * 3 + 2];
          }

          for (let g = 0; g < groupLights.length; g++) {
            const lights = groupLights[g];
            let er = 0, eg = 0, eb = 0;
            for (let li = 0; li < lights.length; li++) {
              const L = lights[li];
              const dx = L.px - hx, dy = L.py - hy, dz = L.pz - hz;
              const d2 = dx * dx + dy * dy + dz * dz;
              if (d2 < 1e-6) continue;
              const dist = Math.sqrt(d2);
              const invD = 1 / dist;
              const lx = dx * invD, ly = dy * invD, lz = dz * invD;
              const cosSurface = nX * lx + nY * ly + nZ * lz;
              if (cosSurface <= 0) continue;

              // Shadow ray: prevent bounce light from leaking through walls, desk, or wardrobe.
              if (dist > 0.08) {
                shadowRay.origin.set(hx + nX * 0.015, hy + nY * 0.015, hz + nZ * 0.015);
                shadowRay.direction.set(lx, ly, lz);
                if (bvh.raycastFirst(shadowRay, THREE.DoubleSide, 0.005, dist - 0.06)) continue;
              }

              let att: number;
              if (L.decay === 2) att = 1 / d2;
              else if (L.decay === 0) att = 1;
              else att = Math.pow(d2, -L.decay * 0.5);

              if (L.distance > 0) {
                const t = Math.min(1, Math.sqrt(d2) / L.distance);
                const t4 = t * t * t * t;
                const f = 1 - t4;
                att *= f * f;
              }

              let cone = 1;
              if (L.kind === 'spot') {
                const cosLight = -(L.dx * lx + L.dy * ly + L.dz * lz);
                if (cosLight <= L.cosOuter) continue;
                const denom = Math.max(1e-5, L.cosInner - L.cosOuter);
                const t = Math.min(1, Math.max(0, (cosLight - L.cosOuter) / denom));
                cone = t * t * (3 - 2 * t);
              } else if (L.kind === 'rect') {
                const cosLight = -(L.dx * lx + L.dy * ly + L.dz * lz);
                if (cosLight <= 0) continue;
                att *= L.area * cosLight;
              }

              const k = L.intensity * att * cone * cosSurface;
              er += L.r * k; eg += L.g * k; eb += L.b * k;
            }
            // Outgoing radiance from the hit surface (Lambertian).
            gr[g * 3] += ar * er * inv;
            gr[g * 3 + 1] += ag * eg * inv;
            gr[g * 3 + 2] += ab * eb * inv;
          }
        }

        const base = cell * 3;
        for (let g = 0; g < groupLights.length; g++) {
          const arr = interior[g];
          arr[base] += gr[g * 3] * k0 * interiorBoost;
          arr[base + 1] += gr[g * 3 + 1] * k0 * interiorBoost;
          arr[base + 2] += gr[g * 3 + 2] * k0 * interiorBoost;
        }

        const sb = cell * 12;
        skyData[sb] += s0r; skyData[sb + 1] += s0g; skyData[sb + 2] += s0b;
        skyData[sb + 3] += s1r; skyData[sb + 4] += s1g; skyData[sb + 5] += s1b;
        skyData[sb + 6] += s2r; skyData[sb + 7] += s2g; skyData[sb + 8] += s2b;
        skyData[sb + 9] += s3r; skyData[sb + 10] += s3g; skyData[sb + 11] += s3b;
      }
    }
  }

  return { sky: skyData, interior };
}

/** Blurs and packs the traced GI volume (all z-slices, in order) into its RGBA16F texture. */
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
  const blocks = 4 + groupCount;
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
