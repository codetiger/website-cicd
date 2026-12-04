import * as THREE from 'three';
import type { MeshBVH } from 'three-mesh-bvh';
import { blur3D, fibonacciSphere, type BakeGeometry } from './volumeBake';

export interface VolumeAoResult {
  texture: THREE.Data3DTexture;
  boxMin: THREE.Vector3;
  boxMax: THREE.Vector3;
  normalBias: number;
}

const SAMPLE_DIRS = fibonacciSphere(20);

/**
 * Large-scale room Ambient Occlusion in a compact 3D texture, traced against the
 * shared `three-mesh-bvh` bake mesh. Hardware trilinear filtering lets every
 * surface (even 2-triangle floors/walls and mirror reflections) sample smooth
 * room-scale occlusion at near-zero runtime cost.
 *
 * Split for the parallel bake (bakeJobs.ts): traceVolumeAo does z-slices
 * [z0, z1) independently; finishVolumeAo blurs and packs the whole volume.
 */
export function traceVolumeAo(
  bvh: MeshBVH,
  bounds: THREE.Box3,
  dims: [number, number, number],
  rays: number,
  z0: number,
  z1: number,
): Float32Array {
  const sampleDirs = rays === SAMPLE_DIRS.length ? SAMPLE_DIRS : fibonacciSphere(rays);

  const [nx, ny, nz] = dims;
  const boxMin = bounds.min;
  const size = bounds.max.clone().sub(boxMin);
  const maxDist = 0.85; // occlusion reach in metres
  const raw = new Float32Array(nx * ny * (z1 - z0));
  const ray = new THREE.Ray();

  for (let iz = z0; iz < z1; iz++) {
    const z = boxMin.z + ((iz + 0.5) / nz) * size.z;
    for (let iy = 0; iy < ny; iy++) {
      const y = boxMin.y + ((iy + 0.5) / ny) * size.y;
      for (let ix = 0; ix < nx; ix++) {
        const x = boxMin.x + ((ix + 0.5) / nx) * size.x;
        ray.origin.set(x, y, z);

        let sum = 0;
        for (let d = 0; d < sampleDirs.length; d++) {
          ray.direction.copy(sampleDirs[d]);
          const hit = bvh.raycastFirst(ray, THREE.DoubleSide, 0.015, maxDist);
          if (!hit) {
            sum += 1;
          } else {
            const t = hit.distance / maxDist;
            sum += t * t * (3 - 2 * t); // smoothstep falloff
          }
        }
        const open = sum / sampleDirs.length;
        // Keep a natural indirect-light floor so deep cavities stay readable.
        raw[((iz - z0) * ny + iy) * nx + ix] = 0.3 + 0.7 * Math.pow(open, 0.85);
      }
    }
  }
  return raw;
}

/** Blurs and packs the traced AO volume (all z-slices, in order). */
export function finishVolumeAo(raw: Float32Array, bounds: THREE.Box3, dims: [number, number, number]): VolumeAoResult {
  const [nx, ny, nz] = dims;
  const boxMin = bounds.min.clone();
  const boxMax = bounds.max.clone();
  const size = boxMax.clone().sub(boxMin);

  // One light separable blur pass removes voxel grid stairstepping.
  const smoothed = blur3D(raw, nx, ny, nz);
  const data = new Uint8Array(nx * ny * nz);
  for (let i = 0; i < data.length; i++) {
    data[i] = Math.round(Math.min(1, Math.max(0, smoothed[i])) * 255);
  }

  const texture = new THREE.Data3DTexture(data, nx, ny, nz);
  texture.format = THREE.RedFormat;
  texture.type = THREE.UnsignedByteType;
  texture.minFilter = THREE.LinearFilter;
  texture.magFilter = THREE.LinearFilter;
  texture.wrapS = texture.wrapT = texture.wrapR = THREE.ClampToEdgeWrapping;
  texture.unpackAlignment = 1;
  texture.needsUpdate = true;

  const voxelSize = Math.max(size.x / nx, size.y / ny, size.z / nz);
  return { texture, boxMin, boxMax, normalBias: voxelSize * 0.45 };
}

/** Single-threaded bake of the whole AO volume (trace every slice, then finish). */
export function bakeVolumeAo(
  geom: BakeGeometry,
  bounds: THREE.Box3,
  dims: [number, number, number] = [16, 12, 20],
  rays = 20,
): VolumeAoResult {
  return finishVolumeAo(traceVolumeAo(geom.bvh, bounds, dims, rays, 0, dims[2]), bounds, dims);
}
