import * as THREE from 'three';
import { mergeGeometries } from 'three/addons/utils/BufferGeometryUtils.js';
import { MeshBVH } from 'three-mesh-bvh';
import type { BakeTexture } from './bakeAlbedo';

export interface BakeBuffers {
  positions: Float32Array;
  albedo: Float32Array;
  uv: Float32Array;
  textureId: Float32Array;
  textures: BakeTexture[];
}

/** One merged, world-space BVH plus the per-vertex albedo used by the GI bake. */
export interface BakeGeometry {
  geometry: THREE.BufferGeometry;
  bvh: MeshBVH;
  /** Linear RGB albedo, three floats per vertex of `geometry`. */
  albedo: Float32Array;
}

/**
 * Collects every static shadow-casting surface into a single position+albedo
 * mesh in world space, so both the AO and GI volumes can share one BVH.
 *
 * Animated subtrees (the ceiling fan rotor) are deliberately excluded: baking
 * them would leave frozen blade shadows / blade colour bleed in the volume.
 */
export function buildBakeGeometry(root: THREE.Object3D): BakeGeometry | null {
  const buffers = collectBakeBuffers(root);
  if (!buffers) return null;
  const geometry = new THREE.BufferGeometry();
  geometry.setAttribute('position', new THREE.BufferAttribute(buffers.positions, 3));
  const bvh = new MeshBVH(geometry);
  return { geometry, bvh, albedo: buffers.albedo };
}

/**
 * Extracts merged world-space triangle positions and vertex albedos without
 * constructing a BVH on the main thread (for zero-stall Web Worker baking).
 */
export function collectBakeBuffers(root: THREE.Object3D): BakeBuffers | null {
  root.updateMatrixWorld(true);

  const geoms: THREE.BufferGeometry[] = [];
  const fallback = new THREE.Color('#c8c8c8');
  const textures: BakeTexture[] = [];
  const textureIds = new Map<THREE.Material, number>();

  // Skip whole subtrees that move at runtime (fan rotor, drawer, cloth, rockers):
  // the bake describes the room's static geometry only.
  const visit = (o: THREE.Object3D) => {
    if (!o.visible || o.userData?.animated || o.userData?.movable) return;
    collect(o);
    for (const c of o.children) visit(c);
  };
  const collect = (o: THREE.Object3D) => {
    const mesh = o as THREE.Mesh;
    if (!mesh.isMesh || !mesh.castShadow || !mesh.geometry || mesh.layers.mask === 0) return;
    if ((mesh as unknown as { isReflector?: boolean }).isReflector) return;
    const pos = mesh.geometry.getAttribute('position');
    if (!pos || pos.count === 0) return;

    const g = mesh.geometry.index ? mesh.geometry.toNonIndexed() : mesh.geometry.clone();
    for (const name of Object.keys(g.attributes)) {
      if (name !== 'position' && name !== 'uv') g.deleteAttribute(name);
    }

    const mat = (Array.isArray(mesh.material) ? mesh.material[0] : mesh.material) as
      | THREE.MeshStandardMaterial
      | undefined;
    const color = mat?.color ?? fallback;
    const count = g.getAttribute('position').count;
    const uv = g.getAttribute('uv');
    if (!uv) g.setAttribute('uv', new THREE.BufferAttribute(new Float32Array(count * 2), 2));
    let textureId = 0;
    const source = mat?.userData.bakeTexture as Omit<BakeTexture, 'uvMatrix'> | undefined;
    if (source && mat?.map) {
      textureId = textureIds.get(mat) ?? 0;
      if (!textureId) {
        mat.map.updateMatrix();
        textures.push({ ...source, uvMatrix: [...mat.map.matrix.elements] });
        textureId = textures.length;
        textureIds.set(mat, textureId);
      }
    }
    g.setAttribute('textureId', new THREE.BufferAttribute(new Float32Array(count).fill(textureId), 1));
    const albedo = new Float32Array(count * 3);
    for (let i = 0; i < count; i++) {
      albedo[i * 3] = color.r;
      albedo[i * 3 + 1] = color.g;
      albedo[i * 3 + 2] = color.b;
    }
    g.setAttribute('albedo', new THREE.BufferAttribute(albedo, 3));
    g.applyMatrix4(mesh.matrixWorld);
    geoms.push(g);
  };
  visit(root);

  if (geoms.length === 0) return null;
  const merged = mergeGeometries(geoms, false);
  for (const g of geoms) g.dispose();
  if (!merged) return null;

  const positions = new Float32Array(merged.getAttribute('position').array as Float32Array);
  const albedo = new Float32Array(merged.getAttribute('albedo').array as Float32Array);
  const uv = new Float32Array(merged.getAttribute('uv').array as Float32Array);
  const textureId = new Float32Array(merged.getAttribute('textureId').array as Float32Array);
  merged.dispose();
  return { positions, albedo, uv, textureId, textures };
}

/** Evenly distributed unit directions on a sphere (Fibonacci lattice). */
export function fibonacciSphere(n: number): THREE.Vector3[] {
  const dirs: THREE.Vector3[] = [];
  const golden = Math.PI * (3 - Math.sqrt(5));
  for (let i = 0; i < n; i++) {
    const y = 1 - (i / (n - 1)) * 2;
    const r = Math.sqrt(Math.max(0, 1 - y * y));
    const theta = golden * i;
    dirs.push(new THREE.Vector3(Math.cos(theta) * r, y, Math.sin(theta) * r));
  }
  return dirs;
}

/** One separable blur pass removes voxel-grid stairstepping and ray noise. */
export function blur3D(src: Float32Array, nx: number, ny: number, nz: number): Float32Array {
  const tmp = new Float32Array(src.length);
  const dst = new Float32Array(src.length);
  const idx = (x: number, y: number, z: number) => (z * ny + y) * nx + x;

  // X pass
  for (let z = 0; z < nz; z++)
    for (let y = 0; y < ny; y++)
      for (let x = 0; x < nx; x++) {
        const xm = Math.max(0, x - 1), xp = Math.min(nx - 1, x + 1);
        tmp[idx(x, y, z)] = 0.25 * src[idx(xm, y, z)] + 0.5 * src[idx(x, y, z)] + 0.25 * src[idx(xp, y, z)];
      }
  // Y pass
  for (let z = 0; z < nz; z++)
    for (let y = 0; y < ny; y++) {
      const ym = Math.max(0, y - 1), yp = Math.min(ny - 1, y + 1);
      for (let x = 0; x < nx; x++) {
        dst[idx(x, y, z)] = 0.25 * tmp[idx(x, ym, z)] + 0.5 * tmp[idx(x, y, z)] + 0.25 * tmp[idx(x, yp, z)];
      }
    }
  // Z pass
  for (let z = 0; z < nz; z++) {
    const zm = Math.max(0, z - 1), zp = Math.min(nz - 1, z + 1);
    for (let y = 0; y < ny; y++)
      for (let x = 0; x < nx; x++) {
        tmp[idx(x, y, z)] = 0.25 * dst[idx(x, y, zm)] + 0.5 * dst[idx(x, y, z)] + 0.25 * dst[idx(x, y, zp)];
      }
  }
  return tmp;
}

/** Blurs each RGB channel of an interleaved `nx*ny*nz*3` array in place. */
export function blurRgb3D(data: Float32Array, nx: number, ny: number, nz: number): void {
  const cells = nx * ny * nz;
  const channel = new Float32Array(cells);
  for (let c = 0; c < 3; c++) {
    for (let i = 0; i < cells; i++) channel[i] = data[i * 3 + c];
    const blurred = blur3D(channel, nx, ny, nz);
    for (let i = 0; i < cells; i++) data[i * 3 + c] = blurred[i];
  }
}
