import * as THREE from 'three';
import { mergeGeometries } from 'three/addons/utils/BufferGeometryUtils.js';
import { isReflector } from '../room/userData';
import { BEVEL_ATTR } from './geometry';

const movesAtRuntime = (o: THREE.Object3D) => !!o.userData?.animated || !!o.userData?.movable;

/**
 * Collapses the room into as few draw calls as possible:
 *
 * - Static single-material meshes are merged per material (and shadow flags).
 * - Everything that moves at runtime (`animated` / `movable` subtrees: rockers,
 *   drawer, fan rotor, vane, chair, monitors, arm links, the ball, cords that
 *   bend with them) is merged the same way into skinned meshes that share one
 *   skeleton. Each moving object is a bone: a mesh follows its nearest moving
 *   ancestor, or the skin it brings (`userData.skinBones` with skinIndex /
 *   skinWeight attributes, e.g. a cable that bends). Moving an object still
 *   moves its meshes, at one draw call per material for the whole room.
 *
 * Skipped: hidden subtrees, planar Reflectors, instanced, skinned, morphed and
 * multi-material meshes, cloth and `dynamicGeometry` meshes (their vertices are
 * rewritten at runtime).
 */
export function optimizeStaticMeshes(root: THREE.Object3D): { before: number; after: number } {
  root.updateMatrixWorld(true);
  const rootInv = root.matrixWorld.clone().invert();
  const relMatrix = new THREE.Matrix4();
  const shadowBox = new THREE.Box3();
  const shadowSize = new THREE.Vector3();

  type Entry = { mesh: THREE.Mesh; bone: THREE.Object3D | null; geom?: THREE.BufferGeometry };
  // Map<Material, Map<shadowFlags, Entry[]>>, static and moving
  const buckets = new Map<THREE.Material, Map<number, Entry[]>>();
  const movingBuckets = new Map<THREE.Material, Map<number, Entry[]>>();
  let before = 0;

  const push = (map: typeof buckets, mat: THREE.Material, flags: number, e: Entry) => {
    let byFlag = map.get(mat);
    if (!byFlag) map.set(mat, (byFlag = new Map()));
    let list = byFlag.get(flags);
    if (!list) byFlag.set(flags, (list = []));
    list.push(e);
  };

  function collect(obj: THREE.Object3D, bone: THREE.Object3D | null) {
    if (!obj.visible) return;
    if (movesAtRuntime(obj)) bone = obj;
    if ((obj as THREE.Mesh).isMesh) {
      before++;
      const mesh = obj as THREE.Mesh;
      const isSpecial =
        isReflector(mesh) ||
        (mesh as THREE.InstancedMesh).isInstancedMesh ||
        (mesh as THREE.SkinnedMesh).isSkinnedMesh ||
        !!mesh.morphTargetInfluences ||
        !!mesh.userData.cloth ||
        !!mesh.userData.dynamicGeometry;
      if (!isSpecial && mesh.geometry) {
        let cast = mesh.castShadow;
        if (cast) {
          if (!mesh.geometry.boundingBox) mesh.geometry.computeBoundingBox();
          if (mesh.geometry.boundingBox) {
            shadowBox.copy(mesh.geometry.boundingBox).applyMatrix4(mesh.matrixWorld).getSize(shadowSize);
            // Tiny hardware/knobs/rockers/keys (< 6 cm) contribute ~15k tris to the sun shadow map with no visible shadow.
            if (Math.max(shadowSize.x, shadowSize.y, shadowSize.z) < 0.06) cast = false;
          }
        }
        const isBox = mesh.geometry.type === 'BoxGeometry' || mesh.geometry.type === 'PlaneGeometry';
        const flags = (cast ? 1 : 0) | (mesh.receiveShadow ? 2 : 0) | (isBox && !bone ? 4 : 0);
        const target = bone || mesh.userData.skinBones ? movingBuckets : buckets;
        if (Array.isArray(mesh.material)) {
          const split = splitByMaterial(mesh.geometry, mesh.material);
          if (split) {
            for (const [mat, geom] of split) {
              push(target, mat, flags, { mesh, bone: target === movingBuckets ? bone : null, geom });
            }
          }
        } else {
          const mat = mesh.material as THREE.Material;
          push(target, mat, flags, { mesh, bone: target === movingBuckets ? bone : null });
        }
      }
    }
    for (const child of obj.children) collect(child, bone);
  }

  collect(root, null);

  const removedGeoms = new Set<THREE.BufferGeometry>();
  const bonesUsed = new Set<THREE.Object3D>();
  const remove = (meshes: Entry[]) => {
    for (const { mesh } of meshes) {
      if (mesh.children.length > 0 || bonesUsed.has(mesh)) {
        // a mesh that is a bone (a switch rocker, a drawer slide) or holds other
        // objects stays in the tree so its matrices keep updating, but draws nothing
        mesh.layers.disableAll();
        continue;
      }
      removedGeoms.add(mesh.geometry);
      mesh.parent?.remove(mesh);
    }
  };

  // ---------------------------------------------------------------- static
  const mergedGroup = new THREE.Group();
  mergedGroup.name = '__mergedStatic';
  for (const [mat, byFlag] of buckets) {
    for (const [flags, meshes] of byFlag) {
      if (meshes.length < 2 && !meshes.some((e) => e.geom)) continue;
      const indexed = (flags & 4) === 0;
      const prepared: THREE.BufferGeometry[] = [];
      for (const { mesh, geom } of meshes) {
        relMatrix.multiplyMatrices(rootInv, mesh.matrixWorld);
        const g = prepareForMerge(geom ?? mesh.geometry, relMatrix, [], indexed);
        geom?.dispose();
        if (g) prepared.push(g);
      }
      if (prepared.length === 0) continue;
      matchBevels(prepared);
      const merged = mergeGeometries(prepared, false);
      for (const g of prepared) g.dispose();
      if (!merged) continue;
      const out = new THREE.Mesh(merged, mat);
      out.name = `merged_${mat.name || 'mat'}`;
      out.castShadow = (flags & 1) !== 0;
      out.receiveShadow = (flags & 2) !== 0;
      mergedGroup.add(out);
      remove(meshes);
    }
  }
  if (mergedGroup.children.length > 0) root.add(mergedGroup);

  // ---------------------------------------------------------------- moving
  const bones: THREE.Object3D[] = [];
  const boneIndex = new Map<THREE.Object3D, number>();
  const indexOf = (b: THREE.Object3D) => {
    let k = boneIndex.get(b);
    if (k === undefined) {
      k = bones.length;
      bones.push(b);
      boneIndex.set(b, k);
      bonesUsed.add(b);
    }
    return k;
  };
  const movingGroup = new THREE.Group();
  movingGroup.name = '__mergedMoving';
  movingGroup.userData.movable = true; // keeps the bakes off it
  const skinned: { geo: THREE.BufferGeometry; mat: THREE.Material; flags: number; meshes: Entry[] }[] = [];
  for (const [mat, byFlag] of movingBuckets) {
    for (const [flags, meshes] of byFlag) {
      const prepared: THREE.BufferGeometry[] = [];
      for (const { mesh, bone, geom } of meshes) {
        relMatrix.multiplyMatrices(rootInv, mesh.matrixWorld);
        const src = geom ?? mesh.geometry;
        const skin = mesh.userData.skinBones as THREE.Object3D[] | undefined;
        const n = src.getAttribute('position')?.count ?? 0;
        const idx = new Uint16Array(n * 4);
        const wt = new Float32Array(n * 4);
        if (skin && src.getAttribute('skinIndex')) {
          const si = src.getAttribute('skinIndex'), sw = src.getAttribute('skinWeight');
          const map = skin.map(indexOf);
          for (let v = 0; v < n; v++) {
            for (let c = 0; c < 4; c++) {
              idx[v * 4 + c] = map[si.getComponent(v, c)] ?? 0;
              wt[v * 4 + c] = sw.getComponent(v, c);
            }
          }
        } else {
          const k = indexOf(bone ?? root);
          for (let v = 0; v < n; v++) {
            idx[v * 4] = k;
            wt[v * 4] = 1;
          }
        }
        const tagged = src.clone();
        geom?.dispose();
        tagged.setAttribute('skinIndex', new THREE.Uint16BufferAttribute(idx, 4));
        tagged.setAttribute('skinWeight', new THREE.Float32BufferAttribute(wt, 4));
        const g = prepareForMerge(tagged, relMatrix, ['skinIndex', 'skinWeight'], true);
        tagged.dispose();
        if (g) prepared.push(g);
      }
      if (prepared.length === 0) continue;
      matchBevels(prepared);
      const merged = mergeGeometries(prepared, false);
      for (const g of prepared) g.dispose();
      if (!merged) continue;
      skinned.push({ geo: merged, mat, flags, meshes });
    }
  }
  if (skinned.length > 0) {
    const skeleton = new THREE.Skeleton(bones as THREE.Bone[]);
    for (const { geo, mat, flags, meshes } of skinned) {
      // moving meshes get the volume AO, not the surface bake
      const lm = new Float32Array(geo.getAttribute('position').count * 2).fill(-1);
      geo.setAttribute('aRoomLmUv', new THREE.BufferAttribute(lm, 2));
      const out = new THREE.SkinnedMesh(geo, mat);
      out.name = `moving_${mat.name || 'mat'}`;
      out.castShadow = (flags & 1) !== 0;
      out.receiveShadow = (flags & 2) !== 0;
      out.frustumCulled = false; // spans the room; its bounds change as things move
      out.raycast = () => {}; // picked through the physics colliders instead
      movingGroup.add(out);
      out.bind(skeleton, root.matrixWorld.clone());
      remove(meshes);
    }
    root.add(movingGroup);
  }

  // Only dispose geometries no longer referenced by any remaining mesh in root.
  const stillUsed = new Set<THREE.BufferGeometry>();
  let after = 0;
  root.traverse((o) => {
    if ((o as THREE.Mesh).isMesh) {
      after++;
      stillUsed.add((o as THREE.Mesh).geometry);
    }
  });
  for (const g of removedGeoms) {
    if (!stillUsed.has(g)) g.dispose();
  }

  return { before, after };
}

/**
 * Every geometry of a merge needs the same attributes: where some carry rounded
 * box edges (geometry.ts setBoxBevel), the rest get zeros (sharp). A merge with
 * none keeps none (16 bytes a vertex).
 */
function matchBevels(geoms: THREE.BufferGeometry[]) {
  if (!geoms.some((g) => g.getAttribute(BEVEL_ATTR))) return;
  for (const g of geoms) {
    if (!g.getAttribute(BEVEL_ATTR)) {
      g.setAttribute(BEVEL_ATTR, new THREE.BufferAttribute(new Float32Array(g.getAttribute('position').count * 4), 4));
    }
  }
}

/**
 * Splits a multi-material geometry by `geometry.groups` into one sub-geometry
 * per distinct material so its faces merge into the single-material buckets.
 */
function splitByMaterial(
  src: THREE.BufferGeometry,
  materials: THREE.Material[],
): Map<THREE.Material, THREE.BufferGeometry> | null {
  if (src.groups.length === 0) return null;
  const byMat = new Map<THREE.Material, { start: number; count: number }[]>();
  for (const grp of src.groups) {
    const mat = materials[grp.materialIndex ?? 0];
    if (!mat) continue;
    let list = byMat.get(mat);
    if (!list) byMat.set(mat, (list = []));
    list.push({ start: grp.start, count: grp.count });
  }
  if (byMat.size === 0) return null;

  const out = new Map<THREE.Material, THREE.BufferGeometry>();
  const index = src.index;
  for (const [mat, groups] of byMat) {
    const total = groups.reduce((s, g) => s + g.count, 0);
    if (total === 0) continue;
    const sub = new THREE.BufferGeometry();
    if (index) {
      for (const name of Object.keys(src.attributes)) sub.setAttribute(name, src.attributes[name]);
      const dst = new Uint32Array(total);
      let off = 0;
      for (const g of groups) {
        for (let i = 0; i < g.count; i++) dst[off++] = index.getX(g.start + i);
      }
      sub.setIndex(new THREE.BufferAttribute(dst, 1));
    } else {
      for (const name of Object.keys(src.attributes)) {
        const attr = src.attributes[name];
        const itemSize = attr.itemSize;
        const arr = new Float32Array(total * itemSize);
        let off = 0;
        for (const g of groups) {
          for (let i = 0; i < g.count; i++) {
            for (let k = 0; k < itemSize; k++) arr[off++] = attr.array[(g.start + i) * itemSize + k];
          }
        }
        sub.setAttribute(name, new THREE.BufferAttribute(arr, itemSize, attr.normalized));
      }
    }
    out.set(mat, sub);
  }
  return out;
}

function prepareForMerge(
  src: THREE.BufferGeometry,
  matrix: THREE.Matrix4,
  keep: string[] = [],
  indexed = false,
): THREE.BufferGeometry | null {
  const posAttr = src.getAttribute('position');
  if (!posAttr || posAttr.count === 0) return null;

  const g = indexed ? src.clone() : src.index ? src.toNonIndexed() : src.clone();

  for (const name of Object.keys(g.attributes)) {
    if (name !== 'position' && name !== 'normal' && name !== 'uv' && name !== BEVEL_ATTR && !keep.includes(name)) {
      g.deleteAttribute(name);
    }
  }
  if (!g.getAttribute('normal')) g.computeVertexNormals();
  if (!g.getAttribute('uv')) {
    g.setAttribute('uv', new THREE.BufferAttribute(new Float32Array(g.getAttribute('position').count * 2), 2));
  }
  if (indexed && !g.index) {
    const count = g.getAttribute('position').count;
    const arr = count <= 65535 ? new Uint16Array(count) : new Uint32Array(count);
    for (let i = 0; i < count; i++) arr[i] = i;
    g.setIndex(new THREE.BufferAttribute(arr, 1));
  }
  g.applyMatrix4(matrix);

  // Mirrored meshes have negative determinant; flip triangle winding so front faces stay outward.
  if (matrix.determinant() < 0) {
    if (g.index) flipIndexedWinding(g);
    else flipNonIndexedWinding(g);
  }

  return g;
}

function flipIndexedWinding(g: THREE.BufferGeometry) {
  const index = g.index!;
  const arr = index.array as Uint16Array | Uint32Array;
  const triCount = Math.floor(index.count / 3);
  for (let t = 0; t < triCount; t++) {
    const i1 = t * 3 + 1;
    const i2 = t * 3 + 2;
    const tmp = arr[i1];
    arr[i1] = arr[i2];
    arr[i2] = tmp;
  }
  index.needsUpdate = true;
}

function flipNonIndexedWinding(g: THREE.BufferGeometry) {
  for (const name of Object.keys(g.attributes)) {
    const attr = g.getAttribute(name);
    if (!attr) continue;
    const itemSize = attr.itemSize;
    const arr = attr.array as Float32Array;
    const triCount = Math.floor(attr.count / 3);
    for (let t = 0; t < triCount; t++) {
      const i1 = (t * 3 + 1) * itemSize;
      const i2 = (t * 3 + 2) * itemSize;
      for (let k = 0; k < itemSize; k++) {
        const tmp = arr[i1 + k];
        arr[i1 + k] = arr[i2 + k];
        arr[i2 + k] = tmp;
      }
    }
    attr.needsUpdate = true;
  }
}
