import * as THREE from 'three';
import type { MeshBVH } from 'three-mesh-bvh';
import type { GiLightGroup } from './volumeGi';
import { GI_ATLAS_SIZE } from './giAtlas';

export const ATLAS_SIZE = 512;
export const MAX_SHADOW_GROUPS = 8;

/** Serialized light description safe for Web Worker transfer. */
export interface SerializedLight {
  kind: 'point' | 'spot' | 'rect';
  px: number;
  py: number;
  pz: number;
  dx: number;
  dy: number;
  dz: number;
  /** Local X axis for rect lights (strip length direction). */
  ux: number;
  uy: number;
  uz: number;
  width: number;
  height: number;
  r: number;
  g: number;
  b: number;
  intensity: number;
  decay: number;
  distance: number;
  cosOuter: number;
  cosInner: number;
  area: number;
}

/** Prepared atlas layout attached to static meshes, plus flat buffers for baking. */
export interface SurfaceAtlasPrep {
  atlasSize: number;
  chartCount: number;
  texelsPerMeter: number;
  /** 19 floats per triangle: [u0,v0, u1,v1, u2,v2, p0x..p2z (9), nx,ny,nz, chartId] */
  rasterTris: Float32Array;
  /** The bounced-light atlas (giAtlas.ts): the same charts packed again, coarser, as `aRoomGiUv`. */
  giAtlasSize: number;
  giTexelsPerMeter: number;
  /** As rasterTris, in the bounced-light atlas. */
  giRasterTris: Float32Array;
  curvedPositions: Float32Array;
  curvedNormals: Float32Array;
  /**
   * Points spread evenly (one per ~8 cm square) over the curved and small static meshes
   * that cast shadows, with their normals: they stand for those surfaces in the
   * bounced-light bake (their vertices are too uneven: a mattress has them on its edges).
   */
  giSamplePositions: Float32Array;
  giSampleNormals: Float32Array;
  /** Applies the baked per-vertex AO array back onto curved static meshes. */
  applyCurvedAo(aoValues: Float32Array): void;
}

export interface SurfaceBakeBuffers {
  atlasSize: number;
  /** RGBA8: RGB = world bent normal * 0.5 + 0.5, A = high-res AO. */
  aoBentData: Uint8Array;
  /** RGBA8: shadow visibility for groups 0..3. */
  shadowMask0: Uint8Array;
  /** RGBA8: shadow visibility for groups 4..7. */
  shadowMask1: Uint8Array;
  /** Per-vertex AO for curved static meshes. */
  curvedAo: Float32Array;
  activeTexels: number;
  ms: number;
}

export interface SurfaceBakeTextures {
  aoBentTex: THREE.DataTexture;
  shadowMask0Tex: THREE.DataTexture;
  shadowMask1Tex: THREE.DataTexture;
}

const GUTTER = 2;
/** Spacing of the bounced-light sample points on curved meshes (m). */
const GI_SAMPLE_SPACING = 0.08;
const MIN_CHART_AREA = 0.015; // ~12cm x 12cm; tiny hardware parts sample the 3D AO volume

interface PlanarTri {
  meshIdx: number;
  triStart: number; // vertex index (multiple of 3)
  p0: [number, number, number];
  p1: [number, number, number];
  p2: [number, number, number];
  nx: number;
  ny: number;
  nz: number;
}

interface Chart {
  id: number;
  nx: number;
  ny: number;
  nz: number;
  tx: number;
  ty: number;
  tz: number;
  bx: number;
  by: number;
  bz: number;
  uMin: number;
  uMax: number;
  vMin: number;
  vMax: number;
  area: number;
  tris: PlanarTri[];
  // Packed rect in texels
  rx: number;
  ry: number;
  rw: number;
  rh: number;
}

/**
 * Serializes light groups into plain numeric structs so both GI and surface
 * shadowmask bakers (including Web Workers) can evaluate them identically.
 */
export function serializeLightGroups(groups: GiLightGroup[]): SerializedLight[][] {
  const pos = new THREE.Vector3();
  const dir = new THREE.Vector3();
  const uAxis = new THREE.Vector3();
  const quat = new THREE.Quaternion();

  return groups.map((group) =>
    group.lights.map((light) => {
      light.getWorldPosition(pos);
      const color = light.color;
      const out: SerializedLight = {
        kind: 'point',
        px: pos.x,
        py: pos.y,
        pz: pos.z,
        dx: 0,
        dy: -1,
        dz: 0,
        ux: 1,
        uy: 0,
        uz: 0,
        width: 0.08,
        height: 0.08,
        r: color.r,
        g: color.g,
        b: color.b,
        intensity: (light.userData.baseIntensity as number | undefined) ?? light.intensity ?? 0,
        decay: 2,
        distance: 0,
        cosOuter: -1,
        cosInner: 1,
        area: 1,
      };

      if ((light as THREE.SpotLight).isSpotLight) {
        const spot = light as THREE.SpotLight;
        spot.target.getWorldPosition(dir);
        dir.sub(pos).normalize();
        out.kind = 'spot';
        out.dx = dir.x;
        out.dy = dir.y;
        out.dz = dir.z;
        out.decay = spot.decay;
        out.distance = spot.distance;
        out.cosOuter = Math.cos(spot.angle);
        out.cosInner = Math.cos(spot.angle * (1 - spot.penumbra));
      } else if ((light as THREE.RectAreaLight).isRectAreaLight) {
        const rect = light as THREE.RectAreaLight;
        rect.getWorldDirection(dir).negate();
        rect.getWorldQuaternion(quat);
        uAxis.set(1, 0, 0).applyQuaternion(quat).normalize();
        out.kind = 'rect';
        out.dx = dir.x;
        out.dy = dir.y;
        out.dz = dir.z;
        out.ux = uAxis.x;
        out.uy = uAxis.y;
        out.uz = uAxis.z;
        out.width = Math.max(0.02, rect.width);
        out.height = Math.max(0.02, rect.height);
        out.area = Math.max(0, rect.width) * Math.max(0, rect.height);
      } else {
        const point = light as THREE.PointLight;
        out.decay = point.decay;
        out.distance = point.distance;
      }
      return out;
    }),
  );
}

/**
 * Generates non-overlapping `aRoomLmUv` attributes on static room meshes:
 * - Each connected 3D solid is checked for strict planarity (>= 98% flat faces).
 * - Strictly planar architectural solids (walls, floor, ceiling, cabinets, desk panels)
 *   are packed into the UV2 atlas for crisp high-res AO, Bent Normals, and soft shadowmasks.
 * - Curved, pillowed, or rounded solids (headrest cushions, A/C, cot/mattress, mouse,
 *   monitor arm, bevelled panels) and dynamic/movable meshes stay 100% on the smooth
 *   trilinear 3D AO/GI volumes — completely preventing 1-texel bevel seams, jagged
 *   45-degree chart-boundary artifacts, and bleached rounded corners.
 */
export function prepareSurfaceAtlas(root: THREE.Object3D, atlasSize = ATLAS_SIZE, giAtlasSize = GI_ATLAS_SIZE): SurfaceAtlasPrep {
  root.updateMatrixWorld(true);

  const staticMeshes: { mesh: THREE.Mesh; lmAttr: THREE.BufferAttribute }[] = [];
  const charts: Chart[] = [];

  // Deduplicated curved vertices for fast, silky-smooth per-vertex BVH AO
  // (used by A/C, headrest cushions, cot, mattress, bevelled door panels, etc.).
  const curvedUniqueMap = new Map<number | string, number>();
  const curvedPosList: number[] = [];
  const curvedNorList: number[] = [];
  const curvedMeshTargets: { attr: THREE.BufferAttribute; map: Uint32Array }[] = [];
  const giSamplePos: number[] = [];
  const giSampleNor: number[] = [];
  let giSampleDue = 0;
  let giSampleIndex = 0;

  const v0 = new THREE.Vector3();
  const v1 = new THREE.Vector3();
  const v2 = new THREE.Vector3();
  const e1 = new THREE.Vector3();
  const e2 = new THREE.Vector3();
  const fn = new THREE.Vector3();
  const vn0 = new THREE.Vector3();
  const vn1 = new THREE.Vector3();
  const vn2 = new THREE.Vector3();
  const normalMat = new THREE.Matrix3();

  // 6 cardinal projection bases: [nx, ny, nz, tx, ty, tz, bx, by, bz]
  const AXES: [number, number, number, number, number, number, number, number, number][] = [
    [1, 0, 0, 0, 0, -1, 0, 1, 0],  // 0: +X
    [-1, 0, 0, 0, 0, 1, 0, 1, 0],  // 1: -X
    [0, 1, 0, 1, 0, 0, 0, 0, -1],  // 2: +Y
    [0, -1, 0, 1, 0, 0, 0, 0, 1],  // 3: -Y
    [0, 0, 1, 1, 0, 0, 0, 1, 0],   // 4: +Z
    [0, 0, -1, -1, 0, 0, 0, 1, 0], // 5: -Z
  ];

  // Vertex keys are packed into exact integers (< 2^53) instead of strings: same
  // equality as the string form, so dedup, insertion order and therefore the atlas
  // layout stay identical (the pre-baked lighting depends on it). Values outside
  // the packable range fall back to the string form.
  /** 1 mm position key (17 bits per axis, +-65 m). */
  const qPos = (x: number, y: number, z: number): number | string => {
    const qx = Math.round(x * 1000), qy = Math.round(y * 1000), qz = Math.round(z * 1000);
    if (Math.abs(qx) < 65536 && Math.abs(qy) < 65536 && Math.abs(qz) < 65536) {
      return ((qx + 65536) * 131072 + (qy + 65536)) * 131072 + (qz + 65536);
    }
    return `${qx},${qy},${qz}`;
  };
  /** 4 mm position + coarse normal bucket (13 bits per axis, +-16 m; normal code 0..4912). */
  const curvedKey = (x: number, y: number, z: number, nx: number, ny: number, nz: number): number | string => {
    const px = Math.round(x * 250), py = Math.round(y * 250), pz = Math.round(z * 250);
    const ax = Math.round(nx * 8), ay = Math.round(ny * 8), az = Math.round(nz * 8);
    if (
      Math.abs(px) < 4096 && Math.abs(py) < 4096 && Math.abs(pz) < 4096 &&
      Math.abs(ax) <= 8 && Math.abs(ay) <= 8 && Math.abs(az) <= 8
    ) {
      const n = ((ax + 8) * 17 + (ay + 8)) * 17 + (az + 8);
      return (((px + 4096) * 8192 + (py + 4096)) * 8192 + (pz + 4096)) * 8192 + n;
    }
    return `${px},${py},${pz}:${ax},${ay},${az}`;
  };

  function registerCurvedMesh(mesh: THREE.Mesh, lmAttr: THREE.BufferAttribute) {
    const pos = mesh.geometry.getAttribute('position');
    if (!mesh.geometry.getAttribute('normal')) mesh.geometry.computeVertexNormals();
    const nor = mesh.geometry.getAttribute('normal');
    const m = mesh.matrixWorld;
    normalMat.getNormalMatrix(m);
    const map = new Uint32Array(pos.count);
    for (let i = 0; i < pos.count; i++) {
      v0.fromBufferAttribute(pos, i).applyMatrix4(m);
      vn0.fromBufferAttribute(nor, i).applyMatrix3(normalMat).normalize();
      // 4 mm position + coarse normal bucket keeps unique vertex count compact and smooth.
      const key = curvedKey(v0.x, v0.y, v0.z, vn0.x, vn0.y, vn0.z);
      let uid = curvedUniqueMap.get(key);
      if (uid === undefined) {
        uid = curvedPosList.length / 3;
        curvedUniqueMap.set(key, uid);
        curvedPosList.push(v0.x, v0.y, v0.z);
        curvedNorList.push(vn0.x, vn0.y, vn0.z);
      }
      map[i] = uid;
    }
    curvedMeshTargets.push({ attr: lmAttr, map });
    if (mesh.castShadow) sampleCurvedSurface(mesh);
  }

  /**
   * Spreads bounced-light sample points over a mesh: each triangle is owed
   * area / GI_SAMPLE_SPACING^2 points (carried over between triangles, so small
   * ones add up), placed by a Kronecker sequence: deterministic, even.
   */
  function sampleCurvedSurface(mesh: THREE.Mesh) {
    const geo = mesh.geometry;
    const pos = geo.getAttribute('position');
    const nor = geo.getAttribute('normal');
    const index = geo.index;
    const m = mesh.matrixWorld;
    normalMat.getNormalMatrix(m);
    const tris = index ? index.count / 3 : pos.count / 3;
    for (let t = 0; t < tris; t++) {
      const i0 = index ? index.getX(t * 3) : t * 3;
      const i1 = index ? index.getX(t * 3 + 1) : t * 3 + 1;
      const i2 = index ? index.getX(t * 3 + 2) : t * 3 + 2;
      v0.fromBufferAttribute(pos, i0).applyMatrix4(m);
      v1.fromBufferAttribute(pos, i1).applyMatrix4(m);
      v2.fromBufferAttribute(pos, i2).applyMatrix4(m);
      e1.subVectors(v1, v0);
      e2.subVectors(v2, v0);
      giSampleDue += (0.5 * fn.crossVectors(e1, e2).length()) / (GI_SAMPLE_SPACING * GI_SAMPLE_SPACING);
      if (giSampleDue < 1) continue;
      vn0.fromBufferAttribute(nor, i0).applyMatrix3(normalMat);
      vn1.fromBufferAttribute(nor, i1).applyMatrix3(normalMat);
      vn2.fromBufferAttribute(nor, i2).applyMatrix3(normalMat);
      for (; giSampleDue >= 1; giSampleDue--) {
        const k = giSampleIndex++;
        let a = (0.5 + k * 0.7548776662466927) % 1;
        let b = (0.5 + k * 0.5698402909980532) % 1;
        if (a + b > 1) {
          a = 1 - a;
          b = 1 - b;
        }
        const c = 1 - a - b;
        giSamplePos.push(v0.x * c + v1.x * a + v2.x * b, v0.y * c + v1.y * a + v2.y * b, v0.z * c + v1.z * a + v2.z * b);
        const nx = vn0.x * c + vn1.x * a + vn2.x * b;
        const ny = vn0.y * c + vn1.y * a + vn2.y * b;
        const nz = vn0.z * c + vn1.z * a + vn2.z * b;
        const l = Math.hypot(nx, ny, nz) || 1;
        giSampleNor.push(nx / l, ny / l, nz / l);
      }
    }
  }

  function visit(obj: THREE.Object3D, isDynamic: boolean) {
    const dyn = isDynamic || !obj.visible || !!obj.userData?.animated || !!obj.userData?.movable;
    const mesh = obj as THREE.Mesh;

    if (mesh.isMesh && mesh.geometry) {
      const isSpecial =
        (mesh as unknown as { isReflector?: boolean }).isReflector ||
        (mesh as THREE.InstancedMesh).isInstancedMesh ||
        (mesh as THREE.SkinnedMesh).isSkinnedMesh ||
        mesh.layers.mask === 0; // merged away, kept only as a bone / parent

      if (!isSpecial) {
        const mats = [mesh.material].flat() as THREE.MeshStandardMaterial[];
        const isGlass = mats.every((m) => !!m?.userData?.glass);
        const isStandard = mats.some((m) => !!m?.isMeshStandardMaterial);

        if (isStandard) {
          if (dyn || isGlass) {
            const count = mesh.geometry.getAttribute('position')?.count ?? 0;
            if (count > 0) {
              const arr = new Float32Array(count * 2);
              arr.fill(-1);
              mesh.geometry.setAttribute('aRoomLmUv', new THREE.BufferAttribute(arr, 2));
            }
          } else {
            const origPos = mesh.geometry.getAttribute('position');
            if (origPos && origPos.count >= 3) {
              if (!mesh.geometry.getAttribute('normal')) mesh.geometry.computeVertexNormals();
              const origNor = mesh.geometry.getAttribute('normal');
              const origIdx = mesh.geometry.index;
              const triCount = origIdx ? Math.floor(origIdx.count / 3) : Math.floor(origPos.count / 3);
              const m = mesh.matrixWorld;
              normalMat.getNormalMatrix(m);
              const flipWinding = m.determinant() < 0;

              // Quick mesh-level planarity check before expanding indexed geometry.
              let meshTotalArea = 0;
              let hasCurved = false;
              for (let t = 0; t < triCount; t++) {
                const i0 = origIdx ? origIdx.getX(t * 3) : t * 3;
                const i1 = origIdx ? origIdx.getX(t * 3 + 1) : t * 3 + 1;
                const i2 = origIdx ? origIdx.getX(t * 3 + 2) : t * 3 + 2;
                v0.fromBufferAttribute(origPos, i0).applyMatrix4(m);
                v1.fromBufferAttribute(origPos, i1).applyMatrix4(m);
                v2.fromBufferAttribute(origPos, i2).applyMatrix4(m);
                e1.subVectors(v1, v0);
                e2.subVectors(v2, v0);
                fn.crossVectors(e1, e2);
                const area = 0.5 * fn.length();
                if (area < 1e-8) continue;
                meshTotalArea += area;
                fn.normalize();
                if (flipWinding) fn.negate();
                vn0.fromBufferAttribute(origNor, i0).applyMatrix3(normalMat).normalize();
                vn1.fromBufferAttribute(origNor, i1).applyMatrix3(normalMat).normalize();
                vn2.fromBufferAttribute(origNor, i2).applyMatrix3(normalMat).normalize();
                if (vn0.dot(fn) <= 0.999 || vn1.dot(fn) <= 0.999 || vn2.dot(fn) <= 0.999) {
                  hasCurved = true;
                  break;
                }
              }

              if (hasCurved || meshTotalArea < MIN_CHART_AREA) {
                // Keep curved mesh indexed and bake deduplicated per-vertex BVH AO.
                const lmArr = new Float32Array(origPos.count * 2);
                lmArr.fill(-1);
                const lmAttr = new THREE.BufferAttribute(lmArr, 2);
                mesh.geometry.setAttribute('aRoomLmUv', lmAttr);
                registerCurvedMesh(mesh, lmAttr);
                for (const child of obj.children) visit(child, dyn);
                return;
              }

              // Strictly flat architectural mesh: convert to non-indexed for clean chart UVs.
              if (mesh.geometry.index) {
                const old = mesh.geometry;
                mesh.geometry = old.toNonIndexed();
                old.dispose();
              }
              const pos = mesh.geometry.getAttribute('position');
              const lmArr = new Float32Array(pos.count * 2);
              lmArr.fill(-1);
              const lmAttr = new THREE.BufferAttribute(lmArr, 2);
              mesh.geometry.setAttribute('aRoomLmUv', lmAttr);

              const meshIdx = staticMeshes.length;
              staticMeshes.push({ mesh, lmAttr });

              interface RawTri extends PlanarTri {
                area: number;
                axis: number;
                keys: [number | string, number | string, number | string];
              }
              const allTris: RawTri[] = [];
              const vertToTris = new Map<number | string, number[]>();

              for (let i = 0; i + 2 < pos.count; i += 3) {
                v0.fromBufferAttribute(pos, i).applyMatrix4(m);
                v1.fromBufferAttribute(pos, i + 1).applyMatrix4(m);
                v2.fromBufferAttribute(pos, i + 2).applyMatrix4(m);
                e1.subVectors(v1, v0);
                e2.subVectors(v2, v0);
                fn.crossVectors(e1, e2);
                const area = 0.5 * fn.length();
                if (area < 1e-8) continue;
                fn.normalize();
                if (flipWinding) fn.negate();

                const ax = Math.abs(fn.x), ay = Math.abs(fn.y), az = Math.abs(fn.z);
                let axis: number;
                if (ax >= ay && ax >= az) axis = fn.x >= 0 ? 0 : 1;
                else if (ay >= az) axis = fn.y >= 0 ? 2 : 3;
                else axis = fn.z >= 0 ? 4 : 5;

                const keys: [number | string, number | string, number | string] = [
                  qPos(v0.x, v0.y, v0.z),
                  qPos(v1.x, v1.y, v1.z),
                  qPos(v2.x, v2.y, v2.z),
                ];
                const ti = allTris.length;
                allTris.push({
                  meshIdx,
                  triStart: i,
                  p0: [v0.x, v0.y, v0.z],
                  p1: [v1.x, v1.y, v1.z],
                  p2: [v2.x, v2.y, v2.z],
                  nx: fn.x,
                  ny: fn.y,
                  nz: fn.z,
                  area,
                  axis,
                  keys,
                });
                for (let k = 0; k < 3; k++) {
                  let arr = vertToTris.get(keys[k]);
                  if (!arr) { arr = []; vertToTris.set(keys[k], arr); }
                  arr.push(ti);
                }
              }

              // Flood-fill connected 3D solids and pack planar faces by (axis, planeD).
              const solidVisited = new Uint8Array(allTris.length);
              const queue: number[] = [];

              for (let start = 0; start < allTris.length; start++) {
                if (solidVisited[start]) continue;
                solidVisited[start] = 1;
                queue.length = 0;
                queue.push(start);

                let solidArea = 0;
                for (let qHead = 0; qHead < queue.length; qHead++) {
                  const ti = queue[qHead];
                  const tri = allTris[ti];
                  solidArea += tri.area;
                  for (let k = 0; k < 3; k++) {
                    const nbrs = vertToTris.get(tri.keys[k]);
                    if (!nbrs) continue;
                    for (let ni = 0; ni < nbrs.length; ni++) {
                      const nb = nbrs[ni];
                      if (!solidVisited[nb]) {
                        solidVisited[nb] = 1;
                        queue.push(nb);
                      }
                    }
                  }
                }

                if (solidArea < MIN_CHART_AREA) continue;

                const faceCharts = new Map<number | string, Chart>();
                for (let qi = 0; qi < queue.length; qi++) {
                  const tri = allTris[queue[qi]];
                  const [anx, any, anz, tx, ty, tz, bx, by, bz] = AXES[tri.axis];
                  const d = tri.nx * tri.p0[0] + tri.ny * tri.p0[1] + tri.nz * tri.p0[2];
                  const qd = Math.round(d * 50);
                  // axis is 0..5, so this has the same equality as `${axis}:${qd}`
                  const key = Number.isFinite(qd) ? qd * 8 + tri.axis : `${tri.axis}:${qd}`;
                  let chart = faceCharts.get(key);
                  if (!chart) {
                    chart = {
                      id: 0,
                      nx: anx, ny: any, nz: anz,
                      tx, ty, tz,
                      bx, by, bz,
                      uMin: Infinity, uMax: -Infinity,
                      vMin: Infinity, vMax: -Infinity,
                      area: 0,
                      tris: [],
                      rx: 0, ry: 0, rw: 0, rh: 0,
                    };
                    faceCharts.set(key, chart);
                  }
                  chart.area += tri.area;
                  chart.tris.push(tri);
                  const pts = [tri.p0, tri.p1, tri.p2];
                  for (let k = 0; k < 3; k++) {
                    const pt = pts[k];
                    const u = pt[0] * tx + pt[1] * ty + pt[2] * tz;
                    const v = pt[0] * bx + pt[1] * by + pt[2] * bz;
                    if (u < chart.uMin) chart.uMin = u;
                    if (u > chart.uMax) chart.uMax = u;
                    if (v < chart.vMin) chart.vMin = v;
                    if (v > chart.vMax) chart.vMax = v;
                  }
                }

                for (const c of faceCharts.values()) {
                  if (c.area >= MIN_CHART_AREA) charts.push(c);
                }
              }
            }
          }
        }
      }
    }

    for (const child of obj.children) visit(child, dyn);
  }

  visit(root, false);

  const texelsPerMeter = packCharts(charts, atlasSize);
  const rasterTris = writeChartUvs(charts, atlasSize, staticMeshes.map((m) => m.lmAttr));
  // the bounced-light atlas: the same charts again, coarser (after the main atlas is written)
  const giAttrs = staticMeshes.map(({ mesh, lmAttr }) => {
    const attr = new THREE.BufferAttribute(new Float32Array(lmAttr.count * 2).fill(-1), 2);
    mesh.geometry.setAttribute('aRoomGiUv', attr);
    return attr;
  });
  const giTexelsPerMeter = packCharts(charts, giAtlasSize);
  const giRasterTris = writeChartUvs(charts, giAtlasSize, giAttrs);

  return {
    atlasSize,
    chartCount: charts.length,
    texelsPerMeter,
    rasterTris,
    giAtlasSize,
    giTexelsPerMeter,
    giRasterTris,
    curvedPositions: new Float32Array(curvedPosList),
    curvedNormals: new Float32Array(curvedNorList),
    giSamplePositions: new Float32Array(giSamplePos),
    giSampleNormals: new Float32Array(giSampleNor),
    applyCurvedAo(aoValues: Float32Array) {
      for (const { attr, map } of curvedMeshTargets) {
        const arr = attr.array as Float32Array;
        for (let i = 0; i < map.length; i++) {
          const uid = map[i];
          if (uid < aoValues.length) {
            arr[i * 2] = aoValues[uid];
            arr[i * 2 + 1] = -1; // sentinel: use x as per-vertex AO
          }
        }
        attr.needsUpdate = true;
      }
    },
  };
}

/** Packs the charts at the highest texel density that fits atlasSize x atlasSize; returns it. */
function packCharts(charts: Chart[], atlasSize: number): number {
  // binary search
  let lo = 6;
  let hi = 96;
  let bestScale = lo;
  for (let iter = 0; iter < 12; iter++) {
    const mid = (lo + hi) * 0.5;
    if (tryPackCharts(charts, mid, atlasSize)) {
      bestScale = mid;
      lo = mid;
    } else {
      hi = mid;
    }
  }
  tryPackCharts(charts, bestScale, atlasSize);
  return bestScale;
}

/**
 * Writes the packed charts' UVs into `attrs` (one per static mesh) and returns the
 * flat raster triangle buffer. Chart ids are 1-based (0 = empty texel).
 */
function writeChartUvs(charts: Chart[], atlasSize: number, attrs: THREE.BufferAttribute[]): Float32Array {
  let totalPackedTris = 0;
  for (let c = 0; c < charts.length; c++) {
    charts[c].id = c + 1;
    totalPackedTris += charts[c].tris.length;
  }

  const rasterTris = new Float32Array(totalPackedTris * 19);
  let rOff = 0;
  const invAtlas = 1 / atlasSize;

  for (const chart of charts) {
    const spanU = Math.max(1e-5, chart.uMax - chart.uMin);
    const spanV = Math.max(1e-5, chart.vMax - chart.vMin);
    const innerW = Math.max(1, chart.rw - 1);
    const innerH = Math.max(1, chart.rh - 1);

    for (const tri of chart.tris) {
      const arr = attrs[tri.meshIdx].array as Float32Array;
      const pts = [tri.p0, tri.p1, tri.p2];
      const uvs: [number, number][] = [];

      for (let k = 0; k < 3; k++) {
        const pt = pts[k];
        const lu = (pt[0] * chart.tx + pt[1] * chart.ty + pt[2] * chart.tz - chart.uMin) / spanU;
        const lv = (pt[0] * chart.bx + pt[1] * chart.by + pt[2] * chart.bz - chart.vMin) / spanV;
        const au = (chart.rx + 0.5 + lu * innerW) * invAtlas;
        const av = (chart.ry + 0.5 + lv * innerH) * invAtlas;
        uvs.push([au, av]);
        const vi = (tri.triStart + k) * 2;
        arr[vi] = au;
        arr[vi + 1] = av;
      }

      rasterTris[rOff++] = uvs[0][0];
      rasterTris[rOff++] = uvs[0][1];
      rasterTris[rOff++] = uvs[1][0];
      rasterTris[rOff++] = uvs[1][1];
      rasterTris[rOff++] = uvs[2][0];
      rasterTris[rOff++] = uvs[2][1];
      rasterTris[rOff++] = tri.p0[0];
      rasterTris[rOff++] = tri.p0[1];
      rasterTris[rOff++] = tri.p0[2];
      rasterTris[rOff++] = tri.p1[0];
      rasterTris[rOff++] = tri.p1[1];
      rasterTris[rOff++] = tri.p1[2];
      rasterTris[rOff++] = tri.p2[0];
      rasterTris[rOff++] = tri.p2[1];
      rasterTris[rOff++] = tri.p2[2];
      rasterTris[rOff++] = tri.nx;
      rasterTris[rOff++] = tri.ny;
      rasterTris[rOff++] = tri.nz;
      rasterTris[rOff++] = chart.id;
    }
  }
  for (const a of attrs) a.needsUpdate = true;
  return rasterTris;
}

function tryPackCharts(charts: Chart[], texelsPerMeter: number, atlasSize: number): boolean {
  const order = charts.map((c, idx) => {
    const rw = Math.max(2, Math.ceil((c.uMax - c.uMin) * texelsPerMeter) + 1);
    const rh = Math.max(2, Math.ceil((c.vMax - c.vMin) * texelsPerMeter) + 1);
    return { idx, rw, rh };
  });
  // Sort tallest first for tight shelf packing.
  order.sort((a, b) => b.rh - a.rh || b.rw - a.rw);

  let x = GUTTER;
  let y = GUTTER;
  let shelfH = 0;

  for (const item of order) {
    if (item.rw + GUTTER * 2 > atlasSize || item.rh + GUTTER * 2 > atlasSize) return false;
    if (x + item.rw + GUTTER > atlasSize) {
      x = GUTTER;
      y += shelfH + GUTTER;
      shelfH = 0;
    }
    if (y + item.rh + GUTTER > atlasSize) return false;
    const c = charts[item.idx];
    c.rx = x;
    c.ry = y;
    c.rw = item.rw;
    c.rh = item.rh;
    x += item.rw + GUTTER;
    if (item.rh > shelfH) shelfH = item.rh;
  }
  return true;
}

/** Quality settings of the surface bake. */
export interface SurfaceBakeOptions {
  aoRays?: number;
  aoDist?: number;
  curvedRays?: number;
  rectShadowSamples?: number;
  spotShadowSamples?: number;
}

/** World-space position, normal and chart id of every atlas texel (chart 0 = empty). */
export interface AtlasGBuffer {
  posBuf: Float32Array;
  norBuf: Float32Array;
  chartBuf: Uint32Array;
}

/** Raw traced values for a range of atlas texels (inactive texels: ao 0, bent 0, shadow 1). */
export interface AtlasTrace {
  ao: Float32Array;
  bent: Float32Array;
  shadow: Float32Array;
}

/*
 * The surface bake in stages, so bakeJobs.ts can run the expensive ones in
 * parallel: rasterizeAtlas (cheap, every worker repeats it), traceAtlasTexels
 * and traceCurvedAo over independent index ranges, then finishAtlas once over
 * the concatenated ranges. Every texel and vertex is computed the same way
 * whatever the split, so the output does not depend on the worker count.
 */

/** 1. Rasterizes all packed triangles into world-space G-buffers. */
export function rasterizeAtlas(atlasSize: number, rasterTris: Float32Array): AtlasGBuffer {
  const N = atlasSize;
  const pixels = N * N;
  const posBuf = new Float32Array(pixels * 3);
  const norBuf = new Float32Array(pixels * 3);
  const chartBuf = new Uint32Array(pixels);

  const triCount = rasterTris.length / 19;
  for (let t = 0; t < triCount; t++) {
    const o = t * 19;
    const x0 = rasterTris[o] * N - 0.5;
    const y0 = rasterTris[o + 1] * N - 0.5;
    const x1 = rasterTris[o + 2] * N - 0.5;
    const y1 = rasterTris[o + 3] * N - 0.5;
    const x2 = rasterTris[o + 4] * N - 0.5;
    const y2 = rasterTris[o + 5] * N - 0.5;

    const p0x = rasterTris[o + 6], p0y = rasterTris[o + 7], p0z = rasterTris[o + 8];
    const p1x = rasterTris[o + 9], p1y = rasterTris[o + 10], p1z = rasterTris[o + 11];
    const p2x = rasterTris[o + 12], p2y = rasterTris[o + 13], p2z = rasterTris[o + 14];
    const nx = rasterTris[o + 15], ny = rasterTris[o + 16], nz = rasterTris[o + 17];
    const chartId = rasterTris[o + 18] | 0;

    const minX = Math.max(0, Math.floor(Math.min(x0, x1, x2)) - 1);
    const maxX = Math.min(N - 1, Math.ceil(Math.max(x0, x1, x2)) + 1);
    const minY = Math.max(0, Math.floor(Math.min(y0, y1, y2)) - 1);
    const maxY = Math.min(N - 1, Math.ceil(Math.max(y0, y1, y2)) + 1);

    const denom = (y1 - y2) * (x0 - x2) + (x2 - x1) * (y0 - y2);
    if (Math.abs(denom) < 1e-10) continue;
    const invD = 1 / denom;

    for (let py = minY; py <= maxY; py++) {
      for (let px = minX; px <= maxX; px++) {
        let w0 = ((y1 - y2) * (px - x2) + (x2 - x1) * (py - y2)) * invD;
        let w1 = ((y2 - y0) * (px - x2) + (x0 - x2) * (py - y2)) * invD;
        let w2 = 1 - w0 - w1;
        // Slight conservative epsilon so thin strips/edges are covered cleanly.
        if (w0 < -0.02 || w1 < -0.02 || w2 < -0.02) continue;
        // Clamp barycentrics to triangle interior so world position stays on the surface.
        if (w0 < 0) w0 = 0;
        if (w1 < 0) w1 = 0;
        if (w2 < 0) w2 = 0;
        const ws = w0 + w1 + w2 || 1;
        w0 /= ws; w1 /= ws; w2 /= ws;

        const idx = py * N + px;
        chartBuf[idx] = chartId;
        const p3 = idx * 3;
        posBuf[p3] = w0 * p0x + w1 * p1x + w2 * p2x;
        posBuf[p3 + 1] = w0 * p0y + w1 * p1y + w2 * p2y;
        posBuf[p3 + 2] = w0 * p0z + w1 * p1z + w2 * p2z;
        norBuf[p3] = nx;
        norBuf[p3 + 1] = ny;
        norBuf[p3 + 2] = nz;
      }
    }
  }

  return { posBuf, norBuf, chartBuf };
}

function hemisphereSamples(aoRays: number): [number, number, number][] {
  // Precompute cosine-weighted hemisphere base samples (concentric Fibonacci disk).
  const hemiSamples: [number, number, number][] = [];
  const golden = Math.PI * (3 - Math.sqrt(5));
  for (let i = 0; i < aoRays; i++) {
    const u = (i + 0.5) / aoRays;
    const r = Math.sqrt(u);
    const phi = golden * i;
    const x = r * Math.cos(phi);
    const y = r * Math.sin(phi);
    const z = Math.sqrt(Math.max(0.001, 1 - u));
    hemiSamples.push([x, y, z]);
  }

  return hemiSamples;
}

function spotDiskOffsetsFor(spotShadowSamples: number): [number, number][] {
  // Precompute deterministic spotlight disk offsets (center + concentric ring).
  const spotDiskOffsets: [number, number][] = [];
  const rDisk = 0.045;
  if (spotShadowSamples <= 1) {
    spotDiskOffsets.push([0, 0]);
  } else if (spotShadowSamples <= 4) {
    for (let k = 0; k < spotShadowSamples; k++) {
      const ang = (k * Math.PI * 2) / spotShadowSamples;
      spotDiskOffsets.push([Math.cos(ang) * rDisk, Math.sin(ang) * rDisk]);
    }
  } else {
    spotDiskOffsets.push([0, 0]);
    const ring = spotShadowSamples - 1;
    for (let k = 0; k < ring; k++) {
      const ang = (k * Math.PI * 2) / ring;
      spotDiskOffsets.push([Math.cos(ang) * rDisk, Math.sin(ang) * rDisk]);
    }
  }

  return spotDiskOffsets;
}

/** 2. Raytraces AO, bent normals and per-circuit soft shadowmasks for atlas texels [i0, i1). */
export function traceAtlasTexels(
  bvh: MeshBVH,
  gbuf: AtlasGBuffer,
  lightGroups: SerializedLight[][],
  opts: SurfaceBakeOptions,
  i0: number,
  i1: number,
): AtlasTrace {
  const aoRays = opts.aoRays ?? 32;
  const aoDist = opts.aoDist ?? 0.65;
  const rectShadowSamples = opts.rectShadowSamples ?? 4;
  const spotShadowSamples = opts.spotShadowSamples ?? 3;
  const groupCount = Math.min(MAX_SHADOW_GROUPS, lightGroups.length);
  const { posBuf, norBuf, chartBuf } = gbuf;
  const hemiSamples = hemisphereSamples(aoRays);
  const spotDiskOffsets = spotDiskOffsetsFor(spotShadowSamples);

  const aoBuf = new Float32Array(i1 - i0);
  const bentBuf = new Float32Array((i1 - i0) * 3);
  const shadowBuf = new Float32Array((i1 - i0) * MAX_SHADOW_GROUPS);
  shadowBuf.fill(1);
  const ray = new THREE.Ray();

  for (let idx = i0; idx < i1; idx++) {
    if (chartBuf[idx] === 0) continue;
    const p3 = idx * 3;
    const q3 = (idx - i0) * 3; // offset in this range's output
    const px = posBuf[p3], py = posBuf[p3 + 1], pz = posBuf[p3 + 2];
    const nx = norBuf[p3], ny = norBuf[p3 + 1], nz = norBuf[p3 + 2];

    // Tangent basis around N
    let ux = 0, uy = 1, uz = 0;
    if (Math.abs(ny) > 0.9) { ux = 0; uy = 0; uz = 1; }
    let tx = uy * nz - uz * ny;
    let ty = uz * nx - ux * nz;
    let tz = ux * ny - uy * nx;
    const tl = Math.hypot(tx, ty, tz) || 1;
    tx /= tl; ty /= tl; tz /= tl;
    const bx = ny * tz - nz * ty;
    const by = nz * tx - nx * tz;
    const bz = nx * ty - ny * tx;

    // Deterministic 32-ray Fibonacci hemisphere (no per-texel random hash) produces
    // completely smooth, uniform, noise-free AO gradients across painted walls.
    const ox = px + nx * 0.012;
    const oy = py + ny * 0.012;
    const oz = pz + nz * 0.012;
    ray.origin.set(ox, oy, oz);

    let aoSum = 0;
    let bentX = 0, bentY = 0, bentZ = 0;
    for (let s = 0; s < aoRays; s++) {
      const [sx, sy, sz] = hemiSamples[s];
      const dx = tx * sx + bx * sy + nx * sz;
      const dy = ty * sx + by * sy + ny * sz;
      const dz = tz * sx + bz * sy + nz * sz;

      ray.direction.set(dx, dy, dz);
      const hit = bvh.raycastFirst(ray, THREE.DoubleSide, 0.005, aoDist);
      let vis = 1;
      if (hit) {
        const k = hit.distance / aoDist;
        vis = k * k * (3 - 2 * k);
      }
      aoSum += vis;
      bentX += dx * vis;
      bentY += dy * vis;
      bentZ += dz * vis;
    }

    const open = aoSum / aoRays;
    aoBuf[idx - i0] = 0.25 + 0.75 * Math.pow(open, 0.9);
    const bl = Math.hypot(bentX, bentY, bentZ);
    if (bl > 1e-4) {
      bentBuf[q3] = bentX / bl;
      bentBuf[q3 + 1] = bentY / bl;
      bentBuf[q3 + 2] = bentZ / bl;
    } else {
      bentBuf[q3] = nx;
      bentBuf[q3 + 1] = ny;
      bentBuf[q3 + 2] = nz;
    }

    // Per-circuit soft shadowmasks
    const sBase = (idx - i0) * MAX_SHADOW_GROUPS;
    for (let g = 0; g < groupCount; g++) {
      const lights = lightGroups[g];
      let litW = 0;
      let totW = 0;

      for (let li = 0; li < lights.length; li++) {
        const L = lights[li];
        const ldx = L.px - ox;
        const ldy = L.py - oy;
        const ldz = L.pz - oz;
        const d2 = ldx * ldx + ldy * ldy + ldz * ldz;
        if (d2 < 1e-5) continue;
        const dist = Math.sqrt(d2);
        const invDist = 1 / dist;
        const dirX = ldx * invDist;
        const dirY = ldy * invDist;
        const dirZ = ldz * invDist;

        const cosSurf = nx * dirX + ny * dirY + nz * dirZ;
        if (cosSurf <= 0.005) continue;

        let att = L.decay === 2 ? 1 / d2 : L.decay === 0 ? 1 : Math.pow(d2, -L.decay * 0.5);
        if (L.distance > 0) {
          const kt = Math.min(1, dist / L.distance);
          const f = 1 - kt * kt * kt * kt;
          att *= f * f;
        }
        let cone = 1;
        if (L.kind === 'spot') {
          const cosLight = -(L.dx * dirX + L.dy * dirY + L.dz * dirZ);
          if (cosLight <= L.cosOuter) continue;
          const t = Math.min(1, Math.max(0, (cosLight - L.cosOuter) / Math.max(1e-5, L.cosInner - L.cosOuter)));
          cone = t * t * (3 - 2 * t);
        } else if (L.kind === 'rect') {
          const cosLight = -(L.dx * dirX + L.dy * dirY + L.dz * dirZ);
          if (cosLight <= 0.005) continue;
          att *= L.area * cosLight;
        }

        const weight = L.intensity * att * cone * cosSurf;
        if (weight < 1e-4) continue;

        let vis = 1;
        if (dist > 0.06) {
          if (L.kind === 'rect') {
            // Stratified samples along the LED strip length for soft area shadows.
            const samples = rectShadowSamples;
            let hitFree = 0;
            for (let k = 0; k < samples; k++) {
              const frac = ((k + 0.5) / samples - 0.5) * 0.92;
              const sx = L.px + L.ux * (L.width * frac) - ox;
              const sy = L.py + L.uy * (L.width * frac) - oy;
              const sz = L.pz + L.uz * (L.width * frac) - oz;
              const sd = Math.hypot(sx, sy, sz);
              if (sd <= 0.05) { hitFree++; continue; }
              ray.direction.set(sx / sd, sy / sd, sz / sd);
              if (!bvh.raycastFirst(ray, THREE.DoubleSide, 0.004, sd - 0.045)) hitFree++;
            }
            vis = hitFree / samples;
          } else if (L.kind === 'spot') {
            // Disk samples (4.5 cm radius) for smooth downlight penumbras (deterministic, no noise).
            const samples = spotDiskOffsets.length;
            let hitFree = 0;
            for (let k = 0; k < samples; k++) {
              const [jx, jz] = spotDiskOffsets[k];
              const sx = L.px + jx - ox;
              const sy = L.py - oy;
              const sz = L.pz + jz - oz;
              const sd = Math.hypot(sx, sy, sz);
              if (sd <= 0.05) { hitFree++; continue; }
              ray.direction.set(sx / sd, sy / sd, sz / sd);
              if (!bvh.raycastFirst(ray, THREE.DoubleSide, 0.004, sd - 0.05)) hitFree++;
            }
            vis = hitFree / samples;
          } else {
            ray.direction.set(dirX, dirY, dirZ);
            vis = bvh.raycastFirst(ray, THREE.DoubleSide, 0.004, dist - 0.05) ? 0 : 1;
          }
        }

        litW += weight * vis;
        totW += weight;
      }

      shadowBuf[sBase + g] = totW > 0 ? litW / totW : 1;
    }
  }
  return { ao: aoBuf, bent: bentBuf, shadow: shadowBuf };
}

/** 3–4. Chart-aware smoothing, RGBA8 packing and gutter dilation over the whole atlas. */
export function finishAtlas(
  atlasSize: number,
  chartBuf: Uint32Array,
  aoBuf: Float32Array,
  bentBuf: Float32Array,
  shadowBuf: Float32Array,
  groupCount: number,
): { aoBentData: Uint8Array; shadowMask0: Uint8Array; shadowMask1: Uint8Array; activeTexels: number } {
  const N = atlasSize;
  const pixels = N * N;
  let activeTexels = 0;
  for (let i = 0; i < pixels; i++) if (chartBuf[i] !== 0) activeTexels++;

  // 3. Two-pass chart-aware Gaussian smoothing (silky smooth walls, zero bleed across corners).
  let aoSrc = aoBuf;
  let aoSmooth = new Float32Array(aoBuf);
  let shadowSrc = shadowBuf;
  let shadowSmooth = new Float32Array(shadowBuf);
  for (let pass = 0; pass < 2; pass++) {
    for (let y = 0; y < N; y++) {
      for (let x = 0; x < N; x++) {
        const idx = y * N + x;
        const cid = chartBuf[idx];
        if (cid === 0) continue;

        let wSum = 0;
        let aoAcc = 0;
        for (let dy = -1; dy <= 1; dy++) {
          const ny = y + dy;
          if (ny < 0 || ny >= N) continue;
          for (let dx = -1; dx <= 1; dx++) {
            const nx = x + dx;
            if (nx < 0 || nx >= N) continue;
            const nIdx = ny * N + nx;
            if (chartBuf[nIdx] !== cid) continue;
            const w = dx === 0 && dy === 0 ? 4 : dx === 0 || dy === 0 ? 2 : 1;
            wSum += w;
            aoAcc += aoSrc[nIdx] * w;
          }
        }
        aoSmooth[idx] = aoAcc / wSum;

        for (let g = 0; g < groupCount; g++) {
          let sAcc = 0;
          for (let dy = -1; dy <= 1; dy++) {
            const ny = y + dy;
            if (ny < 0 || ny >= N) continue;
            for (let dx = -1; dx <= 1; dx++) {
              const nx = x + dx;
              if (nx < 0 || nx >= N) continue;
              const nIdx = ny * N + nx;
              if (chartBuf[nIdx] !== cid) continue;
              const w = dx === 0 && dy === 0 ? 4 : dx === 0 || dy === 0 ? 2 : 1;
              sAcc += shadowSrc[nIdx * MAX_SHADOW_GROUPS + g] * w;
            }
          }
          shadowSmooth[idx * MAX_SHADOW_GROUPS + g] = sAcc / wSum;
        }
      }
    }
    if (pass === 0) {
      aoSrc = aoSmooth;
      aoSmooth = new Float32Array(aoSrc);
      shadowSrc = shadowSmooth;
      shadowSmooth = new Float32Array(shadowSrc);
    }
  }

  // 4. Pack into RGBA8 textures and run 3-pass gutter dilation so bilinear filtering never samples black.
  const aoBentData = new Uint8Array(pixels * 4);
  const shadowMask0 = new Uint8Array(pixels * 4);
  const shadowMask1 = new Uint8Array(pixels * 4);
  shadowMask0.fill(255);
  shadowMask1.fill(255);

  const valid = new Uint8Array(pixels);
  for (let idx = 0; idx < pixels; idx++) {
    if (chartBuf[idx] === 0) continue;
    valid[idx] = 1;
    const p3 = idx * 3;
    const p4 = idx * 4;
    aoBentData[p4] = Math.round((bentBuf[p3] * 0.5 + 0.5) * 255);
    aoBentData[p4 + 1] = Math.round((bentBuf[p3 + 1] * 0.5 + 0.5) * 255);
    aoBentData[p4 + 2] = Math.round((bentBuf[p3 + 2] * 0.5 + 0.5) * 255);
    aoBentData[p4 + 3] = Math.round(Math.min(1, Math.max(0, aoSmooth[idx])) * 255);

    const sBase = idx * MAX_SHADOW_GROUPS;
    for (let c = 0; c < 4; c++) {
      shadowMask0[p4 + c] = Math.round(Math.min(1, Math.max(0, shadowSmooth[sBase + c])) * 255);
      shadowMask1[p4 + c] = Math.round(Math.min(1, Math.max(0, shadowSmooth[sBase + 4 + c])) * 255);
    }
  }

  dilateRgba(aoBentData, shadowMask0, shadowMask1, valid, N, 3);

  return { aoBentData, shadowMask0, shadowMask1, activeTexels };
}

/** 5. Per-vertex AO for small/curved static surfaces, vertices [i0, i1). */
export function traceCurvedAo(
  bvh: MeshBVH,
  curvedPositions: Float32Array,
  curvedNormals: Float32Array,
  opts: SurfaceBakeOptions,
  i0: number,
  i1: number,
): Float32Array {
  const aoRays = opts.aoRays ?? 32;
  const aoDist = opts.aoDist ?? 0.65;
  const curvedRays = opts.curvedRays ?? 16;
  const curvedAo = new Float32Array(i1 - i0);
  const curvedHemi = hemisphereSamples(aoRays).slice(0, Math.min(curvedRays, aoRays));
  const ray = new THREE.Ray();
  for (let i = i0; i < i1; i++) {
    const p3 = i * 3;
    const px = curvedPositions[p3], py = curvedPositions[p3 + 1], pz = curvedPositions[p3 + 2];
    const nx = curvedNormals[p3], ny = curvedNormals[p3 + 1], nz = curvedNormals[p3 + 2];

    let ux = 0, uy = 1, uz = 0;
    if (Math.abs(ny) > 0.9) { ux = 0; uy = 0; uz = 1; }
    let tx = uy * nz - uz * ny;
    let ty = uz * nx - ux * nz;
    let tz = ux * ny - uy * nx;
    const tl = Math.hypot(tx, ty, tz) || 1;
    tx /= tl; ty /= tl; tz /= tl;
    const bx = ny * tz - nz * ty;
    const by = nz * tx - nx * tz;
    const bz = nx * ty - ny * tx;

    ray.origin.set(px + nx * 0.01, py + ny * 0.01, pz + nz * 0.01);
    let sum = 0;
    for (let s = 0; s < curvedHemi.length; s++) {
      const [sx, sy, sz] = curvedHemi[s];
      ray.direction.set(
        tx * sx + bx * sy + nx * sz,
        ty * sx + by * sy + ny * sz,
        tz * sx + bz * sy + nz * sz,
      );
      const hit = bvh.raycastFirst(ray, THREE.DoubleSide, 0.005, aoDist);
      if (!hit) {
        sum += 1;
      } else {
        const k = hit.distance / aoDist;
        sum += k * k * (3 - 2 * k);
      }
    }
    curvedAo[i - i0] = 0.25 + 0.75 * Math.pow(sum / curvedHemi.length, 0.9);
  }
  return curvedAo;
}

function dilateRgba(
  ao: Uint8Array,
  sm0: Uint8Array,
  sm1: Uint8Array,
  valid: Uint8Array,
  N: number,
  passes: number,
) {
  const nextValid = new Uint8Array(valid);
  for (let pass = 0; pass < passes; pass++) {
    for (let y = 0; y < N; y++) {
      for (let x = 0; x < N; x++) {
        const idx = y * N + x;
        if (valid[idx]) continue;
        let count = 0;
        let a0 = 0, a1 = 0, a2 = 0, a3 = 0;
        let s00 = 0, s01 = 0, s02 = 0, s03 = 0;
        let s10 = 0, s11 = 0, s12 = 0, s13 = 0;
        for (let dy = -1; dy <= 1; dy++) {
          const ny = y + dy;
          if (ny < 0 || ny >= N) continue;
          for (let dx = -1; dx <= 1; dx++) {
            const nx = x + dx;
            if (nx < 0 || nx >= N) continue;
            const nIdx = ny * N + nx;
            if (!valid[nIdx]) continue;
            const p4 = nIdx * 4;
            a0 += ao[p4]; a1 += ao[p4 + 1]; a2 += ao[p4 + 2]; a3 += ao[p4 + 3];
            s00 += sm0[p4]; s01 += sm0[p4 + 1]; s02 += sm0[p4 + 2]; s03 += sm0[p4 + 3];
            s10 += sm1[p4]; s11 += sm1[p4 + 1]; s12 += sm1[p4 + 2]; s13 += sm1[p4 + 3];
            count++;
          }
        }
        if (count > 0) {
          const p4 = idx * 4;
          ao[p4] = Math.round(a0 / count);
          ao[p4 + 1] = Math.round(a1 / count);
          ao[p4 + 2] = Math.round(a2 / count);
          ao[p4 + 3] = Math.round(a3 / count);
          sm0[p4] = Math.round(s00 / count);
          sm0[p4 + 1] = Math.round(s01 / count);
          sm0[p4 + 2] = Math.round(s02 / count);
          sm0[p4 + 3] = Math.round(s03 / count);
          sm1[p4] = Math.round(s10 / count);
          sm1[p4 + 1] = Math.round(s11 / count);
          sm1[p4 + 2] = Math.round(s12 / count);
          sm1[p4 + 3] = Math.round(s13 / count);
          nextValid[idx] = 1;
        }
      }
    }
    valid.set(nextValid);
  }
}

export function createSurfaceBakeTextures(buffers: SurfaceBakeBuffers): SurfaceBakeTextures {
  const makeTex = (data: Uint8Array) => {
    const tex = new THREE.DataTexture(data, buffers.atlasSize, buffers.atlasSize, THREE.RGBAFormat);
    tex.type = THREE.UnsignedByteType;
    tex.minFilter = THREE.LinearFilter;
    tex.magFilter = THREE.LinearFilter;
    tex.wrapS = THREE.ClampToEdgeWrapping;
    tex.wrapT = THREE.ClampToEdgeWrapping;
    tex.colorSpace = THREE.NoColorSpace;
    tex.flipY = false;
    tex.generateMipmaps = false;
    tex.needsUpdate = true;
    return tex;
  };
  return {
    aoBentTex: makeTex(buffers.aoBentData),
    shadowMask0Tex: makeTex(buffers.shadowMask0),
    shadowMask1Tex: makeTex(buffers.shadowMask1),
  };
}
