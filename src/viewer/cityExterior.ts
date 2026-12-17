import * as THREE from 'three';
import { stripInteriorLights } from './shaderUtils';

/**
 * Blocky extruded city exterior loaded from `public/city-exterior.json`
 * (compiled from OpenStreetMap around Jones Blazia, 12.94955° N, 80.19012° E).
 *
 * Renders ~1,600+ buildings, 460+ roads (including 200ft Radial Road and
 * Keelkattalai Flyover), nearby lakes, parks, blocky trees, and night lights
 * in ~9 draw calls using merged vertex-colored BufferGeometries & InstancedMeshes.
 */

interface CityBuilding {
  p: number[];
  h: number;
  c: number;
  r: number;
}

interface CityRoad {
  p: number[];
  w: number;
  k: number;
}

interface CityData {
  anchor: { lat: number; lon: number };
  buildings: CityBuilding[];
  roads: CityRoad[];
  waters: number[][];
  greens: number[][];
  trees: number[];
}

// Muted South-Chennai architectural facade palette (untextured blocky look)
const BUILDING_PALETTE = [
  new THREE.Color('#cfc4b0'), // warm cream
  new THREE.Color('#c7b79e'), // sand / pale ochre
  new THREE.Color('#b9b6af'), // concrete grey
  new THREE.Color('#c9a892'), // muted terracotta
  new THREE.Color('#d6d2c8'), // off-white
  new THREE.Color('#b4beb2'), // pale sage
  new THREE.Color('#aeb7bf'), // muted blue-grey
  new THREE.Color('#c4baa6'), // warm taupe
];

const ROOF_BASE = new THREE.Color('#8c8880');
const HEADROOM_COLOR = new THREE.Color('#bdb5a6');
const TANK_COLOR = new THREE.Color('#7f8a92');

interface MeshBuilder {
  positions: number[];
  normals: number[];
  colors: number[];
  indices: number[];
}

function createBuilder(): MeshBuilder {
  return { positions: [], normals: [], colors: [], indices: [] };
}

function pushTri(
  b: MeshBuilder,
  ax: number,
  ay: number,
  az: number,
  bx: number,
  by: number,
  bz: number,
  cx: number,
  cy: number,
  cz: number,
  nx: number,
  ny: number,
  nz: number,
  rA: number,
  gA: number,
  bA: number,
  rB = rA,
  gB = gA,
  bB = bA,
  rC = rA,
  gC = gA,
  bC = bA,
) {
  const base = b.positions.length / 3;
  b.positions.push(ax, ay, az, bx, by, bz, cx, cy, cz);
  b.normals.push(nx, ny, nz, nx, ny, nz, nx, ny, nz);
  b.colors.push(rA, gA, bA, rB, gB, bB, rC, gC, bC);
  b.indices.push(base, base + 1, base + 2);
}

function pushQuad(
  b: MeshBuilder,
  ax: number,
  ay: number,
  az: number,
  bx: number,
  by: number,
  bz: number,
  cx: number,
  cy: number,
  cz: number,
  dx: number,
  dy: number,
  dz: number,
  nx: number,
  ny: number,
  nz: number,
  rA: number,
  gA: number,
  bA: number,
  rB = rA,
  gB = gA,
  bB = bA,
  rC = rA,
  gC = gA,
  bC = bA,
  rD = rC,
  gD = gC,
  bD = bC,
) {
  const base = b.positions.length / 3;
  b.positions.push(ax, ay, az, bx, by, bz, cx, cy, cz, dx, dy, dz);
  b.normals.push(nx, ny, nz, nx, ny, nz, nx, ny, nz, nx, ny, nz);
  b.colors.push(rA, gA, bA, rB, gB, bB, rC, gC, bC, rD, gD, bD);
  b.indices.push(base, base + 1, base + 2, base, base + 2, base + 3);
}

function pushBox(
  b: MeshBuilder,
  x0: number,
  y0: number,
  z0: number,
  x1: number,
  y1: number,
  z1: number,
  col: THREE.Color,
  aoBottom = 0.78,
) {
  const r = col.r;
  const g = col.g;
  const bl = col.b;
  const rb = r * aoBottom;
  const gb = g * aoBottom;
  const bb = bl * aoBottom;

  // +Y top
  pushQuad(b, x0, y1, z1, x1, y1, z1, x1, y1, z0, x0, y1, z0, 0, 1, 0, r, g, bl);
  // +X east
  pushQuad(b, x1, y0, z1, x1, y0, z0, x1, y1, z0, x1, y1, z1, 1, 0, 0, rb, gb, bb, rb, gb, bb, r, g, bl, r, g, bl);
  // -X west
  pushQuad(b, x0, y0, z0, x0, y0, z1, x0, y1, z1, x0, y1, z0, -1, 0, 0, rb, gb, bb, rb, gb, bb, r, g, bl, r, g, bl);
  // +Z south
  pushQuad(b, x0, y0, z1, x1, y0, z1, x1, y1, z1, x0, y1, z1, 0, 0, 1, rb, gb, bb, rb, gb, bb, r, g, bl, r, g, bl);
  // -Z north
  pushQuad(b, x1, y0, z0, x0, y0, z0, x0, y1, z0, x1, y1, z0, 0, 0, -1, rb, gb, bb, rb, gb, bb, r, g, bl, r, g, bl);
}

function finalizeGeometry(b: MeshBuilder): THREE.BufferGeometry {
  const geo = new THREE.BufferGeometry();
  geo.setAttribute('position', new THREE.Float32BufferAttribute(b.positions, 3));
  geo.setAttribute('normal', new THREE.Float32BufferAttribute(b.normals, 3));
  geo.setAttribute('color', new THREE.Float32BufferAttribute(b.colors, 3));
  geo.setIndex(b.indices);
  geo.computeBoundingSphere();
  return geo;
}

/** Signed area in XZ plane: positive = CCW in (x, z), negative = CW. */
function signedAreaXZ(flat: number[]): number {
  let sum = 0;
  const n = flat.length / 2;
  for (let i = 0; i < n; i++) {
    const x1 = flat[i * 2];
    const z1 = flat[i * 2 + 1];
    const x2 = flat[((i + 1) % n) * 2];
    const z2 = flat[((i + 1) % n) * 2 + 1];
    sum += x1 * z2 - x2 * z1;
  }
  return sum * 0.5;
}

function appendFlatPolygon(b: MeshBuilder, flat: number[], y: number, col: THREE.Color) {
  const n = flat.length / 2;
  if (n < 3) return;
  const contour: THREE.Vector2[] = [];
  for (let i = 0; i < n; i++) {
    contour.push(new THREE.Vector2(flat[i * 2], flat[i * 2 + 1]));
  }
  const faces = THREE.ShapeUtils.triangulateShape(contour, []);
  const r = col.r;
  const g = col.g;
  const bl = col.b;
  for (const [ia, ib, ic] of faces) {
    const a = contour[ia];
    const pB = contour[ib];
    const c = contour[ic];
    // Ensure upward (+Y) winding in Three.js XZ plane
    const crossY = (pB.x - a.x) * (c.y - a.y) - (pB.y - a.y) * (c.x - a.x);
    if (crossY < 0) {
      pushTri(b, a.x, y, a.y, pB.x, y, pB.y, c.x, y, c.y, 0, 1, 0, r, g, bl);
    } else {
      pushTri(b, a.x, y, a.y, c.x, y, c.y, pB.x, y, pB.y, 0, 1, 0, r, g, bl);
    }
  }
}

function appendExtrudedBuilding(
  b: MeshBuilder,
  bld: CityBuilding,
  baseY: number,
  wallCol: THREE.Color,
  roofCol: THREE.Color,
) {
  const flat = bld.p;
  const n = flat.length / 2;
  if (n < 3) return;

  const y0 = baseY;
  const y1 = baseY + bld.h;

  // Ensure consistent winding so outward side normals always point out
  // In (x, z) with +Y up: a CCW contour in (x, -z) has signedAreaXZ < 0.
  const cw = signedAreaXZ(flat) > 0;

  let cx = 0;
  let cz = 0;
  let minX = Infinity;
  let maxX = -Infinity;
  let minZ = Infinity;
  let maxZ = -Infinity;

  for (let i = 0; i < n; i++) {
    const x = flat[i * 2];
    const z = flat[i * 2 + 1];
    cx += x;
    cz += z;
    if (x < minX) minX = x;
    if (x > maxX) maxX = x;
    if (z < minZ) minZ = z;
    if (z > maxZ) maxZ = z;
  }
  cx /= n;
  cz /= n;

  // Extruded side walls with baked vertical AO (darker at street level)
  const aoBot = 0.68;
  for (let i = 0; i < n; i++) {
    const j = (i + 1) % n;
    const xA = flat[(cw ? j : i) * 2];
    const zA = flat[(cw ? j : i) * 2 + 1];
    const xB = flat[(cw ? i : j) * 2];
    const zB = flat[(cw ? i : j) * 2 + 1];

    const dx = xB - xA;
    const dz = zB - zA;
    const len = Math.hypot(dx, dz);
    if (len < 1e-4) continue;

    // Outward normal for CCW contour in (x, -z)
    const nx = -dz / len;
    const nz = dx / len;

    // Subtle directional shade variation so blocky corners pop cleanly
    const dirShade = 0.92 + 0.08 * (nx * 0.6 + nz * 0.4);
    const rt = wallCol.r * dirShade;
    const gt = wallCol.g * dirShade;
    const bt = wallCol.b * dirShade;
    const rb = rt * aoBot;
    const gb = gt * aoBot;
    const bb = bt * aoBot;

    pushQuad(b, xA, y0, zA, xB, y0, zB, xB, y1, zB, xA, y1, zA, nx, 0, nz, rb, gb, bb, rb, gb, bb, rt, gt, bt, rt, gt, bt);
  }

  // Flat roof cap
  appendFlatPolygon(b, flat, y1, roofCol);

  // Blocky rooftop headroom & water tank cubes for nearby buildings
  if (bld.r >= 1) {
    const spanX = maxX - minX;
    const spanZ = maxZ - minZ;
    const hw = Math.min(2.6, Math.max(1.2, spanX * 0.16));
    const hd = Math.min(2.6, Math.max(1.2, spanZ * 0.16));
    const hh = 2.2;
    pushBox(b, cx - hw, y1, cz - hd, cx + hw, y1 + hh, cz + hd, HEADROOM_COLOR, 0.82);

    if (bld.r >= 2 && spanX > 7 && spanZ > 7) {
      const tw = 1.0;
      const th = 1.4;
      const tx = cx + hw + 1.1;
      const tz = cz - hd * 0.3;
      pushBox(b, tx - tw, y1, tz - tw, tx + tw, y1 + th, tz + tw, TANK_COLOR, 0.85);
    }
  }
}

function appendRoadRibbon(
  b: MeshBuilder,
  pts: number[],
  halfW: number,
  y: number,
  col: THREE.Color,
  thickness = 0,
) {
  const n = pts.length / 2;
  if (n < 2) return;
  const r = col.r;
  const g = col.g;
  const bl = col.b;
  const sr = r * 0.78;
  const sg = g * 0.78;
  const sb = bl * 0.78;

  for (let i = 0; i < n - 1; i++) {
    const x0 = pts[i * 2];
    const z0 = pts[i * 2 + 1];
    const x1 = pts[(i + 1) * 2];
    const z1 = pts[(i + 1) * 2 + 1];
    const dx = x1 - x0;
    const dz = z1 - z0;
    const len = Math.hypot(dx, dz);
    if (len < 0.2) continue;

    // Slight overlap along segment direction so miter joints don't leave hairline gaps
    const ux = dx / len;
    const uz = dz / len;
    const pad = Math.min(halfW * 0.35, 1.8);
    const ax = x0 - ux * pad;
    const az = z0 - uz * pad;
    const bx = x1 + ux * pad;
    const bz = z1 + uz * pad;

    const nx = -uz * halfW;
    const nz = ux * halfW;

    const l0x = ax + nx;
    const l0z = az + nz;
    const r0x = ax - nx;
    const r0z = az - nz;
    const l1x = bx + nx;
    const l1z = bz + nz;
    const r1x = bx - nx;
    const r1z = bz - nz;

    // Top deck (+Y)
    pushQuad(b, l0x, y, l0z, l1x, y, l1z, r1x, y, r1z, r0x, y, r0z, 0, 1, 0, r, g, bl);

    if (thickness > 0) {
      const yb = y - thickness;
      const snx = -uz;
      const snz = ux;
      // Left girder wall
      pushQuad(b, l0x, yb, l0z, l1x, yb, l1z, l1x, y, l1z, l0x, y, l0z, snx, 0, snz, sr, sg, sb);
      // Right girder wall
      pushQuad(b, r1x, yb, r1z, r0x, yb, r0z, r0x, y, r0z, r1x, y, r1z, -snx, 0, -snz, sr, sg, sb);
    }
  }
}

function appendSlopedRamp(
  b: MeshBuilder,
  pts: number[],
  halfW: number,
  yStart: number,
  yEnd: number,
  groundY: number,
  deckCol: THREE.Color,
  wallCol: THREE.Color,
) {
  const n = pts.length / 2;
  if (n < 2) return;

  // Compute cumulative arc length so elevation slopes smoothly from ground (yStart) to deck (yEnd)
  const cumLen = new Float64Array(n);
  for (let i = 1; i < n; i++) {
    cumLen[i] = cumLen[i - 1] + Math.hypot(pts[i * 2] - pts[(i - 1) * 2], pts[i * 2 + 1] - pts[(i - 1) * 2 + 1]);
  }
  const totalLen = Math.max(cumLen[n - 1], 1e-3);

  const r = deckCol.r;
  const g = deckCol.g;
  const bl = deckCol.b;
  const wr = wallCol.r;
  const wg = wallCol.g;
  const wb = wallCol.b;
  const wrb = wr * 0.72;
  const wgb = wg * 0.72;
  const wbb = wb * 0.72;

  for (let i = 0; i < n - 1; i++) {
    const x0 = pts[i * 2];
    const z0 = pts[i * 2 + 1];
    const x1 = pts[(i + 1) * 2];
    const z1 = pts[(i + 1) * 2 + 1];
    const dx = x1 - x0;
    const dz = z1 - z0;
    const len = Math.hypot(dx, dz);
    if (len < 0.2) continue;

    const y0 = yStart + (yEnd - yStart) * (cumLen[i] / totalLen);
    const y1 = yStart + (yEnd - yStart) * (cumLen[i + 1] / totalLen);

    const ux = dx / len;
    const uz = dz / len;
    const nx = -uz * halfW;
    const nz = ux * halfW;

    const l0x = x0 + nx;
    const l0z = z0 + nz;
    const r0x = x0 - nx;
    const r0z = z0 - nz;
    const l1x = x1 + nx;
    const l1z = z1 + nz;
    const r1x = x1 - nx;
    const r1z = z1 - nz;

    // Sloped deck top surface
    const dy = y1 - y0;
    const slopeLen = Math.hypot(len, dy);
    const tny = len / slopeLen;
    const tnx = (-dy / slopeLen) * ux;
    const tnz = (-dy / slopeLen) * uz;
    pushQuad(b, l0x, y0, l0z, l1x, y1, l1z, r1x, y1, r1z, r0x, y0, r0z, tnx, tny, tnz, r, g, bl);

    // Solid concrete retaining side walls down to groundY so the ramp sits solidly on the road
    const snx = -uz;
    const snz = ux;
    pushQuad(b, l0x, groundY, l0z, l1x, groundY, l1z, l1x, y1, l1z, l0x, y0, l0z, snx, 0, snz, wrb, wgb, wbb, wrb, wgb, wbb, wr, wg, wb, wr, wg, wb);
    pushQuad(b, r1x, groundY, r1z, r0x, groundY, r0z, r0x, y0, r0z, r1x, y1, r1z, -snx, 0, -snz, wrb, wgb, wbb, wrb, wgb, wbb, wr, wg, wb, wr, wg, wb);
  }
}

export class CityExterior {
  readonly root = new THREE.Group();

  private geos: THREE.BufferGeometry[] = [];
  private mats: THREE.Material[] = [];
  private nightMat: THREE.MeshBasicMaterial | null = null;
  private streetLightMat: THREE.MeshBasicMaterial | null = null;
  private disposed = false;

  constructor(private readonly groundY: number) {
    this.root.name = 'CityExterior';
  }

  /** Asynchronously fetches `city-exterior.json` and populates the blocky city meshes. */
  async load(onReady?: () => void): Promise<void> {
    try {
      const url = `${import.meta.env.BASE_URL}city-exterior.json`;
      const res = await fetch(url);
      if (!res.ok) return;
      const data = (await res.json()) as CityData;
      if (this.disposed) return;
      this.build(data);
      onReady?.();
    } catch {
      // Offline or missing city JSON: fail silently so the room & main tower still render.
    }
  }

  update(daylight: number) {
    const night = Math.pow(1 - THREE.MathUtils.clamp(daylight, 0, 1), 1.5);
    if (this.nightMat) {
      this.nightMat.opacity = night * 0.92;
      this.nightMat.visible = night > 0.02;
    }
    if (this.streetLightMat) {
      this.streetLightMat.opacity = night * 0.96;
      this.streetLightMat.visible = night > 0.02;
    }
  }

  dispose() {
    this.disposed = true;
    for (const g of this.geos) g.dispose();
    for (const m of this.mats) m.dispose();
    this.geos.length = 0;
    this.mats.length = 0;
  }

  private trackGeo<T extends THREE.BufferGeometry>(g: T): T {
    this.geos.push(g);
    return g;
  }

  private trackMat<T extends THREE.Material>(m: T): T {
    this.mats.push(m);
    return m;
  }

  private build(data: CityData) {
    const baseY = this.groundY;

    // 1. Buildings (1 merged draw call)
    const bldBuilder = createBuilder();
    const wallTmp = new THREE.Color();
    const roofTmp = new THREE.Color();
    const distCool = new THREE.Color('#8e97a3');
    const windowLightPoints: Array<[number, number, number]> = [];

    for (let i = 0; i < data.buildings.length; i++) {
      const bld = data.buildings[i];
      const baseCol = BUILDING_PALETTE[bld.c % BUILDING_PALETTE.length];
      // Subtle natural aerial perspective: gently desaturate & cool distant buildings
      // without washing them out into bright fog (actual brightness stays driven by sun/hemi)
      const dist = bld.p.length >= 2 ? Math.hypot(bld.p[0], bld.p[1]) : 0;
      const distFade = THREE.MathUtils.clamp((dist - 180) / 850, 0, 1);
      wallTmp.copy(baseCol).lerp(distCool, distFade * 0.38);
      roofTmp.copy(wallTmp).lerp(ROOF_BASE, 0.42);
      appendExtrudedBuilding(bldBuilder, bld, baseY, wallTmp, roofTmp);

      // Sparse night window glow blocks on buildings within 650 m
      if (bld.p.length >= 6 && bld.h >= 6.5) {
        const x0 = bld.p[0];
        const z0 = bld.p[1];
        const dist = Math.hypot(x0, z0);
        if (dist < 650 && (i % 3 === 0 || bld.h > 13)) {
          const floors = Math.max(1, Math.floor((bld.h - 2.5) / 3.2));
          const x1 = bld.p[2];
          const z1 = bld.p[3];
          const mx = (x0 + x1) * 0.5;
          const mz = (z0 + z1) * 0.5;
          const samples = Math.min(3, floors);
          for (let s = 0; s < samples; s++) {
            const fy = baseY + 2.5 + ((s + 0.5) / samples) * (bld.h - 3.5);
            windowLightPoints.push([mx, fy, mz]);
          }
        }
      }
    }

    if (bldBuilder.positions.length > 0) {
      const bldGeo = this.trackGeo(finalizeGeometry(bldBuilder));
      const bldMat = this.trackMat(
        stripInteriorLights(
          new THREE.MeshLambertMaterial({
            vertexColors: true,
            flatShading: true,
          }),
        ),
      );
      const bldMesh = new THREE.Mesh(bldGeo, bldMat);
      bldMesh.name = 'CityBuildings';
      this.root.add(bldMesh);
    }

    // 2. Roads + 200ft Radial Road median + Keelkattalai Flyover (1 merged draw call)
    const roadBuilder = createBuilder();
    const primaryCol = new THREE.Color('#34373c');
    const secondaryCol = new THREE.Color('#42454a');
    const residentialCol = new THREE.Color('#4f5154');
    const medianCol = new THREE.Color('#9a958b');
    const flyoverDeckCol = new THREE.Color('#44474d');
    const pierCol = new THREE.Color('#9d988e');
    const streetLightPoints: Array<[number, number, number]> = [];

    for (const rd of data.roads) {
      if (rd.k === 4) {
        // Sloped flyover approach ramp: smoothly connects ground road (baseY + 0.2) to deck (baseY + 6.2)
        appendSlopedRamp(roadBuilder, rd.p, rd.w, baseY + 0.2, baseY + 6.2, baseY, flyoverDeckCol, pierCol);
      } else if (rd.k === 3) {
        // Elevated flyover deck (Keelkattalai Flyover)
        const deckY = baseY + 6.2;
        appendRoadRibbon(roadBuilder, rd.p, rd.w, deckY, flyoverDeckCol, 1.1);
        // Support piers every ~28 m
        for (let i = 0; i + 2 < rd.p.length; i += 2) {
          const x0 = rd.p[i];
          const z0 = rd.p[i + 1];
          const x1 = rd.p[i + 2];
          const z1 = rd.p[i + 3];
          const len = Math.hypot(x1 - x0, z1 - z0);
          const count = Math.max(1, Math.floor(len / 28));
          for (let c = 0; c < count; c++) {
            const t = (c + 0.5) / count;
            const px = x0 + (x1 - x0) * t;
            const pz = z0 + (z1 - z0) * t;
            pushBox(roadBuilder, px - 1.2, baseY, pz - 1.2, px + 1.2, deckY - 1.0, pz + 1.2, pierCol, 0.72);
            streetLightPoints.push([px, deckY + 2.8, pz]);
          }
        }
      } else if (rd.k === 0) {
        // Primary arterial (200ft Radial Road, Mount-Medavakkam Road)
        appendRoadRibbon(roadBuilder, rd.p, rd.w, baseY + 0.2, primaryCol);
        appendRoadRibbon(roadBuilder, rd.p, 0.75, baseY + 0.42, medianCol, 0.22);
        // Streetlights along major arterials
        for (let i = 0; i + 2 < rd.p.length; i += 2) {
          const x0 = rd.p[i];
          const z0 = rd.p[i + 1];
          const x1 = rd.p[i + 2];
          const z1 = rd.p[i + 3];
          const len = Math.hypot(x1 - x0, z1 - z0);
          const count = Math.max(1, Math.floor(len / 42));
          for (let c = 0; c < count; c++) {
            const t = (c + 0.5) / count;
            streetLightPoints.push([x0 + (x1 - x0) * t, baseY + 6.5, z0 + (z1 - z0) * t]);
          }
        }
      } else if (rd.k === 1) {
        appendRoadRibbon(roadBuilder, rd.p, rd.w, baseY + 0.16, secondaryCol);
      } else {
        appendRoadRibbon(roadBuilder, rd.p, rd.w, baseY + 0.12, residentialCol);
      }
    }

    if (roadBuilder.positions.length > 0) {
      const roadGeo = this.trackGeo(finalizeGeometry(roadBuilder));
      const roadMat = this.trackMat(
        stripInteriorLights(
          new THREE.MeshLambertMaterial({
            vertexColors: true,
            flatShading: true,
          }),
        ),
      );
      const roadMesh = new THREE.Mesh(roadGeo, roadMat);
      roadMesh.name = 'CityRoads';
      this.root.add(roadMesh);
    }

    // 3. Water bodies (Kovilambakkam Lake, Keelkatalai Lake, ponds — 1 draw call)
    const waterBuilder = createBuilder();
    const waterCol = new THREE.Color('#3c5a6e');
    for (const poly of data.waters) {
      appendFlatPolygon(waterBuilder, poly, baseY + 0.09, waterCol);
    }
    if (waterBuilder.positions.length > 0) {
      const waterGeo = this.trackGeo(finalizeGeometry(waterBuilder));
      const waterMat = this.trackMat(
        stripInteriorLights(
          new THREE.MeshPhongMaterial({
            vertexColors: true,
            specular: '#7a98ab',
            shininess: 65,
          }),
        ),
      );
      const waterMesh = new THREE.Mesh(waterGeo, waterMat);
      waterMesh.name = 'CityWaters';
      this.root.add(waterMesh);
    }

    // 4. Parks & green patches (1 draw call)
    const greenBuilder = createBuilder();
    const greenCol = new THREE.Color('#385230');
    for (const poly of data.greens) {
      appendFlatPolygon(greenBuilder, poly, baseY + 0.07, greenCol);
    }
    if (greenBuilder.positions.length > 0) {
      const greenGeo = this.trackGeo(finalizeGeometry(greenBuilder));
      const greenMat = this.trackMat(
        stripInteriorLights(
          new THREE.MeshLambertMaterial({
            vertexColors: true,
          }),
        ),
      );
      const greenMesh = new THREE.Mesh(greenGeo, greenMat);
      greenMesh.name = 'CityGreens';
      this.root.add(greenMesh);
    }

    // 5. Blocky Minecraft-style roadside trees (2 InstancedMeshes)
    const treeCount = Math.floor(data.trees.length / 3);
    if (treeCount > 0) {
      const unitBox = this.trackGeo(new THREE.BoxGeometry(1, 1, 1));
      const trunkMat = this.trackMat(stripInteriorLights(new THREE.MeshLambertMaterial({ color: '#5c4734' })));
      const canopyMat = this.trackMat(stripInteriorLights(new THREE.MeshLambertMaterial({ color: '#ffffff' })));

      const trunks = new THREE.InstancedMesh(unitBox, trunkMat, treeCount);
      const canopies = new THREE.InstancedMesh(unitBox, canopyMat, treeCount);
      trunks.name = 'CityTreeTrunks';
      canopies.name = 'CityTreeCanopies';

      const dummy = new THREE.Object3D();
      const cA = new THREE.Color('#2f4c28');
      const cB = new THREE.Color('#446432');
      const tmpC = new THREE.Color();

      for (let i = 0; i < treeCount; i++) {
        const tx = data.trees[i * 3];
        const tz = data.trees[i * 3 + 1];
        const sc = data.trees[i * 3 + 2];

        const trunkH = 2.6 * sc;
        dummy.position.set(tx, baseY + trunkH * 0.5, tz);
        dummy.scale.set(0.65 * sc, trunkH, 0.65 * sc);
        dummy.updateMatrix();
        trunks.setMatrixAt(i, dummy.matrix);

        const canW = 3.6 * sc;
        const canH = 3.2 * sc;
        dummy.position.set(tx, baseY + trunkH + canH * 0.45, tz);
        dummy.scale.set(canW, canH, canW);
        dummy.updateMatrix();
        canopies.setMatrixAt(i, dummy.matrix);

        tmpC.copy(cA).lerp(cB, (i * 0.37) % 1);
        canopies.setColorAt(i, tmpC);
      }
      trunks.instanceMatrix.needsUpdate = true;
      canopies.instanceMatrix.needsUpdate = true;
      if (canopies.instanceColor) canopies.instanceColor.needsUpdate = true;
      this.root.add(trunks, canopies);
    }

    // 6. Night lights (city window dots + arterial streetlights — 2 InstancedMeshes)
    if (windowLightPoints.length > 0) {
      const unitBox = this.trackGeo(new THREE.BoxGeometry(1, 1, 1));
      this.nightMat = this.trackMat(
        new THREE.MeshBasicMaterial({
          color: '#ffd699',
          transparent: true,
          opacity: 0,
          depthWrite: false,
        }),
      );
      this.nightMat.visible = false;
      const winLights = new THREE.InstancedMesh(unitBox, this.nightMat, windowLightPoints.length);
      winLights.name = 'CityWindowLights';
      const dummy = new THREE.Object3D();
      for (let i = 0; i < windowLightPoints.length; i++) {
        const [x, y, z] = windowLightPoints[i];
        dummy.position.set(x, y, z);
        dummy.scale.set(1.6, 0.9, 1.6);
        dummy.updateMatrix();
        winLights.setMatrixAt(i, dummy.matrix);
      }
      winLights.instanceMatrix.needsUpdate = true;
      this.root.add(winLights);
    }

    if (streetLightPoints.length > 0) {
      const unitBox = this.trackGeo(new THREE.BoxGeometry(1, 1, 1));
      this.streetLightMat = this.trackMat(
        new THREE.MeshBasicMaterial({
          color: '#ffb75e',
          transparent: true,
          opacity: 0,
          depthWrite: false,
        }),
      );
      this.streetLightMat.visible = false;
      const lamps = new THREE.InstancedMesh(unitBox, this.streetLightMat, streetLightPoints.length);
      lamps.name = 'CityStreetLights';
      const dummy = new THREE.Object3D();
      for (let i = 0; i < streetLightPoints.length; i++) {
        const [x, y, z] = streetLightPoints[i];
        dummy.position.set(x, y, z);
        dummy.scale.set(1.1, 0.6, 1.1);
        dummy.updateMatrix();
        lamps.setMatrixAt(i, dummy.matrix);
      }
      lamps.instanceMatrix.needsUpdate = true;
      this.root.add(lamps);
    }

    // Render city after opaque room walls (renderOrder 0) so hardware Early-Z
    // discards pixels occluded by the room's interior walls.
    this.root.traverse((o) => {
      if ((o as THREE.Mesh).isMesh) o.renderOrder = 10;
    });
  }
}
