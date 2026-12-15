/**
 * Fetches OpenStreetMap data around Jones Blazia (12.94955° N, 80.19012° E)
 * and compiles a compact static JSON (`public/city-exterior.json`) in the
 * room's local meter coordinate system (+x East, -x West, -z North, +z South).
 *
 * Usage:
 *   npx tsx scripts/fetch-city.ts                  # fetches live from OSM API v0.6
 *   npx tsx scripts/fetch-city.ts /tmp/osm.json    # compiles from cached OSM JSON
 */
import fs from 'node:fs';
import path from 'node:path';

// Anchor: Bedroom 1 NW corner of Flat A1302, Jones Blazia, 200ft Radial Road, Kovilambakkam
const ANCHOR_LAT = 12.94955;
const ANCHOR_LON = 80.19012;

// ~1.1 km West, ~200 m East, ~850 m North/South
const BBOX = {
  minLat: 12.942,
  maxLat: 12.957,
  minLon: 80.18,
  maxLon: 80.192,
};

const METERS_PER_DEG_LAT = 111320;
const METERS_PER_DEG_LON = 111320 * Math.cos((ANCHOR_LAT * Math.PI) / 180);

// Exclude Jones Blazia Block A's own handcrafted tower footprint in exterior.ts
const OWN_BLOCK_BOUNDS = { x0: -5, x1: 24, z0: -15, z1: 40 };

interface OsmNode {
  type: 'node';
  id: number;
  lat: number;
  lon: number;
}

interface OsmWay {
  type: 'way';
  id: number;
  nodes: number[];
  tags?: Record<string, string>;
}

interface OsmRelation {
  type: 'relation';
  id: number;
  members: Array<{ type: string; ref: number; role: string }>;
  tags?: Record<string, string>;
}

interface OsmResponse {
  elements: Array<OsmNode | OsmWay | OsmRelation>;
}

export interface CityBuilding {
  /** Flat [x0, z0, x1, z1, ...] footprint in meters (CCW or CW, unclosed). */
  p: number[];
  /** Extrusion height in meters. */
  h: number;
  /** Palette index (0..7). */
  c: number;
  /** Roof detail level: 0 = flat, 1 = parapet + box, 2 = parapet + box + tank. */
  r: number;
}

export interface CityRoad {
  /** Flat [x0, z0, x1, z1, ...] polyline in meters. */
  p: number[];
  /** Half-width in meters. */
  w: number;
  /** Kind: 0 = primary/arterial, 1 = secondary/tertiary, 2 = residential/service, 3 = flyover/bridge. */
  k: number;
}

export interface CityData {
  anchor: { lat: number; lon: number };
  buildings: CityBuilding[];
  roads: CityRoad[];
  waters: number[][];
  greens: number[][];
  /** Flat [x, z, scale, ...] for blocky trees. */
  trees: number[];
}

function round1(v: number): number {
  return Math.round(v * 10) / 10;
}

function hash01(seed: number): number {
  const s = Math.sin(seed * 127.1 + 311.7) * 43758.5453123;
  return s - Math.floor(s);
}

function toXZ(lat: number, lon: number): [number, number] {
  const x = (lon - ANCHOR_LON) * METERS_PER_DEG_LON;
  const z = (ANCHOR_LAT - lat) * METERS_PER_DEG_LAT;
  return [x, z];
}

function polygonArea(pts: Array<[number, number]>): number {
  let sum = 0;
  for (let i = 0; i < pts.length; i++) {
    const [x1, z1] = pts[i];
    const [x2, z2] = pts[(i + 1) % pts.length];
    sum += x1 * z2 - x2 * z1;
  }
  return Math.abs(sum) * 0.5;
}

function simplifyRing(pts: Array<[number, number]>, minSeg = 0.8): Array<[number, number]> {
  if (pts.length <= 4) return pts;
  const out: Array<[number, number]> = [pts[0]];
  for (let i = 1; i < pts.length; i++) {
    const prev = out[out.length - 1];
    const cur = pts[i];
    if (Math.hypot(cur[0] - prev[0], cur[1] - prev[1]) >= minSeg) {
      out.push(cur);
    }
  }
  if (out.length > 2) {
    const first = out[0];
    const last = out[out.length - 1];
    if (Math.hypot(last[0] - first[0], last[1] - first[1]) < minSeg) {
      out.pop();
    }
  }
  return out;
}

function flatten(pts: Array<[number, number]>): number[] {
  const arr: number[] = [];
  for (const [x, z] of pts) {
    arr.push(round1(x), round1(z));
  }
  return arr;
}

/** Stitch outer way chains of an OSM multipolygon relation into closed rings. */
function stitchOuterRings(
  rel: OsmRelation,
  waysById: Map<number, OsmWay>,
  nodesById: Map<number, [number, number]>,
): Array<Array<[number, number]>> {
  const segments: number[][] = [];
  for (const m of rel.members) {
    if (m.type !== 'way' || (m.role !== 'outer' && m.role !== '')) continue;
    const w = waysById.get(m.ref);
    if (w && w.nodes.length >= 2) segments.push([...w.nodes]);
  }

  const rings: Array<Array<[number, number]>> = [];
  const used = new Array(segments.length).fill(false);

  for (let i = 0; i < segments.length; i++) {
    if (used[i]) continue;
    used[i] = true;
    const chain = [...segments[i]];
    let progressed = true;
    while (progressed && chain[0] !== chain[chain.length - 1]) {
      progressed = false;
      const tail = chain[chain.length - 1];
      for (let j = 0; j < segments.length; j++) {
        if (used[j]) continue;
        const seg = segments[j];
        if (seg[0] === tail) {
          chain.push(...seg.slice(1));
          used[j] = true;
          progressed = true;
          break;
        } else if (seg[seg.length - 1] === tail) {
          chain.push(...seg.slice(0, -1).reverse());
          used[j] = true;
          progressed = true;
          break;
        }
      }
    }
    if (chain.length >= 4 && chain[0] === chain[chain.length - 1]) {
      chain.pop();
      const pts: Array<[number, number]> = [];
      for (const nid of chain) {
        const p = nodesById.get(nid);
        if (p) pts.push(p);
      }
      if (pts.length >= 3) rings.push(pts);
    }
  }
  return rings;
}

function estimateHeight(
  id: number,
  area: number,
  tags: Record<string, string>,
  cx: number,
  cz: number,
): number {
  if (tags.height) {
    const parsed = parseFloat(tags.height);
    if (Number.isFinite(parsed) && parsed >= 2.5 && parsed <= 120) return round1(parsed);
  }
  if (tags['building:levels']) {
    const levels = parseFloat(tags['building:levels']);
    if (Number.isFinite(levels) && levels >= 1 && levels <= 40) return round1(levels * 3.1 + 1.0);
  }

  const r = hash01(id * 0.137 + 11.3);
  const btype = (tags.building ?? '').toLowerCase();
  const amenity = (tags.amenity ?? '').toLowerCase();

  // Near 200ft Radial Road (z ~ 85) or Medavakkam Main Road (x ~ -470) tends to have taller commercial/apartments
  const nearRadial = Math.abs(cz - 88) < 75 && cx > -600 && cx < 120;
  const nearMedavakkam = Math.abs(cx + 470) < 60;

  if (btype === 'apartments' || amenity === 'hospital') {
    return round1(14 + r * 14); // 5-9 floors
  }
  if (btype === 'commercial' || btype === 'retail' || btype === 'office' || btype === 'hotel') {
    return round1(10 + r * 10); // 3-6 floors
  }
  if (btype === 'school' || btype === 'college' || btype === 'public') {
    return round1(9 + r * 5);
  }
  if (btype === 'industrial' || btype === 'warehouse') {
    return round1(7 + r * 4);
  }
  if (btype === 'shed' || btype === 'garage' || btype === 'hut' || area < 35) {
    return round1(3.4 + r * 1.4);
  }

  // Footprint-area heuristic tuned for South Chennai (Kovilambakkam / Keelkattalai)
  let base: number;
  if (area > 1200) {
    base = 16 + r * 15; // Large apartment / commercial block (5-10 floors)
  } else if (area > 550) {
    base = 11 + r * 9; // Mid-rise apartment / complex (4-6 floors)
  } else if (area > 220) {
    base = 8.5 + r * 5.5; // 3-4 floor residential / small apartment
  } else if (area > 95) {
    base = 6.5 + r * 4.5; // 2-3 floor house
  } else {
    base = 4.2 + r * 3.8; // 1-2 floor house
  }

  if ((nearRadial || nearMedavakkam) && area > 140) {
    base += 3.0 + r * 3.5;
  }
  return round1(base);
}

function classifyRoad(tags: Record<string, string>): { w: number; k: number } | null {
  const hw = tags.highway;
  if (!hw) return null;
  const isFlyover =
    tags.bridge === 'yes' ||
    tags.layer === '1' ||
    (tags.name != null && tags.name.toLowerCase().includes('flyover'));

  if (isFlyover && (hw === 'primary' || hw === 'trunk' || hw === 'secondary')) {
    return { w: 7.5, k: 3 };
  }
  switch (hw) {
    case 'motorway':
    case 'trunk':
    case 'primary':
    case 'primary_link':
      return { w: 8.5, k: 0 };
    case 'secondary':
    case 'secondary_link':
      return { w: 6.0, k: 1 };
    case 'tertiary':
    case 'tertiary_link':
      return { w: 4.5, k: 1 };
    case 'residential':
    case 'unclassified':
    case 'living_street':
      return { w: 3.1, k: 2 };
    case 'service':
      return { w: 2.1, k: 2 };
    default:
      return null;
  }
}

async function loadOsm(inputPath?: string): Promise<OsmResponse> {
  if (inputPath) {
    console.log(`Reading cached OSM JSON from ${inputPath}...`);
    return JSON.parse(fs.readFileSync(inputPath, 'utf8')) as OsmResponse;
  }
  const url = `https://api.openstreetmap.org/api/0.6/map?bbox=${BBOX.minLon},${BBOX.minLat},${BBOX.maxLon},${BBOX.maxLat}`;
  console.log(`Fetching OSM data from ${url}...`);
  const res = await fetch(url, {
    headers: {
      'User-Agent': 'website-cicd-city-builder/1.0',
      Accept: 'application/json',
    },
  });
  if (!res.ok) {
    throw new Error(`OSM API returned ${res.status} ${res.statusText}`);
  }
  return (await res.json()) as OsmResponse;
}

async function main() {
  const inputPath = process.argv[2];
  const osm = await loadOsm(inputPath);

  const nodesById = new Map<number, [number, number]>();
  const waysById = new Map<number, OsmWay>();
  const ways: OsmWay[] = [];
  const relations: OsmRelation[] = [];

  for (const el of osm.elements) {
    if (el.type === 'node') {
      nodesById.set(el.id, toXZ(el.lat, el.lon));
    } else if (el.type === 'way') {
      waysById.set(el.id, el);
      ways.push(el);
    } else if (el.type === 'relation') {
      relations.push(el);
    }
  }

  const buildings: CityBuilding[] = [];
  const roads: CityRoad[] = [];
  const waters: number[][] = [];
  const greens: number[][] = [];

  const pushBuilding = (id: number, rawPts: Array<[number, number]>, tags: Record<string, string>) => {
    const pts = simplifyRing(rawPts, 0.7);
    if (pts.length < 3) return;
    const area = polygonArea(pts);
    if (area < 14) return;

    let sx = 0;
    let sz = 0;
    for (const [x, z] of pts) {
      sx += x;
      sz += z;
    }
    const cx = sx / pts.length;
    const cz = sz / pts.length;

    // Skip anything overlapping our handcrafted Block A tower
    if (
      cx > OWN_BLOCK_BOUNDS.x0 &&
      cx < OWN_BLOCK_BOUNDS.x1 &&
      cz > OWN_BLOCK_BOUNDS.z0 &&
      cz < OWN_BLOCK_BOUNDS.z1
    ) {
      return;
    }

    // Keep mostly West/SW/NW visible area + modest East buffer
    if (cx > 180 || cx < -1120 || Math.abs(cz) > 880) return;

    const h = estimateHeight(id, area, tags, cx, cz);
    const dist = Math.hypot(cx, cz);
    const c = Math.floor(hash01(id * 0.71 + 3.1) * 8);
    let r = 0;
    if (dist < 420 && area > 55 && h >= 6) {
      r = hash01(id * 1.37 + 9.2) > 0.45 ? 2 : 1;
    } else if (dist < 650 && area > 120) {
      r = 1;
    }

    buildings.push({ p: flatten(pts), h, c, r });
  };

  for (const w of ways) {
    const tags = w.tags;
    if (!tags) continue;

    if (tags.building && tags.building !== 'no') {
      const pts: Array<[number, number]> = [];
      const nCount = w.nodes[0] === w.nodes[w.nodes.length - 1] ? w.nodes.length - 1 : w.nodes.length;
      for (let i = 0; i < nCount; i++) {
        const p = nodesById.get(w.nodes[i]);
        if (p) pts.push(p);
      }
      pushBuilding(w.id, pts, tags);
      continue;
    }

    if (tags.highway) {
      const cls = classifyRoad(tags);
      if (!cls) continue;
      const pts: Array<[number, number]> = [];
      for (const nid of w.nodes) {
        const p = nodesById.get(nid);
        if (p) pts.push(p);
      }
      if (pts.length < 2) continue;
      // Clip roads that are completely East of our view
      if (pts.every(([x]) => x > 220)) continue;
      roads.push({ p: flatten(pts), w: cls.w, k: cls.k });
      continue;
    }

    if (tags.natural === 'water' || tags.water) {
      const pts: Array<[number, number]> = [];
      const nCount = w.nodes[0] === w.nodes[w.nodes.length - 1] ? w.nodes.length - 1 : w.nodes.length;
      for (let i = 0; i < nCount; i++) {
        const p = nodesById.get(w.nodes[i]);
        if (p) pts.push(p);
      }
      const simp = simplifyRing(pts, 2.5);
      if (simp.length >= 3 && polygonArea(simp) > 100) {
        waters.push(flatten(simp));
      }
      continue;
    }

    if (
      tags.leisure === 'park' ||
      tags.landuse === 'grass' ||
      tags.landuse === 'meadow' ||
      tags.landuse === 'recreation_ground' ||
      tags.natural === 'wood' ||
      tags.natural === 'scrub'
    ) {
      const pts: Array<[number, number]> = [];
      const nCount = w.nodes[0] === w.nodes[w.nodes.length - 1] ? w.nodes.length - 1 : w.nodes.length;
      for (let i = 0; i < nCount; i++) {
        const p = nodesById.get(w.nodes[i]);
        if (p) pts.push(p);
      }
      const simp = simplifyRing(pts, 2.5);
      if (simp.length >= 3 && polygonArea(simp) > 80) {
        greens.push(flatten(simp));
      }
    }
  }

  for (const rel of relations) {
    const tags = rel.tags;
    if (!tags || tags.type !== 'multipolygon') continue;
    const rings = stitchOuterRings(rel, waysById, nodesById);
    if (tags.building && tags.building !== 'no') {
      for (const ring of rings) pushBuilding(rel.id, ring, tags);
    } else if (tags.natural === 'water' || tags.water) {
      for (const ring of rings) {
        const simp = simplifyRing(ring, 3.0);
        if (simp.length >= 3 && polygonArea(simp) > 150) waters.push(flatten(simp));
      }
    } else if (tags.leisure === 'park' || tags.landuse === 'grass' || tags.natural === 'wood') {
      for (const ring of rings) {
        const simp = simplifyRing(ring, 3.0);
        if (simp.length >= 3 && polygonArea(simp) > 100) greens.push(flatten(simp));
      }
    }
  }

  // Generate deterministic roadside & open-plot blocky trees along primary/secondary roads
  // (keeping clear of buildings via a simple coarse grid occupancy check)
  const occupied = new Set<string>();
  const markCell = (x: number, z: number, pad = 1) => {
    const gx = Math.floor(x / 8);
    const gz = Math.floor(z / 8);
    for (let dx = -pad; dx <= pad; dx++) {
      for (let dz = -pad; dz <= pad; dz++) {
        occupied.add(`${gx + dx},${gz + dz}`);
      }
    }
  };
  for (const b of buildings) {
    for (let i = 0; i < b.p.length; i += 2) {
      markCell(b.p[i], b.p[i + 1], 1);
    }
  }

  const trees: number[] = [];
  let treeSeed = 1;
  for (const rd of roads) {
    if (rd.k === 3) continue; // no trees on elevated flyover
    const spacing = rd.k === 0 ? 22 : rd.k === 1 ? 28 : 42;
    for (let i = 0; i + 2 < rd.p.length; i += 2) {
      const x0 = rd.p[i];
      const z0 = rd.p[i + 1];
      const x1 = rd.p[i + 2];
      const z1 = rd.p[i + 3];
      const segLen = Math.hypot(x1 - x0, z1 - z0);
      if (segLen < 8) continue;
      const nx = -(z1 - z0) / segLen;
      const nz = (x1 - x0) / segLen;
      const steps = Math.max(1, Math.floor(segLen / spacing));
      for (let s = 0; s < steps; s++) {
        treeSeed++;
        const t = (s + 0.5) / steps;
        const side = hash01(treeSeed * 3.1) > 0.5 ? 1 : -1;
        const offset = rd.w + 3.5 + hash01(treeSeed * 7.3) * 3.0;
        const tx = x0 + (x1 - x0) * t + nx * offset * side;
        const tz = z0 + (z1 - z0) * t + nz * offset * side;
        if (tx > 80 || tx < -980 || Math.abs(tz) > 780) continue;
        if (Math.hypot(tx, tz) < 38) continue; // keep immediate compound clean
        const key = `${Math.floor(tx / 8)},${Math.floor(tz / 8)}`;
        if (occupied.has(key)) continue;
        occupied.add(key);
        const scale = round1(0.8 + hash01(treeSeed * 11.9) * 0.7);
        trees.push(round1(tx), round1(tz), scale);
      }
    }
  }

  const out: CityData = {
    anchor: { lat: ANCHOR_LAT, lon: ANCHOR_LON },
    buildings,
    roads,
    waters,
    greens,
    trees,
  };

  const outPath = path.resolve(process.cwd(), 'public/city-exterior.json');
  fs.mkdirSync(path.dirname(outPath), { recursive: true });
  fs.writeFileSync(outPath, JSON.stringify(out));
  const kb = (fs.statSync(outPath).size / 1024).toFixed(1);
  console.log(
    `Wrote ${outPath} (${kb} KB): ${buildings.length} buildings, ${roads.length} roads, ${waters.length} waters, ${greens.length} greens, ${trees.length / 3} trees.`,
  );
}

main().catch((err) => {
  console.error(err);
  process.exit(1);
});
