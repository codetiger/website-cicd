/**
 * Compiles a compact static city exterior JSON (`public/city-exterior.json`)
 * in the room's local meter coordinate system (+x East, -x West, -z North, +z South)
 * anchored at Bedroom 1 NW corner of Flat A1302, Jones Blazia (12.94955° N, 80.19012° E).
 *
 * Data sources:
 *   - Buildings: Overture Maps GeoJSON (Microsoft ML + Google Open Buildings + OSM)
 *     when `--overture <path>` is passed (falls back to OSM buildings otherwise).
 *   - Roads, flyover, lakes, parks: OpenStreetMap API v0.6 (or `--osm <path>`).
 *
 * Usage:
 *   npx tsx scripts/fetch-city.ts --osm /tmp/osm_jones.json --overture /tmp/overture_buildings.geojson
 *   npx tsx scripts/fetch-city.ts   # fetches live OSM (buildings + roads + water)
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

/**
 * Height & color overrides for prominent foreground landmarks whose exact floor
 * counts are known but untagged in OSM/Overture.
 */
interface LandmarkOverride {
  label: string;
  cx: number;
  cz: number;
  radius: number;
  minArea?: number;
  height: number;
  colorIndex?: number;
}

const LANDMARK_OVERRIDES: LandmarkOverride[] = [
  {
    // Kauvery Hospital (200ft Radial Road, Kovilambakkam) — Ground + 12 floors, opposite Radial Road (visible through W2)
    label: 'Kauvery Hospital',
    cx: -46,
    cz: 154,
    radius: 30,
    minArea: 600,
    height: 42.0,
    colorIndex: 6, // crisp blue-grey / white hospital facade
  },
  {
    // Tall residential tower due West along Radial Road corridor (DRA 90 Degrees — Stilt + 11 floors, visible through W1)
    label: 'DRA 90 Degrees',
    cx: -195,
    cz: -3,
    radius: 35,
    minArea: 500,
    height: 36.5,
    colorIndex: 4, // clean off-white / modern facade
  },
];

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

interface GeoJsonFeature {
  type: 'Feature';
  id?: string | number;
  properties?: {
    height?: number | null;
    num_floors?: number | null;
    class?: string | null;
    subtype?: string | null;
    names?: { primary?: string | null } | null;
  };
  geometry:
    | { type: 'Polygon'; coordinates: number[][][] }
    | { type: 'MultiPolygon'; coordinates: number[][][][] };
}

interface GeoJsonCollection {
  type: 'FeatureCollection';
  features: GeoJsonFeature[];
}

export interface CityBuilding {
  /** Flat [x0, z0, x1, z1, ...] footprint in meters (unclosed). */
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
  /** Kind: 0 = primary/arterial, 1 = secondary/tertiary, 2 = residential/service, 3 = flyover deck, 4 = flyover ramp (ground->deck). */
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
  seed: number,
  area: number,
  btype: string,
  cx: number,
  cz: number,
  explicitHeight?: number | null,
  explicitFloors?: number | null,
): number {
  if (explicitHeight != null && Number.isFinite(explicitHeight) && explicitHeight >= 2.5 && explicitHeight <= 120) {
    return round1(explicitHeight);
  }
  if (explicitFloors != null && Number.isFinite(explicitFloors) && explicitFloors >= 1 && explicitFloors <= 40) {
    return round1(explicitFloors * 3.1 + 1.0);
  }

  const r = hash01(seed * 0.137 + 11.3);
  const t = btype.toLowerCase();

  // Near 200ft Radial Road (z ~ 88) or Medavakkam Main Road (x ~ -470) tends to have taller commercial/apartments
  const nearRadial = Math.abs(cz - 88) < 75 && cx > -600 && cx < 120;
  const nearMedavakkam = Math.abs(cx + 470) < 60;

  if (t === 'apartments' || t === 'hospital') return round1(15 + r * 14);
  if (t === 'commercial' || t === 'retail' || t === 'office' || t === 'hotel') return round1(10 + r * 10);
  if (t === 'school' || t === 'college' || t === 'public') return round1(9 + r * 5);
  if (t === 'industrial' || t === 'warehouse') return round1(7 + r * 4);
  if (t === 'shed' || t === 'garage' || t === 'hut' || area < 35) return round1(3.4 + r * 1.4);

  let base: number;
  if (area > 1200) base = 16 + r * 15;
  else if (area > 550) base = 11 + r * 9;
  else if (area > 220) base = 8.5 + r * 5.5;
  else if (area > 95) base = 6.5 + r * 4.5;
  else base = 4.2 + r * 3.8;

  if ((nearRadial || nearMedavakkam) && area > 140) {
    base += 3.0 + r * 3.5;
  }
  return round1(base);
}

function classifyRoad(tags: Record<string, string>): { w: number; k: number } | null {
  const hw = tags.highway;
  if (!hw) return null;
  const isNamedFlyover = tags.name != null && tags.name.toLowerCase().includes('flyover');
  if (isNamedFlyover && (hw === 'primary' || hw === 'trunk' || hw === 'secondary')) {
    // Elevated deck has bridge=yes / layer=1; approach ramps connect ground to deck
    const isDeck = tags.bridge === 'yes' || tags.layer === '1';
    return { w: 7.5, k: isDeck ? 3 : 4 };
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

function parseArgs(): { osmPath?: string; overturePath?: string } {
  const args = process.argv.slice(2);
  let osmPath: string | undefined;
  let overturePath: string | undefined;
  for (let i = 0; i < args.length; i++) {
    if (args[i] === '--osm' && args[i + 1]) osmPath = args[++i];
    else if (args[i] === '--overture' && args[i + 1]) overturePath = args[++i];
    else if (!args[i].startsWith('--') && !osmPath) osmPath = args[i];
  }
  return { osmPath, overturePath };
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
  if (!res.ok) throw new Error(`OSM API returned ${res.status} ${res.statusText}`);
  return (await res.json()) as OsmResponse;
}

async function main() {
  const { osmPath, overturePath } = parseArgs();
  const osm = await loadOsm(osmPath);

  const nodesById = new Map<number, [number, number]>();
  const waysById = new Map<number, OsmWay>();
  const ways: OsmWay[] = [];
  const relations: OsmRelation[] = [];

  for (const el of osm.elements) {
    if (el.type === 'node') nodesById.set(el.id, toXZ(el.lat, el.lon));
    else if (el.type === 'way') {
      waysById.set(el.id, el);
      ways.push(el);
    } else if (el.type === 'relation') relations.push(el);
  }

  const buildings: CityBuilding[] = [];
  const roads: CityRoad[] = [];
  const waters: number[][] = [];
  const greens: number[][] = [];

  const pushBuilding = (
    seed: number,
    rawPts: Array<[number, number]>,
    btype: string,
    explicitH?: number | null,
    explicitFloors?: number | null,
  ) => {
    const pts = simplifyRing(rawPts, 0.75);
    if (pts.length < 3) return;
    const area = polygonArea(pts);
    if (area < 16) return;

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

    // Keep West/SW/NW visible area + modest East buffer
    if (cx > 180 || cx < -1120 || Math.abs(cz) > 880) return;

    let h = estimateHeight(seed, area, btype, cx, cz, explicitH, explicitFloors);
    let c = Math.floor(hash01(seed * 0.71 + 3.1) * 8);

    // Apply foreground landmark height/color overrides
    for (const lm of LANDMARK_OVERRIDES) {
      if (Math.hypot(cx - lm.cx, cz - lm.cz) <= lm.radius && area >= (lm.minArea ?? 0)) {
        h = lm.height;
        if (lm.colorIndex != null) c = lm.colorIndex;
        console.log(`  Matched landmark override "${lm.label}" at (${round1(cx)}, ${round1(cz)}), area=${Math.round(area)}m² -> h=${h}m`);
        break;
      }
    }

    const dist = Math.hypot(cx, cz);
    let r = 0;
    if (dist < 420 && area > 55 && h >= 6) {
      r = hash01(seed * 1.37 + 9.2) > 0.45 ? 2 : 1;
    } else if (dist < 650 && area > 120) {
      r = 1;
    }

    buildings.push({ p: flatten(pts), h, c, r });
  };

  // Prefer Overture Maps buildings (Microsoft ML + Google Open Buildings + OSM) when provided
  if (overturePath) {
    console.log(`Reading Overture Maps buildings from ${overturePath}...`);
    const gj = JSON.parse(fs.readFileSync(overturePath, 'utf8')) as GeoJsonCollection;
    let idx = 1;
    for (const feat of gj.features) {
      const props = feat.properties ?? {};
      const btype = props.class ?? props.subtype ?? '';
      const rings: number[][][] =
        feat.geometry.type === 'Polygon'
          ? [feat.geometry.coordinates[0]]
          : feat.geometry.type === 'MultiPolygon'
            ? feat.geometry.coordinates.map((poly) => poly[0])
            : [];
      for (const ring of rings) {
        if (!ring || ring.length < 4) continue;
        const pts: Array<[number, number]> = [];
        for (let i = 0; i < ring.length - 1; i++) {
          const [lon, lat] = ring[i];
          pts.push(toXZ(lat, lon));
        }
        pushBuilding(idx++, pts, btype, props.height, props.num_floors);
      }
    }
  }

  // Extract roads, waters, greens (and buildings if no Overture file was provided) from OSM
  for (const w of ways) {
    const tags = w.tags;
    if (!tags) continue;

    if (!overturePath && tags.building && tags.building !== 'no') {
      const pts: Array<[number, number]> = [];
      const nCount = w.nodes[0] === w.nodes[w.nodes.length - 1] ? w.nodes.length - 1 : w.nodes.length;
      for (let i = 0; i < nCount; i++) {
        const p = nodesById.get(w.nodes[i]);
        if (p) pts.push(p);
      }
      const explicitH = tags.height ? parseFloat(tags.height) : null;
      const explicitF = tags['building:levels'] ? parseFloat(tags['building:levels']) : null;
      pushBuilding(w.id, pts, tags.amenity ?? tags.building, explicitH, explicitF);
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
      if (simp.length >= 3 && polygonArea(simp) > 100) waters.push(flatten(simp));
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
      if (simp.length >= 3 && polygonArea(simp) > 80) greens.push(flatten(simp));
    }
  }

  for (const rel of relations) {
    const tags = rel.tags;
    if (!tags || tags.type !== 'multipolygon') continue;
    const rings = stitchOuterRings(rel, waysById, nodesById);
    if (!overturePath && tags.building && tags.building !== 'no') {
      for (const ring of rings) pushBuilding(rel.id, ring, tags.building);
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

  // Orient every flyover ramp (k === 4) so vertex 0 is the ground end and the last vertex is the elevated deck end
  const deckEndpoints: Array<[number, number]> = [];
  for (const rd of roads) {
    if (rd.k === 3 && rd.p.length >= 4) {
      deckEndpoints.push([rd.p[0], rd.p[1]], [rd.p[rd.p.length - 2], rd.p[rd.p.length - 1]]);
    }
  }
  const distToDeck = (x: number, z: number) => {
    let best = Infinity;
    for (const [dx, dz] of deckEndpoints) {
      const d = Math.hypot(x - dx, z - dz);
      if (d < best) best = d;
    }
    return best;
  };
  for (const rd of roads) {
    if (rd.k !== 4 || rd.p.length < 4) continue;
    const dStart = distToDeck(rd.p[0], rd.p[1]);
    const dEnd = distToDeck(rd.p[rd.p.length - 2], rd.p[rd.p.length - 1]);
    if (dStart < dEnd) {
      // Currently starts at deck -> reverse so it runs ground -> deck
      const rev: number[] = [];
      for (let i = rd.p.length - 2; i >= 0; i -= 2) {
        rev.push(rd.p[i], rd.p[i + 1]);
      }
      rd.p = rev;
    }
  }

  // Deterministic roadside blocky trees avoiding building footprints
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
    if (rd.k === 3) continue;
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
        if (Math.hypot(tx, tz) < 38) continue;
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
