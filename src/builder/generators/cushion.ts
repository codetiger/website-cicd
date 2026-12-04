import * as THREE from 'three';
import type { GeneratorCtx } from './types';
import { named, p } from './types';

/**
 * Upholstered panel cushion: a smooth pillowed rectangle bulging out to `d`
 * along +z with a uniform physical edge rounding on all four sides and exact
 * shared-vertex smooth normals (no polar pinch or corner clumping).
 *
 * Params: w, h (outline), d (bulge at the centre), bevel (edge curve width in metres).
 * Optional cutout (e.g. for a switchboard set into the cushion): holeW, holeH (size),
 * holeX, holeY (its centre: x from the cushion's centre line, y from its bottom) and
 * holeBevel (how far out from the hole the upholstery rolls back up to full height).
 * Inside the cutout the cushion lies flat on its back (z = 0).
 * Frame: origin at the bottom-centre of the back; the cushion faces +z.
 */
export function cushion({ params, materials }: GeneratorCtx): THREE.Object3D {
  const w = p(params, 'w', 0.4);
  const h = p(params, 'h', 0.5);
  const d = p(params, 'd', 0.07);
  // Physical rounding width along the perimeter (uniform in metres on all 4 sides).
  const rim = Math.min(w * 0.42, h * 0.42, p(params, 'bevel', Math.max(0.035, d * 0.9)));

  const holeW = p(params, 'holeW', 0);
  const holeH = p(params, 'holeH', 0);
  const hole = holeW > 0 && holeH > 0;
  const hx = p(params, 'holeX', 0);
  const hy = p(params, 'holeY', h / 2);
  const hBevel = Math.max(1e-4, p(params, 'holeBevel', 0.025));
  const hx0 = hx - holeW / 2, hx1 = hx + holeW / 2;
  const hy0 = hy - holeH / 2, hy1 = hy + holeH / 2;

  // Cosine-clustered coordinates in [-1, 1] put extra triangles along the curved rim;
  // a cutout adds lines clustered along its edges, where its bevel is steepest.
  const coords = (n: number, size: number, lo: number, hi: number, toUnit: (m: number) => number) => {
    const out: number[] = [];
    for (let i = 0; i <= n; i++) out.push(-Math.cos((i / n) * Math.PI));
    if (hole) {
      const steps = 10;
      for (let k = 0; k <= steps; k++) {
        const t = (k / steps) ** 2 * hBevel;
        out.push(toUnit(lo - t), toUnit(hi + t));
      }
    }
    const eps = 1e-4 / size;
    return Float32Array.from(
      out
        .filter((c) => c >= -1 && c <= 1)
        .sort((a, b) => a - b)
        .filter((c, i, a) => i === 0 || c - a[i - 1] > eps),
    );
  };
  const uCoords = coords(36, w, hx0, hx1, (x) => x / (w * 0.5));
  const vCoords = coords(48, h, hy0, hy1, (y) => (y / h) * 2 - 1);
  const segX = uCoords.length - 1;
  const segY = vCoords.length - 1;
  const cols = segX + 1;
  const rows = segY + 1;

  // 0 inside the cutout, rising to 1 at holeBevel out from it (rounded at the corners).
  const holeProfile = (x: number, y: number) => {
    if (!hole) return 1;
    const dx = Math.max(hx0 - x, 0, x - hx1);
    const dy = Math.max(hy0 - y, 0, y - hy1);
    const t = Math.min(1, Math.hypot(dx, dy) / hBevel);
    return Math.pow(Math.sin(t * Math.PI * 0.5), 0.72);
  };

  const pos = new Float32Array(cols * rows * 3);
  const uv = new Float32Array(cols * rows * 2);

  // C2-smooth pillow profile: vertical tangent at the edge and zero curvature
  // discontinuity where the rounded rim meets the face (eliminates rim highlight bands).
  const edgeProfile = (distFromEdge: number) => {
    const t = Math.min(1, Math.max(0, distFromEdge / rim));
    return Math.pow(Math.sin(t * Math.PI * 0.5), 0.72);
  };

  let pOff = 0;
  let uvOff = 0;
  for (let j = 0; j <= segY; j++) {
    const v = vCoords[j]; // -1..1
    const y = (v * 0.5 + 0.5) * h;
    const distY = (1 - Math.abs(v)) * (h * 0.5);
    const py = edgeProfile(distY);
    const crownY = 1 - 0.12 * v * v;

    for (let i = 0; i <= segX; i++) {
      const u = uCoords[i]; // -1..1
      const x = u * (w * 0.5);
      const distX = (1 - Math.abs(u)) * (w * 0.5);
      const px = edgeProfile(distX);
      const crownX = 1 - 0.14 * u * u;

      const z = d * px * py * crownX * crownY * holeProfile(x, y);
      pos[pOff++] = x;
      pos[pOff++] = y;
      pos[pOff++] = z;
      uv[uvOff++] = x;
      uv[uvOff++] = y;
    }
  }

  const idx: number[] = [];
  for (let j = 0; j < segY; j++) {
    for (let i = 0; i < segX; i++) {
      const a = j * cols + i;
      const b = a + 1;
      const c = a + cols;
      const e = c + 1;
      idx.push(a, b, c, b, e, c);
    }
  }

  const geo = new THREE.BufferGeometry();
  geo.setAttribute('position', new THREE.BufferAttribute(pos, 3));
  geo.setAttribute('uv', new THREE.BufferAttribute(uv, 2));
  geo.setIndex(idx);
  geo.computeVertexNormals();

  const mat = named(materials, 'velvet', { base: '#3e2a20', rough: 0.85, sheen: 1, sheenColor: '#8a6a52' });
  const mesh = new THREE.Mesh(geo, mat);
  mesh.castShadow = true;
  mesh.receiveShadow = true;
  return mesh;
}
