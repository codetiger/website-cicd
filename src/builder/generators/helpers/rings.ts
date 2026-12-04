import * as THREE from 'three';

/**
 * Ring lofting for closed sculpted solids (chair seat, base legs, frame rails,
 * curved plates). A shape is a list of rings with the same number of points;
 * consecutive rings are joined into quads. Rings may collapse to a point (poles).
 */

export type Cap = 'none' | 'fan' | 'strip';

/** sign(c)|c|^e: superellipse helper. */
export const spow = (c: number, e: number) => Math.sign(c) * Math.pow(Math.abs(c), e);

/** How far a rounded corner of radius r pulls a straight edge in, at distance d from the end. */
export const cornerInset = (d: number, r: number) => (d >= r ? 0 : r - Math.sqrt(Math.max(0, r * r - (r - d) * (r - d))));

/** n + 1 values from a to b, clustered towards both ends (resolves rounded corners). */
export function clustered(n: number, a = 0, b = 1) {
  return Array.from({ length: n + 1 }, (_, i) => a + (b - a) * (0.5 - 0.5 * Math.cos((Math.PI * i) / n)));
}

/** Rounded-rectangle (squircle) ring of m points: half sizes a, b, exponent e (1 = ellipse, small = boxy). */
export function squircle(m: number, a: number, b: number, e = 0.4): [number, number][] {
  return Array.from({ length: m }, (_, i) => {
    const t = (2 * Math.PI * i) / m;
    return [a * spow(Math.cos(t), e), b * spow(Math.sin(t), e)];
  });
}

/**
 * Joins rings into one solid. `closed` also joins the last ring to the first
 * (a loop such as a frame rail). Caps: `fan` from the ring centre (convex rings),
 * `strip` for a thin band ring [front 0..h-1, back h-1..0] (curved plates).
 * Cap vertices are separate so the edges stay crisp. Winding is fixed outward.
 */
export function loftRings(rings: THREE.Vector3[][], opt: { closed?: boolean; start?: Cap; end?: Cap } = {}): THREE.BufferGeometry {
  const m = rings[0].length;
  const n = rings.length;
  const pos: number[] = [];
  const idx: number[] = [];
  for (const r of rings) for (const v of r) pos.push(v.x, v.y, v.z);
  const spans = opt.closed ? n : n - 1;
  for (let j = 0; j < spans; j++) {
    const j1 = (j + 1) % n;
    for (let i = 0; i < m; i++) {
      const i1 = (i + 1) % m;
      const a = j * m + i, b = j * m + i1, c = j1 * m + i, d = j1 * m + i1;
      idx.push(a, b, c, b, d, c);
    }
  }
  const cap = (j: number, kind: Cap | undefined, reverse: boolean) => {
    if (!kind || kind === 'none') return;
    const base = pos.length / 3;
    for (const v of rings[j]) pos.push(v.x, v.y, v.z);
    if (kind === 'fan') {
      const c = new THREE.Vector3();
      rings[j].forEach((v) => c.add(v));
      c.divideScalar(m);
      const ci = pos.length / 3;
      pos.push(c.x, c.y, c.z);
      for (let i = 0; i < m; i++) {
        const a = base + i, b = base + ((i + 1) % m);
        if (reverse) idx.push(ci, b, a);
        else idx.push(ci, a, b);
      }
    } else {
      const h = m / 2;
      for (let i = 0; i < h - 1; i++) {
        const f0 = base + i, f1 = base + i + 1, b0 = base + m - 1 - i, b1 = base + m - 2 - i;
        if (reverse) idx.push(f0, b1, f1, f0, b0, b1);
        else idx.push(f0, f1, b1, f0, b1, b0);
      }
    }
  };
  cap(0, opt.start, true);
  cap(n - 1, opt.end, false);
  const g = new THREE.BufferGeometry();
  g.setAttribute('position', new THREE.Float32BufferAttribute(pos, 3));
  g.setIndex(idx);
  return ensureOutward(g);
}

/** Flips the triangles of a closed indexed mesh if its signed volume is negative, then sets normals. */
export function ensureOutward(g: THREE.BufferGeometry): THREE.BufferGeometry {
  const p = g.getAttribute('position');
  const src = g.index ? Array.from(g.index.array) : Array.from({ length: p.count }, (_, i) => i);
  const a = new THREE.Vector3(), b = new THREE.Vector3(), c = new THREE.Vector3();
  let vol = 0;
  for (let i = 0; i < src.length; i += 3) {
    a.fromBufferAttribute(p, src[i]);
    b.fromBufferAttribute(p, src[i + 1]);
    c.fromBufferAttribute(p, src[i + 2]);
    vol += a.dot(b.cross(c));
  }
  if (vol < 0) for (let i = 0; i < src.length; i += 3) [src[i + 1], src[i + 2]] = [src[i + 2], src[i + 1]];
  g.setIndex(src);
  g.computeVertexNormals();
  return g;
}

/** Open surface over (s, t) in [0, 1]^2, with its own UVs (for double-sided sheets such as chair mesh). */
export function sheet(nu: number, nv: number, f: (s: number, t: number) => THREE.Vector3, uv: (s: number, t: number) => [number, number]): THREE.BufferGeometry {
  const pos: number[] = [];
  const uvs: number[] = [];
  const idx: number[] = [];
  for (let j = 0; j <= nv; j++) {
    for (let i = 0; i <= nu; i++) {
      const s = i / nu, t = j / nv;
      const v = f(s, t);
      pos.push(v.x, v.y, v.z);
      uvs.push(...uv(s, t));
    }
  }
  const w = nu + 1;
  for (let j = 0; j < nv; j++) {
    for (let i = 0; i < nu; i++) {
      const a = j * w + i, b = a + 1, c = a + w, d = c + 1;
      idx.push(a, b, c, b, d, c);
    }
  }
  const g = new THREE.BufferGeometry();
  g.setAttribute('position', new THREE.Float32BufferAttribute(pos, 3));
  g.setAttribute('uv', new THREE.Float32BufferAttribute(uvs, 2));
  g.setIndex(idx);
  g.computeVertexNormals();
  return g;
}
