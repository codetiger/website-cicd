import * as THREE from 'three';

/**
 * Lofting helpers shared by the sculpted generators (mxMaster, wristRest).
 * A shape is a run of cross-sections along z; each section is a superellipse
 * arch across x from its left base to its right base, standing on y = 0.
 */

const SE = 2.6; // superellipse exponent: rounded but full-shouldered sections
export const EX = 2 / SE;

export type Section = { cx: number; aL: number; aR: number; h: number; k: number };

export type Pt = [number, number];

/** Smooth interpolation through [u, value] points (cubic Hermite, finite-difference slopes). */
export function interp(pts: Pt[], u: number): number {
  if (u <= pts[0][0]) return pts[0][1];
  const n = pts.length - 1;
  if (u >= pts[n][0]) return pts[n][1];
  let i = 0;
  while (pts[i + 1][0] < u) i++;
  const slope = (j: number) => {
    const a = pts[Math.max(j - 1, 0)], b = pts[Math.min(j + 1, n)];
    return (b[1] - a[1]) / (b[0] - a[0]);
  };
  const [u0, v0] = pts[i], [u1, v1] = pts[i + 1];
  const h = u1 - u0, t = (u - u0) / h;
  const m0 = slope(i) * h, m1 = slope(i + 1) * h;
  const t2 = t * t, t3 = t2 * t;
  return (2 * t3 - 3 * t2 + 1) * v0 + (t3 - 2 * t2 + t) * m0 + (-2 * t3 + 3 * t2) * v1 + (t3 - t2) * m1;
}

/** Point on a section at angle phi (0 = right base, pi/2 = crest, pi = left base). */
export function sectionPoint(s: Section, phi: number, norm: number): [number, number] {
  const c = Math.cos(phi), sn = Math.max(0, Math.sin(phi));
  const xn = Math.sign(c) * Math.pow(Math.abs(c), EX);
  const yn = Math.pow(sn, EX);
  const x = s.cx + (xn >= 0 ? s.aR : s.aL) * xn;
  const y = (s.h * yn * (1 - s.k * xn)) / norm;
  return [x, y];
}

/** Scale so the crest of the section is exactly s.h. */
export function sectionNorm(s: Section): number {
  let m = 0;
  for (let i = 0; i <= 96; i++) {
    const phi = (Math.PI * i) / 96;
    const xn = Math.sign(Math.cos(phi)) * Math.pow(Math.abs(Math.cos(phi)), EX);
    m = Math.max(m, Math.pow(Math.max(0, Math.sin(phi)), EX) * (1 - s.k * xn));
  }
  return m || 1;
}

/** Lofts sections (closed at both ends) into a shell plus a flat bottom. */
export function loft(sections: { z: number; s: Section }[], ring = 48): THREE.BufferGeometry[] {
  const pos: number[] = [];
  const idx: number[] = [];
  const rows = sections.length;
  for (const { z, s } of sections) {
    const norm = sectionNorm(s);
    for (let i = 0; i <= ring; i++) {
      const [x, y] = sectionPoint(s, (Math.PI * i) / ring, norm);
      pos.push(x, y, z);
    }
  }
  const w = ring + 1;
  for (let j = 0; j < rows - 1; j++) {
    for (let i = 0; i < ring; i++) {
      const a = j * w + i, b = a + 1, c = a + w, d = c + 1;
      idx.push(a, b, c, b, d, c); // outward: along the arch x along z
    }
  }
  // End caps: fan from each end section's centre.
  for (const [j, flip] of [[0, true], [rows - 1, false]] as const) {
    const { z, s } = sections[j];
    const c = pos.length / 3;
    pos.push(s.cx, s.h * 0.35, z);
    for (let i = 0; i < ring; i++) {
      const a = j * w + i, b = a + 1;
      if (flip) idx.push(c, b, a);
      else idx.push(c, a, b);
    }
  }
  const shell = new THREE.BufferGeometry();
  shell.setAttribute('position', new THREE.Float32BufferAttribute(pos, 3));
  shell.setIndex(idx);
  shell.computeVertexNormals();

  // Flat bottom: the footprint traced by each section's two base points.
  const outline: THREE.Vector2[] = [];
  for (const { z, s } of sections) outline.push(new THREE.Vector2(s.cx + s.aR, z));
  for (let j = rows - 1; j >= 0; j--) outline.push(new THREE.Vector2(sections[j].s.cx - sections[j].s.aL, sections[j].z));
  const bottom = new THREE.ShapeGeometry(new THREE.Shape(outline));
  bottom.rotateX(Math.PI / 2); // shape (x, y) -> (x, 0, y), facing down
  return [shell, bottom];
}


/**
 * A flat slab following the footprint of lofted sections, grown outwards by
 * `out` (sides and ends), from y0 up by `height`, with softly rounded edges.
 */
export function footprintSlab(sections: { z: number; s: Section }[], out: number, y0: number, height: number): THREE.BufferGeometry {
  const n = sections.length;
  const zOut = (j: number, z: number) => z + (j === 0 ? -out : j === n - 1 ? out : 0);
  const pts: THREE.Vector2[] = [];
  sections.forEach(({ z, s }, j) => pts.push(new THREE.Vector2(s.cx + s.aR + out, -zOut(j, z))));
  for (let j = n - 1; j >= 0; j--) {
    const { z, s } = sections[j];
    pts.push(new THREE.Vector2(s.cx - s.aL - out, -zOut(j, z)));
  }
  const r = Math.min(0.6, height / 3);
  const g = new THREE.ExtrudeGeometry(new THREE.Shape(pts), {
    depth: Math.max(1e-4, height - 2 * r),
    bevelEnabled: r > 0,
    bevelThickness: r,
    bevelSize: r,
    bevelOffset: -r,
    bevelSegments: 2,
  });
  g.translate(0, 0, r);
  g.rotateX(-Math.PI / 2); // shape (x, -z) -> floor plane, extruded up
  g.translate(0, y0, 0);
  return g;
}
