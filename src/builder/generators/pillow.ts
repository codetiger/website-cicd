import * as THREE from 'three';
import { named, p, type GeneratorCtx } from './types';

/**
 * A stuffed bed pillow: two panels sewn together round the edge, filled so they bulge
 * out to `t` at the middle and meet at the seam with an upright tangent. The sides draw
 * in a little between the corners (`pinch`), as a filled case does, and the stuffing
 * is a little uneven (seeded).
 *
 * Params: w (along x), d (along z), t (thickness at the middle), pinch (how far each
 * side draws in at its middle, m).
 * Material: `mattress` (the bed's striped fabric) if the files define it.
 * Frame: origin under the middle (on what it lies on), the seam t/2 up; UVs in metres (x, z), so a
 * textured material tiles as it does on a box.
 */
export function pillow({ params, materials, rng }: GeneratorCtx): THREE.Object3D {
  const w = p(params, 'w', 0.69);
  const d = p(params, 'd', 0.43);
  const t = p(params, 't', 0.14);
  const pinch = p(params, 'pinch', 0.025);
  const mat = named(materials, 'mattress', { base: '#A69786', rough: 0.9, sheen: 0.3, sheenColor: '#c6bbae' });

  // cosine-clustered, so the rounded edge gets most of the rows
  const NU = 20, NV = 14;
  const coords = (n: number) => Array.from({ length: n + 1 }, (_, i) => -Math.cos((i / n) * Math.PI));
  const us = coords(NU), vs = coords(NV);
  // the bulge across one side: upright at the seam, flat-ish in the middle
  const bulge = (s: number) => Math.pow(Math.max(0, 1 - Math.pow(Math.abs(s), 2.6)), 0.55);
  // uneven stuffing: a few soft bumps
  const bumps = Array.from({ length: 4 }, () => ({ u: rng() * 1.2 - 0.6, v: rng() * 1.2 - 0.6, a: (rng() - 0.5) * 0.16 }));
  const lumpy = (u: number, v: number) =>
    1 + bumps.reduce((acc, b) => acc + b.a * Math.exp(-((u - b.u) ** 2 + (v - b.v) ** 2) / 0.18), 0);

  const cols = NU + 1;
  const perFace = cols * (NV + 1);
  const pos = new Float32Array(perFace * 2 * 3);
  const uv = new Float32Array(perFace * 2 * 2);
  for (const [face, sign] of [[0, 1], [1, -1]] as const) {
    for (let j = 0; j <= NV; j++) {
      for (let i = 0; i <= NU; i++) {
        const u = us[i], v = vs[j];
        // the outline: each side drawn in towards its middle, the corners left out
        const sx = (w / 2) * u - pinch * u * Math.cos((v * Math.PI) / 2) ** 2 * Math.abs(u) ** 6;
        const sz = (d / 2) * v - pinch * v * Math.cos((u * Math.PI) / 2) ** 2 * Math.abs(v) ** 6;
        const h = (t / 2) * bulge(u) * bulge(v) * lumpy(u, v) * (sign > 0 ? 1 : 0.92); // it sags a little underneath
        const k = face * perFace + j * cols + i;
        pos[k * 3] = sx;
        pos[k * 3 + 1] = t / 2 + sign * h;
        pos[k * 3 + 2] = sz;
        uv[k * 2] = sx;
        uv[k * 2 + 1] = sz;
      }
    }
  }
  const idx: number[] = [];
  for (const face of [0, 1]) {
    const o = face * perFace;
    for (let j = 0; j < NV; j++) {
      for (let i = 0; i < NU; i++) {
        const a = o + j * cols + i, b = a + 1, c = a + cols, e = c + 1;
        // both faces outward: the top counter-clockwise from above, the bottom from below
        if (face === 0) idx.push(a, c, b, b, c, e);
        else idx.push(a, b, c, b, e, c);
      }
    }
  }
  const geo = new THREE.BufferGeometry();
  geo.setAttribute('position', new THREE.BufferAttribute(pos, 3));
  geo.setAttribute('uv', new THREE.BufferAttribute(uv, 2));
  geo.setIndex(idx);
  geo.computeVertexNormals();
  geo.computeBoundingBox();

  const mesh = new THREE.Mesh(geo, mat);
  mesh.castShadow = true;
  mesh.receiveShadow = true;
  return mesh;
}
