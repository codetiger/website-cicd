import * as THREE from 'three';
import { mergeGeometries } from 'three/addons/utils/BufferGeometryUtils.js';
import type { GeneratorCtx } from './types';
import { named, p } from './types';

/**
 * What the viewer's cloth simulation needs from a curtain half: the grid, its
 * rest lengths, and the tailored fold shape at any `draw` (which it uses as the
 * pinned top row and as a soft target for the rest). Keyed by the fabric mesh.
 */
export interface CurtainLayout {
  cols: number;
  rows: number;
  /** Fabric between neighbouring columns (metres). */
  colRest: number;
  /** Row heights, top first. */
  ys: number[];
  /** The draw value the mesh was built at. */
  draw: number;
  /** Writes the tailored shape at draw `d` into `pos` (first `rows` rows; all by default). */
  shapeAt(d: number, pos: Float32Array, rows?: number): void;
  /** Slides the hooks to where they are at draw `d`. */
  placeHooks(d: number): void;
}
export const curtainLayouts = new WeakMap<THREE.Object3D, CurtainLayout>();

/**
 * One half of a curtain hanging from hooks on a rail (ripple fold).
 *
 * The fabric is a single sheet whose top edge hangs from `hooks` hooks, evenly
 * spaced along its width, each on a runner gliding inside the rail. Between two
 * hooks it folds alternately towards the room and towards the wall (the outer
 * and leading edges both turn back to the wall, so the count is even). Each
 * fold is a circular arc through the two hooks; once there is more cloth than a
 * half circle can hold (a drawn-back stack) the arc becomes a U with straight
 * sides. Every row keeps the full fabric width, so the folds deepen as the
 * curtain is drawn back.
 *
 * The mesh is a regular grid in fabric coordinates (column = a fixed point
 * across the cloth, row = a fixed height), so it can later drive a cloth
 * simulation directly, with the hook points of the top row pinned to the rail.
 *
 * Params:
 * - span: closed width, from the outer edge to the leading edge (metres)
 * - drop: top edge to hem
 * - hookDrop: rail axis down to the fabric's top edge
 * - railH: rail height (the hooks show below it)
 * - fullness: flat fabric width / span (default 1.5)
 * - hooks: hook count (even, default from a ~9 cm spacing on the fabric)
 * - draw: 0 = closed, 1 = drawn back into a stack at the outer edge
 * - stack: stacked width at draw = 1 (default 1.5 cm per hook)
 * - dir: +1 if the leading edge is towards +x from the outer edge, -1 otherwise
 * - uOffset: texture offset across the fabric (metres), to vary the pattern
 *
 * Frame: origin on the rail axis at the outer edge; the rail runs along x, +z
 * is into the room, y up. Texture u runs along +x in metres of fabric, v up.
 * Materials: `curtainFabric` (double-sided), `curtainRail` (hooks).
 */
export function curtain({ params, materials, rng }: GeneratorCtx): THREE.Object3D {
  const span = p(params, 'span', 0.7);
  const drop = p(params, 'drop', 1.5);
  const hookDrop = p(params, 'hookDrop', 0.022);
  const railH = p(params, 'railH', 0.014);
  const fullness = p(params, 'fullness', 1.5);
  const F = span * fullness;
  const hooks = Math.max(2, 2 * Math.round(p(params, 'hooks', F / 0.09) / 2));
  const H = hooks - 1; // folds between hooks (odd)
  const f = F / H; // cloth per fold
  const draw = Math.min(1, Math.max(0, p(params, 'draw', 0)));
  const stack = Math.min(span, p(params, 'stack', hooks * 0.015));
  const dir = p(params, 'dir', 1) < 0 ? -1 : 1;
  const uOffset = p(params, 'uOffset', 0);

  const top = -hookDrop;
  const bottom = top - drop;
  // Uneven fold widths when bunched (runners slide unevenly along the rail),
  // varying slowly down the drop.
  const jitter = Array.from({ length: H }, () => [rng() - 0.5, rng() - 0.5]);
  const foldWidths = (S: number, t: number, d: number) => {
    const amount = 0.08 + 0.3 * d;
    const w = jitter.map(([a, b]) => Math.max(0.3, 1 + amount * (a + b * t)));
    const sum = w.reduce((s, x) => s + x, 0);
    return w.map((x) => (x / sum) * S);
  };
  const spanTopAt = (d: number) => span + (stack - span) * d;

  // One fold of chord hw from x0; side = +1 bulges into the room. Returns the
  // point at fabric length u (0..f) along it as [x, z]. The arc is solved once
  // per fold, not per point.
  const fold = (x0: number, hw: number, side: number): ((u: number) => [number, number]) => {
    const r = f / hw;
    if (r <= Math.PI / 2 + 1e-6) {
      // arc: f / hw = a / sin(a)
      let lo = 1e-4, hi = Math.PI / 2;
      for (let k = 0; k < 40; k++) {
        const mid = (lo + hi) / 2;
        if (mid / Math.sin(mid) < r) lo = mid;
        else hi = mid;
      }
      const a = (lo + hi) / 2;
      const R = hw / (2 * Math.sin(a));
      const xc = x0 + hw / 2, zc = -side * R * Math.cos(a);
      return (u) => {
        const psi = -a + u / R;
        return [xc + R * Math.sin(psi), zc + side * R * Math.cos(psi)];
      };
    }
    // U: straight sides square to the rod, half-circle end
    const R = hw / 2;
    const dd = (f - Math.PI * R) / 2;
    return (u) => {
      if (u <= dd) return [x0, side * u];
      if (u >= f - dd) return [x0 + hw, side * (f - u)];
      const th = (u - dd) / R;
      return [x0 + R - R * Math.cos(th), side * (dd + R * Math.sin(th))];
    };
  };

  // Grid: columns at equal fabric spacing, rows denser near the top.
  const perFold = 14;
  const cols = H * perFold + 1;
  const rowsN = 40;
  const ys: number[] = [];
  for (let j = 0; j <= rowsN; j++) {
    const t = j / rowsN;
    ys.push(top + (bottom - top) * Math.pow(t, 1.35));
  }
  const rows = ys.length;

  /** The tailored shape at a draw value: every row keeps the full fabric width. */
  const shapeAt = (d: number, pos: Float32Array, rowsToFill = rows) => {
    const spanTop = spanTopAt(d);
    // A drawn-back stack spreads a little towards the hem, where nothing holds it.
    const hemSpread = Math.min(span - spanTop, 0.05) * d;
    for (let j = 0; j < rowsToFill; j++) {
      const y = ys[j];
      const t = (top - y) / drop;
      const S = spanTop + hemSpread * Math.pow(t, 1.6);
      const widths = foldWidths(S, t, d);
      let x0 = 0;
      for (let k = 0; k < H; k++) {
        const side = k % 2 === 0 ? -1 : 1; // the outer edge turns back to the wall
        const at = fold(x0, widths[k], side);
        for (let q = 0; q < perFold + (k === H - 1 ? 1 : 0); q++) {
          const [x, z] = at((q / perFold) * f);
          const i = j * cols + k * perFold + q;
          pos[i * 3] = dir * x;
          pos[i * 3 + 1] = y;
          pos[i * 3 + 2] = z;
        }
        x0 += widths[k];
      }
    }
  };

  const pos = new Float32Array(cols * rows * 3);
  const uv = new Float32Array(cols * rows * 2);
  shapeAt(draw, pos);
  for (let j = 0; j < rows; j++) {
    for (let c = 0; c < cols; c++) {
      const i = j * cols + c;
      uv[i * 2] = dir * (c / perFold) * f + uOffset;
      uv[i * 2 + 1] = ys[j];
    }
  }

  const idx: number[] = [];
  for (let j = 0; j < rows - 1; j++) {
    for (let i = 0; i < cols - 1; i++) {
      // a: (i, j) upper row; c: (i, j + 1) lower row
      const a = j * cols + i, b = a + 1, c = a + cols, e = c + 1;
      // faces +z with x along +dir: keep the winding counter-clockwise from the room
      if (dir > 0) idx.push(a, c, b, b, c, e);
      else idx.push(a, b, c, b, e, c);
    }
  }
  const geo = new THREE.BufferGeometry();
  geo.setAttribute('position', new THREE.BufferAttribute(pos, 3));
  geo.setAttribute('uv', new THREE.BufferAttribute(uv, 2));
  geo.setIndex(idx);
  geo.computeVertexNormals();
  // Covers the cloth both closed and drawn back, so the sphere never needs recomputing.
  geo.boundingSphere = new THREE.Sphere(
    new THREE.Vector3((dir * span) / 2, top - drop / 2, 0.05),
    Math.hypot(span / 2 + 0.1, drop / 2 + 0.1, 0.25),
  );

  const group = new THREE.Group();
  const fabric = new THREE.Mesh(
    geo,
    named(materials, 'curtainFabric', { base: '#af8454', rough: 0.9, doubleSided: true }),
  );
  fabric.name = 'fabric';
  fabric.userData.dynamicGeometry = true; // the cloth sim rewrites it: never merged
  fabric.castShadow = true;
  fabric.receiveShadow = true;
  group.add(fabric);

  // A hook at each fold point of the top edge: a wire from the runner inside
  // the rail down to the fabric, with a small curl through the header tape.
  // Built at x = 0 and moved per hook, so the runners can slide with `draw`.
  const parts: THREE.BufferGeometry[] = [];
  const hookOf: number[] = [];
  const wireLen = hookDrop - railH / 2;
  for (let k = 0; k <= H; k++) {
    const wire = new THREE.CylinderGeometry(0.0011, 0.0011, wireLen + 0.004, 6);
    wire.translate(0, -railH / 2 - wireLen / 2 + 0.002, 0);
    const curl = new THREE.TorusGeometry(0.003, 0.0011, 5, 10, Math.PI * 1.4);
    curl.rotateY(Math.PI / 2);
    curl.translate(0, -hookDrop + 0.002, 0);
    for (const indexed of [wire, curl]) {
      const g = indexed.toNonIndexed();
      indexed.dispose();
      parts.push(g);
      for (let v = 0; v < g.getAttribute('position').count; v++) hookOf.push(k);
    }
  }
  const hookGeo = mergeGeometries(parts, false);
  parts.forEach((g) => g.dispose());
  let hookMesh: THREE.Mesh | null = null;
  const hookBase = hookGeo ? Float32Array.from(hookGeo.getAttribute('position').array as Float32Array) : null;
  const placeHooks = (d: number) => {
    if (!hookMesh || !hookBase) return;
    const spanTop = spanTopAt(d);
    const widths = foldWidths(spanTop, 0, d);
    const xs: number[] = [];
    let x0 = 0;
    for (let k = 0; k <= H; k++) {
      xs.push(dir * (k < H ? x0 : spanTop));
      if (k < H) x0 += widths[k];
    }
    const attr = hookMesh.geometry.getAttribute('position') as THREE.BufferAttribute;
    const arr = attr.array as Float32Array;
    for (let v = 0; v < attr.count; v++) arr[v * 3] = hookBase[v * 3] + xs[hookOf[v]];
    attr.needsUpdate = true;
  };
  if (hookGeo) {
    hookMesh = new THREE.Mesh(hookGeo, named(materials, 'curtainRail', { base: '#f7f7f4', metal: 0.12, rough: 0.28 }));
    hookMesh.name = 'hooks';
    hookMesh.userData.dynamicGeometry = true; // rewritten as the runners slide: never merged
    hookMesh.castShadow = false;
    hookMesh.receiveShadow = true;
    hookGeo.boundingSphere = geo.boundingSphere.clone();
    group.add(hookMesh);
    placeHooks(draw);
  }

  curtainLayouts.set(fabric, {
    cols,
    rows,
    colRest: f / perFold,
    ys,
    draw,
    shapeAt,
    placeHooks,
  });
  return group;
}
