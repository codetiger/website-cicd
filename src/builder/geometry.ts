import * as THREE from 'three';
import { roundedBoxGeometry } from './geometryCache';
import { Brush, Evaluator, ADDITION, SUBTRACTION, INTERSECTION } from 'three-bvh-csg';
import type { GeoDef, Shape2DDef, Vec2, Vec3 } from '../room/schema';
import { num, type Scope } from '../room/expr';

export interface GeoCtx {
  scope: Scope;
  curveSegments: number;
  bevelSegments: number;
  /** Edge radius (m) of boxes without their own `bevel` (shading only, see setBoxBevel). */
  bevel?: number;
}

/** Per-vertex data of the shading-only rounded box edges (read by roomShaders.ts). */
export const BEVEL_ATTR = 'aRoomBevel';

const DEG = Math.PI / 180;
const csg = new Evaluator();
csg.attributes = ['position', 'normal', 'uv'];
csg.useGroups = false;

const v3 = (v: Vec3, s: Scope) => new THREE.Vector3(num(v[0], s), num(v[1], s), num(v[2], s));
const v2 = (v: Vec2, s: Scope) => new THREE.Vector2(num(v[0], s), num(v[1], s));

function positive(name: string, v: number) {
  if (!(v > 0)) throw new Error(`${name} must be > 0 (got ${v})`);
  return v;
}

/** Builds a BufferGeometry for a geometry definition (including its own at/rot/scale). */
export function buildGeometry(g: GeoDef, c: GeoCtx): THREE.BufferGeometry {
  const geom = buildRaw(g, c);
  if (g.at || g.rot || g.scale) {
    const m = new THREE.Matrix4().compose(
      g.at ? v3(g.at, c.scope) : new THREE.Vector3(),
      g.rot
        ? new THREE.Quaternion().setFromEuler(
            new THREE.Euler(num(g.rot[0], c.scope) * DEG, num(g.rot[1], c.scope) * DEG, num(g.rot[2], c.scope) * DEG),
          )
        : new THREE.Quaternion(),
      g.scale ? v3(g.scale, c.scope) : new THREE.Vector3(1, 1, 1),
    );
    geom.applyMatrix4(m);
  }
  return geom;
}

function buildRaw(g: GeoDef, c: GeoCtx): THREE.BufferGeometry {
  const s = c.scope;
  const seg = (n?: number) => n ?? c.curveSegments;

  if (g.box) {
    const v = v3(g.box.size, s);
    const geom = new THREE.BoxGeometry(positive('box x', v.x), positive('box y', v.y), positive('box z', v.z));
    const r = g.box.bevel !== undefined ? num(g.box.bevel, s) : (c.bevel ?? 0);
    if (r > 0) setBoxBevel(geom, v, r);
    return geom;
  }
  if (g.roundedBox) {
    const v = v3(g.roundedBox.size, s);
    const r = Math.min(num(g.roundedBox.radius, s), v.x / 2, v.y / 2, v.z / 2) * 0.999;
    return roundedBoxGeometry(v.x, v.y, v.z, g.roundedBox.segments ?? c.bevelSegments, r);
  }
  if (g.cylinder) {
    const d = g.cylinder;
    const r = d.r !== undefined ? num(d.r, s) : undefined;
    const rTop = d.rTop !== undefined ? num(d.rTop, s) : r;
    const rBottom = d.rBottom !== undefined ? num(d.rBottom, s) : r;
    if (rTop === undefined || rBottom === undefined) throw new Error('cylinder needs r (or rTop and rBottom)');
    return new THREE.CylinderGeometry(rTop, rBottom, positive('cylinder h', num(d.h, s)), seg(d.segments), 1, d.open ?? false);
  }
  if (g.cone) return new THREE.ConeGeometry(num(g.cone.r, s), num(g.cone.h, s), seg(g.cone.segments));
  if (g.sphere) {
    const n = seg(g.sphere.segments);
    return new THREE.SphereGeometry(num(g.sphere.r, s), n, Math.max(6, Math.round(n / 2)));
  }
  if (g.capsule) {
    return new THREE.CapsuleGeometry(num(g.capsule.r, s), num(g.capsule.h, s), Math.max(2, c.bevelSegments * 2), seg(g.capsule.segments));
  }
  if (g.torus) {
    const n = seg(g.torus.segments);
    const arc = g.torus.arc !== undefined ? num(g.torus.arc, s) * DEG : Math.PI * 2;
    return new THREE.TorusGeometry(num(g.torus.r, s), num(g.torus.tube, s), Math.max(6, Math.round(n / 3)), n, arc);
  }
  if (g.plane) {
    const v = v2(g.plane.size, s);
    const [sx, sy] = g.plane.segments ?? [1, 1];
    return new THREE.PlaneGeometry(v.x, v.y, sx, sy);
  }
  if (g.extrude) {
    const d = g.extrude;
    const depth = positive('extrude depth', num(d.depth, s));
    const bevel = d.bevel !== undefined ? num(d.bevel, s) : 0;
    const geom = new THREE.ExtrudeGeometry(buildShape(d.shape, s), {
      depth: Math.max(1e-4, depth - 2 * bevel),
      bevelEnabled: bevel > 0,
      bevelThickness: bevel,
      bevelSize: bevel,
      bevelOffset: -bevel,
      bevelSegments: Math.max(6, c.bevelSegments * 2),
      curveSegments: Math.max(12, Math.round(c.curveSegments / 2)),
    });
    geom.translate(0, 0, -(depth - 2 * bevel) / 2);
    if (d.axis === 'y') geom.rotateX(-Math.PI / 2); // shape XY -> XZ (shape +y becomes -z)
    if (d.axis === 'x') geom.rotateY(Math.PI / 2);
    smoothCreaseNormals(geom, 45);
    return geom;
  }
  if (g.lathe) {
    const pts = g.lathe.profile.map((p) => v2(p, s));
    const arc = g.lathe.arc !== undefined ? num(g.lathe.arc, s) * DEG : Math.PI * 2;
    const geom = new THREE.LatheGeometry(pts, seg(g.lathe.segments), 0, arc);
    return geom;
  }
  if (g.tube) {
    const curve = new THREE.CatmullRomCurve3(g.tube.points.map((p) => v3(p, s)), g.tube.closed ?? false);
    return new THREE.TubeGeometry(curve, g.tube.segments ?? 64, num(g.tube.r, s), Math.max(6, Math.round(c.curveSegments / 3)), g.tube.closed ?? false);
  }
  const op = g.union ? ADDITION : g.subtract ? SUBTRACTION : g.intersect ? INTERSECTION : null;
  const operands = g.union ?? g.subtract ?? g.intersect;
  if (op !== null && operands) {
    const brushes = operands.map((o) => {
      const b = new Brush(toCsgReady(buildGeometry(o, c)));
      b.updateMatrixWorld();
      return b;
    });
    let acc = brushes[0];
    for (let i = 1; i < brushes.length; i++) {
      const next = csg.evaluate(acc, brushes[i], op);
      next.updateMatrixWorld();
      if (acc !== brushes[0]) acc.geometry.dispose();
      acc = next;
    }
    const out = acc.geometry;
    brushes.forEach((b) => b !== acc && b.geometry.dispose());
    smoothCreaseNormals(out, 45);
    return out;
  }
  throw new Error('geometry has no shape');
}

/**
 * Rounded edges for a box, drawn by shading alone: near an edge the shader tilts
 * the normal towards the neighbouring face (45° on the edge itself, so the two
 * faces meet smoothly), which catches the thin highlight real edges have. The
 * outline stays sharp and the triangles stay the box's 12, so the lighting bake
 * still sees flat faces (smooth vertex normals would make it treat a whole merged
 * mesh as curved and drop its baked shadows).
 *
 * Per vertex, in units of the radius: the vertex's coordinates along the face's
 * two in-plane box axes, and the face's half sizes along them. The shader takes
 * the distance to the nearest edge from these, and the world direction and scale
 * of each axis from their screen-space derivatives, so any transform works.
 */
function setBoxBevel(geom: THREE.BufferGeometry, size: THREE.Vector3, radius: number) {
  const half = [size.x / 2, size.y / 2, size.z / 2];
  const r = Math.min(radius, ...half);
  const pos = geom.getAttribute('position');
  const nor = geom.getAttribute('normal');
  const out = new Float32Array(pos.count * 4);
  for (let i = 0; i < pos.count; i++) {
    const ax = Math.abs(nor.getX(i)), ay = Math.abs(nor.getY(i)), az = Math.abs(nor.getZ(i));
    const [a, b] = ax >= ay && ax >= az ? [1, 2] : ay >= az ? [0, 2] : [0, 1];
    out[i * 4] = pos.getComponent(i, a) / r;
    out[i * 4 + 1] = pos.getComponent(i, b) / r;
    out[i * 4 + 2] = half[a] / r;
    out[i * 4 + 3] = half[b] / r;
  }
  geom.setAttribute(BEVEL_ATTR, new THREE.BufferAttribute(out, 4));
}

/** CSG needs matching attribute sets on every operand. */
function toCsgReady(g: THREE.BufferGeometry) {
  if (!g.getAttribute('normal')) g.computeVertexNormals();
  if (!g.getAttribute('uv')) {
    g.setAttribute('uv', new THREE.BufferAttribute(new Float32Array(g.getAttribute('position').count * 2), 2));
  }
  for (const name of Object.keys(g.attributes)) {
    if (!['position', 'normal', 'uv'].includes(name)) g.deleteAttribute(name);
  }
  return g;
}

function buildPath<T extends THREE.Path>(target: T, d: Shape2DDef, s: Scope): T {
  const o = d.at ? v2(d.at, s) : new THREE.Vector2();
  if (d.rect || d.roundedRect) {
    const [w, h, r] = d.rect
      ? [num(d.rect[0], s), num(d.rect[1], s), 0]
      : [num(d.roundedRect![0], s), num(d.roundedRect![1], s), num(d.roundedRect![2], s)];
    const x0 = o.x - w / 2, y0 = o.y - h / 2;
    const rr = Math.min(r, w / 2, h / 2);
    target.moveTo(x0 + rr, y0);
    target.lineTo(x0 + w - rr, y0);
    if (rr > 0) target.quadraticCurveTo(x0 + w, y0, x0 + w, y0 + rr);
    target.lineTo(x0 + w, y0 + h - rr);
    if (rr > 0) target.quadraticCurveTo(x0 + w, y0 + h, x0 + w - rr, y0 + h);
    target.lineTo(x0 + rr, y0 + h);
    if (rr > 0) target.quadraticCurveTo(x0, y0 + h, x0, y0 + h - rr);
    target.lineTo(x0, y0 + rr);
    if (rr > 0) target.quadraticCurveTo(x0, y0, x0 + rr, y0);
  } else if (d.circle !== undefined) {
    target.absarc(o.x, o.y, num(d.circle, s), 0, Math.PI * 2, false);
  } else if (d.polygon) {
    d.polygon.forEach((p, i) => {
      const q = v2(p, s).add(o);
      if (i === 0) target.moveTo(q.x, q.y);
      else target.lineTo(q.x, q.y);
    });
    target.closePath();
  }
  return target;
}

function buildShape(d: Shape2DDef, s: Scope): THREE.Shape {
  const shape = buildPath(new THREE.Shape(), d, s);
  for (const h of d.holes ?? []) shape.holes.push(buildPath(new THREE.Path(), h, s));
  return shape;
}

/**
 * Recomputes area-weighted smooth normals across coincident vertices whose
 * face normals differ by less than `creaseAngleDeg`, keeping sharper edges crisp.
 * Fixes flat faceting on ExtrudeGeometry bevels/curves and CSG intersections.
 */
function smoothCreaseNormals(geom: THREE.BufferGeometry, creaseAngleDeg: number) {
  const pos = geom.getAttribute('position');
  if (!pos || pos.count < 3) return;

  const index = geom.index;
  const triCount = index ? Math.floor(index.count / 3) : Math.floor(pos.count / 3);
  if (triCount === 0) return;

  // Compute area-weighted face normal + unit face normal per triangle.
  const fwx = new Float32Array(triCount);
  const fwy = new Float32Array(triCount);
  const fwz = new Float32Array(triCount);
  const fnx = new Float32Array(triCount);
  const fny = new Float32Array(triCount);
  const fnz = new Float32Array(triCount);

  const buckets = new Map<string, number[]>();
  const q = (n: number) => Math.round(n * 10000);

  for (let t = 0; t < triCount; t++) {
    const i0 = index ? index.getX(t * 3) : t * 3;
    const i1 = index ? index.getX(t * 3 + 1) : t * 3 + 1;
    const i2 = index ? index.getX(t * 3 + 2) : t * 3 + 2;

    const x0 = pos.getX(i0), y0 = pos.getY(i0), z0 = pos.getZ(i0);
    const x1 = pos.getX(i1), y1 = pos.getY(i1), z1 = pos.getZ(i1);
    const x2 = pos.getX(i2), y2 = pos.getY(i2), z2 = pos.getZ(i2);

    const e1x = x1 - x0, e1y = y1 - y0, e1z = z1 - z0;
    const e2x = x2 - x0, e2y = y2 - y0, e2z = z2 - z0;
    const cx = e1y * e2z - e1z * e2y;
    const cy = e1z * e2x - e1x * e2z;
    const cz = e1x * e2y - e1y * e2x;
    const len = Math.hypot(cx, cy, cz);
    if (len < 1e-12) continue;

    fwx[t] = cx; fwy[t] = cy; fwz[t] = cz;
    fnx[t] = cx / len; fny[t] = cy / len; fnz[t] = cz / len;

    for (const vi of [i0, i1, i2]) {
      const key = `${q(pos.getX(vi))},${q(pos.getY(vi))},${q(pos.getZ(vi))}`;
      let list = buckets.get(key);
      if (!list) {
        list = [];
        buckets.set(key, list);
      }
      list.push(t);
    }
  }

  // If indexed, convert to non-indexed so hard creases can hold split normals.
  const target = index ? geom.toNonIndexed() : geom;
  if (index) {
    geom.setIndex(null);
    for (const name of Object.keys(target.attributes)) {
      geom.setAttribute(name, target.getAttribute(name));
    }
  }

  const outPos = geom.getAttribute('position');
  const normals = new Float32Array(outPos.count * 3);
  const cosThresh = Math.cos(creaseAngleDeg * DEG);

  for (let t = 0; t < triCount; t++) {
    const nx = fnx[t], ny = fny[t], nz = fnz[t];
    for (let k = 0; k < 3; k++) {
      const vi = t * 3 + k;
      const key = `${q(outPos.getX(vi))},${q(outPos.getY(vi))},${q(outPos.getZ(vi))}`;
      const list = buckets.get(key);
      let sx = 0, sy = 0, sz = 0;
      if (list) {
        for (let j = 0; j < list.length; j++) {
          const ot = list[j];
          if (nx * fnx[ot] + ny * fny[ot] + nz * fnz[ot] >= cosThresh) {
            sx += fwx[ot];
            sy += fwy[ot];
            sz += fwz[ot];
          }
        }
      }
      const sl = Math.hypot(sx, sy, sz);
      if (sl > 1e-12) {
        normals[vi * 3] = sx / sl;
        normals[vi * 3 + 1] = sy / sl;
        normals[vi * 3 + 2] = sz / sl;
      } else {
        normals[vi * 3] = nx;
        normals[vi * 3 + 1] = ny;
        normals[vi * 3 + 2] = nz;
      }
    }
  }

  geom.setAttribute('normal', new THREE.BufferAttribute(normals, 3));
}
