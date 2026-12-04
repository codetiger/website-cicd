import * as THREE from 'three';
import { roundedBoxGeometry } from '../../geometryCache';

/** Small mesh helpers shared by generators. */

export const Y = new THREE.Vector3(0, 1, 0);

export function cylinder(at: THREE.Vector3, r: number, h: number, mat: THREE.Material, axis: 'x' | 'y' | 'z' = 'y', seg = 32) {
  const mesh = new THREE.Mesh(new THREE.CylinderGeometry(r, r, h, seg), mat);
  if (axis === 'x') mesh.rotation.z = Math.PI / 2;
  if (axis === 'z') mesh.rotation.x = Math.PI / 2;
  mesh.position.copy(at);
  return mesh;
}

export function box(at: THREE.Vector3, size: [number, number, number], mat: THREE.Material, radius = 0.002) {
  const mesh = new THREE.Mesh(roundedBoxGeometry(size[0], size[1], size[2], 2, Math.min(radius, ...size.map((v) => v / 2.01))), mat);
  mesh.position.copy(at);
  return mesh;
}

/** A cylinder whose axis runs from a to b. */
export function rod(a: THREE.Vector3, b: THREE.Vector3, r: number, mat: THREE.Material, seg = 20) {
  const d = b.clone().sub(a);
  const mesh = new THREE.Mesh(new THREE.CylinderGeometry(r, r, d.length(), seg), mat);
  mesh.quaternion.setFromUnitVectors(Y, d.normalize());
  mesh.position.copy(a).add(b).multiplyScalar(0.5);
  return mesh;
}

/** A rounded box turned about the vertical so its local +x points along `dir` (horizontal). */
export function yawBox(at: THREE.Vector3, size: [number, number, number], dir: THREE.Vector3, mat: THREE.Material, radius = 0.002) {
  const mesh = box(at, size, mat, radius);
  mesh.rotation.y = Math.atan2(-dir.z, dir.x);
  return mesh;
}

/** Mesh whose geometry is authored in a local frame with axes x, y, z (unit, right-handed) at `origin`. */
export function placed(geo: THREE.BufferGeometry, mat: THREE.Material, origin: THREE.Vector3, x: THREE.Vector3, y: THREE.Vector3, z: THREE.Vector3) {
  const mesh = new THREE.Mesh(geo, mat);
  mesh.quaternion.setFromRotationMatrix(new THREE.Matrix4().makeBasis(x, y, z));
  mesh.position.copy(origin);
  return mesh;
}

/** Rounded-rectangle outline (w across, h tall, corner radius r) as 2D points, counter-clockwise. */
export function roundRect(w: number, h: number, r: number, seg = 4): [number, number][] {
  r = Math.min(r, w / 2, h / 2);
  const pts: [number, number][] = [];
  const corners: [number, number, number][] = [
    [w / 2 - r, h / 2 - r, 0], [-w / 2 + r, h / 2 - r, 90], [-w / 2 + r, -h / 2 + r, 180], [w / 2 - r, -h / 2 + r, 270],
  ];
  for (const [cx, cy, a0] of corners) {
    for (let i = 0; i <= seg; i++) {
      const a = THREE.MathUtils.degToRad(a0 + (90 * i) / seg);
      pts.push([cx + r * Math.cos(a), cy + r * Math.sin(a)]);
    }
  }
  return pts;
}

/**
 * Sweeps a convex 2D profile along a path. Profile points are (across, normal):
 * `across` runs along the fixed `side` vector, `normal` along side x tangent.
 * Use for planar bent parts (side = the plane's normal), so the section never twists.
 */
export function sweep(path: THREE.Vector3[], side: THREE.Vector3, profile: [number, number][], mat: THREE.Material) {
  const n = profile.length;
  const pos: number[] = [];
  const idx: number[] = [];
  const s = side.clone().normalize();
  const ring = (i: number) => {
    const t = path[Math.min(i + 1, path.length - 1)].clone().sub(path[Math.max(i - 1, 0)]).normalize();
    const nrm = new THREE.Vector3().crossVectors(s, t).normalize();
    return profile.map(([a, b]) => path[i].clone().addScaledVector(s, a).addScaledVector(nrm, b));
  };
  const rings = path.map((_, i) => ring(i));
  for (const r of rings) for (const v of r) pos.push(v.x, v.y, v.z);
  for (let i = 0; i < rings.length - 1; i++) {
    for (let j = 0; j < n; j++) {
      const a = i * n + j, b = i * n + ((j + 1) % n), c = a + n, d = b + n;
      idx.push(a, c, b, b, c, d);
    }
  }
  // end caps (separate vertices so they shade flat)
  for (const [ri, flip] of [[0, true], [rings.length - 1, false]] as const) {
    const base = pos.length / 3;
    for (const v of rings[ri]) pos.push(v.x, v.y, v.z);
    for (let j = 1; j < n - 1; j++) idx.push(...(flip ? [base, base + j + 1, base + j] : [base, base + j, base + j + 1]));
  }
  const geo = new THREE.BufferGeometry();
  geo.setAttribute('position', new THREE.Float32BufferAttribute(pos, 3));
  geo.setIndex(idx);
  geo.computeVertexNormals();
  return new THREE.Mesh(geo, mat);
}

/** Points along a cubic Bezier. */
export function bezier(a: THREE.Vector3, b: THREE.Vector3, c: THREE.Vector3, d: THREE.Vector3, n = 24) {
  const curve = new THREE.CubicBezierCurve3(a, b, c, d);
  return curve.getPoints(n);
}
