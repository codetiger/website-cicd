import * as THREE from 'three';
import { ConvexGeometry } from 'three/addons/geometries/ConvexGeometry.js';
import type { Shape } from './shapes';

export type WireSource =
  | Shape
  | { kind: 'sphere'; r: number; at: THREE.Vector3 }
  | { kind: 'cylinder'; r: number; hh: number; at: THREE.Vector3 }
  | { kind: 'capsule'; r: number; hh: number; at: THREE.Vector3; quat?: THREE.Quaternion };

/**
 * Line segments (x, y, z pairs) outlining a collider in its body's frame. Statics
 * are built at the body pose they get, so theirs are in world space.
 */
export function wireOf(s: WireSource, p?: THREE.Vector3, q?: THREE.Quaternion): Float32Array {
  let geo: THREE.BufferGeometry;
  const m = new THREE.Matrix4();
  if (s.kind === 'box') {
    geo = new THREE.EdgesGeometry(new THREE.BoxGeometry(s.half.x * 2, s.half.y * 2, s.half.z * 2));
    m.compose(s.center, s.quat, new THREE.Vector3(1, 1, 1)); // the box's own frame inside its body
    if (p) m.identity().compose(p, q!, new THREE.Vector3(1, 1, 1)); // a static: its body sits at the box
  } else if (s.kind === 'hull') {
    const pts: THREE.Vector3[] = [];
    for (let i = 0; i < s.points.length; i += 3) pts.push(new THREE.Vector3(s.points[i], s.points[i + 1], s.points[i + 2]));
    geo = new THREE.EdgesGeometry(new ConvexGeometry(pts));
  } else if (s.kind === 'mesh') {
    const g = new THREE.BufferGeometry();
    g.setAttribute('position', new THREE.BufferAttribute(s.vertices, 3));
    g.setIndex(new THREE.BufferAttribute(s.indices, 1));
    geo = new THREE.WireframeGeometry(g);
    g.dispose();
  } else if (s.kind === 'sphere') {
    geo = new THREE.WireframeGeometry(new THREE.SphereGeometry(s.r, 12, 8));
    m.makeTranslation(s.at);
  } else if (s.kind === 'cylinder') {
    geo = new THREE.EdgesGeometry(new THREE.CylinderGeometry(s.r, s.r, s.hh * 2, 16));
    m.makeTranslation(s.at);
  } else {
    geo = new THREE.WireframeGeometry(new THREE.CapsuleGeometry(s.r, s.hh * 2, 3, 10));
    if (s.quat) m.compose(s.at, s.quat, new THREE.Vector3(1, 1, 1));
    else m.makeTranslation(s.at);
  }
  geo.applyMatrix4(m);
  const out = new Float32Array(geo.getAttribute('position').array);
  geo.dispose();
  return out;
}

export function concatFloatArrays(parts: Float32Array[]): Float32Array {
  const out = new Float32Array(parts.reduce((a, p) => a + p.length, 0));
  let o = 0;
  for (const p of parts) {
    out.set(p, o);
    o += p.length;
  }
  return out;
}
