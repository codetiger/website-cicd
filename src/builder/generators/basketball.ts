import * as THREE from 'three';
import { named, p, type GeneratorCtx } from './types';

/**
 * A size 7 basketball (75 cm round, 24 cm across): orange pebbled rubber with
 * black channels. The channels of an eight-panel ball are two great circles at
 * right angles plus two curved loops, one round each end of the axis they
 * share.
 *
 * Params: r (radius), seam (channel width).
 * Frame: origin on the floor under the ball's centre.
 */
export function basketball({ params, materials }: GeneratorCtx): THREE.Object3D {
  const r = p(params, 'r', 0.1194);
  const seam = p(params, 'seam', 0.006);
  const rubber = named(materials, 'ballRubber', { base: '#c4561f', rough: 0.78 });
  const channel = named(materials, 'ballSeam', { base: '#16110e', rough: 0.7 });

  const g = new THREE.Group();
  const ball = new THREE.Mesh(new THREE.SphereGeometry(r, 48, 32), rubber);
  ball.position.y = r;
  g.add(ball);

  // channels: thin tubes sunk halfway into the surface
  const loop = (f: (a: number) => THREE.Vector3) => {
    const pts: THREE.Vector3[] = [];
    for (let k = 0; k < 96; k++) pts.push(f((k / 96) * Math.PI * 2).normalize().multiplyScalar(r));
    const curve = new THREE.CatmullRomCurve3(pts, true, 'centripetal');
    const m = new THREE.Mesh(new THREE.TubeGeometry(curve, 160, seam / 2, 6, true), channel);
    m.position.y = r;
    g.add(m);
  };
  const V = (x: number, y: number, z: number) => new THREE.Vector3(x, y, z);
  loop((a) => V(Math.cos(a), Math.sin(a), 0)); // great circle across x-y
  loop((a) => V(0, Math.sin(a), Math.cos(a))); // great circle across y-z
  for (const sx of [-1, 1]) loop((a) => V(sx * 0.78, 0.62 * Math.sin(a), 0.95 * Math.cos(a))); // curved loops round ±x

  g.traverse((o) => {
    o.castShadow = true;
    o.receiveShadow = true;
  });
  return g;
}
