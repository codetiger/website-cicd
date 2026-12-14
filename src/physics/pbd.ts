import type * as THREE from 'three';

/** Moving capsule (segment a -> b, radius r) that pushes cloth particles out of its way. */
export interface CapsuleToucher {
  a: THREE.Vector3;
  b: THREE.Vector3;
  r: number;
}

/**
 * Pushes particle at offset `p` in `pos` out of the capsule `(ax,ay,az) -> (ax+abx,ay+aby,az+abz)`
 * with radius `r`. `ab2` is `abx*abx + aby*aby + abz*abz`.
 */
export function pushOutOfCapsule(
  pos: Float32Array,
  p: number,
  ax: number,
  ay: number,
  az: number,
  abx: number,
  aby: number,
  abz: number,
  ab2: number,
  r: number,
  minDist2 = 0,
) {
  const px = pos[p] - ax, py = pos[p + 1] - ay, pz = pos[p + 2] - az;
  let u = ab2 > 0 ? (px * abx + py * aby + pz * abz) / ab2 : 0;
  if (u < 0) u = 0;
  else if (u > 1) u = 1;
  const dx = px - abx * u, dy = py - aby * u, dz = pz - abz * u;
  const d2 = dx * dx + dy * dy + dz * dz;
  if (d2 >= r * r || d2 < minDist2) return;
  const d = Math.sqrt(d2) || 1e-6;
  const k = (r - d) / d;
  pos[p] += dx * k;
  pos[p + 1] += dy * k;
  pos[p + 2] += dz * k;
}
