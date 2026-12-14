import * as THREE from 'three';

const Y = new THREE.Vector3(0, 1, 0);
const fmt = (m: number) => `${Math.round(m * 1000)} mm`;

/** Parallelogram: upper to lower pivot. */
export const LINK_GAP = 0.028;
export const KNUCKLE_R = 0.021;

/** The arm's rigid parts, in chain order. */
export const ARM_BONES = ['lower', 'rear', 'link', 'upper', 'gasBody', 'gasRod', 'front', 'head'] as const;
export type ArmBone = (typeof ARM_BONES)[number];

export interface ArmCfg {
  r1: number;
  l2: number;
  head: number;
  headRise: number;
  pivotH: number;
  maxTilt: number;
  wall: number;
  baseTop: number;
  postGap: number;
}

export interface ArmRig {
  cfg: ArmCfg;
  /** left (s = -1), then right (s = 1); `t` is the VESA plate centre, `E` the elbow (generator frame). */
  arms: { s: number; name: string; bones: Record<ArmBone, THREE.Object3D>; t: THREE.Vector3; E: THREE.Vector3 }[];
}

/** The rig of each built arm (keyed by the generator's root object). */
export const armRigs = new WeakMap<THREE.Object3D, ArmRig>();

export interface ArmSolution {
  /** VESA plate centre, moved into the arm's reach if it was out of it. */
  t: THREE.Vector3;
  /** Elbow axis (xz; y = 0). */
  E: THREE.Vector3;
  /** Forearm rise from the elbow to the head pivots. */
  dy: number;
  /** How the target was out of reach (then moved into it). */
  clamped: string[];
  /** What the real arm could not do at this pose. */
  bad: string[];
}

/**
 * Solves one arm (s = -1 left, 1 right) for a VESA plate centre `want`
 * (generator frame). The head knuckle sits `head` behind the plate; the
 * forearm's tilt follows from the plate height, which fixes its horizontal
 * length; the elbow is where the lower arm's circle meets the forearm's. Of the
 * two solutions, the one that keeps the elbow off the wall, behind the monitor,
 * on its own side and within the head's swivel range wins (and, when dragging,
 * the one nearer `prevE`, so the arm doesn't flip).
 */
export function solveArm(cfg: ArmCfg, s: number, want: THREE.Vector3, prevE?: THREE.Vector3, stick = 4): ArmSolution {
  const { r1, l2, head, headRise, pivotH, maxTilt, wall, baseTop, postGap } = cfg;
  const t = want.clone();
  const clamped: string[] = [];
  const P = new THREE.Vector3(0, baseTop, (s * postGap) / 2);

  let dy = t.y - headRise - pivotH;
  const dyMax = l2 * Math.sin(maxTilt);
  if (Math.abs(dy) > dyMax) {
    clamped.push(
      `${dy > 0 ? 'above' : 'below'} the arm's height range ` +
        `(VESA centre ${fmt(t.y)} above the desk; the arm reaches ${fmt(pivotH + headRise - dyMax)}-${fmt(pivotH + headRise + dyMax)})`,
    );
    dy = Math.sign(dy) * dyMax;
    t.y = pivotH + headRise + dy;
  }
  const reach = Math.sqrt(l2 * l2 - dy * dy); // forearm, horizontal

  // elbow: circle(P, r1) ∩ circle(K, reach)
  let ex = t.x + head - P.x,
    ez = t.z - P.z;
  let D = Math.hypot(ex, ez);
  const dMax = r1 + reach - 1e-5,
    dMin = Math.abs(r1 - reach) + 1e-5;
  if (D > dMax || D < dMin) {
    clamped.push(
      `${D > dMax ? 'out of reach' : 'too close to the base'} ` +
        `(head axis ${fmt(D)} from the post; the arm covers ${fmt(dMin)}-${fmt(dMax)} at this height)`,
    );
    const k = (D > dMax ? dMax : dMin) / Math.max(D, 1e-6);
    ex *= k;
    ez *= k;
    D = Math.hypot(ex, ez);
    t.x = P.x + ex - head;
    t.z = P.z + ez;
  }
  const a = (r1 * r1 - reach * reach + D * D) / (2 * D);
  const h = Math.sqrt(Math.max(0, r1 * r1 - a * a));
  const cands: { E: THREE.Vector3; bad: string[]; cost: number }[] = [];
  for (const sg of [-1, 1]) {
    const E = new THREE.Vector3(P.x + (a * ex - sg * h * ez) / D, 0, P.z + (a * ez + sg * h * ex) / D);
    const bad: string[] = [];
    let cost = 0;
    const wallGap = wall - (E.x + KNUCKLE_R + 0.002);
    if (wallGap < 0) {
      bad.push(`the elbow would be ${fmt(-wallGap)} into the wall`);
      cost += 10 - wallGap * 100;
    }
    const behind = E.x - KNUCKLE_R - t.x;
    if (behind < 0.005) {
      bad.push(`the elbow would hit the monitor's back (${fmt(0.005 - behind)} short)`);
      cost += 10 + (0.005 - behind) * 100;
    }
    if (s * E.z < 0.01) {
      bad.push('the elbow would cross the other arm');
      cost += 10;
    }
    const fdx = t.x + head - E.x,
      fdz = t.z - E.z;
    const swivel = THREE.MathUtils.radToDeg(Math.acos(THREE.MathUtils.clamp(-fdx / Math.hypot(fdx, fdz), -1, 1)));
    if (swivel > 90) {
      bad.push(`the head would need ${swivel.toFixed(0)}° of swivel (max 90°)`);
      cost += 5 + (swivel - 90) / 10;
    }
    cost += swivel / 180; // prefer the forearm pointing at the screen
    if (prevE) cost += E.distanceTo(prevE) * stick;
    cands.push({ E, bad, cost });
  }
  cands.sort((u, v) => u.cost - v.cost);
  return { t, E: cands[0].E, dy, clamped, bad: cands[0].bad };
}

/** Where the gas spring is fixed on the lower link (gs0) and the upper body (gs1). */
export function gasEnds(El: THREE.Vector3, Eu: THREE.Vector3, along: THREE.Vector3, ax: THREE.Vector3, up: THREE.Vector3) {
  return {
    gs0: El.clone().addScaledVector(ax, 0.045).addScaledVector(up, 0.006),
    gs1: Eu.clone().addScaledVector(along, 0.72).addScaledVector(up, -0.006),
  };
}

/** Each bone's frame (generator frame) for a solved pose. */
export function armFrames(cfg: ArmCfg, s: number, sol: ArmSolution): Record<ArmBone, THREE.Matrix4> {
  const { pivotH, head, baseTop, postGap } = cfg;
  const { t, E, dy } = sol;
  const V = (x: number, y: number, z: number) => new THREE.Vector3(x, y, z);
  const basis = (o: THREE.Vector3, x: THREE.Vector3, y: THREE.Vector3, z: THREE.Vector3) =>
    new THREE.Matrix4().makeBasis(x, y, z).setPosition(o);
  const P = V(0, baseTop, (s * postGap) / 2);
  const K = V(t.x + head, 0, t.z);
  const dir = V(E.x - P.x, 0, E.z - P.z).normalize();
  const fd = V(K.x - E.x, 0, K.z - E.z).normalize();
  const side = new THREE.Vector3().crossVectors(fd, Y).normalize();
  const Eu = V(E.x, pivotH, E.z),
    El = Eu.clone().add(V(0, -LINK_GAP, 0));
  const Fu = V(K.x, pivotH + dy, K.z);
  const along = Fu.clone().sub(Eu);
  const ax = along.clone().normalize();
  const up = new THREE.Vector3().crossVectors(side, ax).normalize();
  const { gs0, gs1 } = gasEnds(El, Eu, along, ax, up);
  const gx = gs1.clone().sub(gs0).normalize();
  const gy = new THREE.Vector3().crossVectors(side, gx).normalize();
  return {
    lower: basis(P, dir, Y, new THREE.Vector3().crossVectors(dir, Y)),
    rear: basis(Eu, fd, Y, side),
    link: basis(El, ax, up, side),
    upper: basis(Eu, ax, up, side),
    gasBody: basis(gs0, gx, gy, side),
    gasRod: basis(gs1, gx, gy, side),
    front: basis(Fu, fd, Y, side),
    head: new THREE.Matrix4().makeTranslation(t.x, t.y, t.z),
  };
}
