import * as THREE from 'three';
import type { RagdollData } from '../physics/ragdoll';

/**
 * Target poses in the body terms of human/ragdoll.yaml, in degrees from the rest (A-)pose:
 * flex, abduct (away from the middle), twist (outward), or a hinge's bend from straight.
 * Keys are part names; a name without its side (`upperarm`) sets both sides. Missing
 * joints stay at rest. Poses are plain numbers, so they blend and add up.
 */
export type JointAngles = { flex?: number; abduct?: number; twist?: number; bend?: number };
export type Pose = Record<string, JointAngles>;

const TERMS = ['flex', 'abduct', 'twist', 'bend'] as const;

/** Turns poses into per-part joint targets (rotation relative to the parent part) for `RagdollRig.drive`. */
export class PoseSpace {
  readonly names: string[];
  private axes: { flex?: THREE.Vector3; abduct?: THREE.Vector3; twist?: THREE.Vector3; bend?: THREE.Vector3 }[];
  private restBend: number[];

  constructor(readonly data: RagdollData) {
    this.names = data.parts.map((p) => p.name);
    this.axes = data.parts.map((p) => {
      const a = p.joint?.axes ?? {};
      const out: (typeof this.axes)[number] = {};
      for (const t of TERMS) if (a[t]) out[t] = new THREE.Vector3(...a[t]!);
      return out;
    });
    this.restBend = data.parts.map((p) => p.joint?.restBend ?? 0);
  }

  /** Per part, the angles a pose gives it (a `.L`/`.R` key over a side-free one). */
  angles(pose: Pose): JointAngles[] {
    return this.names.map((n) => {
      const side = n.endsWith('.L') || n.endsWith('.R');
      const base = side ? pose[n.slice(0, -2)] : undefined;
      return { ...base, ...pose[n] };
    });
  }

  /** Joint targets for a pose, into `out` (one per part; the root's is ignored). */
  targets(pose: Pose, out: THREE.Quaternion[]) {
    const q = new THREE.Quaternion();
    this.angles(pose).forEach((a, i) => {
      const t = (out[i] ??= new THREE.Quaternion()).identity();
      const ax = this.axes[i];
      const turn = (axis: THREE.Vector3 | undefined, deg: number | undefined) => {
        if (axis && deg) t.multiply(q.setFromAxisAngle(axis, THREE.MathUtils.degToRad(deg)));
      };
      if (ax.bend) {
        turn(ax.bend, (a.bend ?? this.restBend[i]) - this.restBend[i]);
      } else {
        // flex last, about the rest axes: what a person's `pose` does too
        turn(ax.flex, a.flex);
        turn(ax.abduct, a.abduct);
        turn(ax.twist, a.twist);
      }
    });
    return out;
  }
}

/** a + (b - a) * t, joint by joint and term by term (missing = rest; a missing bend = no change). */
export function blend(a: Pose, b: Pose, t: number): Pose {
  const out: Pose = {};
  for (const key of new Set([...Object.keys(a), ...Object.keys(b)])) {
    const x = a[key] ?? {}, y = b[key] ?? {};
    const j: JointAngles = {};
    for (const term of TERMS) {
      if (x[term] === undefined && y[term] === undefined) continue;
      const from = x[term] ?? (term === 'bend' ? y[term]! : 0);
      const to = y[term] ?? (term === 'bend' ? x[term]! : 0);
      j[term] = from + (to - from) * t;
    }
    out[key] = j;
  }
  return out;
}

/** b's angles added to a's (b's bends replace a's). */
export function add(a: Pose, b: Pose): Pose {
  const out: Pose = structuredClone(a);
  for (const [key, j] of Object.entries(b)) {
    const o = (out[key] ??= {});
    for (const term of TERMS) if (j[term] !== undefined) o[term] = term === 'bend' ? j[term] : (o[term] ?? 0) + j[term]!;
  }
  return out;
}

// ------------------------------------------------------------ the poses (procedural, until clips)

/** Standing at ease: arms hanging close to the body, knees soft. */
export const STAND: Pose = {
  abdomen: { flex: 2 },
  chest: { flex: 0 },
  head: { flex: 4 },
  upperarm: { abduct: -24, flex: -4, twist: 10 }, // hands clear of the thighs
  forearm: { bend: 18 },
  hand: { flex: 0 },
  thigh: { flex: -3, abduct: 1 },
  shin: { bend: 8 },
  foot: { flex: -3 },
};

/** Breathing and a slow sway, `t` in seconds (add it to STAND). */
export function breathing(t: number): Pose {
  const b = Math.sin(t * 2 * Math.PI * 0.23);
  const sway = Math.sin(t * 2 * Math.PI * 0.11);
  return {
    chest: { flex: -1.2 * b },
    head: { flex: 0.8 * b, abduct: 1.5 * sway },
    abdomen: { abduct: 0.8 * sway },
    upperarm: { abduct: 1.2 * b },
  };
}

/** Losing balance: arms out to catch it, knees bent. */
export const STUMBLE: Pose = {
  abdomen: { flex: 6 },
  chest: { flex: 4 },
  head: { flex: -10 },
  upperarm: { abduct: 25, flex: -35 },
  forearm: { bend: 35 },
  hand: { flex: -20 },
  thigh: { flex: -18 },
  shin: { bend: 30 },
  foot: { flex: 8 },
};

/** Arms and legs going, as when held up or flying: `t` in seconds. */
export function flail(t: number, speed = 1): Pose {
  const w = 2 * Math.PI * 1.4 * speed;
  const s = (phase: number) => Math.sin(w * t + phase);
  return {
    abdomen: { flex: 8 + 6 * s(1) },
    chest: { flex: 4, twist: 8 * s(0.5) },
    head: { flex: -15 + 10 * s(2) },
    'upperarm.L': { flex: -55 + 45 * s(0), abduct: 40 + 25 * s(1.2) },
    'upperarm.R': { flex: -55 + 45 * s(Math.PI), abduct: 40 + 25 * s(Math.PI + 1.2) },
    'forearm.L': { bend: 70 + 30 * s(0.8) },
    'forearm.R': { bend: 70 + 30 * s(Math.PI + 0.8) },
    hand: { flex: -25 },
    'thigh.L': { flex: -35 + 30 * s(Math.PI / 2), abduct: 12 },
    'thigh.R': { flex: -35 + 30 * s(-Math.PI / 2), abduct: 12 },
    'shin.L': { bend: 60 + 35 * s(Math.PI / 2 + 1) },
    'shin.R': { bend: 60 + 35 * s(-Math.PI / 2 + 1) },
    foot: { flex: 15 },
  };
}

/**
 * Seated at the desk chair with forearms forward and hands typing on the keyboard.
 * `restArmDeg` is the rest-pose upper-arm angle from straight down (~40° A-pose, ~90° T-pose),
 * so arms lower cleanly to desk height regardless of the character's bind pose.
 */
export function sitTyping(restArmDeg: number, t: number): Pose {
  const b = Math.sin(t * 2 * Math.PI * 0.23);
  const tapL = Math.sin(t * 2 * Math.PI * 2.1);
  const tapR = Math.sin(t * 2 * Math.PI * 2.1 + 2.4);
  const armAbduct = 18 - restArmDeg;
  return {
    abdomen: { flex: 7 },
    chest: { flex: 4 - 1.0 * b },
    head: { flex: 10 + 0.8 * b },
    'upperarm.L': { abduct: armAbduct, flex: -42, twist: -10 },
    'upperarm.R': { abduct: armAbduct, flex: -42, twist: -10 },
    'forearm.L': { bend: 80 + 2.5 * tapL },
    'forearm.R': { bend: 80 + 2.5 * tapR },
    'hand.L': { flex: -12 + 5 * tapL },
    'hand.R': { flex: -12 + 5 * tapR },
    thigh: { flex: -86, abduct: 6 },
    shin: { bend: 88 },
    foot: { flex: 4 },
  };
}

/** Seated on the chair away from the desk: relaxed posture with hands resting on lap/thighs. */
export function sitRelaxed(restArmDeg: number, t: number): Pose {
  const b = Math.sin(t * 2 * Math.PI * 0.23);
  const armAbduct = 14 - restArmDeg;
  return {
    abdomen: { flex: 4 },
    chest: { flex: 2 - 1.0 * b },
    head: { flex: 4 + 0.8 * b },
    upperarm: { abduct: armAbduct, flex: -22, twist: -8 },
    forearm: { bend: 62 },
    hand: { flex: -6 },
    thigh: { flex: -86, abduct: 6 },
    shin: { bend: 88 },
    foot: { flex: 4 },
  };
}

/** Lying where it fell: everything loose (the muscles are nearly off). */
export const LIMP: Pose = {};
