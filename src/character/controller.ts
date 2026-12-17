import * as THREE from 'three';
import type { RagdollData } from '../physics/ragdoll';
import { worldPose, type Motion } from './motion';
import { pathLength, pointAlong } from './walk';
import { add, blend, breathing, flail, LIMP, PoseSpace, sitRelaxed, sitTyping, STAND, STUMBLE, type Pose } from './pose';

/**
 * What a controller can sense and do to the character's body: the seam between behaviour
 * and physics. `Physics` implements it on the ragdoll; a learned policy would be another
 * `Controller` on the same body.
 */
export interface CharacterBody {
  readonly data: RagdollData;
  /** Held by the player's hand, and by which part (-1: not held). */
  readonly held: boolean;
  readonly heldPart: number;
  /** Counts the pokes it has had. */
  readonly knocks: number;
  /**
   * How a held body is held: `hold` hangs it from the hand (picked up), `tug` pulls the held
   * point softly towards the hand, harder the further it is (it is standing).
   */
  setGrip(mode: 'hold' | 'tug'): void;
  /** There is room to stand at `at` (on the floor). */
  canStand(at: THREE.Vector3): boolean;
  /** Moves a part towards a world pose over `dt` by its velocities (still colliding). */
  track(part: number, p: THREE.Vector3, q: THREE.Quaternion, dt: number): void;
  /** Its bodies are awake (forces would wake them up again). */
  readonly awake: boolean;
  pose(part: number, p: THREE.Vector3, q: THREE.Quaternion): void;
  velocity(part: number, lin: THREE.Vector3, ang?: THREE.Vector3): void;
  /** Height of what is under `at` (not the character itself), looking down `depth` metres; null if nothing. */
  ground(at: THREE.Vector3, depth: number): number | null;
  setStrength(strength: number | number[]): void;
  drive(targets: THREE.Quaternion[]): void;
  addForce(part: number, f: THREE.Vector3, at?: THREE.Vector3): void;
  addTorque(part: number, t: THREE.Vector3): void;
  /** Puts the body to sleep as it is (it wakes when touched, held or pushed). */
  sleep(): void;
  /** Wakes it (to move it while it sleeps). */
  wake(): void;
  /** Enables or disables ragdoll-vs-chair collisions (disabled while seated so the chair holds the character cleanly). */
  setChairCollision?(enabled: boolean): void;
  /** Teleports all parts directly to a world pose (zero velocity, deactivated — e.g. seated). */
  snap?(positions: THREE.Vector3[], rotations: THREE.Quaternion[]): void;
  /** Teleports all parts directly to a world pose (zero velocity, activated — e.g. standing without T-pose). */
  placePose?(positions: THREE.Vector3[], rotations: THREE.Quaternion[]): void;
}

export interface Controller {
  readonly state: string;
  /** It has something to do even while the body sleeps (getting up): keep stepping. */
  readonly busy: boolean;
  /** Standing still in its rest place (after it was stood somewhere, or a reset). */
  reset(body?: CharacterBody, spawn?: THREE.Matrix4): void;
  /** Once per physics step, before it. */
  step(dt: number, body: CharacterBody): void;
}

export type BehaviourState = 'standing' | 'sitting' | 'walking' | 'stumble' | 'fallen' | 'getup' | 'held' | 'airborne';

/**
 * Tuning. The strings are the puppet's: forces and torques from nowhere that a person makes
 * with balance (a lift at the pelvis, its centre kept over the feet, the trunk and head kept
 * upright, the heading kept). Spring rates are in Hz for the whole body.
 */
export const BEHAVIOUR = {
  liftHz: 1.4,
  /** Share of the weight the lift carries without being asked (the legs do the rest). */
  liftCarry: 0.5,
  liftMax: 1.3,
  balanceHz: 0.9,
  balanceHzStumble: 1.3,
  /** Most horizontal pull, in body weights. */
  balanceMax: 0.2,
  /**
   * Past this lean (degrees) the strings start to let go, and past `giveUp` they are gone: a
   * nudge makes it wobble, a shove knocks it over.
   */
  holdUntil: 8,
  giveUp: 20,
  /**
   * Upright torque per radian of lean for the trunk as a whole (N·m), and for the head; yaw
   * per radian off the heading. Damping: N·m·s per rad/s. The trunk's act on its shared
   * motion, shared out over pelvis, abdomen and chest by mass: damping one light part on its
   * own at these rates would go unstable at 60 steps a second.
   */
  upright: 700,
  uprightDamping: 40,
  head: 25,
  headDamping: 1.2,
  yaw: 200,
  yawDamping: 60,
  /** Standing loses its balance past these: centre off the feet (m), lean (degrees), drift (m/s). */
  stumbleAt: { off: 0.1, tilt: 14, speed: 0.5 },
  /** Back to standing when below these for `calm` seconds. */
  steadyAt: { off: 0.05, tilt: 7, speed: 0.15, calm: 0.4 },
  /** It falls past this lean, or with the pelvis below this share of its standing height. */
  fallTilt: 45,
  fallHeight: 0.55,
  stumbleFor: 2.5,
  /** Standing calmly this long (no part faster than `restSpeed`, m/s): it goes to sleep, and no frames are drawn. */
  restAfter: 4,
  restSpeed: 0.2,
  /**
   * Held while on its feet it is tugged (the rest of it keeps standing; the held limb gives,
   * at this strength); off its feet this long (s), it hangs from the hand instead.
   */
  tuggedLimb: 0.2,
  liftedAfter: 0.2,
  /** Lying there this long (s), and still (no part faster than `lieSpeed`), it gets up. */
  lieFor: 1.2,
  lieSpeed: 0.3,
  /**
   * Getting up: the clip played this much faster, after a blend from how it lies into the
   * clip's first frame (s). It may shift this far (m) to find room to stand, further after
   * a failed try. A body part lagging its place by `getupLag` (m) means something is in the
   * way: it gives up and lies there again.
   */
  getupSpeed: 1.25,
  getupBlend: 0.5,
  getupShift: 0.5,
  getupShiftFailed: 1.5,
  getupLag: 0.3,
  /**
   * A clip starts at the moment in its first `getupFrom` share that looks most like how it
   * lies, if that is within `getupMatch` (metres of height plus a quarter of the tilts' sines).
   */
  getupFrom: 0.6,
  getupMatch: 0.75,
  /** Its last seconds blend into the standing pose. */
  getupSettle: 0.6,
  /**
   * After this many failed tries, or without a clip, it straightens up into the standing
   * pose over `popTime` (s): sliding out along the floor to where there is room first (from
   * under the desk), then rising. Falling again within `popHeld` (s) of it marks the spot bad.
   */
  popAfter: 2,
  popTime: 1.6,
  popHeld: 1.5,
  /** Nowhere to stand this many times running: it stays down until it is touched again. */
  giveUpAfter: 4,
  /**
   * Looking at something (`lookAt`), each layer takes what the one before can't reach: the
   * eyes (degrees either way), the head, the spine. Pitch: head up and down, eyes up and
   * down. Each follows with its own lag (s): the eyes first, the spine last.
   */
  eyesReach: 30,
  eyesPitchReach: 25,
  headReach: 70,
  headUp: 35,
  headDown: 30,
  spineReach: 30,
  /** The spine's share of a turn, before the head's limit asks for more. */
  spineShare: 0.3,
  eyesLag: 0.05,
  headLag: 0.25,
  spineLag: 0.5,
  /** Further off than this (degrees) for `turnAfter` (s): it turns to face it, stepping. */
  turnPast: 50,
  turnAfter: 0.5,
  /** Without a turn clip: the turn takes this long (s). */
  turnTime: 1,
  /**
   * Walking: at this share of the walk clip's own speed, speeding up and slowing down at
   * `walkAccel` (m/s²), turning at most `walkTurn` (degrees a second) towards the path
   * `walkAhead` metres on. Further off than `walkTurnOnSpot` (degrees) it turns before it
   * goes on. Its pelvis lagging by `getupLag` means something is in the way: it stops, and
   * after `walkBlocked` of those it gives up on where it was going.
   */
  walkPace: 0.8,
  walkAccel: 1.6,
  walkTurn: 220,
  walkAhead: 0.35,
  walkTurnOnSpot: 60,
  walkBlocked: 3,
};

const UP = new THREE.Vector3(0, 1, 0);
const STRENGTH: Record<BehaviourState, { body: number; arms: number }> = {
  standing: { body: 1, arms: 0.7 },
  sitting: { body: 0, arms: 0 }, // tracked cleanly onto the chair seat & keyboard
  walking: { body: 0, arms: 0 }, // it follows the clip by its velocities
  stumble: { body: 1, arms: 0.8 },
  getup: { body: 0, arms: 0 }, // it follows the clip by its velocities
  held: { body: 0.35, arms: 0.35 },
  airborne: { body: 0.4, arms: 0.4 },
  fallen: { body: 0, arms: 0 },
};

/** Clips the controller plays instead of its procedural poses (`motionsFor`): standing idle, and flailing in the air. */
export interface BehaviourMotions {
  idle?: Motion;
  flail?: Motion;
  /** Getting up from lying on its back, and on its front (with their pelvis tracks). */
  getupBack?: Motion;
  getupFront?: Motion;
  /** Turning on the spot, about 90° to its left and right (their pelvis tracks turn). */
  turnLeft?: Motion;
  turnRight?: Motion;
  /** A walk cycle (its `speed` set: the pelvis track only bobs and sways). */
  walk?: Motion;
}

/** A walk under way along `path` (on the floor at `floor`). */
interface Walk {
  path: THREE.Vector3[];
  len: number;
  floor: number;
  /** How far along (m), at what speed (m/s), facing which way (rad), where in the cycle (clip s), how far into the walk pose (0 to 1). */
  d: number;
  v: number;
  heading: number;
  phase: number;
  blend: number;
  /** The last step: the moment in the cycle (both feet down) it lands on as it gets there. */
  land: number | null;
}

/** Where it looks, in radians from straight ahead: yaw to its left, pitch up. */
export interface Gaze {
  eyeYaw: number;
  eyePitch: number;
  headYaw: number;
  headPitch: number;
  spineYaw: number;
}

/** A get-up under way: a clip placed where it lies (turned by `yaw`, moved by `off`), or straightening up on the spot. */
interface GetUp {
  motion: Motion | null;
  /** Where in the clip it starts (s). */
  start: number;
  yaw: THREE.Quaternion;
  off: THREE.Vector3;
  /** How it lay when it started: the pelvis, and each joint's turn from its parent. */
  fromP: THREE.Vector3;
  fromQ: THREE.Quaternion;
  fromJoint: THREE.Quaternion[];
  /** Straightening up: the pelvis's standing pose. */
  standP?: THREE.Vector3;
  duration: number;
}

type CharacterSense = ReturnType<BehaviourController['sense']>;

/** Clumsy-but-trying behaviour: stands, wobbles, falls, flails when picked up or thrown. */
export class BehaviourController implements Controller {
  state: BehaviourState = 'standing';
  /** Seconds in this state. */
  t = 0;
  /** What it sensed last step (for tests and debugging). */
  last: CharacterSense | null = null;
  /** Called when the state changes. */
  onState?: (state: BehaviourState, from: BehaviourState) => void;
  /** Called when it is poked. */
  onPoke?: () => void;
  /** What it looks at (world), or null: straight ahead. Whoever watches it sets this (the sandbox: the camera, while it can see it). */
  lookAt: THREE.Vector3 | null = null;
  /** Where its eyes are in its head part's frame (the mesh knows: `CharacterView.eyeOffset`). */
  readonly eyeOffset = new THREE.Vector3(0, 0.15, 0.09);
  /** Where it looks now (the face turns its eyes by this). */
  readonly gaze: Gaze = { eyeYaw: 0, eyePitch: 0, headYaw: 0, headPitch: 0, spineYaw: 0 };
  /**
   * Where it is to walk to (it goes when it is standing), and how it finds the way there:
   * a path over the floor from where it is, or null if there is none. Whoever sets `goal`
   * sets `planner` (the sandbox: `findPath` over `canStand`).
   */
  goal: THREE.Vector3 | null = null;
  planner?: (from: THREE.Vector3, to: THREE.Vector3) => THREE.Vector3[] | null;
  /** Called when it gets where it was going (or gives up: `false`). */
  onArrive?: (arrived: boolean) => void;
  private walk: Walk | null = null;
  private blocked = 0;
  private walkTargets: THREE.Quaternion[] = [];
  /** Moments in the walk cycle with both feet on the floor (s): it starts and stops on these. */
  private restPhases: number[] = [];
  /** Turning on the spot: the clip (or none), the heading it started from, how far to turn (rad), and the time in. */
  private turn: { motion: Motion | null; from: number; amount: number; t: number } | null = null;
  private offFor = 0;
  /** Until then (clock) it is still finding its feet after a turn. */
  private settled = 0;
  /** The head and spine moving to where it looks. */
  private gazing = false;
  /** Per part: the sign that turns a twist to its left, and a head flex up. */
  private sign = { head: 1, chest: 1, abdomen: 1, up: 1 };
  private gazeTargets: THREE.Quaternion[] = [];
  private clock = 0;
  private calm = 0;
  private steady = 0;
  private heading: number | null = null;
  private getup: GetUp | null = null;
  private fails = 0;
  private nowhere = 0;
  private retryAt = 0;
  private knocks = -1;
  private lifted = 0;
  /** The held limb (weak while tugged). */
  private limb: boolean[] = [];
  private wantP: THREE.Vector3[] = [];
  private wantQ: THREE.Quaternion[] = [];
  private lastP: THREE.Vector3[] = [];
  private tracking = false;
  /** Where straightening up didn't hold (it fell again), to try elsewhere. */
  private badSpots: THREE.Vector3[] = [];
  private popped: THREE.Vector3 | null = null;
  /** Why the last get-up straightened up instead of playing a clip, or '' (debugging). */
  why = '';
  private poses: PoseSpace | null = null;
  private targets: THREE.Quaternion[] = [];
  private standTargets: THREE.Quaternion[] = [];
  private idx = { pelvis: 0, abdomen: 0, chest: 0, head: 0, footL: 0, footR: 0 };
  /** Pelvis, abdomen and chest, and their share of the trunk's mass. */
  private trunk: { part: number; share: number }[] = [];
  private arms: boolean[] = [];
  private comOffset: THREE.Vector3[] = [];
  private restHeight = 1;
  /** Rest-pose upper-arm angle from straight down (degrees: ~40° A-pose, ~90° T-pose). */
  private restArmDeg = 40;
  /** Live chair seat pose provider (pelvis world position, facing yaw, and whether the chair is at the desk). */
  private seatSource: (() => { position: THREE.Vector3; yaw: number; atDesk: boolean } | null) | null = null;
  private startSeated = false;
  private sitQ = new THREE.Quaternion();
  /** 1 while typing at the desk, smoothly blending to 0 if the chair is rolled away from the desk. */
  private typingBlend = 1;
  /** True during brief reading pauses while seated at the desk so on-demand rendering can settle. */
  private sitPaused = false;
  private lastSeatPos = new THREE.Vector3();
  private lastSeatYaw = NaN;
  private chairColliding = true;
  /** How far the trunk leans in the standing pose (degrees). */
  private standLean = 0;
  // scratch
  private p = new THREE.Vector3();
  private q = new THREE.Quaternion();
  private v = new THREE.Vector3();
  private w = new THREE.Vector3();

  constructor(private motions: BehaviourMotions = {}) {}

  /** Walks to `to` (on the floor; the nearest place it can reach). */
  goTo(to: THREE.Vector3) {
    this.goal = to.clone();
    this.blocked = 0;
    const w = this.walk, at = this.last?.pelvis;
    if (this.state === 'walking' && w && at) {
      // already walking: on from here, in stride
      const path = this.planner?.(new THREE.Vector3(at.x, w.floor, at.z), to);
      if (path && path.length > 1) {
        Object.assign(w, { path, len: pathLength(path), d: 0, land: null });
        return;
      }
    }
    if (this.state !== 'walking') this.walk = null;
  }

  /** Starts (and resets) the character seated using `source` (live chair transform) when the chair is at the desk. */
  sitAt(source: () => { position: THREE.Vector3; yaw: number; atDesk: boolean } | null) {
    this.seatSource = source;
    this.startSeated = true;
  }

  /** Switches spawn/reset back to standing (e.g. pressing C to stand in front of you). */
  standUp() {
    this.startSeated = false;
  }

  reset(body?: CharacterBody, spawn?: THREE.Matrix4) {
    const cur = this.startSeated ? this.seatSource?.() : null;
    this.typingBlend = cur?.atDesk ? 1 : 0;
    this.go(cur?.atDesk ? 'sitting' : 'standing');
    this.goal = null;
    this.walk = null;
    this.heading = null;
    this.calm = 0;
    this.fails = 0;
    this.nowhere = 0;
    this.getup = null;
    this.badSpots = [];
    this.popped = null;
    this.gaze.eyeYaw = 0;
    this.gaze.eyePitch = 0;
    this.gazing = false;
    this.lookAt = null;
    this.turn = null;
    this.offFor = 0;
    this.settled = 0;
    this.lifted = 0;
    this.blocked = 0;
    this.tracking = false;
    this.why = '';

    if (!body) return;
    if (!this.poses || this.poses.data !== body.data) this.setup(body.data);

    if (this.state === 'sitting' && cur) {
      if (this.chairColliding) {
        this.chairColliding = false;
        body.setChairCollision?.(false);
      }
      this.heading = cur.yaw;
      this.poses!.targets(sitTyping(this.restArmDeg, this.clock), this.targets);
      this.sitQ.setFromAxisAngle(UP, cur.yaw);
      worldPose(body.data, cur.position, this.sitQ, this.targets, this.wantP, this.wantQ);
      body.setStrength(0);
      body.snap?.(this.wantP, this.wantQ);
      this.tracking = true;
      return;
    }

    if (!this.chairColliding) {
      this.chairColliding = true;
      body.setChairCollision?.(true);
    }
    if (this.motions.idle) this.motions.idle.sample(this.clock, this.targets);
    else this.poses!.targets(STAND, this.targets);
    if (spawn) {
      const rootP = new THREE.Vector3(...body.data.parts[this.idx.pelvis].position).applyMatrix4(spawn);
      const rootQ = new THREE.Quaternion();
      spawn.decompose(new THREE.Vector3(), rootQ, new THREE.Vector3());
      const fwd = new THREE.Vector3(0, 0, 1).applyQuaternion(rootQ);
      this.heading = Math.atan2(fwd.x, fwd.z);
      worldPose(body.data, rootP, rootQ, this.targets, this.wantP, this.wantQ);
      body.placePose?.(this.wantP, this.wantQ);
    }
    const st = STRENGTH.standing;
    body.setStrength(this.arms.map((arm) => (arm ? st.arms : st.body)));
    body.drive(this.targets);
  }

  get busy() {
    if (this.state === 'sitting') return !this.sitPaused;
    if (this.state === 'standing') return this.gazing || !!this.turn || !!this.goal;
    return !(this.state === 'fallen' && this.nowhere >= BEHAVIOUR.giveUpAfter);
  }

  step(dt: number, body: CharacterBody) {
    if (!this.poses || this.poses.data !== body.data) this.setup(body.data);
    this.clock += dt;
    this.t += dt;
    const s = this.sense(body);
    this.last = s;
    const knocked = this.knocks >= 0 && body.knocks !== this.knocks;
    this.knocks = body.knocks;
    if (knocked) this.onPoke?.();
    if (knocked || body.held) this.nowhere = 0; // touched: worth another try
    this.transition(dt, s, body, knocked);
    const wantChairCol = this.state !== 'sitting';
    if (wantChairCol !== this.chairColliding) {
      this.chairColliding = wantChairCol;
      body.setChairCollision?.(wantChairCol);
    }
    this.act(dt, s, body);
  }

  private setup(data: RagdollData) {
    this.poses = new PoseSpace(data);
    const at = (n: string) => {
      const i = data.parts.findIndex((p) => p.name === n);
      if (i < 0) throw new Error(`character: no ragdoll part ${n}`);
      return i;
    };
    this.idx = { pelvis: at('pelvis'), abdomen: at('abdomen'), chest: at('chest'), head: at('head'), footL: at('foot.L'), footR: at('foot.R') };
    this.arms = data.parts.map((p) => /^(upperarm|forearm|hand)\./.test(p.name));
    this.limb = data.parts.map(() => false);
    this.comOffset = data.parts.map((p) => {
      const s = p.shape;
      return s.type === 'capsule' ? new THREE.Vector3(...s.a).add(new THREE.Vector3(...s.b)).multiplyScalar(0.5) : new THREE.Vector3(...s.center);
    });
    this.restHeight = data.parts[this.idx.pelvis].position[1];
    const ua = data.parts.find((p) => p.name === 'upperarm.L');
    const fa = data.parts.find((p) => p.name === 'forearm.L');
    if (ua && fa) {
      const armDir = new THREE.Vector3(...fa.position).sub(new THREE.Vector3(...ua.position)).normalize();
      this.restArmDeg = THREE.MathUtils.radToDeg(armDir.angleTo(new THREE.Vector3(0, -1, 0)));
    }
    const trunk = [this.idx.pelvis, this.idx.abdomen, this.idx.chest];
    const tm = trunk.reduce((a, i) => a + data.parts[i].mass, 0);
    this.trunk = trunk.map((part) => ({ part, share: data.parts[part].mass / tm }));
    this.targets = data.parts.map(() => new THREE.Quaternion());
    this.standTargets = this.motions.idle ? this.motions.idle.sample(0, []) : this.poses.targets(STAND, []);
    // the walk's double-support moments (one each step, half a cycle apart): its higher ankle at its lowest
    const walk = this.motions.walk;
    this.restPhases = [];
    if (walk) {
      const n = 60, high: number[] = [], rp = new THREE.Vector3(), rq = new THREE.Quaternion(), P: THREE.Vector3[] = [], Q: THREE.Quaternion[] = [];
      for (let k = 0; k < n; k++) {
        const t = (k / n) * walk.duration;
        walk.rootAt(t, rp, rq);
        worldPose(data, rp, rq, walk.sample(t, []), P, Q);
        high.push(Math.max(P[this.idx.footL].y, P[this.idx.footR].y));
      }
      const k0 = high.indexOf(Math.min(...high));
      let k1 = -1;
      for (let j = Math.round(n / 3); j <= Math.round((2 * n) / 3); j++) {
        const k = (k0 + j) % n;
        if (k1 < 0 || high[k] < high[k1]) k1 = k;
      }
      this.restPhases = [k0, k1].sort((a, b) => a - b).map((k) => (k / n) * walk.duration);
    }
    // which way a twist turns the head and the spine, and a flex tips the head: by trying
    const fwd = (part: number, pose: Pose) => new THREE.Vector3(0, 0, 1).applyQuaternion(this.poses!.targets(pose, [])[part]);
    this.sign = {
      head: Math.sign(fwd(this.idx.head, { head: { twist: 10 } }).x) || 1,
      chest: Math.sign(fwd(this.idx.chest, { chest: { twist: 10 } }).x) || 1,
      abdomen: Math.sign(fwd(this.idx.abdomen, { abdomen: { twist: 10 } }).x) || 1,
      up: Math.sign(fwd(this.idx.head, { head: { flex: 10 } }).y) || 1,
    };
    // the standing pose's own lean: chain the trunk's targets from an upright pelvis
    const t = this.standTargets;
    const up = new THREE.Vector3(), q = new THREE.Quaternion();
    for (const { part, share } of this.trunk) {
      q.identity();
      for (let i = part; i > this.idx.pelvis; i = data.parts[i].parent) q.premultiply(t[i]);
      up.addScaledVector(UP.clone().applyQuaternion(q), share);
    }
    this.standLean = THREE.MathUtils.radToDeg(up.angleTo(UP));
  }

  private go(state: BehaviourState) {
    if (state === this.state) return;
    this.sitPaused = false;
    this.lastSeatYaw = NaN;
    const from = this.state;
    if (from === 'getup' && state === 'standing' && !this.getup?.motion) this.popped = this.getup!.standP!.clone().setY(0);
    else if (from === 'standing' && this.popped) {
      if (this.t < BEHAVIOUR.popHeld && state !== 'walking') {
        this.badSpots.push(this.popped);
        if (this.badSpots.length > 6) this.badSpots.shift();
        this.fails++;
      }
      this.popped = null;
    }
    this.state = state;
    this.t = 0;
    this.steady = 0;
    this.calm = 0;
    this.retryAt = 0;
    this.turn = null;
    this.offFor = 0;
    this.onState?.(state, from);
  }

  // ------------------------------------------------------------ senses

  private sense(body: CharacterBody) {
    const { data } = body;
    const { p, q, v } = this;
    const com = new THREE.Vector3(), comVel = new THREE.Vector3();
    let fastest = 0;
    data.parts.forEach((part, i) => {
      body.pose(i, p, q);
      com.addScaledVector(this.comOffset[i].clone().applyQuaternion(q).add(p), part.mass);
      body.velocity(i, v);
      comVel.addScaledVector(v, part.mass);
      fastest = Math.max(fastest, v.length());
    });
    com.divideScalar(data.mass);
    comVel.divideScalar(data.mass);

    // lean: the trunk's mean up (by mass) from vertical, less what the standing pose leans
    const up = new THREE.Vector3();
    for (const { part, share } of this.trunk) {
      body.pose(part, p, q);
      up.addScaledVector(UP.clone().applyQuaternion(q), share);
    }
    const tilt = Math.max(0, THREE.MathUtils.radToDeg(up.angleTo(UP)) - this.standLean);
    body.pose(this.idx.pelvis, p, q);
    const pelvis = p.clone();
    const fwd = new THREE.Vector3(0, 0, 1).applyQuaternion(q);
    const yaw = Math.atan2(fwd.x, fwd.z);

    // the feet: on the ground if the ankle is about its standing height above what is under it
    const feet = [this.idx.footL, this.idx.footR].map((i) => {
      body.pose(i, p, q);
      const at = p.clone();
      const g = body.ground(at.clone().setY(at.y + 0.1), 0.6);
      return { at, ground: g, down: g !== null && at.y - g < 0.14 };
    });
    const grounds = feet.filter((f) => f.ground !== null).map((f) => f.ground!);
    const under = body.ground(pelvis, 2.5);
    const groundY = grounds.length ? Math.min(...grounds) : under ?? pelvis.y - this.restHeight;
    const planted = feet.filter((f) => f.down);
    const support = (planted.length ? planted : feet).reduce((a, f) => a.add(f.at), new THREE.Vector3()).divideScalar(planted.length || feet.length);
    const off = new THREE.Vector2(support.x - com.x, support.z - com.z);
    return {
      com, comVel, fastest, tilt, pelvis, yaw, feet, planted: planted.length, support, off,
      height: pelvis.y - groundY,
      drift: Math.hypot(comVel.x, comVel.z),
    };
  }

  // ------------------------------------------------------------ states

  private transition(dt: number, s: CharacterSense, body: CharacterBody, knocked: boolean) {
    const B = BEHAVIOUR;
    if (this.state !== 'getup' && this.state !== 'walking' && this.state !== 'sitting') this.tracking = false;
    if (body.held) {
      // on its feet it is tugged (and falls by the rules below); lifted off them, or picked
      // up from anywhere else, it hangs from the hand
      this.lifted = s.planted === 0 ? this.lifted + dt : 0;
      const onFeet = this.state === 'standing' || this.state === 'stumble' || this.state === 'walking';
      if (!onFeet || this.lifted > B.liftedAfter) {
        if (this.goal) this.giveUpWalking(); // picked up: it forgets where it was going
        this.go('held');
        return;
      }
    } else this.lifted = 0;
    const fell = s.tilt > B.fallTilt || s.height < B.fallHeight * this.restHeight;
    switch (this.state) {
      case 'held':
        this.go('airborne');
        break;
      case 'sitting':
        // Stays seated typing until grabbed (`body.held` above transitions to `held`)
        break;
      case 'standing':
        if (fell) this.go('fallen');
        // (turning, it steps: its centre leaves the feet a little and moves, that's fine)
        else if ((!this.turn && this.clock > this.settled && (s.off.length() > B.stumbleAt.off || s.drift > B.stumbleAt.speed || s.planted === 0)) || s.tilt > B.stumbleAt.tilt) this.go('stumble');
        else if (this.goal && !body.held && this.t > 0.3 && !this.turn) this.startWalk(s, body);
        break;
      case 'walking': {
        const w = this.walk!;
        if (fell) this.go('fallen');
        else if (knocked || body.held) this.go('stumble'); // pushed or tugged: it finds its feet, then goes on
        else if (this.tracking && this.lagging(body)) {
          // walked into something: it stops, and tries another way (or gives up)
          if (++this.blocked >= B.walkBlocked) this.giveUpWalking();
          this.go('stumble');
        } else if (w.d >= w.len - 1e-3 && w.blend < 0.03) {
          this.heading = w.heading;
          this.goal = null;
          this.walk = null;
          this.go('standing');
          this.onArrive?.(true);
        }
        break;
      }
      case 'stumble': {
        if (body.held) this.t = 0; // held up by the hand: it has its time to recover once let go
        if (fell || this.t > B.stumbleFor) {
          this.go('fallen');
          break;
        }
        const ok = s.off.length() < B.steadyAt.off && s.tilt < B.steadyAt.tilt && s.drift < B.steadyAt.speed && s.planted > 0;
        this.steady = ok ? this.steady + dt : 0;
        if (this.steady > B.steadyAt.calm) this.go('standing');
        break;
      }
      case 'airborne': {
        if (this.t < 0.15) break;
        const onFeet = s.planted === 2 && s.tilt < 25 && s.height > 0.75 * this.restHeight;
        if (onFeet) this.go('stumble'); // landed on its feet: wobbles, then stands
        else if (s.height < 0.6 * this.restHeight || this.t > 4 || (s.fastest < 0.8 && this.t > 0.5)) this.go('fallen');
        break;
      }
      case 'fallen': {
        this.calm = s.fastest < B.lieSpeed ? this.calm + dt : 0;
        if (this.t < B.lieFor || this.calm < 0.4 || this.t < this.retryAt || this.nowhere >= B.giveUpAfter) break;
        const plan = this.plan(s, body);
        if (plan) {
          this.getup = plan;
          this.go('getup');
        } else {
          this.nowhere++;
          this.retryAt = this.t + 1.5;
        }
        break;
      }
      case 'getup': {
        if (knocked) {
          this.go('fallen'); // knocked back down: it lies there a moment and tries again
          break;
        }
        if (this.tracking && this.getup?.motion && this.lagging(body)) {
          this.fails++;
          this.go('fallen');
          break;
        }
        const g = this.getup!;
        if (this.t >= g.duration) {
          // it got through the clip (even if it ends not quite on its feet: then it lies
          // down again and tries afresh, without a moment's standing in between)
          this.fails = 0;
          this.nowhere = 0;
          this.walk = null;
          if (fell) {
            this.go('fallen');
            break;
          }
          this.heading = s.yaw;
          this.go('standing');
        }
        break;
      }
    }
  }

  /**
   * The pelvis or chest is further from where it was sent last step than `getupLag`:
   * something is in the way. (A hand or the head may lag at a joint's limit.)
   */
  private lagging(body: CharacterBody) {
    for (const i of [this.idx.pelvis, this.idx.chest]) {
      if (!this.lastP[i]) continue;
      body.pose(i, this.p, this.q);
      if (this.p.distanceTo(this.lastP[i]) > BEHAVIOUR.getupLag) return true;
    }
    return false;
  }

  // ------------------------------------------------------------ walking

  /** Plans the way to `goal` from where it stands, and sets off (or gives up if there is none). */
  private startWalk(s: CharacterSense, body: CharacterBody) {
    const m = this.motions.walk, goal = this.goal!;
    const floor = body.ground(s.pelvis, 3);
    const path = m && floor !== null ? this.planner?.(new THREE.Vector3(s.pelvis.x, floor, s.pelvis.z), goal) : null;
    if (!path || floor === null) {
      this.giveUpWalking();
      return;
    }
    const len = pathLength(path);
    if (len < 0.08) {
      // already there
      this.goal = null;
      this.onArrive?.(true);
      return;
    }
    this.walk = { path, len, floor, d: 0, v: 0, heading: this.heading ?? s.yaw, phase: this.restPhases[0] ?? 0, blend: 0, land: null };
    body.wake();
    this.go('walking');
  }

  private giveUpWalking() {
    this.goal = null;
    this.walk = null;
    this.onArrive?.(false);
  }

  /**
   * One step of the walk: along the path at the speed it can go (slowing for the end, and
   * to turn), the clip's cycle advanced by the distance walked (so its feet don't slide),
   * its pose blended in from standing as it gets going and out as it stops. Its parts
   * follow that pose by their velocities, still colliding.
   */
  private walking(dt: number, s: CharacterSense, body: CharacterBody) {
    const B = BEHAVIOUR, w = this.walk!, m = this.motions.walk!, data = body.data, rad = THREE.MathUtils.degToRad;
    const vmax = m.speed * B.walkPace;
    const left = w.len - w.d;
    // which way: towards the path a little ahead
    const here = pointAlong(w.path, w.d, new THREE.Vector3());
    const ahead = pointAlong(w.path, Math.min(w.len, w.d + B.walkAhead), new THREE.Vector3()).sub(here);
    let err = 0;
    if (ahead.lengthSq() > 1e-4) {
      const want = Math.atan2(ahead.x, ahead.z);
      err = Math.atan2(Math.sin(want - w.heading), Math.cos(want - w.heading));
      w.heading += THREE.MathUtils.clamp(err, -rad(B.walkTurn) * dt, rad(B.walkTurn) * dt);
    }
    this.heading = w.heading; // if it is pushed, it keeps facing where it was going
    // how fast: up to its pace, down to a stop at the end, and on the spot while it turns a lot
    const turning = Math.abs(err) > rad(B.walkTurnOnSpot);
    const vWant = turning || left <= 0 ? 0 : Math.max(0.1, Math.min(vmax, Math.sqrt(2 * B.walkAccel * left)) * Math.max(0.3, Math.cos(err)));
    w.v += THREE.MathUtils.clamp(vWant - w.v, -B.walkAccel * dt, B.walkAccel * dt);
    const step = Math.min(left, Math.max(0, w.v * dt));
    w.d += step;
    // the cycle: by distance walked (the feet don't slide), stepping round while it turns on
    // the spot; the last step stretched or shortened to land, both feet down, at the end
    if (w.land === null && !turning && this.restPhases.length) {
      const dur = m.duration, base = Math.floor(w.phase / dur) * dur;
      const next = [...this.restPhases, ...this.restPhases.map((r) => r + dur)].map((r) => base + r).find((r) => r > w.phase + 1e-3)!;
      if ((next - w.phase) * m.speed >= left) w.land = next;
    }
    if (w.land !== null) w.phase += (w.land - w.phase) * (left > 0 ? step / left : 1);
    else w.phase += Math.max(step / m.speed, turning ? 0.5 * B.walkPace * dt : 0);
    const going = left > 1e-3 || turning;
    w.blend = THREE.MathUtils.clamp(w.blend + (going ? dt : -dt) / 0.35, 0, 1);
    const k = THREE.MathUtils.smoothstep(w.blend, 0, 1);

    m.sample(w.phase, this.walkTargets);
    for (let i = 0; i < data.parts.length; i++) this.targets[i].slerpQuaternions(this.standTargets[i], this.walkTargets[i], k);
    this.look(dt, s, body, true);
    const bobP = this.p, bobQ = this.q;
    m.rootAt(w.phase, bobP, bobQ);
    const yaw = new THREE.Quaternion().setFromAxisAngle(UP, w.heading);
    const rq = new THREE.Quaternion().slerp(bobQ, k).premultiply(yaw);
    const sway = new THREE.Vector3(bobP.x * k, 0, bobP.z * k).applyQuaternion(yaw);
    const rp = pointAlong(w.path, w.d, new THREE.Vector3()).add(sway);
    rp.y = w.floor + this.restHeight * 0.985 + (bobP.y - this.restHeight * 0.985) * k;
    worldPose(data, rp, rq, this.targets, this.wantP, this.wantQ);
    for (let i = 0; i < this.wantP.length; i++) {
      body.track(i, this.wantP[i], this.wantQ[i], dt);
      (this.lastP[i] ??= new THREE.Vector3()).copy(this.wantP[i]);
    }
    this.tracking = true;
  }

  // ------------------------------------------------------------ getting up

  /**
   * How to get up from here. The clip and the moment in it that look most like how it lies
   * (pelvis and chest: height off the ground, which way they face up or down), turned so
   * its body lies along ours and moved onto where we lie, then shifted a little if it would
   * end up somewhere there is no room to stand. Lying like no clip does (draped over the
   * desk), after failed tries, or without clips: it just straightens up, somewhere near with
   * room. Null if there is nowhere to stand.
   */
  private plan(s: CharacterSense, body: CharacterBody): GetUp | null {
    const B = BEHAVIOUR, { data } = body, { motions } = this;
    const fromP = data.parts.map(() => new THREE.Vector3());
    const fromQ = data.parts.map(() => new THREE.Quaternion());
    data.parts.forEach((_, i) => body.pose(i, fromP[i], fromQ[i]));
    const from = {
      fromP: fromP[this.idx.pelvis].clone(),
      fromQ: fromQ[this.idx.pelvis].clone(),
      fromJoint: data.parts.map((part, i) => (part.parent < 0 ? new THREE.Quaternion() : fromQ[part.parent].clone().invert().multiply(fromQ[i]))),
    };
    const { pelvis, head, chest } = this.idx;
    const reach = this.fails > 0 ? B.getupShiftFailed + 0.5 * (this.fails - 1) : B.getupShift;
    const spots = (centre: THREE.Vector3, radius: number) => {
      const out = [centre.clone()];
      for (let r = 0.25; r <= radius + 1e-6; r += 0.25)
        for (let k = 0; k < 8; k++) out.push(centre.clone().add(new THREE.Vector3(Math.sin((k * Math.PI) / 4) * r, 0, Math.cos((k * Math.PI) / 4) * r)));
      return out;
    };
    const groundAt = (at: THREE.Vector3) => body.ground(new THREE.Vector3(at.x, s.pelvis.y + 1, at.z), 3);
    const here = groundAt(s.pelvis);
    /** The ground's height at `at` if there is room to stand there; with `level`, only where it lies (on the bed, it gets up on the bed). */
    const standable = (at: THREE.Vector3, level: boolean) => {
      if (this.badSpots.some((b) => Math.hypot(b.x - at.x, b.z - at.z) < 0.3)) return null;
      const g = groundAt(at);
      if (g === null || (level && (here === null || Math.abs(g - here) > 0.2))) return null;
      return body.canStand(new THREE.Vector3(at.x, g, at.z)) ? g : null;
    };
    /** What a pose looks like, whichever way it faces: heights, up and forward tilts, and a heading on the floor. */
    const look = (P: THREE.Vector3[], Q: THREE.Quaternion[], ground: number) => {
      const z = new THREE.Vector3(0, 0, 1);
      const fwd = z.clone().applyQuaternion(Q[pelvis]);
      const heading = P[head].clone().sub(P[pelvis]).setY(0).addScaledVector(fwd.clone().setY(0), 0.3);
      return {
        sig: [P[pelvis].y - ground, P[chest].y - ground, UP.clone().applyQuaternion(Q[pelvis]).y * 0.25, fwd.y * 0.25,
          UP.clone().applyQuaternion(Q[chest]).y * 0.25, z.applyQuaternion(Q[chest]).y * 0.25],
        yaw: Math.atan2(heading.x, heading.z),
      };
    };

    const ours = here === null ? null : look(fromP, fromQ, here);
    let best: { motion: Motion; start: number; score: number } | null = null;
    if (ours && this.fails < B.popAfter) {
      for (const motion of [motions.getupBack, motions.getupFront]) {
        if (!motion) continue;
        for (let t = 0; t <= motion.duration * B.getupFrom; t += 0.1) {
          const rp = new THREE.Vector3(), rq = new THREE.Quaternion();
          motion.rootAt(t, rp, rq);
          worldPose(data, rp, rq, motion.sample(t, this.targets), this.wantP, this.wantQ);
          const sig = look(this.wantP, this.wantQ, 0).sig;
          const score = sig.reduce((a, v, k) => a + Math.abs(v - ours.sig[k]), 0);
          if (!best || score < best.score) best = { motion, start: t, score };
        }
      }
    }
    if (best && best.score <= B.getupMatch) {
      const { motion, start } = best;
      const p0 = new THREE.Vector3(), q0 = new THREE.Quaternion(), pEnd = new THREE.Vector3();
      motion.rootAt(start, p0, q0);
      motion.rootAt(motion.duration, pEnd, new THREE.Quaternion());
      worldPose(data, p0, q0, motion.sample(start, this.targets), this.wantP, this.wantQ);
      const yaw = new THREE.Quaternion().setFromAxisAngle(UP, ours!.yaw - look(this.wantP, this.wantQ, 0).yaw);
      const off = s.pelvis.clone().sub(p0.clone().applyQuaternion(yaw)).setY(0);
      const end = pEnd.clone().applyQuaternion(yaw).add(off).setY(0);
      for (const at of spots(end, reach)) {
        const g = standable(at, true);
        if (g === null) continue;
        off.add(at.clone().sub(end));
        off.y = g;
        this.why = '';
        return { motion, start, yaw, off, ...from, duration: B.getupBlend + (motion.duration - start) / B.getupSpeed };
      }
    }
    // straighten up where there is room, facing back along where its head lay
    this.why = !best ? (this.fails >= B.popAfter ? 'failed before' : 'no clips') : best.score > B.getupMatch ? `lies like no clip (${best.score.toFixed(2)})` : 'no room for the clip';
    const along = fromP[head].clone().sub(fromP[pelvis]).setY(0);
    for (const at of spots(s.pelvis.clone().setY(0), Math.max(reach, B.getupShiftFailed))) {
      const g = standable(at, false);
      if (g === null) continue;
      const yaw = new THREE.Quaternion().setFromAxisAngle(UP, Math.atan2(along.x, along.z) + Math.PI);
      return { motion: null, start: 0, yaw, off: new THREE.Vector3(), ...from, standP: new THREE.Vector3(at.x, g + this.restHeight * 0.985, at.z), duration: B.popTime };
    }
    return null;
  }

  /** Where each part should be `t` seconds into the get-up, into wantP and wantQ. */
  private getupPose(g: GetUp, t: number) {
    const B = BEHAVIOUR, data = this.poses!.data;
    const rp = new THREE.Vector3(), rq = new THREE.Quaternion();
    let blendFor: number, tm: number;
    if (g.motion) {
      blendFor = B.getupBlend;
      tm = g.start + Math.max(0, t - blendFor) * B.getupSpeed;
      g.motion.rootAt(tm, rp, rq);
      rp.applyQuaternion(g.yaw).add(g.off);
      rq.premultiply(g.yaw);
      g.motion.sample(tm, this.targets);
      // the last moments: into the standing pose, upright, at standing height
      const k = THREE.MathUtils.smoothstep((t - (g.duration - B.getupSettle)) / B.getupSettle, 0, 1);
      if (k > 0) {
        for (let i = 0; i < data.parts.length; i++) this.targets[i].slerp(this.standTargets[i], k);
        const fwd = new THREE.Vector3(0, 0, 1).applyQuaternion(rq).setY(0);
        rq.slerp(new THREE.Quaternion().setFromAxisAngle(UP, Math.atan2(fwd.x, fwd.z)), k);
        rp.y += (g.off.y + this.restHeight * 0.985 - rp.y) * k;
      }
    } else {
      // slide out along the floor as it lies, then rise into the standing pose
      const slide = THREE.MathUtils.smoothstep(t / (0.45 * g.duration), 0, 1);
      const rise = THREE.MathUtils.smoothstep((t - 0.4 * g.duration) / (0.6 * g.duration), 0, 1);
      rp.set(g.fromP.x + (g.standP!.x - g.fromP.x) * slide, g.fromP.y + (g.standP!.y - g.fromP.y) * rise, g.fromP.z + (g.standP!.z - g.fromP.z) * slide);
      rq.slerpQuaternions(g.fromQ, g.yaw, rise);
      for (let i = 0; i < data.parts.length; i++) this.targets[i].slerpQuaternions(g.fromJoint[i], this.standTargets[i], rise);
      worldPose(data, rp, rq, this.targets, this.wantP, this.wantQ);
      return;
    }
    if (t < blendFor) {
      // from how it lay, joint by joint (blending positions would stretch and squash it)
      const k = THREE.MathUtils.smoothstep(t / blendFor, 0, 1);
      rp.lerpVectors(g.fromP, rp, k);
      rq.slerpQuaternions(g.fromQ, rq, k);
      for (let i = 0; i < data.parts.length; i++) this.targets[i].slerpQuaternions(g.fromJoint[i], this.targets[i], k);
    }
    worldPose(data, rp, rq, this.targets, this.wantP, this.wantQ);
  }

  // ------------------------------------------------------------ muscles and strings

  private act(dt: number, s: CharacterSense, body: CharacterBody) {
    const st = STRENGTH[this.state];
    const tugged = body.held && this.state !== 'held';
    body.setGrip(tugged ? 'tug' : 'hold');
    // tugged, the held limb gives (from the held part up to the trunk); the rest stands
    this.limb.fill(false);
    if (tugged) for (let i = body.heldPart; i >= 0 && !this.trunkPart(i); i = body.data.parts[i].parent) this.limb[i] = true;
    body.setStrength(this.arms.map((arm, i) => (this.limb[i] ? Math.min(BEHAVIOUR.tuggedLimb, st.body) : arm ? st.arms : st.body)));
    if (this.state === 'walking') {
      this.walking(dt, s, body);
      return;
    }
    if (this.state === 'getup') {
      this.getupPose(this.getup!, this.t);
      for (let i = 0; i < this.wantP.length; i++) {
        body.track(i, this.wantP[i], this.wantQ[i], dt);
        (this.lastP[i] ??= new THREE.Vector3()).copy(this.wantP[i]);
      }
      this.tracking = true;
      return;
    }

    const { idle, flail: flailing } = this.motions;
    let pose: Pose;
    switch (this.state) {
      case 'sitting': {
        const seat = this.seatSource?.();
        if (!seat) {
          this.sitPaused = false;
          this.go('standing');
          return;
        }
        this.heading = seat.yaw;
        const targetTyping = seat.atDesk ? 1 : 0;
        this.typingBlend += (targetTyping - this.typingBlend) * (1 - Math.exp(-dt / 0.25));
        const seatMoved =
          !Number.isFinite(this.lastSeatYaw) ||
          Math.abs(seat.yaw - this.lastSeatYaw) > 1e-4 ||
          seat.position.distanceToSquared(this.lastSeatPos) > 1e-8;
        // Alternate 5 s typing bursts with 3.5 s reading pauses so the renderer can enter idle / still-frame AA.
        const cycle = 8.5;
        const burst = 5.0;
        const phase = this.clock % cycle;
        const canPause = seat.atDesk && this.typingBlend > 0.99 && !this.gazing && phase >= burst;
        if (canPause && this.sitPaused && !seatMoved) {
          this.tracking = true;
          return;
        }
        const poseClock = canPause ? Math.floor(this.clock / cycle) * cycle + burst : this.clock;
        const sitPose =
          this.typingBlend > 0.99
            ? sitTyping(this.restArmDeg, poseClock)
            : this.typingBlend < 0.01
              ? sitRelaxed(this.restArmDeg, this.clock)
              : blend(sitRelaxed(this.restArmDeg, this.clock), sitTyping(this.restArmDeg, this.clock), this.typingBlend);
        this.poses!.targets(sitPose, this.targets);
        this.look(dt, s, body, true);
        this.sitQ.setFromAxisAngle(UP, seat.yaw);
        worldPose(body.data, seat.position, this.sitQ, this.targets, this.wantP, this.wantQ);
        if (body.snap) {
          body.snap(this.wantP, this.wantQ);
        } else {
          for (let i = 0; i < this.wantP.length; i++) body.track(i, this.wantP[i], this.wantQ[i], dt);
        }
        this.lastSeatPos.copy(seat.position);
        this.lastSeatYaw = seat.yaw;
        this.sitPaused = canPause && !this.gazing;
        this.tracking = true;
        return;
      }
      case 'standing': {
        // idling (or turning to what it looks at) while it settles; then still where it is,
        // and asleep (the muscles' jitter would keep it awake)
        this.turning(dt, s, body);
        const still = body.awake && !body.held && !this.turn && !this.gazing && s.fastest < BEHAVIOUR.restSpeed && s.off.length() < 0.04;
        this.calm = still ? this.calm + dt : 0;
        if (this.calm > BEHAVIOUR.restAfter) {
          body.sleep();
          this.calm = 0;
          return;
        }
        const tm = this.turn;
        if (tm?.motion) tm.motion.sample(tm.t, this.targets);
        else if (idle) idle.sample(this.clock, this.targets);
        else this.poses!.targets(add(STAND, breathing(this.clock)), this.targets);
        this.look(dt, s, body, true);
        body.drive(this.targets);
        if (body.awake) this.strings(s, body);
        return;
      }
      case 'stumble':
        pose = blend(STAND, STUMBLE, Math.min(1, this.t / 0.15));
        break;
      case 'held':
      case 'airborne': {
        const speed = this.state === 'held' ? 1 : 1.4;
        if (flailing) {
          body.drive(flailing.sample(this.clock * speed, this.targets));
          this.look(dt, s, body, false);
          return;
        }
        pose = flail(this.clock, speed);
        break;
      }
      default:
        pose = LIMP;
    }
    if (st.body > 0) body.drive(this.poses!.targets(pose, this.targets));
    this.look(dt, s, body, false);

    if (this.state === 'stumble' && body.awake) this.strings(s, body);
  }

  // ------------------------------------------------------------ looking and turning

  /**
   * Where it looks: the eyes, head and spine each take what the one before can't reach
   * (`withBody`: standing, the head and spine turn the targets in `this.targets`; otherwise
   * only the eyes follow, while the head is the right way up).
   */
  private look(dt: number, s: CharacterSense, body: CharacterBody, withBody: boolean) {
    const B = BEHAVIOUR, g = this.gaze, rad = THREE.MathUtils.degToRad;
    const ease = (from: number, to: number, lag: number) => from + (to - from) * (1 - Math.exp(-dt / lag));
    body.pose(this.idx.head, this.p, this.q);
    const headUp = UP.clone().applyQuaternion(this.q).y;
    // yaw and pitch to it: from where the pelvis faces (for the head and spine), and from
    // where the head does face now (for the eyes)
    let yaw = 0, pitch = 0, eyeYaw = 0, eyePitch = 0;
    if (this.lookAt) {
      const wrap = (a: number) => Math.atan2(Math.sin(a), Math.cos(a));
      const eye = this.eyeOffset.clone().applyQuaternion(this.q).add(this.p);
      const d = this.lookAt.clone().sub(eye);
      const fwd = new THREE.Vector3(0, 0, 1).applyQuaternion(this.q);
      const to = Math.atan2(d.x, d.z);
      pitch = Math.atan2(d.y, Math.hypot(d.x, d.z));
      yaw = wrap(to - s.yaw);
      eyeYaw = wrap(to - Math.atan2(fwd.x, fwd.z));
      eyePitch = pitch - Math.asin(THREE.MathUtils.clamp(fwd.y, -1, 1));
    }
    if (!withBody) {
      // the eyes only, when the head is up; the rest lets go of where it looked
      const can = this.lookAt && headUp > 0.5;
      g.eyeYaw = ease(g.eyeYaw, can ? THREE.MathUtils.clamp(eyeYaw, -rad(B.eyesReach), rad(B.eyesReach)) : 0, B.eyesLag);
      g.eyePitch = ease(g.eyePitch, can ? THREE.MathUtils.clamp(eyePitch, -rad(B.eyesPitchReach), rad(B.eyesPitchReach)) : 0, B.eyesLag);
      g.headYaw = g.headPitch = g.spineYaw = 0;
      this.gazing = false;
      return;
    }
    const spine = THREE.MathUtils.clamp(yaw * B.spineShare + Math.sign(yaw) * Math.max(0, Math.abs(yaw) - rad(B.headReach)), -rad(B.spineReach), rad(B.spineReach));
    const head = THREE.MathUtils.clamp(yaw - spine, -rad(B.headReach), rad(B.headReach));
    const headPitch = THREE.MathUtils.clamp(pitch * 0.7, -rad(B.headDown), rad(B.headUp));
    const before = Math.abs(g.headYaw - head) + Math.abs(g.spineYaw - spine) + Math.abs(g.headPitch - headPitch);
    g.spineYaw = ease(g.spineYaw, spine, B.spineLag);
    g.headYaw = ease(g.headYaw, head, B.headLag);
    g.headPitch = ease(g.headPitch, headPitch, B.headLag);
    g.eyeYaw = ease(g.eyeYaw, THREE.MathUtils.clamp(eyeYaw, -rad(B.eyesReach), rad(B.eyesReach)), B.eyesLag);
    g.eyePitch = ease(g.eyePitch, THREE.MathUtils.clamp(eyePitch, -rad(B.eyesPitchReach), rad(B.eyesPitchReach)), B.eyesLag);
    const moving = before > rad(0.5);
    if (moving && !body.awake) body.wake();
    this.gazing = moving;
    // onto the targets: the head's twist and tilt, the spine's twist shared by chest and abdomen
    const deg = THREE.MathUtils.radToDeg, sg = this.sign;
    this.poses!.targets({
      head: { twist: sg.head * deg(g.headYaw), flex: sg.up * deg(g.headPitch) },
      chest: { twist: sg.chest * deg(g.spineYaw) * 0.55 },
      abdomen: { twist: sg.abdomen * deg(g.spineYaw) * 0.45 },
    }, this.gazeTargets);
    for (const i of [this.idx.head, this.idx.chest, this.idx.abdomen]) this.targets[i].multiply(this.gazeTargets[i]);
  }

  /**
   * Turning on the spot to face what it looks at, once that is further off than the head
   * likes for a moment: a turn clip's steps, while its heading follows the clip's pelvis
   * (scaled to the turn wanted). Without clips the heading just swings round.
   */
  private turning(dt: number, s: CharacterSense, body: CharacterBody) {
    const B = BEHAVIOUR, tm = this.turn;
    if (tm) {
      tm.t += dt;
      const end = tm.motion ? tm.motion.duration : B.turnTime;
      const k = tm.motion ? this.turnShare(tm.motion, tm.t) : THREE.MathUtils.smoothstep(tm.t / end, 0, 1);
      this.heading = tm.from + tm.amount * k;
      if (tm.t >= end) {
        this.turn = null;
        this.settled = this.clock + 0.6;
      }
      return;
    }
    if (!this.lookAt || body.held) {
      this.offFor = 0;
      return;
    }
    const d = this.lookAt.clone().sub(s.pelvis);
    const off = Math.atan2(Math.sin(Math.atan2(d.x, d.z) - s.yaw), Math.cos(Math.atan2(d.x, d.z) - s.yaw));
    this.offFor = Math.abs(off) > THREE.MathUtils.degToRad(B.turnPast) ? this.offFor + dt : 0;
    if (this.offFor < B.turnAfter) return;
    this.offFor = 0;
    const motion = (off > 0 ? this.motions.turnLeft : this.motions.turnRight) ?? null;
    this.turn = { motion, from: this.heading ?? s.yaw, amount: off, t: 0 };
    body.wake();
  }

  /** How far through its turn a turn clip's pelvis is at `t` (0 to 1). */
  private turnShare(m: Motion, t: number) {
    const yawAt = (u: number) => {
      m.rootAt(u, this.p, this.q);
      const f = new THREE.Vector3(0, 0, 1).applyQuaternion(this.q);
      return Math.atan2(f.x, f.z);
    };
    const a = yawAt(0), b = yawAt(m.duration);
    return THREE.MathUtils.clamp((yawAt(t) - a) / (b - a || 1), 0, 1);
  }

  /** Pelvis, abdomen, chest or head: a tug there pulls the whole body, it doesn't give. */
  private trunkPart(i: number) {
    const { pelvis, abdomen, chest, head } = this.idx;
    return i === pelvis || i === abdomen || i === chest || i === head;
  }

  private strings(s: CharacterSense, body: CharacterBody) {
    const B = BEHAVIOUR;
    const M = body.data.mass, g = 9.81;
    const stumbling = this.state === 'stumble';
    this.heading ??= s.yaw;
    const grip = THREE.MathUtils.clamp(1 - (s.tilt - B.holdUntil) / (B.giveUp - B.holdUntil), 0, 1);
    if (grip <= 0) return;

    // lift: the pelvis at its standing height (a little lower when stumbling), damped by the
    // centre of mass's speed
    const wl = 2 * Math.PI * B.liftHz;
    const want = this.restHeight * (stumbling ? 0.93 : 0.985);
    const lift = THREE.MathUtils.clamp(M * (wl * wl * (want - s.height) - 2 * wl * s.comVel.y) + M * g * B.liftCarry, 0, B.liftMax * M * g);
    // balance: the centre of mass over the feet
    const wb = 2 * Math.PI * (stumbling ? B.balanceHzStumble : B.balanceHz);
    const f = new THREE.Vector3(M * (wb * wb * s.off.x - 2 * wb * s.comVel.x), 0, M * (wb * wb * s.off.y - 2 * wb * s.comVel.z));
    if (f.length() > B.balanceMax * M * g) f.setLength(B.balanceMax * M * g);
    f.y = lift;

    // upright and heading: the trunk's mean up and spin
    const up = new THREE.Vector3(), spin = new THREE.Vector3();
    for (const { part, share } of this.trunk) {
      body.pose(part, this.p, this.q);
      up.addScaledVector(UP.clone().applyQuaternion(this.q), share);
      body.velocity(part, this.v, this.w);
      spin.addScaledVector(this.w, share);
    }
    const yawErr = Math.atan2(Math.sin(this.heading - s.yaw), Math.cos(this.heading - s.yaw));
    const torque = up.normalize().cross(UP).multiplyScalar(B.upright); // |up x Y| = sin(lean), about the axis that rights it
    torque.x -= B.uprightDamping * spin.x;
    torque.z -= B.uprightDamping * spin.z;
    torque.y = B.yaw * yawErr - B.yawDamping * spin.y;
    for (const { part, share } of this.trunk) {
      body.addForce(part, f.clone().multiplyScalar(share * grip));
      body.addTorque(part, torque.clone().multiplyScalar(share * grip));
    }

    // the head: upright on its own, gently
    const { head } = this.idx;
    body.pose(head, this.p, this.q);
    body.velocity(head, this.v, this.w);
    const th = UP.clone().applyQuaternion(this.q).cross(UP).multiplyScalar(B.head);
    th.x -= B.headDamping * this.w.x;
    th.z -= B.headDamping * this.w.z;
    body.addTorque(head, th);
  }
}
