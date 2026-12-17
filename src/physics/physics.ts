import * as THREE from 'three';
import type Jolt from 'jolt-physics/wasm';
import type { BuiltRoom } from '../builder/build';
import type { BodyMover } from '../viewer/controls';
import type { Viewer } from '../viewer/viewer';
import { ArmDrive, type ArmSide } from './arm';
import { concatFloatArrays as concat, wireOf } from './debugWire';
import type { CapsuleToucher } from './pbd';
import { clearPhysicsState, loadPhysicsState, savePhysicsState } from './persistence';
import type { JoltApi } from './jolt';
import { RagdollRig, type RagdollData } from './ragdoll';
import type { CharacterBody, Controller } from '../character/controller';
import { collectShapes, frameOf, type BodyPart, type BoxShape, type LooseObject, type RoomShapes, type Shape } from './shapes';

/** Collision groups (membership bits). Two things collide when each one's group is in the other's mask. */
const G = { STATIC: 0x1, FLOOR: 0x2, FOLLOW: 0x4, LOOSE: 0x8, CHAIR: 0x10, PLAYER: 0x20, MONITOR: 0x40, CHARACTER: 0x80, HAND: 0x100 } as const;
const ALL = 0xffff;

const STEP = 1 / 60;
const MAX_STEPS = 4;
/** Rounding of box, cylinder and hull corners (Jolt's default 5 cm would round off thin panels). */
const CONVEX_RADIUS = 0.002;
/** How far things may sink into each other before they are pushed apart (Jolt's default 2 cm: the ball would sit in the floor). */
const PENETRATION_SLOP = 0.0005;
/**
 * Collision passes per step. Jolt bounces a fast ball off a contact it predicts within the
 * step, a few cm short of the floor; two passes halve that (bounces as high as Rapier's were).
 */
const COLLISION_STEPS = 2;
/** Speed under which a body may fall asleep (Jolt's default 3 cm/s stops a rolling chair visibly early). */
const SLEEP_SPEED = 0.01;
/** Gap the monitor keeps from what it slides along. */
const MONITOR_SKIN = 0.004;
/**
 * Holding the character: the hand moves at most this fast (m/s) and accelerates at most this
 * much (m/s²), so a throw tops out at about 9 m/s and a flick of the mouse doesn't tear an arm.
 */
const HAND_SPEED = 9;
const HAND_ACCEL = 40;
/** The grip: a spring this stiff for the whole body (Hz, damping ratio), pulling at most this many body weights. */
const GRIP_HZ = 2.5;
const GRIP_DAMPING = 0.9;
const GRIP_MAX_WEIGHTS = 3;
/** Carrying a pillow: a stiffer spring for its own mass (Hz, damping ratio, most body weights it pulls). */
const CARRY_HZ = 5;
const CARRY_DAMPING = 0.8;
const CARRY_MAX_WEIGHTS = 20;
/**
 * Tugging the character while it stands (the controller asks for it, `setGrip('tug')`): a
 * soft spring at the held point that stiffens as it stretches, F = k x (1 + (x/x0)²) (N/m, m),
 * so a gentle drag moves the arm and a long one pulls it over. Up and down it is `TUG_LIFT`
 * times stiffer, so a firm pull up lifts it off its feet (its weight is more than any
 * sideways pull it resists). Damping in N·s/m; past `TUG_REACH` metres it lets go.
 */
const TUG_K = 300;
const TUG_LIFT = 4;
const TUG_X0 = 0.35;
const TUG_DAMPING = 80;
const TUG_REACH = 1.2;

/** Something in the room you can point at that the physics knows about. */
export type Thing =
  | { kind: 'loose'; loose: Loose; part: number; hint: string; action: string }
  | { kind: 'monitor'; arm: ArmDrive; side: ArmSide; object: THREE.Object3D; hint: string; action: string }
  | { kind: 'character'; rig: RagdollRig; part: number; hint: string; action: string }
  | { kind: 'follower'; object: THREE.Object3D };

/** A character to add to the world as a ragdoll: its parts, and where it stands (its frame: feet on y, facing +z). */
export interface CharacterSpec {
  data: RagdollData;
  spawn: THREE.Matrix4;
  hint: string;
  /** What moves it (every physics step); without one it is a limp ragdoll. */
  controller?: Controller;
  /** Normal standing joint targets used when placing without a controller (avoids T-pose). */
  restTargets?: THREE.Quaternion[];
}

export interface PhysicsHit {
  thing: Thing | null; // null: something that doesn't move (wall, furniture)
  dist: number;
  point: THREE.Vector3;
}

/** A capsule (or sphere when a = b) the cloth gets out of the way of. */
export type Toucher = CapsuleToucher;

interface Loose {
  src: LooseObject;
  bodies: Jolt.Body[];
  rest: { p: THREE.Vector3; q: THREE.Quaternion }[];
  mass: number;
  ball: boolean;
  /** Picked up and thrown (the ball, a pillow), not pushed along the floor (the chair). */
  carry: boolean;
  radius: number; // ball: its radius; others: rough size for the curtains
  lastSound: number;
  /** A swivel chair is one body (the seat's frame); its base follows the body but keeps its own heading. */
  base?: { object: THREE.Object3D; offset: THREE.Vector3; quat: THREE.Quaternion };
}

interface FollowerBody {
  object: THREE.Object3D;
  body: Jolt.Body;
  last: THREE.Matrix4;
  target: { p: THREE.Vector3; q: THREE.Quaternion };
  /** Steps left to drive the body to its target: one to get there, one more to stop it. */
  drive: number;
}

interface MonitorBody {
  body: Jolt.Body;
  /** A box round the whole monitor (with its webcam / speaker) in the body's frame, for sliding it. */
  shape: Jolt.Shape;
  offset: THREE.Vector3;
}

interface Player {
  character: Jolt.CharacterVirtual;
  inner: Jolt.BodyID;
  centerY: number;
  half: number;
  r: number;
}

interface Grab {
  thing: Thing;
  /** loose: grab point in the part's frame */
  local: THREE.Vector3;
  target: THREE.Vector3;
  /** monitor: plate position and grab point when grabbed */
  t0?: THREE.Vector3;
  p0?: THREE.Vector3;
}

/** Wireframe of one collider for the debug view, in its body's frame (or the world's, `body` null). */
interface DebugShape {
  body: Jolt.Body | null;
  segments: Float32Array;
  color: [number, number, number];
}

/** Query filters and scratch objects that live as long as the world. */
interface Scratch {
  v: Jolt.Vec3;
  v2: Jolt.Vec3;
  r: Jolt.RVec3;
  q: Jolt.Quat;
  zero: Jolt.Vec3;
  rZero: Jolt.RVec3;
  bpAll: Jolt.BroadPhaseLayerFilter;
  olAll: Jolt.ObjectLayerFilter;
  shapeAll: Jolt.ShapeFilter;
  bodyAll: Jolt.BodyFilter;
  ray: Jolt.RayCastSettings;
  rayHit: Jolt.CastRayClosestHitCollisionCollector;
  rayFilter: Jolt.BodyFilterJS;
  cast: Jolt.ShapeCastSettings;
  castHit: Jolt.CastShapeClosestHitCollisionCollector;
  castFilter: Jolt.BodyFilterJS;
  monitorBp: Jolt.DefaultBroadPhaseLayerFilter;
  monitorOl: Jolt.DefaultObjectLayerFilter;
  playerBp: Jolt.DefaultBroadPhaseLayerFilter;
  playerOl: Jolt.DefaultObjectLayerFilter;
  contacts: Jolt.ContactListenerJS;
}

let joltPromise: Promise<JoltApi> | null = null;
/** Loads the physics engine (a WebAssembly module, ~2 MB) once, after the room is on screen. */
function loadEngine(): Promise<JoltApi> {
  joltPromise ??= import('./jolt').then((m) => m.loadJolt());
  return joltPromise;
}

/**
 * The room's rigid-body physics (Jolt):
 *
 * - Every static mesh is a box collider in its own frame (or one box / hull /
 *   trimesh for a subtree marked `collider:`); the floor is its own group so
 *   the chair's casters roll on it without friction.
 * - Things that move on their own (drawer, fan rotor, vane, monitors) are
 *   kinematic bodies that follow their objects, so they push loose things.
 * - Loose objects (`physics:` in the YAML: the chair, the basketball) are
 *   dynamic bodies; a `swivel` chair is one upright body whose base keeps its heading
 *   while the seat turns (the casters don't follow the seat).
 * - The walker is a virtual character (a capsule): it slides along walls and
 *   furniture and pushes loose things; a kinematic body inside it lets them hit it.
 * - The monitor arm is posed by its own solver; the monitors' boxes stop it
 *   against the wall, the desk, the cupboard and each other.
 * - The character (`setCharacter`) is a ragdoll. It is held by a force-limited spring from
 *   a kinematic hand that collides with nothing, and thrown with the hand's speed; or,
 *   while it stands, tugged by a soft pull at the held point (`setGrip`). Its
 *   spec's `Controller` runs before each step on a `CharacterBody` (motors, forces, sleep).
 *
 * Contacts combine friction and restitution as averages of the two bodies'.
 * Positions of loose objects and monitors persist in localStorage.
 */
export class Physics {
  private J: JoltApi | null = null;
  private jolt: Jolt.JoltInterface | null = null;
  private sys: Jolt.PhysicsSystem | null = null;
  private bi: Jolt.BodyInterface | null = null;
  private s: Scratch | null = null;
  private shapes: RoomShapes | null = null;
  private room: BuiltRoom | null = null;
  private generation = 0;
  private acc = 0;
  private lastDt = STEP;
  private owners = new Map<number, Thing>();
  private loose: Loose[] = [];
  private followers: FollowerBody[] = [];
  private arms: ArmDrive[] = [];
  private monitorBodies = new Map<ArmSide, MonitorBody>();
  private player: Player | null = null;
  private grab: Grab | null = null;
  private characterSpec: CharacterSpec | null = null;
  private rig: RagdollRig | null = null;
  private rigAwake = false;
  private rigSnapped = false;
  private rigOccIdx: [number, number, number, number] = [0, 0, 0, 0];
  private rigOccSpheres: [THREE.Vector4, THREE.Vector4] = [new THREE.Vector4(0, 0, 0, 0.28), new THREE.Vector4(0, 0, 0, 0.2)];
  private rigOccEmpty: THREE.Vector4[] = [];
  /** The ragdoll as its controller senses and moves it. */
  private body: CharacterBody | null = null;
  private rayIgnoreCharacter = false;
  private rigSound = 0;
  /** Holding the character: a kinematic body at the hand, and a force-limited spring from it to the part held. */
  private hand: Jolt.Body | null = null;
  /**
   * The hand that carries a pillow (`carry`, not a ball): a kinematic body that collides with
   * nothing, tied to the point it was taken by with a spring (`carryGrip`), so it hangs from there.
   */
  private carryHand: Jolt.Body | null = null;
  private carryGrip: Jolt.SixDOFConstraint | null = null;
  private carryHandVel = new THREE.Vector3();
  private handVel = new THREE.Vector3();
  private grip: Jolt.SixDOFConstraint | null = null;
  /** Hold: the grip's stiff spring from the hand (it dangles). Tug: a soft pull at the held point (it stands). */
  private gripMode: 'hold' | 'tug' = 'hold';
  /** Pokes the character has had (the controller notices a new one). */
  private knocks = 0;
  /** New contacts whose bodies were still closing in after the last step ("a:b"): Jolt finds contacts a step early. */
  private closing = new Map<string, { a: Jolt.Body; b: Jolt.Body; n: THREE.Vector3; gone: boolean }>();
  private rayOnlyThings = false;
  private castIgnore = -1;
  private debugShapes: DebugShape[] = [];
  private debugLines: THREE.LineSegments | null = null;
  private saveClock = 0;
  private dirty = false;
  private restKey = '';
  private time = 0;
  /** Something moved this frame (loose objects awake, an arm dragged, or the character). */
  moving = false;
  /** Coarse motion (loose objects, monitor drag, or non-seated character) that needs immediate shadow/mirror updates. */
  majorMoving = false;
  onImpact?: (at: THREE.Vector3, strength: number, kind: 'ball' | 'soft' | 'chair' | 'body') => void;
  /** The character's ragdoll moved this frame (its pose is in `characterPose`). */
  onCharacterMoved?: () => void;

  constructor(private viewer: Viewer) {
    window.addEventListener('pagehide', () => this.save());
  }

  get ready() {
    return !!this.sys;
  }

  /** Reads a freshly built room (before the viewer merges its meshes). */
  prepare(room: BuiltRoom) {
    this.teardown();
    this.room = room;
    this.shapes = collectShapes(room);
  }

  /** Builds the world once the engine has loaded (after the first frame). `engine`: for Node scripts. */
  async start(engine?: Promise<JoltApi>) {
    const gen = ++this.generation;
    const J = await (engine ?? loadEngine()).catch((e) => {
      console.warn('[room] physics unavailable', e);
      return null;
    });
    if (!J || gen !== this.generation || !this.shapes || !this.room) return;
    this.J = J;
    const t0 = performance.now();
    this.build(J, this.shapes, this.room);
    console.info(`[room] physics: ${this.shapes.statics.length} static colliders, ${this.followers.length} followers, ` +
      `${this.loose.length} loose objects in ${(performance.now() - t0).toFixed(0)} ms`);
  }

  private teardown() {
    this.generation++;
    this.grab = null;
    const J = this.J;
    if (J && this.jolt) {
      if (this.player) J.destroy(this.player.character);
      this.rig?.destroy(); // before the world: it removes its bodies from it
      for (const mb of this.monitorBodies.values()) mb.shape.Release();
      J.destroy(this.jolt); // the physics system and every body in it
      const s = this.s;
      if (s) {
        for (const o of [s.v, s.v2, s.r, s.q, s.zero, s.rZero, s.bpAll, s.olAll, s.shapeAll, s.bodyAll, s.ray, s.rayHit,
          s.rayFilter, s.cast, s.castHit, s.castFilter, s.monitorBp, s.monitorOl, s.playerBp, s.playerOl, s.contacts]) J.destroy(o);
      }
    }
    this.jolt = null;
    this.sys = null;
    this.bi = null;
    this.s = null;
    this.owners.clear();
    this.loose = [];
    this.followers = [];
    this.arms = [];
    this.monitorBodies.clear();
    this.player = null;
    this.rig = null;
    this.body = null;
    this.hand = null;
    this.grip = null;
    this.carryHand = null;
    this.carryGrip = null;
    this.rigAwake = false;
    this.rigSnapped = false;
    this.closing.clear();
    this.debugShapes = [];
    this.debugLines?.removeFromParent();
    this.debugLines?.geometry.dispose();
    (this.debugLines?.material as THREE.Material | undefined)?.dispose();
    this.debugLines = null;
    this.viewer.controls.mover = null;
  }

  // ------------------------------------------------------------ building

  private layer(group: number, mask: number): number {
    return this.J!.ObjectLayerPairFilterMask.prototype.sGetObjectLayer(group, mask);
  }

  private build(J: JoltApi, shapes: RoomShapes, room: BuiltRoom) {
    // Layers by group and mask: statics and the floor in one broad-phase tree, everything else in another.
    const settings = new J.JoltSettings();
    const bp = new J.BroadPhaseLayerInterfaceMask(2);
    const still = new J.BroadPhaseLayer(0), moving = new J.BroadPhaseLayer(1);
    bp.ConfigureLayer(still, G.STATIC | G.FLOOR, 0);
    bp.ConfigureLayer(moving, ALL, G.STATIC | G.FLOOR);
    J.destroy(still);
    J.destroy(moving);
    settings.mObjectLayerPairFilter = new J.ObjectLayerPairFilterMask();
    settings.mBroadPhaseLayerInterface = bp;
    settings.mObjectVsBroadPhaseLayerFilter = new J.ObjectVsBroadPhaseLayerFilterMask(bp);
    // sized for the room (the defaults reserve tens of MB of Jolt's fixed 128 MB heap)
    settings.mMaxBodies = shapes.statics.length + shapes.followers.length + 256;
    settings.mMaxBodyPairs = 4096;
    settings.mMaxContactConstraints = 2048;
    settings.mMaxWorkerThreads = 0;
    const jolt = new J.JoltInterface(settings);
    J.destroy(settings);
    this.jolt = jolt;
    const sys = jolt.GetPhysicsSystem();
    this.sys = sys;
    this.bi = sys.GetBodyInterface();
    const ps = sys.GetPhysicsSettings();
    ps.mPenetrationSlop = PENETRATION_SLOP;
    ps.mPointVelocitySleepThreshold = SLEEP_SPEED;
    sys.SetPhysicsSettings(ps);

    const monitorLayer = this.layer(G.MONITOR, G.STATIC | G.FLOOR | G.FOLLOW | G.MONITOR);
    const playerLayer = this.layer(G.PLAYER, ALL & ~G.FLOOR);
    const s: Scratch = {
      v: new J.Vec3(), v2: new J.Vec3(), r: new J.RVec3(), q: new J.Quat(), zero: new J.Vec3(0, 0, 0), rZero: new J.RVec3(0, 0, 0),
      bpAll: new J.BroadPhaseLayerFilter(), olAll: new J.ObjectLayerFilter(), shapeAll: new J.ShapeFilter(), bodyAll: new J.BodyFilter(),
      ray: new J.RayCastSettings(), rayHit: new J.CastRayClosestHitCollisionCollector(), rayFilter: new J.BodyFilterJS(),
      cast: new J.ShapeCastSettings(), castHit: new J.CastShapeClosestHitCollisionCollector(), castFilter: new J.BodyFilterJS(),
      monitorBp: new J.DefaultBroadPhaseLayerFilter(jolt.GetObjectVsBroadPhaseLayerFilter(), monitorLayer),
      monitorOl: new J.DefaultObjectLayerFilter(jolt.GetObjectLayerPairFilter(), monitorLayer),
      playerBp: new J.DefaultBroadPhaseLayerFilter(jolt.GetObjectVsBroadPhaseLayerFilter(), playerLayer),
      playerOl: new J.DefaultObjectLayerFilter(jolt.GetObjectLayerPairFilter(), playerLayer),
      contacts: new J.ContactListenerJS(),
    };
    this.s = s;
    s.ray.SetBackFaceMode(J.EBackFaceMode_CollideWithBackFaces);
    const idOfPtr = (ptr: number) => J.wrapPointer(ptr, J.BodyID).GetIndexAndSequenceNumber();
    const idOfBodyPtr = (ptr: number) => J.wrapPointer(ptr, J.Body).GetID().GetIndexAndSequenceNumber();
    // rays: never the walker; with `rayOnlyThings`, only bodies that belong to something that moves
    const rayAccepts = (id: number) => id !== this.playerId() && id !== this.handId() && id !== (this.carryHand ? idOf(this.carryHand) : -1) && (!this.rayOnlyThings || this.owners.has(id)) &&
      !(this.rayIgnoreCharacter && this.owners.get(id)?.kind === 'character');
    s.rayFilter.ShouldCollide = (ptr: number) => rayAccepts(idOfPtr(ptr));
    s.rayFilter.ShouldCollideLocked = (ptr: number) => rayAccepts(idOfBodyPtr(ptr));
    // casts: never `castIgnore`; with `rayIgnoreCharacter`, not the character or its hand either
    const castAccepts = (id: number) => id !== this.castIgnore &&
      !(this.rayIgnoreCharacter && (id === this.handId() || this.owners.get(id)?.kind === 'character'));
    s.castFilter.ShouldCollide = (ptr: number) => castAccepts(idOfPtr(ptr));
    s.castFilter.ShouldCollideLocked = (ptr: number) => castAccepts(idOfBodyPtr(ptr));

    // contacts: friction and restitution average the two bodies' (as before), new contacts may make a sound
    const combine = (b1: number, b2: number, settingsPtr: number) => {
      const a = J.wrapPointer(b1, J.Body), b = J.wrapPointer(b2, J.Body);
      const cs = J.wrapPointer(settingsPtr, J.ContactSettings);
      cs.mCombinedFriction = (a.GetFriction() + b.GetFriction()) / 2;
      cs.mCombinedRestitution = (a.GetRestitution() + b.GetRestitution()) / 2;
    };
    s.contacts.OnContactValidate = () => J.ValidateResult_AcceptAllContactsForThisBodyPair;
    // new contacts may make a sound once they have acted (see `contactsActed`)
    s.contacts.OnContactAdded = (b1: number, b2: number, m: number, cs: number) => {
      combine(b1, b2, cs);
      const a = J.wrapPointer(b1, J.Body), b = J.wrapPointer(b2, J.Body);
      const key = `${idOf(a)}:${idOf(b)}`;
      const c = this.closing.get(key);
      if (c) c.gone = false;
      else this.closing.set(key, { a, b, n: toV(J.wrapPointer(m, J.ContactManifold).mWorldSpaceNormal), gone: false });
    };
    s.contacts.OnContactPersisted = (b1: number, b2: number, _m: number, cs: number) => combine(b1, b2, cs);
    s.contacts.OnContactRemoved = (pair: number) => {
      // ended, maybe within the same step (Jolt looks for contacts twice per step): judged after the step
      const p = J.wrapPointer(pair, J.SubShapeIDPair);
      const c = this.closing.get(`${p.GetBody1ID().GetIndexAndSequenceNumber()}:${p.GetBody2ID().GetIndexAndSequenceNumber()}`);
      if (c) c.gone = true;
    };
    sys.SetContactListener(s.contacts);

    // statics: a body each, so each keeps its group
    for (const { shape, floor } of shapes.statics) {
      const made = this.staticShape(J, shape);
      if (!made) continue;
      const body = this.addBody(made.shape, made.p, made.q, J.EMotionType_Static,
        floor ? this.layer(G.FLOOR, ALL & ~G.CHAIR) : this.layer(G.STATIC, ALL), { friction: 0.6, restitution: 0, activate: false });
      this.debugShapes.push({ body, segments: wireOf(shape, made.p, made.q), color: floor ? [0.35, 0.6, 0.35] : [0.55, 0.55, 0.55] });
    }

    // arms: drives for the monitors (their followers are made below)
    const monitorSide = new Map<THREE.Object3D, { arm: ArmDrive; side: ArmSide }>();
    for (const entry of shapes.arms) {
      const arm = new ArmDrive(entry);
      this.arms.push(arm);
      for (const side of arm.sides) if (side.monitor) monitorSide.set(side.monitor, { arm, side });
    }

    // followers: kinematic bodies on things that move by themselves
    for (const f of shapes.followers) {
      if (!f.boxes.length) continue;
      const { m } = frameOf(f.object);
      const p = new THREE.Vector3(), q = new THREE.Quaternion();
      m.decompose(p, q, new THREE.Vector3());
      const mon = monitorSide.get(f.object);
      const thing: Thing = mon
        ? { kind: 'monitor', arm: mon.arm, side: mon.side, object: f.object, hint: monitorHint(f.object), action: 'Drag to move it on its arm' }
        : { kind: 'follower', object: f.object };
      const shape = this.compound(J, f.boxes.map((b) => ({ box: b, density: 1000 })));
      const body = this.addBody(shape, p, q, J.EMotionType_Kinematic, this.layer(mon ? G.MONITOR : G.FOLLOW, ALL), { friction: 0.5, restitution: 0, activate: false });
      this.owners.set(idOf(body), thing);
      this.debugShapes.push({ body, segments: concat(f.boxes.map((b) => wireOf(b))), color: [0.35, 0.55, 0.95] });
      if (mon) {
        // one box round the whole monitor (with its webcam / speaker) for the arm's collisions
        const box = new THREE.Box3();
        for (const b of f.boxes) {
          const corner = new THREE.Vector3();
          for (const sx of [-1, 1]) for (const sy of [-1, 1]) for (const sz of [-1, 1]) {
            box.expandByPoint(corner.set(sx * b.half.x, sy * b.half.y, sz * b.half.z).applyQuaternion(b.quat).add(b.center));
          }
        }
        const half = box.getSize(new THREE.Vector3()).multiplyScalar(0.5);
        const offset = box.getCenter(new THREE.Vector3());
        const whole = this.made(new J.BoxShapeSettings(this.vec(half), radiusFor(half)))!;
        this.monitorBodies.set(mon.side, { body, shape: whole, offset });
      } else {
        this.followers.push({ object: f.object, body, last: f.object.matrixWorld.clone(), target: { p, q }, drive: 0 });
      }
    }

    // loose objects
    for (const src of shapes.loose) this.loose.push(this.makeLoose(J, src));
    if (this.loose.some((l) => l.carry && !l.ball)) {
      this.carryHand = this.addBody(this.made(new J.SphereShapeSettings(0.01))!, new THREE.Vector3(), new THREE.Quaternion(), J.EMotionType_Kinematic,
        this.layer(G.HAND, 0), { friction: 0, restitution: 0, activate: false });
    }

    // the walker, and the character if there is one
    this.makePlayer(J, room);
    if (this.characterSpec) this.makeCharacter(J, this.characterSpec);

    sys.OptimizeBroadPhase();
    this.restKey = this.signature();
    this.load();
    jolt.Step(STEP, 1); // settle contacts
    this.closing.clear();
    this.sync();
  }

  /** A shape and the body pose to put it at, for a static collider. */
  private staticShape(J: JoltApi, s: Shape): { shape: Jolt.Shape; p: THREE.Vector3; q: THREE.Quaternion } | null {
    if (s.kind === 'box') {
      const shape = this.made(new J.BoxShapeSettings(this.vec(clampHalf(s.half)), radiusFor(s.half)));
      return shape && { shape, p: s.center.clone(), q: s.quat.clone() };
    }
    const shape = s.kind === 'hull' ? this.hull(J, s.points) : this.mesh(J, s.vertices, s.indices);
    return shape && { shape, p: new THREE.Vector3(), q: new THREE.Quaternion() };
  }

  /** Creates a shape from its settings (and frees them); null with a warning if Jolt refuses it. */
  private made(settings: Jolt.ShapeSettings): Jolt.Shape | null {
    const J = this.J!;
    const res = settings.Create();
    if (res.HasError()) {
      console.warn('[room] physics: skipped a collider:', res.GetError().c_str());
      J.destroy(settings);
      return null;
    }
    const shape = res.Get();
    shape.AddRef(); // ours until a body holds it
    J.destroy(settings);
    return shape;
  }

  private hull(J: JoltApi, points: Float32Array): Jolt.Shape | null {
    return this.made(this.hullSettings(J, points));
  }

  /** Settings for the convex hull of points; `tolerance` (m) drops points that barely add to it. */
  private hullSettings(J: JoltApi, points: Float32Array, tolerance?: number): Jolt.ConvexHullShapeSettings {
    const hs = new J.ConvexHullShapeSettings();
    const v = this.s!.v;
    for (let i = 0; i < points.length; i += 3) {
      v.Set(points[i], points[i + 1], points[i + 2]);
      hs.mPoints.push_back(v);
    }
    hs.mMaxConvexRadius = CONVEX_RADIUS;
    if (tolerance !== undefined) hs.mHullTolerance = tolerance;
    return hs;
  }

  private mesh(J: JoltApi, vertices: Float32Array, indices: Uint32Array): Jolt.Shape | null {
    const verts = new J.VertexList(), tris = new J.IndexedTriangleList(), mats = new J.PhysicsMaterialList();
    const f = new J.Float3(0, 0, 0);
    for (let i = 0; i < vertices.length; i += 3) {
      f.x = vertices[i];
      f.y = vertices[i + 1];
      f.z = vertices[i + 2];
      verts.push_back(f);
    }
    for (let i = 0; i < indices.length; i += 3) {
      const t = new J.IndexedTriangle(indices[i], indices[i + 1], indices[i + 2], 0);
      tris.push_back(t);
      J.destroy(t);
    }
    const ms = new J.MeshShapeSettings(verts, tris, mats);
    ms.Sanitize();
    for (const o of [f, verts, tris, mats]) J.destroy(o);
    return this.made(ms);
  }

  /** Boxes (in a body's frame), each with its own density, as one shape. */
  private compound(J: JoltApi, parts: { box?: BoxShape; settings?: Jolt.ConvexShapeSettings; at?: THREE.Vector3; density: number }[]): Jolt.Shape {
    const cs = new J.StaticCompoundShapeSettings();
    for (const part of parts) {
      let sub = part.settings;
      let at = part.at ?? new THREE.Vector3();
      let rot = new THREE.Quaternion();
      if (part.box) {
        sub = new J.BoxShapeSettings(this.vec(clampHalf(part.box.half)), radiusFor(part.box.half));
        at = part.box.center;
        rot = part.box.quat;
      }
      sub!.mDensity = part.density;
      cs.AddShape(this.vec(at), this.quat(rot), sub!, 0); // the compound keeps the sub-settings
    }
    return this.made(cs)!;
  }

  private addBody(shape: Jolt.Shape, p: THREE.Vector3, q: THREE.Quaternion, motion: Jolt.EMotionType, layer: number,
    o: { friction: number; restitution: number; activate: boolean; linearDamping?: number; angularDamping?: number; dofs?: number; ccd?: boolean }) {
    const J = this.J!;
    const bcs = new J.BodyCreationSettings(shape, this.rvec(p), this.quat(q), motion, layer);
    bcs.mFriction = o.friction;
    bcs.mRestitution = o.restitution;
    if (o.linearDamping !== undefined) bcs.mLinearDamping = o.linearDamping;
    if (o.angularDamping !== undefined) bcs.mAngularDamping = o.angularDamping;
    if (o.dofs !== undefined) bcs.mAllowedDOFs = o.dofs;
    if (o.ccd) {
      bcs.mMotionQuality = J.EMotionQuality_LinearCast;
      // Jolt caps spin at ~47 rad/s (against long things tunnelling as they turn); a kicked ball spins faster
      bcs.mMaxAngularVelocity = 500;
    }
    const body = this.bi!.CreateBody(bcs);
    J.destroy(bcs);
    shape.Release(); // the body holds it now
    this.bi!.AddBody(body.GetID(), o.activate ? J.EActivation_Activate : J.EActivation_DontActivate);
    return body;
  }

  private makeLoose(J: JoltApi, src: LooseObject): Loose {
    const def = src.def;
    const ball = def.shape === 'sphere';
    const carry = def.carry ?? ball;
    const planar = !!def.planar;
    const hint = def.hint ?? src.node.name;
    const action = carry ? `Drag to pick up and throw, click to ${ball ? 'kick' : 'toss'}` : 'Drag to push and turn it';
    const loose: Loose = { src, bodies: [], rest: [], mass: def.mass, ball, carry, radius: 0.3, lastSound: 0 };
    const swivel = src.parts.length === 2;
    // one body per object; a swivel chair's body is in the seat's frame
    const main = src.parts[src.parts.length - 1];
    const { m, inv } = frameOf(main.object);
    const p = new THREE.Vector3(), q = new THREE.Quaternion();
    m.decompose(p, q, new THREE.Vector3());
    loose.rest.push({ p: p.clone(), q: q.clone() });

    // each collider gets its share of the mass, through its density
    const parts: Parameters<Physics['compound']>[1] = [];
    const wires: Float32Array[] = [];
    const vol = (bx: BoxShape) => 8 * bx.half.x * bx.half.y * bx.half.z;
    const addBoxes = (part: BodyPart, mass: number) => {
      const b = part.bounds;
      const boxes = part.boxes.length
        ? part.boxes
        : [{ kind: 'box', center: b.getCenter(new THREE.Vector3()), quat: new THREE.Quaternion(), half: b.getSize(new THREE.Vector3()).multiplyScalar(0.5) } as BoxShape];
      const total = boxes.reduce((a, bx) => a + vol(bx), 0);
      for (const bx of boxes) {
        const share = Math.max((mass * vol(bx)) / Math.max(total, 1e-9), 1e-4);
        parts.push({ box: bx, density: share / Math.max(vol(bx), 1e-9) });
        wires.push(wireOf(bx));
      }
    };
    if (ball) {
      const b = main.bounds;
      const size = b.getSize(new THREE.Vector3()), center = b.getCenter(new THREE.Vector3());
      const r = Math.max(size.x, size.y, size.z) / 2;
      loose.radius = r;
      parts.push({ settings: new J.SphereShapeSettings(r), at: center, density: def.mass / ((4 / 3) * Math.PI * r ** 3) });
      wires.push(wireOf({ kind: 'sphere', r, at: center }));
    } else if (swivel) {
      // the five-star base as a disc (round, so its heading doesn't matter to the physics)
      const base = src.parts[0];
      const baseM = frameOf(base.object).m;
      const rel = new THREE.Matrix4().multiplyMatrices(inv, baseM);
      const size = base.bounds.getSize(new THREE.Vector3());
      const c = base.bounds.getCenter(new THREE.Vector3()).applyMatrix4(rel);
      const hh = size.y / 2, r = Math.max(size.x, size.z) / 2;
      parts.push({ settings: new J.CylinderShapeSettings(hh, r, Math.min(CONVEX_RADIUS, hh, r)), at: c, density: (def.mass * 0.3) / (Math.PI * r * r * 2 * hh) });
      wires.push(wireOf({ kind: 'cylinder', r, hh, at: c }));
      addBoxes(main, def.mass * 0.7);
      const bp = new THREE.Vector3(), bq = new THREE.Quaternion();
      baseM.decompose(bp, bq, new THREE.Vector3());
      loose.base = { object: base.object, offset: new THREE.Vector3().setFromMatrixPosition(rel), quat: bq };
    } else if (def.shape === 'hull') {
      // its convex hull: a pillow thins to its seam, so it can't stand on an edge and falls flat
      const { points, volume } = hullPoints(main.object, inv);
      parts.push({ settings: this.hullSettings(J, points, 0.001), density: def.mass / Math.max(volume, 1e-6) });
      wires.push(wireOf({ kind: 'hull', points }));
      const half = main.bounds.getSize(new THREE.Vector3()).multiplyScalar(0.5);
      loose.radius = 0.5 * Math.min(half.x, half.z) + 0.5 * half.y;
    } else {
      addBoxes(main, def.mass);
    }

    const shape = this.compound(J, parts);
    const body = this.addBody(shape, p, q, J.EMotionType_Dynamic, planar ? this.layer(G.CHAIR, ALL & ~G.FLOOR) : this.layer(G.LOOSE, ALL), {
      friction: def.friction ?? 0.6,
      restitution: def.restitution ?? 0.1,
      linearDamping: def.damping ?? (planar ? 2.5 : 0.05),
      angularDamping: def.angularDamping ?? (planar ? 1.2 : 0.1),
      dofs: planar ? J.EAllowedDOFs_TranslationX | J.EAllowedDOFs_TranslationZ | J.EAllowedDOFs_RotationY : undefined,
      ccd: carry,
      activate: true,
    });
    loose.bodies.push(body);
    this.owners.set(idOf(body), { kind: 'loose', loose, part: 0, hint, action });
    this.debugShapes.push({ body, segments: concat(wires), color: [0.95, 0.6, 0.25] });
    return loose;
  }

  private makePlayer(J: JoltApi, room: BuiltRoom) {
    const cam = room.camera;
    const r = cam.radius;
    const bottom = 0.06, top = cam.eyeHeight + 0.1;
    const half = Math.max(0.05, (top - bottom) / 2 - r);
    const centerY = (top + bottom) / 2;
    const p = this.viewer.camera.position;
    const capsule = this.made(new J.CapsuleShapeSettings(half, r))!;
    const cs = new J.CharacterVirtualSettings();
    cs.mShape = capsule;
    cs.mInnerBodyShape = capsule; // a kinematic body inside, so loose things hit the walker
    cs.mInnerBodyLayer = this.layer(G.PLAYER, ALL & ~G.FLOOR);
    cs.mCharacterPadding = 0.01;
    cs.mMass = 70;
    cs.mMaxStrength = 1000;
    cs.mMaxSlopeAngle = 0;
    const character = new J.CharacterVirtual(cs, this.rvec(new THREE.Vector3(p.x, p.y - cam.eyeHeight + centerY, p.z)), this.quat(new THREE.Quaternion()), this.sys!);
    J.destroy(cs);
    capsule.Release();
    const inner = character.GetInnerBodyID();
    this.bi!.SetFriction(inner, 0.3);
    this.player = { character, inner, centerY, half, r };
    this.debugShapes.push({ body: null, segments: wireOf({ kind: 'capsule', r, hh: half, at: new THREE.Vector3() }), color: [0.9, 0.4, 0.9] });

    const eye = cam.eyeHeight;
    const mover: BodyMover = {
      move: (from, delta) => {
        const pl = this.player;
        if (!pl) return from.clone().add(delta);
        const cur = toV(pl.character.GetPosition());
        const want = new THREE.Vector3(from.x, cam.mode === 'walk' ? centerY : from.y - eye + centerY, from.z);
        // the camera was moved some other way (bounds, a teleport): follow it
        if (Math.abs(cur.x - want.x) + Math.abs(cur.y - want.y) + Math.abs(cur.z - want.z) > 0.05) pl.character.SetPosition(this.rvec(want));
        // the character moves by its velocity over a time step: this frame's, so pushes have the right speed
        const h = this.lastDt;
        pl.character.SetLinearVelocity(this.vec(delta.clone().divideScalar(h)));
        pl.character.Update(h, this.s!.zero, this.s!.playerBp, this.s!.playerOl, this.s!.bodyAll, this.s!.shapeAll, this.jolt!.GetTempAllocator());
        const next = toV(pl.character.GetPosition());
        return new THREE.Vector3(next.x, next.y - centerY + eye, next.z);
      },
      place: (at) => {
        const pl = this.player;
        if (!pl) return;
        const c = new THREE.Vector3(at.x, at.y - eye + centerY, at.z);
        pl.character.SetPosition(this.rvec(c));
        this.bi!.SetPosition(pl.inner, this.rvec(c), J.EActivation_DontActivate);
      },
    };
    this.viewer.controls.mover = mover;
  }

  private playerId() {
    return this.player ? this.player.inner.GetIndexAndSequenceNumber() : -1;
  }

  private handId() {
    return this.hand ? idOf(this.hand) : -1;
  }

  /**
   * The character as a ragdoll (its parts collide with everything but each other's
   * neighbours), and the hand that holds it: a kinematic body that collides with nothing.
   */
  private makeCharacter(J: JoltApi, spec: CharacterSpec) {
    const rig = new RagdollRig(J, this.sys!, spec.data, this.layer(G.CHARACTER, ALL), spec.spawn);
    this.rig = rig;
    const partIdx = (name: string) => Math.max(0, rig.data.parts.findIndex((p) => p.name === name));
    this.rigOccIdx = [partIdx('pelvis'), partIdx('chest'), partIdx('shin.L'), partIdx('shin.R')];
    rig.bodies.forEach((body, part) => {
      this.owners.set(rig.ids[part], { kind: 'character', rig, part, hint: spec.hint, action: 'Drag to pick up and throw, click to poke' });
      this.debugShapes.push({ body, segments: rig.wires[part], color: [0.95, 0.45, 0.55] });
    });
    const at = new THREE.Vector3().setFromMatrixPosition(spec.spawn);
    this.hand = this.addBody(this.made(new J.SphereShapeSettings(0.01))!, at, new THREE.Quaternion(), J.EMotionType_Kinematic,
      this.layer(G.HAND, 0), { friction: 0, restitution: 0, activate: false });
    this.rigAwake = true;
    // eslint-disable-next-line @typescript-eslint/no-this-alias
    const physics = this;
    this.body = {
      data: spec.data,
      get held() {
        return physics.grab?.thing.kind === 'character';
      },
      get awake() {
        return rig.awake;
      },
      get heldPart() {
        const g = physics.grab;
        return g?.thing.kind === 'character' ? g.thing.part : -1;
      },
      get knocks() {
        return physics.knocks;
      },
      setGrip: (mode) => this.setGripMode(mode),
      canStand: (at) => this.canStand(at),
      track: (i, p, q, dt) => rig.track(i, p, q, dt),
      pose: (i, p, q) => rig.pose(i, p, q),
      velocity: (i, lin, ang) => rig.velocity(i, lin, ang),
      ground: (at, depth) => {
        this.rayIgnoreCharacter = true;
        try {
          const hit = this.raycast(at, new THREE.Vector3(0, -1, 0), depth);
          return hit ? at.y - hit.dist : null;
        } finally {
          this.rayIgnoreCharacter = false;
        }
      },
      setStrength: (k) => rig.setStrength(k),
      drive: (targets) => rig.drive(targets),
      addForce: (i, f, p) => rig.addForce(i, f, p),
      addTorque: (i, t) => rig.addTorque(i, t),
      sleep: () => rig.sleep(),
      wake: () => rig.ragdoll.Activate(),
      setChairCollision: (enabled) => {
        const layer = this.layer(G.CHARACTER, enabled ? ALL : ALL & ~G.CHAIR);
        for (const b of rig.bodies) this.bi?.SetObjectLayer(b.GetID(), layer);
      },
      snap: (p, q) => {
        rig.snap(p, q);
        this.rigSnapped = true;
      },
      placePose: (p, q) => {
        rig.placePose(p, q, true);
        this.rigAwake = true;
      },
    };
    if (spec.controller) spec.controller.reset(this.body, spec.spawn);
    else if (spec.restTargets) rig.place(spec.spawn, spec.restTargets);
    this.onCharacterMoved?.();
  }

  /** Adds the character, or stands it somewhere else. It stays through room reloads. */
  setCharacter(spec: CharacterSpec) {
    this.characterSpec = spec;
    if (!this.J || !this.sys) return; // made with the world
    if (!this.rig) {
      this.makeCharacter(this.J, spec);
      return;
    }
    this.releaseCharacter();
    if (this.grab?.thing.kind === 'character') this.grab = null;
    this.rig.setSpawn(spec.spawn);
    if (spec.controller && this.body) {
      spec.controller.reset(this.body, spec.spawn);
    } else {
      this.rig.place(spec.spawn, spec.restTargets);
      this.rigAwake = true;
    }
    this.onCharacterMoved?.();
  }

  /**
   * Whether a person could stand at `at` (on the floor): something still under it, and
   * nothing but the floor (and the walker) within `radius` (default 25 cm) of the line from there up to 1.7 m.
   */
  canStand(at: THREE.Vector3, radius = 0.25): boolean {
    const J = this.J, s = this.s, sys = this.sys;
    if (!J || !s || !sys) return false;
    const ball = this.made(new J.SphereShapeSettings(radius));
    if (!ball) return false;
    const from = J.RMat44.prototype.sRotationTranslation(this.quat(new THREE.Quaternion()), this.rvec({ x: at.x, y: at.y + 1.7, z: at.z }));
    const cast = new J.RShapeCast(ball, this.vec2({ x: 1, y: 1, z: 1 }), from, this.vec({ x: 0, y: -1.4, z: 0 })); // down to 5 cm off the floor
    s.castHit.Reset();
    this.castIgnore = this.playerId();
    this.rayIgnoreCharacter = true; // where it lies itself is free
    try {
      sys.GetNarrowPhaseQuery().CastShape(cast, s.cast, s.rZero, s.castHit, s.playerBp, s.playerOl, s.castFilter, s.shapeAll);
      if (s.castHit.HadHit()) return false;
      // and something to stand on (not outside the room through a doorway)
      const ground = this.raycast(new THREE.Vector3(at.x, at.y + 0.3, at.z), new THREE.Vector3(0, -1, 0), 0.6);
      return !!ground && !ground.thing;
    } finally {
      this.castIgnore = -1;
      this.rayIgnoreCharacter = false;
      J.destroy(cast);
      ball.Release();
    }
  }

  /** The character is awake (moving, or about to). */
  get characterAwake() {
    return this.rig?.awake ?? false;
  }

  /** A part of the character: its body's position and rotation (see `RagdollRig`). False if there is none. */
  characterPose(part: number, p: THREE.Vector3, q: THREE.Quaternion): boolean {
    if (!this.rig) return false;
    this.rig.pose(part, p, q);
    return true;
  }

  // ------------------------------------------------------------ scratch conversions (valid until the next call)

  private vec(v: { x: number; y: number; z: number }) {
    this.s!.v.Set(v.x, v.y, v.z);
    return this.s!.v;
  }

  private vec2(v: { x: number; y: number; z: number }) {
    this.s!.v2.Set(v.x, v.y, v.z);
    return this.s!.v2;
  }

  private rvec(v: { x: number; y: number; z: number }) {
    this.s!.r.Set(v.x, v.y, v.z);
    return this.s!.r;
  }

  private quat(q: THREE.Quaternion) {
    this.s!.q.Set(q.x, q.y, q.z, q.w);
    return this.s!.q;
  }

  private pos(body: Jolt.Body) {
    return toV(this.bi!.GetPosition(body.GetID()));
  }

  private rot(body: Jolt.Body) {
    const r = this.bi!.GetRotation(body.GetID());
    return new THREE.Quaternion(r.GetX(), r.GetY(), r.GetZ(), r.GetW());
  }

  private setPose(body: Jolt.Body, p: THREE.Vector3, q: THREE.Quaternion, activate = true) {
    this.bi!.SetPositionAndRotation(body.GetID(), this.rvec(p), this.quat(q), activate ? this.J!.EActivation_Activate : this.J!.EActivation_DontActivate);
  }

  private setVelocities(body: Jolt.Body, lin: { x: number; y: number; z: number }, ang: { x: number; y: number; z: number }) {
    this.bi!.SetLinearVelocity(body.GetID(), this.vec(lin));
    this.bi!.SetAngularVelocity(body.GetID(), this.vec(ang));
  }

  // ------------------------------------------------------------ per frame

  step(dt: number) {
    const jolt = this.jolt;
    if (!jolt || !this.sys) return;
    this.time += dt;
    this.lastDt = THREE.MathUtils.clamp(dt, 1 / 240, 1 / 15);
    this.syncFollowers();
    this.acc = Math.min(this.acc + dt, STEP * MAX_STEPS);
    let stepped = false;
    while (this.acc >= STEP) {
      this.acc -= STEP;
      this.applyGrab();
      if (this.body) this.characterSpec?.controller?.step(STEP, this.body);
      this.driveKinematics();
      jolt.Step(STEP, COLLISION_STEPS);
      this.keepUpright();
      stepped = true;
      this.contactsActed();
    }
    if (stepped) this.sync();
    if (this.rig && this.characterSpec?.controller?.busy) this.moving = true; // it has something to do while asleep: keep frames (and steps) coming
    this.drawDebug();
    this.saveClock += dt;
    if (this.dirty && this.saveClock > 1.5) {
      this.saveClock = 0;
      this.save();
    }
  }

  /**
   * Planar objects stay upright on the floor. Jolt locks the other degrees of
   * freedom itself; this only puts the pose back if round-off ever leaks.
   */
  private keepUpright() {
    for (const l of this.loose) {
      if (!l.src.def.planar) continue;
      const b = l.bodies[0];
      if (!b.IsActive()) continue;
      const q = this.rot(b), t = this.pos(b);
      if (Math.abs(q.x) + Math.abs(q.z) < 1e-6 && Math.abs(t.y - l.rest[0].p.y) < 1e-6) continue;
      // heading of the body's x axis, flattened
      const ax = new THREE.Vector3(1, 0, 0).applyQuaternion(q);
      const yaw = Math.atan2(-ax.z, ax.x);
      this.setPose(b, new THREE.Vector3(t.x, l.rest[0].p.y, t.z), new THREE.Quaternion(0, Math.sin(yaw / 2), 0, Math.cos(yaw / 2)), false);
      const w = b.GetAngularVelocity(), w_y = w.GetY();
      const v = b.GetLinearVelocity(), vx = v.GetX(), vz = v.GetZ();
      this.setVelocities(b, { x: vx, y: 0, z: vz }, { x: 0, y: w_y, z: 0 });
    }
  }

  /** Followers take their objects' current pose (they get there over the next step). */
  private syncFollowers() {
    for (const f of this.followers) {
      const mw = f.object.matrixWorld;
      if (mw.equals(f.last)) continue;
      f.last.copy(mw);
      mw.decompose(f.target.p, f.target.q, new THREE.Vector3());
      f.drive = 2;
    }
  }

  /** Kinematic bodies move by velocity, so they push what they touch; a second step at the target stops them. */
  private driveKinematics() {
    const bi = this.bi!;
    for (const f of this.followers) {
      if (f.drive <= 0) continue;
      f.drive--;
      bi.MoveKinematic(f.body.GetID(), this.rvec(f.target.p), this.quat(f.target.q), STEP);
    }
    const pl = this.player;
    if (pl) bi.MoveKinematic(pl.inner, pl.character.GetPosition(), this.quat(new THREE.Quaternion()), STEP);
  }

  /** Loose objects' poses into the scene. */
  private sync() {
    let moving = false;
    for (const l of this.loose) {
      const body = l.bodies[0];
      if (!body.IsActive()) continue;
      moving = true;
      const p = this.pos(body), q = this.rot(body);
      placeWorld(l.src.parts[l.src.parts.length - 1].object, p, q);
      if (l.base) placeWorld(l.base.object, l.base.offset.clone().applyQuaternion(q).add(p), l.base.quat);
    }
    if (moving) {
      this.dirty = true;
      this.majorMoving = true;
    }
    const rig = this.rig;
    if (rig) {
      // one more update after it falls asleep, for its last pose; also update after kinematic snap (sitting)
      const awake = rig.awake;
      if (awake || this.rigAwake || this.rigSnapped) {
        moving = true;
        if (this.characterSpec?.controller?.state !== 'sitting') this.majorMoving = true;
        this.onCharacterMoved?.();
      }
      this.rigAwake = awake;
      this.rigSnapped = false;
    }
    this.moving = moving || this.moving;
  }

  /**
   * New contacts that have acted: the bodies stopped closing in along the normal (a bounce,
   * a stop, a slide). Jolt reports contacts it predicts within the step, before they touch;
   * the sound waits for the step that resolves them and uses the speeds after it, as
   * the Rapier version's contact-started events did.
   */
  private contactsActed() {
    for (const [key, c] of this.closing) {
      const va = c.a.GetLinearVelocity(), ax = va.GetX(), ay = va.GetY(), az = va.GetZ();
      const vb = c.b.GetLinearVelocity();
      const closing = (vb.GetX() - ax) * c.n.x + (vb.GetY() - ay) * c.n.y + (vb.GetZ() - az) * c.n.z < -0.05;
      if (closing && !c.gone) continue;
      this.closing.delete(key);
      if (!closing) this.impact(idOf(c.a), idOf(c.b)); // still closing in when it ended: a near miss
    }
  }

  private impact(id1: number, id2: number) {
    for (const id of [id1, id2]) {
      const thing = this.owners.get(id);
      if (thing?.kind === 'character') {
        const body = thing.rig.bodies[thing.part];
        const speed = toV(body.GetLinearVelocity()).length();
        if (speed < 0.8 || this.time - this.rigSound < 0.08) continue;
        this.rigSound = this.time;
        this.onImpact?.(this.pos(body), Math.min(1, speed / 5), 'body');
        continue;
      }
      if (thing?.kind !== 'loose') continue;
      const l = thing.loose;
      const body = l.bodies[thing.part];
      const v = body.GetLinearVelocity();
      const speed = Math.hypot(v.GetX(), v.GetY(), v.GetZ());
      if (speed < (l.ball ? 0.5 : l.carry ? 1 : 0.35) || this.time - l.lastSound < (l.carry && !l.ball ? 0.2 : 0.06)) continue;
      l.lastSound = this.time;
      this.onImpact?.(this.pos(body), Math.min(1, speed / (l.ball ? 7 : l.carry ? 6 : 2)), l.ball ? 'ball' : l.carry ? 'soft' : 'chair');
    }
  }

  /** Call once per frame after reading `moving`. */
  clearMoving() {
    this.moving = false;
    this.majorMoving = false;
  }

  // ------------------------------------------------------------ picking and grabbing

  /** The nearest collider along a ray (not the walker); `onlyThings`: only things that move. */
  raycast(origin: THREE.Vector3, dir: THREE.Vector3, maxDist: number, onlyThings = false): PhysicsHit | null {
    const J = this.J, sys = this.sys, s = this.s;
    if (!J || !sys || !s) return null;
    const ray = new J.RRayCast(this.rvec(origin), this.vec(dir.clone().multiplyScalar(maxDist)));
    s.rayHit.Reset();
    this.rayOnlyThings = onlyThings;
    sys.GetNarrowPhaseQuery().CastRay(ray, s.ray, s.rayHit, s.bpAll, s.olAll, s.rayFilter, s.shapeAll);
    J.destroy(ray);
    if (!s.rayHit.HadHit()) return null;
    const dist = s.rayHit.mHit.mFraction * maxDist;
    return {
      thing: this.owners.get(s.rayHit.mHit.mBodyID.GetIndexAndSequenceNumber()) ?? null,
      dist,
      point: origin.clone().addScaledVector(dir, dist),
    };
  }

  /** Starts holding a loose object or a monitor at a world point. */
  startGrab(thing: Thing, point: THREE.Vector3): boolean {
    if (thing.kind === 'loose') {
      const body = thing.loose.bodies[thing.part];
      const local = point.clone().sub(this.pos(body)).applyQuaternion(this.rot(body).invert());
      if (thing.loose.ball) {
        local.set(0, 0, 0); // hold a ball by its centre
        this.bi!.SetGravityFactor(body.GetID(), 0);
      } else if (thing.loose.carry && this.carryHand) {
        // held where it was touched
        this.bi!.SetPosition(this.carryHand.GetID(), this.rvec(point), this.J!.EActivation_Activate);
        this.carryHandVel.set(0, 0, 0);
        this.carryGrip = this.springGrip(this.carryHand, body, point, thing.loose.mass, CARRY_HZ, CARRY_DAMPING, CARRY_MAX_WEIGHTS);
      }
      this.grab = { thing, local, target: point.clone() };
      this.bi!.ActivateBody(body.GetID());
      return true;
    }
    if (thing.kind === 'monitor') {
      this.grab = { thing, local: new THREE.Vector3(), target: point.clone(), t0: thing.side.t.clone(), p0: point.clone() };
      return true;
    }
    if (thing.kind === 'character' && this.hand) {
      const body = thing.rig.bodies[thing.part];
      const local = point.clone().sub(this.pos(body)).applyQuaternion(this.rot(body).invert());
      this.grip = this.gripAt(thing.rig, body, point);
      this.grab = { thing, local, target: point.clone() };
      return true;
    }
    return false;
  }

  /**
   * A spring from the hand to the held point, for the whole body's mass and pulling at
   * most a few body weights: the body dangles from it, and can't be torn apart against a wall.
   */
  private gripAt(rig: RagdollRig, body: Jolt.Body, point: THREE.Vector3): Jolt.SixDOFConstraint {
    const hand = this.hand!;
    this.bi!.SetPosition(hand.GetID(), this.rvec(point), this.J!.EActivation_Activate);
    this.handVel.set(0, 0, 0);
    const grip = this.springGrip(hand, body, point, rig.data.mass, GRIP_HZ, GRIP_DAMPING, GRIP_MAX_WEIGHTS, this.gripMode === 'hold');
    rig.ragdoll.Activate();
    return grip;
  }

  /**
   * A spring from a hand body to a point on `body` (world), for `mass` kg at `hz` and
   * `damping`, pulling at most `weights` times its weight; it turns freely about the point.
   * Off (`on` false), the motors are left off for the caller to drive.
   */
  private springGrip(hand: Jolt.Body, body: Jolt.Body, point: THREE.Vector3, mass: number, hz: number, damping: number, weights: number, on = true): Jolt.SixDOFConstraint {
    const J = this.J!;
    const E = J.SixDOFConstraintSettings;
    const move = [J.SixDOFConstraintSettings_EAxis_TranslationX, J.SixDOFConstraintSettings_EAxis_TranslationY, J.SixDOFConstraintSettings_EAxis_TranslationZ];
    const turn = [J.SixDOFConstraintSettings_EAxis_RotationX, J.SixDOFConstraintSettings_EAxis_RotationY, J.SixDOFConstraintSettings_EAxis_RotationZ];
    const settings = new E();
    settings.mSpace = J.EConstraintSpace_WorldSpace;
    settings.mPosition1 = this.rvec(point);
    settings.mPosition2 = this.rvec(point);
    for (const a of [...move, ...turn]) settings.MakeFreeAxis(a); // motors do the holding, the part turns freely
    const grip = J.castObject(settings.Create(hand, body), J.SixDOFConstraint);
    J.destroy(settings);
    const w = 2 * Math.PI * hz;
    const k = mass * w * w, f = weights * mass * 9.81;
    for (const a of move) {
      const ms = grip.GetMotorSettings(a);
      const spring = ms.mSpringSettings;
      spring.mMode = J.ESpringMode_StiffnessAndDamping; // in N/m: a frequency would be for the hand's few grams
      spring.mStiffness = k;
      spring.mDamping = 2 * damping * Math.sqrt(k * mass);
      ms.mSpringSettings = spring;
      ms.mMinForceLimit = -f;
      ms.mMaxForceLimit = f;
      grip.SetMotorState(a, on ? J.EMotorState_Position : J.EMotorState_Off);
    }
    grip.SetTargetPositionCS(this.s!.zero);
    this.sys!.AddConstraint(grip); // the system owns it: removing it frees it
    return grip;
  }

  /**
   * Tug or hold (see `gripMode`). Going to hold, the hand starts where the held point is, so
   * the stiff spring takes over without a yank, and chases the pointer from there.
   */
  private setGripMode(mode: 'hold' | 'tug') {
    if (mode === this.gripMode) return;
    this.gripMode = mode;
    const g = this.grab, J = this.J;
    if (!this.grip || !J || g?.thing.kind !== 'character') return;
    if (mode === 'hold') {
      const body = g.thing.rig.bodies[g.thing.part];
      const anchor = g.local.clone().applyQuaternion(this.rot(body)).add(this.pos(body));
      this.bi!.SetPosition(this.hand!.GetID(), this.rvec(anchor), J.EActivation_Activate);
      this.handVel.copy(toV(this.bi!.GetPointVelocity(body.GetID(), this.rvec(anchor))));
      if (this.handVel.length() > HAND_SPEED) this.handVel.setLength(HAND_SPEED);
    }
    for (const a of [J.SixDOFConstraintSettings_EAxis_TranslationX, J.SixDOFConstraintSettings_EAxis_TranslationY, J.SixDOFConstraintSettings_EAxis_TranslationZ])
      this.grip.SetMotorState(a, mode === 'hold' ? J.EMotorState_Position : J.EMotorState_Off);
  }

  /** The tug: a soft, stiffening pull from the held point towards the pointer; the hand rides along. */
  private tug(g: Grab, thing: Extract<Thing, { kind: 'character' }>) {
    const body = thing.rig.bodies[thing.part], id = body.GetID();
    const anchor = g.local.clone().applyQuaternion(this.rot(body)).add(this.pos(body));
    const x = g.target.clone().sub(anchor);
    const d = x.length();
    if (d > TUG_REACH) {
      this.endGrab(); // pulled too far: lost hold of it
      return;
    }
    const v = toV(this.bi!.GetPointVelocity(id, this.rvec(anchor)));
    const f = x.multiplyScalar(TUG_K * (1 + (d / TUG_X0) ** 2)).addScaledVector(v, -TUG_DAMPING);
    f.y *= TUG_LIFT;
    const max = GRIP_MAX_WEIGHTS * thing.rig.data.mass * 9.81;
    if (f.length() > max) f.setLength(max);
    thing.rig.addForce(thing.part, f, anchor);
    this.bi!.MoveKinematic(this.hand!.GetID(), this.rvec(anchor), this.quat(new THREE.Quaternion()), STEP);
    this.handVel.copy(v);
  }

  /** Lets go of the character: it keeps its speed, up to a little over the hand's. */
  private releaseCharacter() {
    if (!this.grip || !this.sys || !this.rig) return;
    this.sys.RemoveConstraint(this.grip);
    this.grip = null;
    this.handVel.set(0, 0, 0);
    if (this.hand) this.bi!.SetLinearVelocity(this.hand.GetID(), this.s!.zero);
    for (const b of this.rig.bodies) {
      const v = toV(b.GetLinearVelocity());
      if (v.length() > HAND_SPEED + 1) this.bi!.SetLinearVelocity(b.GetID(), this.vec(v.setLength(HAND_SPEED + 1))); // a whipping limb
    }
  }

  /** Where the held point should go (world). */
  setGrabTarget(target: THREE.Vector3) {
    const g = this.grab;
    if (!g) return;
    g.target.copy(target);
    if (g.thing.kind === 'monitor') this.dragMonitor(g);
  }

  get holding(): Thing | null {
    return this.grab?.thing ?? null;
  }

  /** Lets go; a held ball or pillow keeps its speed (a throw). */
  endGrab() {
    const g = this.grab;
    this.grab = null;
    if (g?.thing.kind === 'character') this.releaseCharacter();
    if (this.carryGrip) {
      // let go of a pillow: it keeps its speed
      this.sys?.RemoveConstraint(this.carryGrip);
      this.carryGrip = null;
      this.carryHandVel.set(0, 0, 0);
      if (this.carryHand) this.bi?.SetLinearVelocity(this.carryHand.GetID(), this.s!.zero);
    }
    if (g?.thing.kind === 'loose' && g.thing.loose.ball) {
      const id = g.thing.loose.bodies[g.thing.part].GetID();
      this.bi?.SetGravityFactor(id, 1);
      this.bi?.ActivateBody(id);
    }
  }

  /** A click on a loose object: a kick for the ball, a toss for what is carried, a nudge for the rest. */
  poke(thing: Thing, point: THREE.Vector3, dir: THREE.Vector3) {
    if (thing.kind === 'character' && this.bi) {
      // a shove, as much for a hand as for the chest (a hand would fly off otherwise)
      const mass = thing.rig.data.parts[thing.part].mass;
      const j = dir.clone().setY(0).normalize().multiplyScalar(Math.min(30, mass * 2.5));
      j.y = j.length() * 0.25;
      this.bi.AddImpulse(thing.rig.bodies[thing.part].GetID(), this.vec(j), this.rvec(point));
      thing.rig.ragdoll.Activate();
      this.knocks++;
      return;
    }
    if (thing.kind !== 'loose' || !this.bi) return;
    const body = thing.loose.bodies[thing.part];
    const l = thing.loose;
    const j = dir.clone().setY(0).normalize().multiplyScalar(l.ball ? 2.2 : l.carry ? 2.2 * l.mass : 0.06 * l.mass);
    if (l.ball) j.y = 1.6;
    else if (l.carry) j.y = 2.4 * l.mass; // up and away, a little over the bed
    this.bi.AddImpulse(body.GetID(), this.vec(j), this.rvec(point));
  }

  private applyGrab() {
    const g = this.grab;
    if (g?.thing.kind === 'character') {
      if (this.gripMode === 'tug') this.tug(g, g.thing);
      else this.moveHand(g, g.thing);
      return;
    }
    if (!g || g.thing.kind !== 'loose') return;
    const l = g.thing.loose;
    const body = l.bodies[g.thing.part];
    const id = body.GetID();
    const anchor = g.local.clone().applyQuaternion(this.rot(body)).add(this.pos(body));
    const x = g.target.clone().sub(anchor);
    if (x.length() > 1.6) {
      this.endGrab(); // lost hold of it
      return;
    }
    if (this.carryGrip && this.carryHand) {
      // the hand chases the pointer, speed and acceleration limited (the throw); the spring
      // pulls the pillow after it by where it was taken
      const hid = this.carryHand.GetID();
      const at = toV(this.bi!.GetPosition(hid));
      if (anchor.distanceTo(at) > 1) {
        this.endGrab(); // lost hold of it (stuck behind something)
        return;
      }
      const want = g.target.clone().sub(at).divideScalar(0.08);
      if (want.length() > HAND_SPEED) want.setLength(HAND_SPEED);
      const dv = want.sub(this.carryHandVel);
      if (dv.length() > HAND_ACCEL * STEP) dv.setLength(HAND_ACCEL * STEP);
      this.carryHandVel.add(dv);
      this.bi!.MoveKinematic(hid, this.rvec(at.addScaledVector(this.carryHandVel, STEP)), this.quat(new THREE.Quaternion()), STEP);
      this.bi!.ActivateBody(id);
      return;
    }
    if (l.ball) {
      // follow the hand closely; the speed it has when let go is the throw
      const v = x.multiplyScalar(14);
      if (v.length() > 9) v.setLength(9);
      const w = body.GetAngularVelocity();
      this.setVelocities(body, v, { x: w.GetX() * 0.9, y: w.GetY() * 0.9, z: w.GetZ() * 0.9 });
      this.bi!.ActivateBody(id);
      return;
    }
    // a spring on the grab point, horizontal (the chair rolls and turns)
    x.y = 0;
    const vp = toV(this.bi!.GetPointVelocity(id, this.rvec(anchor)));
    const k = 60, c = 2 * Math.sqrt(k);
    const f = new THREE.Vector3(x.x * k - vp.x * c, 0, x.z * k - vp.z * c).multiplyScalar(l.mass);
    const maxF = 25 * l.mass;
    if (f.length() > maxF) f.setLength(maxF);
    this.bi!.AddImpulse(id, this.vec(f.multiplyScalar(STEP)), this.rvec(anchor));
  }

  /**
   * The hand chases the pointer with a limited speed and acceleration (the throw is the
   * speed it has when let go); the grip's spring pulls the body after it.
   */
  private moveHand(g: Grab, thing: Extract<Thing, { kind: 'character' }>) {
    const id = this.hand!.GetID();
    const at = toV(this.bi!.GetPosition(id));
    const body = thing.rig.bodies[thing.part];
    const anchor = g.local.clone().applyQuaternion(this.rot(body)).add(this.pos(body));
    if (anchor.distanceTo(at) > 1) {
      this.endGrab(); // lost hold of it (stuck behind something)
      return;
    }
    const want = g.target.clone().sub(at).divideScalar(0.08);
    if (want.length() > HAND_SPEED) want.setLength(HAND_SPEED);
    const dv = want.sub(this.handVel);
    if (dv.length() > HAND_ACCEL * STEP) dv.setLength(HAND_ACCEL * STEP);
    this.handVel.add(dv);
    this.bi!.MoveKinematic(id, this.rvec(at.addScaledVector(this.handVel, STEP)), this.quat(new THREE.Quaternion()), STEP);
    thing.rig.ragdoll.Activate(); // held still, it would fall asleep in the air
  }

  private dragMonitor(g: Grab) {
    if (g.thing.kind !== 'monitor' || !g.t0 || !g.p0) return;
    const { arm, side } = g.thing;
    const want = g.t0.clone().add(arm.dirToLocal(g.target.clone().sub(g.p0)));
    // ease towards the hand: it feels like a gas spring arm, not a cursor
    const step = want.sub(side.t).multiplyScalar(0.35).add(side.t);
    const mb = this.monitorBodies.get(side);
    const moved = arm.move(side, step, mb ? (d) => this.slideMonitor(mb, d) : undefined);
    if (moved && mb) {
      this.bi!.SetPosition(mb.body.GetID(), this.rvec(arm.monitorAt(side, side.t)), this.J!.EActivation_Activate);
      this.dirty = true;
      this.moving = true;
      this.majorMoving = true;
    }
  }

  /**
   * How far the monitor's box can go along `delta` (world): against the room and
   * the other monitor, sliding along what it meets (it pushes balls and chairs aside).
   */
  private slideMonitor(mb: MonitorBody, delta: THREE.Vector3): THREE.Vector3 {
    const J = this.J!, s = this.s!;
    const q = this.rot(mb.body);
    const start = this.pos(mb.body).add(mb.offset.clone().applyQuaternion(q));
    const at = start.clone();
    let rest = delta.clone();
    this.castIgnore = idOf(mb.body);
    const query = this.sys!.GetNarrowPhaseQuery();
    for (let i = 0; i < 4 && rest.lengthSq() > 1e-12; i++) {
      const from = J.RMat44.prototype.sRotationTranslation(this.quat(q), this.rvec(at));
      const cast = new J.RShapeCast(mb.shape, this.vec2({ x: 1, y: 1, z: 1 }), from, this.vec(rest));
      s.castHit.Reset();
      query.CastShape(cast, s.cast, s.rZero, s.castHit, s.monitorBp, s.monitorOl, s.castFilter, s.shapeAll);
      J.destroy(cast);
      if (!s.castHit.HadHit()) {
        at.add(rest);
        break;
      }
      const hit = s.castHit.mHit;
      const axis = hit.mPenetrationAxis;
      const n = new THREE.Vector3(-axis.GetX(), -axis.GetY(), -axis.GetZ()).normalize(); // out of what was hit
      const len = rest.length();
      const dir = rest.clone().divideScalar(len);
      const into = -dir.dot(n);
      const travel = Math.max(0, hit.mFraction * len - (into > 1e-3 ? MONITOR_SKIN / into : 0));
      at.addScaledVector(dir, travel);
      rest = dir.multiplyScalar(len - travel);
      const dn = rest.dot(n);
      if (dn < 0) rest.addScaledVector(n, -dn); // keep only the part along the surface
    }
    this.castIgnore = -1;
    return at.sub(start);
  }

  // ------------------------------------------------------------ for the rest of the viewer

  /**
   * Spheres standing in for the character in the ambient occlusion (the room's
   * moving things have boxes fitted to their meshes: occluders.ts).
   */
  occluders(): THREE.Vector4[] {
    const rig = this.rig;
    if (!rig || !this.bi) return this.rigOccEmpty;
    const [pelvis, chest, shinL, shinR] = this.rigOccIdx;
    // Copy components before each subsequent GetPosition (Jolt WASM reuses one temp RVec3).
    const a = this.bi.GetPosition(rig.bodies[pelvis].GetID());
    const ax = a.GetX(), ay = a.GetY(), az = a.GetZ();
    const b = this.bi.GetPosition(rig.bodies[chest].GetID());
    this.rigOccSpheres[0].set((ax + b.GetX()) * 0.5, (ay + b.GetY()) * 0.5, (az + b.GetZ()) * 0.5, 0.28);
    const c = this.bi.GetPosition(rig.bodies[shinL].GetID());
    const cx = c.GetX(), cy = c.GetY(), cz = c.GetZ();
    const d = this.bi.GetPosition(rig.bodies[shinR].GetID());
    this.rigOccSpheres[1].set((cx + d.GetX()) * 0.5, (cy + d.GetY()) * 0.5, (cz + d.GetZ()) * 0.5, 0.2);
    return this.rigOccSpheres;
  }

  /** Capsules the curtains get pushed by: the walker, loose objects. */
  touchers(): Toucher[] {
    const out: Toucher[] = [];
    const pl = this.player;
    if (pl) {
      const t = toV(pl.character.GetPosition());
      out.push({ a: new THREE.Vector3(t.x, t.y - pl.half, t.z), b: new THREE.Vector3(t.x, t.y + pl.half, t.z), r: pl.r });
    }
    for (const l of this.loose) {
      if (l.carry) {
        const c = carriedCentre(l);
        out.push({ a: c, b: c.clone(), r: l.radius });
      } else {
        const obj = l.src.parts[l.src.parts.length - 1].object;
        const p = obj.getWorldPosition(new THREE.Vector3());
        out.push({ a: p.clone().setY(0.45), b: p.clone().setY(1.0), r: 0.22 });
      }
    }
    return out;
  }

  /** Puts every loose object and monitor back where the room file has them. */
  reset() {
    if (!this.bi) return;
    for (const l of this.loose) {
      const b = l.bodies[0];
      this.setPose(b, l.rest[0].p, l.rest[0].q);
      this.setVelocities(b, { x: 0, y: 0, z: 0 }, { x: 0, y: 0, z: 0 });
    }
    for (const arm of this.arms) {
      arm.reset();
      for (const side of arm.sides) {
        const mb = this.monitorBodies.get(side);
        if (mb) this.bi.SetPosition(mb.body.GetID(), this.rvec(arm.monitorAt(side, side.t)), this.J!.EActivation_Activate);
      }
    }
    this.releaseCharacter();
    this.sync(); // update chair `swivel` transforms before controller.reset() checks if the chair is at the desk
    if (this.rig) {
      if (this.characterSpec?.controller && this.body) {
        this.characterSpec.controller.reset(this.body, this.rig.getSpawn());
      } else {
        this.rig.place(undefined, this.characterSpec?.restTargets);
      }
    }
    this.rigAwake = true;
    this.grab = null;
    this.sync();
    this.moving = true;
    this.majorMoving = true;
    clearPhysicsState();
  }

  // ------------------------------------------------------------ persistence

  /** Rest poses, so saved positions from an older room file are ignored. */
  private signature() {
    const r = (v: number) => v.toFixed(3);
    const parts: string[] = [];
    for (const l of this.loose) for (const p of l.rest) parts.push(`${l.src.path}:${r(p.p.x)},${r(p.p.y)},${r(p.p.z)}`);
    for (const a of this.arms) for (const s of a.sides) parts.push(`${a.entry.path}/${s.name}:${r(s.tRest.x)},${r(s.tRest.y)},${r(s.tRest.z)}`);
    return parts.join('|');
  }

  private save() {
    if (!this.sys || !this.dirty) return;
    this.dirty = false;
    const data: { rest: string; loose: Record<string, number[][]>; arms: Record<string, number[][]> } = { rest: this.restKey, loose: {}, arms: {} };
    for (const l of this.loose) {
      data.loose[l.src.path] = l.bodies.map((b) => {
        const t = this.pos(b), q = this.rot(b);
        return [t.x, t.y, t.z, q.x, q.y, q.z, q.w].map((v) => Math.round(v * 1e5) / 1e5);
      });
    }
    for (const a of this.arms) data.arms[a.entry.path] = a.sides.map((s) => [s.t.x, s.t.y, s.t.z, s.E.x, s.E.z]);
    savePhysicsState(data);
  }

  private load() {
    const data = loadPhysicsState(this.restKey);
    if (!data) return;
    for (const l of this.loose) {
      const saved = data.loose?.[l.src.path];
      if (!saved || saved.length !== l.bodies.length) continue;
      l.bodies.forEach((b, i) => {
        const [x, y, z, qx, qy, qz, qw] = saved[i];
        this.setPose(b, new THREE.Vector3(x, y, z), new THREE.Quaternion(qx, qy, qz, qw));
      });
    }
    for (const a of this.arms) {
      const saved = data.arms?.[a.entry.path];
      if (!saved) continue;
      a.sides.forEach((s, i) => {
        const v = saved[i];
        if (!v) return;
        s.t.set(v[0], v[1], v[2]);
        s.E.set(v[3], 0, v[4]);
        a.pose(s);
        const mb = this.monitorBodies.get(s);
        if (mb) this.bi!.SetPosition(mb.body.GetID(), this.rvec(a.monitorAt(s, s.t)), this.J!.EActivation_Activate);
      });
    }
    // the monitors moved: so did their followers' matrices
    this.room?.root.updateMatrixWorld(true);
  }

  // ------------------------------------------------------------ debug

  /** With the helpers on (B key): the colliders as wireframes. */
  private drawDebug() {
    const helpers = this.viewer.helpers;
    if (!helpers.visible || !this.sys) {
      if (this.debugLines) this.debugLines.visible = false;
      return;
    }
    if (!this.debugLines) {
      const geo = new THREE.BufferGeometry();
      this.debugLines = new THREE.LineSegments(geo, new THREE.LineBasicMaterial({ vertexColors: true, depthTest: true, transparent: true, opacity: 0.7 }));
      this.debugLines.frustumCulled = false;
    }
    if (this.debugLines.parent !== helpers) helpers.add(this.debugLines);
    this.debugLines.visible = true;
    let n = 0;
    for (const d of this.debugShapes) n += d.segments.length;
    const pos = new Float32Array(n), col = new Float32Array(n);
    const m = new THREE.Matrix4(), v = new THREE.Vector3();
    let o = 0;
    for (const d of this.debugShapes) {
      if (d.body) m.compose(this.pos(d.body), this.rot(d.body), new THREE.Vector3(1, 1, 1));
      else if (this.player) m.makeTranslation(toV(this.player.character.GetPosition()));
      else m.identity();
      const still = d.body?.IsStatic();
      for (let i = 0; i < d.segments.length; i += 3, o += 3) {
        v.set(d.segments[i], d.segments[i + 1], d.segments[i + 2]);
        if (!still) v.applyMatrix4(m);
        pos[o] = v.x;
        pos[o + 1] = v.y;
        pos[o + 2] = v.z;
        col[o] = d.color[0];
        col[o + 1] = d.color[1];
        col[o + 2] = d.color[2];
      }
    }
    const geo = this.debugLines.geometry;
    geo.setAttribute('position', new THREE.BufferAttribute(pos, 3));
    geo.setAttribute('color', new THREE.BufferAttribute(col, 3));
  }
}

function idOf(body: Jolt.Body) {
  return body.GetID().GetIndexAndSequenceNumber();
}

function toV(v: { GetX(): number; GetY(): number; GetZ(): number }) {
  return new THREE.Vector3(v.GetX(), v.GetY(), v.GetZ());
}

/** Jolt wants box half extents at least as large as the corner rounding. */
function clampHalf(h: THREE.Vector3) {
  return new THREE.Vector3(Math.max(h.x, 1e-4), Math.max(h.y, 1e-4), Math.max(h.z, 1e-4));
}

function radiusFor(h: THREE.Vector3) {
  return Math.min(CONVEX_RADIUS, 0.5 * Math.max(Math.min(h.x, h.y, h.z), 1e-4));
}

/**
 * The vertices of an object's meshes in the frame `inv` maps world into, and the volume
 * they enclose (closed meshes: by the divergence theorem).
 */
function hullPoints(object: THREE.Object3D, inv: THREE.Matrix4): { points: Float32Array; volume: number } {
  const out: number[] = [];
  let volume = 0;
  const m = new THREE.Matrix4();
  const a = new THREE.Vector3(), b = new THREE.Vector3(), c = new THREE.Vector3();
  object.traverse((o) => {
    const mesh = o as THREE.Mesh;
    const pos = mesh.isMesh && o.visible ? mesh.geometry.getAttribute('position') : undefined;
    if (!pos) return;
    m.multiplyMatrices(inv, mesh.matrixWorld);
    const base = out.length / 3;
    for (let i = 0; i < pos.count; i++) {
      a.fromBufferAttribute(pos, i).applyMatrix4(m);
      out.push(a.x, a.y, a.z);
    }
    const index = mesh.geometry.index;
    const n = index ? index.count : pos.count;
    const at = (k: number, v: THREE.Vector3) => v.fromArray(out, 3 * (base + (index ? index.getX(k) : k)));
    for (let k = 0; k + 2 < n; k += 3) volume += at(k, a).dot(at(k + 1, b).cross(at(k + 2, c))) / 6;
  });
  return { points: Float32Array.from(out), volume: Math.abs(volume) };
}

function carriedCentre(l: Loose) {
  const part = l.src.parts[0];
  return part.object.localToWorld(part.bounds.getCenter(new THREE.Vector3()));
}

function monitorHint(o: THREE.Object3D) {
  const dev = o.userData.device as { label?: string } | undefined;
  return dev?.label ?? 'Monitor';
}

/** Puts an object at a world position and rotation (keeping its scale). */
function placeWorld(obj: THREE.Object3D, p: THREE.Vector3, q: THREE.Quaternion) {
  const world = new THREE.Matrix4().compose(p, q, obj.getWorldScale(new THREE.Vector3()));
  const local = obj.parent ? new THREE.Matrix4().copy(obj.parent.matrixWorld).invert().multiply(world) : world;
  local.decompose(obj.position, obj.quaternion, obj.scale);
  obj.updateMatrixWorld(true);
}
