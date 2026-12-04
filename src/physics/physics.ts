import * as THREE from 'three';
import type RAPIER_NS from '@dimforge/rapier3d-compat';
import type { BuiltRoom } from '../builder/build';
import type { BodyMover } from '../viewer/controls';
import type { Viewer } from '../viewer/viewer';
import { ArmDrive, type ArmSide } from './arm';
import { collectShapes, frameOf, type BodyPart, type BoxShape, type LooseObject, type RoomShapes, type Shape } from './shapes';

type Rapier = typeof RAPIER_NS;
type World = RAPIER_NS.World;
type Body = RAPIER_NS.RigidBody;
type Collider = RAPIER_NS.Collider;

/** Collision groups (membership bits). */
const G = { STATIC: 0x1, FLOOR: 0x2, FOLLOW: 0x4, LOOSE: 0x8, CHAIR: 0x10, PLAYER: 0x20, MONITOR: 0x40 } as const;
const ALL = 0xffff;
const groups = (member: number, filter: number) => (member << 16) | filter;

const STEP = 1 / 60;
const MAX_STEPS = 4;
const SAVE_KEY = 'voxelroom:physics:v1';

/** Something in the room you can point at that the physics knows about. */
export type Thing =
  | { kind: 'loose'; loose: Loose; part: number; hint: string; action: string }
  | { kind: 'monitor'; arm: ArmDrive; side: ArmSide; object: THREE.Object3D; hint: string; action: string }
  | { kind: 'follower'; object: THREE.Object3D };

export interface PhysicsHit {
  thing: Thing | null; // null: something that doesn't move (wall, furniture)
  dist: number;
  point: THREE.Vector3;
}

/** A capsule (or sphere when a = b) the cloth gets out of the way of. */
export interface Toucher {
  a: THREE.Vector3;
  b: THREE.Vector3;
  r: number;
}

interface Loose {
  src: LooseObject;
  bodies: Body[];
  rest: { p: THREE.Vector3; q: THREE.Quaternion }[];
  mass: number;
  ball: boolean;
  radius: number; // ball: its radius; others: rough size for the occluder
  lastSound: number;
  /** A swivel chair is one body (the seat's frame); its base follows the body but keeps its own heading. */
  base?: { object: THREE.Object3D; offset: THREE.Vector3; quat: THREE.Quaternion };
}

interface FollowerBody {
  object: THREE.Object3D;
  body: Body;
  last: THREE.Matrix4;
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

let rapierPromise: Promise<Rapier> | null = null;
/** Loads the physics engine (a WebAssembly module, ~2 MB) once, after the room is on screen. */
function loadRapier(): Promise<Rapier> {
  rapierPromise ??= import('@dimforge/rapier3d-compat').then(async (m) => {
    const R = (m.default ?? m) as Rapier;
    await R.init();
    return R;
  });
  return rapierPromise;
}

/**
 * The room's rigid-body physics (Rapier):
 *
 * - Every static mesh is a box collider in its own frame (or one box / hull /
 *   trimesh for a subtree marked `collider:`); the floor is its own group so
 *   the chair's casters roll on it without friction.
 * - Things that move on their own (drawer, fan rotor, vane, monitors) are
 *   kinematic bodies that follow their objects, so they push loose things.
 * - Loose objects (`physics:` in the YAML: the chair, the basketball) are
 *   dynamic bodies; a `swivel` chair is one upright body whose base keeps its heading
 *   while the seat turns (the casters don't follow the seat).
 * - The walker is a capsule moved by a character controller: it slides along
 *   walls and furniture and pushes loose things.
 * - The monitor arm is posed by its own solver; the monitors' boxes stop it
 *   against the wall, the desk, the cupboard and each other.
 *
 * Positions of loose objects and monitors persist in localStorage.
 */
export class Physics {
  private R: Rapier | null = null;
  private world: World | null = null;
  private shapes: RoomShapes | null = null;
  private room: BuiltRoom | null = null;
  private generation = 0;
  private acc = 0;
  private events: RAPIER_NS.EventQueue | null = null;
  private owners = new Map<number, Thing>();
  private loose: Loose[] = [];
  private followers: FollowerBody[] = [];
  private arms: ArmDrive[] = [];
  private monitorBodies = new Map<ArmSide, { body: Body; collider: Collider; offset: THREE.Vector3 }>();
  private monitorCtl: RAPIER_NS.KinematicCharacterController | null = null;
  private player: { body: Body; collider: Collider; ctl: RAPIER_NS.KinematicCharacterController; centerY: number; half: number; r: number } | null = null;
  private grab: Grab | null = null;
  private debugLines: THREE.LineSegments | null = null;
  private saveClock = 0;
  private dirty = false;
  private restKey = '';
  private time = 0;
  /** Something moved this frame (loose objects awake, an arm dragged). */
  moving = false;
  onImpact?: (at: THREE.Vector3, strength: number, kind: 'ball' | 'chair') => void;

  constructor(private viewer: Viewer) {
    window.addEventListener('pagehide', () => this.save());
  }

  get ready() {
    return !!this.world;
  }

  /** Reads a freshly built room (before the viewer merges its meshes). */
  prepare(room: BuiltRoom) {
    this.teardown();
    this.room = room;
    this.shapes = collectShapes(room);
  }

  /** Builds the world once the engine has loaded (after the first frame). */
  async start() {
    const gen = ++this.generation;
    const R = await loadRapier().catch((e) => {
      console.warn('[room] physics unavailable', e);
      return null;
    });
    if (!R || gen !== this.generation || !this.shapes || !this.room) return;
    this.R = R;
    const t0 = performance.now();
    this.build(R, this.shapes, this.room);
    console.info(`[room] physics: ${this.shapes.statics.length} static colliders, ${this.followers.length} followers, ` +
      `${this.loose.length} loose objects in ${(performance.now() - t0).toFixed(0)} ms`);
  }

  private teardown() {
    this.generation++;
    this.grab = null;
    this.world?.free();
    this.events?.free();
    this.world = null;
    this.events = null;
    this.owners.clear();
    this.loose = [];
    this.followers = [];
    this.arms = [];
    this.monitorBodies.clear();
    this.monitorCtl = null;
    this.player = null;
    this.debugLines?.removeFromParent();
    this.debugLines?.geometry.dispose();
    this.debugLines = null;
    this.viewer.controls.mover = null;
  }

  // ------------------------------------------------------------ building

  private build(R: Rapier, shapes: RoomShapes, room: BuiltRoom) {
    const world = new R.World({ x: 0, y: -9.81, z: 0 });
    world.timestep = STEP;
    this.world = world;
    this.events = new R.EventQueue(true);

    // statics: one fixed body
    const fixed = world.createRigidBody(R.RigidBodyDesc.fixed());
    for (const { shape, floor } of shapes.statics) {
      const desc = this.shapeDesc(R, shape);
      if (!desc) continue;
      desc.setFriction(0.6).setCollisionGroups(floor ? groups(G.FLOOR, ALL & ~G.CHAIR) : groups(G.STATIC, ALL));
      world.createCollider(desc, fixed);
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
      const { m } = frameOf(f.object);
      const p = new THREE.Vector3(), q = new THREE.Quaternion();
      m.decompose(p, q, new THREE.Vector3());
      const body = world.createRigidBody(R.RigidBodyDesc.kinematicPositionBased().setTranslation(p.x, p.y, p.z).setRotation(q));
      const mon = monitorSide.get(f.object);
      const thing: Thing = mon
        ? { kind: 'monitor', arm: mon.arm, side: mon.side, object: f.object, hint: monitorHint(f.object), action: 'Drag to move it on its arm' }
        : { kind: 'follower', object: f.object };
      for (const b of f.boxes) {
        const c = world.createCollider(
          this.shapeDesc(R, b)!.setFriction(0.5).setCollisionGroups(groups(mon ? G.MONITOR : G.FOLLOW, ALL)),
          body,
        );
        this.owners.set(c.handle, thing);
      }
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
        const whole = world.createCollider(
          R.ColliderDesc.cuboid(half.x, half.y, half.z).setTranslation(offset.x, offset.y, offset.z).setSensor(true)
            .setCollisionGroups(groups(G.MONITOR, ALL)),
          body,
        );
        this.owners.set(whole.handle, thing);
        this.monitorBodies.set(mon.side, { body, collider: whole, offset });
      } else {
        this.followers.push({ object: f.object, body, last: f.object.matrixWorld.clone() });
      }
    }
    if (this.monitorBodies.size) {
      const ctl = world.createCharacterController(0.004);
      ctl.setSlideEnabled(true);
      ctl.setMaxSlopeClimbAngle(0);
      ctl.setMinSlopeSlideAngle(Math.PI / 2);
      ctl.setUp({ x: 0, y: 1, z: 0 });
      this.monitorCtl = ctl;
    }

    // loose objects
    for (const src of shapes.loose) this.loose.push(this.makeLoose(R, world, src));

    // the walker
    this.makePlayer(R, world, room);

    this.restKey = this.signature();
    this.load();
    world.step(this.events); // settle contacts and the query structures
    this.sync();
  }

  private shapeDesc(R: Rapier, s: Shape): RAPIER_NS.ColliderDesc | null {
    if (s.kind === 'box') {
      return R.ColliderDesc.cuboid(s.half.x, s.half.y, s.half.z)
        .setTranslation(s.center.x, s.center.y, s.center.z)
        .setRotation(s.quat);
    }
    if (s.kind === 'hull') return R.ColliderDesc.convexHull(s.points);
    return R.ColliderDesc.trimesh(s.vertices, s.indices);
  }

  private makeLoose(R: Rapier, world: World, src: LooseObject): Loose {
    const def = src.def;
    const ball = def.shape === 'sphere';
    const planar = !!def.planar;
    const hint = def.hint ?? src.node.name;
    const action = ball ? 'Drag to pick up and throw, click to kick' : 'Drag to push and turn it';
    const loose: Loose = { src, bodies: [], rest: [], mass: def.mass, ball, radius: 0.3, lastSound: 0 };
    const swivel = src.parts.length === 2;
    // one body per object; a swivel chair's body is in the seat's frame
    const main = src.parts[src.parts.length - 1];
    const { m, inv } = frameOf(main.object);
    const p = new THREE.Vector3(), q = new THREE.Quaternion();
    m.decompose(p, q, new THREE.Vector3());
    loose.rest.push({ p: p.clone(), q: q.clone() });
    const desc = R.RigidBodyDesc.dynamic()
      .setTranslation(p.x, p.y, p.z)
      .setRotation(q)
      .setLinearDamping(def.damping ?? (planar ? 2.5 : 0.05))
      .setAngularDamping(def.angularDamping ?? (planar ? 1.2 : 0.1))
      .setCcdEnabled(ball);
    if (planar) desc.enabledTranslations(true, false, true).enabledRotations(false, true, false);
    const body = world.createRigidBody(desc);
    loose.bodies.push(body);
    const group = planar ? groups(G.CHAIR, ALL & ~G.FLOOR) : groups(G.LOOSE, ALL);
    const thing: Thing = { kind: 'loose', loose, part: 0, hint, action };
    // each collider gets its share of the mass
    const add = (d: RAPIER_NS.ColliderDesc, mass: number) => {
      d.setFriction(def.friction ?? 0.6)
        .setRestitution(def.restitution ?? 0.1)
        .setMass(Math.max(mass, 1e-4))
        .setCollisionGroups(group)
        .setActiveEvents(R.ActiveEvents.COLLISION_EVENTS);
      const c = world.createCollider(d, body);
      this.owners.set(c.handle, thing);
    };
    const vol = (bx: BoxShape) => 8 * bx.half.x * bx.half.y * bx.half.z;
    const addBoxes = (part: BodyPart, mass: number) => {
      const b = part.bounds;
      const boxes = part.boxes.length
        ? part.boxes
        : [{ kind: 'box', center: b.getCenter(new THREE.Vector3()), quat: new THREE.Quaternion(), half: b.getSize(new THREE.Vector3()).multiplyScalar(0.5) } as BoxShape];
      const total = boxes.reduce((a, bx) => a + vol(bx), 0);
      for (const bx of boxes) add(this.shapeDesc(R, bx)!, (mass * vol(bx)) / Math.max(total, 1e-9));
    };
    if (ball) {
      const b = main.bounds;
      const size = b.getSize(new THREE.Vector3()), center = b.getCenter(new THREE.Vector3());
      const r = Math.max(size.x, size.y, size.z) / 2;
      loose.radius = r;
      add(R.ColliderDesc.ball(r).setTranslation(center.x, center.y, center.z), def.mass);
    } else if (swivel) {
      // the five-star base as a disc (round, so its heading doesn't matter to the physics)
      const base = src.parts[0];
      const baseM = frameOf(base.object).m;
      const rel = new THREE.Matrix4().multiplyMatrices(inv, baseM);
      const size = base.bounds.getSize(new THREE.Vector3());
      const c = base.bounds.getCenter(new THREE.Vector3()).applyMatrix4(rel);
      add(R.ColliderDesc.cylinder(size.y / 2, Math.max(size.x, size.z) / 2).setTranslation(c.x, c.y, c.z), def.mass * 0.3);
      addBoxes(main, def.mass * 0.7);
      const bp = new THREE.Vector3(), bq = new THREE.Quaternion();
      baseM.decompose(bp, bq, new THREE.Vector3());
      loose.base = { object: base.object, offset: new THREE.Vector3().setFromMatrixPosition(rel), quat: bq };
    } else {
      addBoxes(main, def.mass);
    }
    return loose;
  }

  private makePlayer(R: Rapier, world: World, room: BuiltRoom) {
    const cam = room.camera;
    const r = cam.radius;
    const bottom = 0.06, top = cam.eyeHeight + 0.1;
    const half = Math.max(0.05, (top - bottom) / 2 - r);
    const centerY = (top + bottom) / 2;
    const p = this.viewer.camera.position;
    const body = world.createRigidBody(R.RigidBodyDesc.kinematicPositionBased().setTranslation(p.x, p.y - cam.eyeHeight + centerY, p.z));
    const collider = world.createCollider(
      R.ColliderDesc.capsule(half, r).setCollisionGroups(groups(G.PLAYER, ALL & ~G.FLOOR)).setFriction(0.3),
      body,
    );
    const ctl = world.createCharacterController(0.01);
    ctl.setSlideEnabled(true);
    ctl.setMaxSlopeClimbAngle(0);
    ctl.setApplyImpulsesToDynamicBodies(true);
    ctl.setCharacterMass(70);
    ctl.setUp({ x: 0, y: 1, z: 0 });
    this.player = { body, collider, ctl, centerY, half, r };

    const eye = cam.eyeHeight;
    const mover: BodyMover = {
      move: (from, delta) => {
        const pl = this.player;
        if (!pl) return from.clone().add(delta);
        const cur = pl.body.translation();
        const want = new THREE.Vector3(from.x, cam.mode === 'walk' ? centerY : from.y - eye + centerY, from.z);
        // the camera was moved some other way (bounds, a teleport): follow it
        if (Math.abs(cur.x - want.x) + Math.abs(cur.y - want.y) + Math.abs(cur.z - want.z) > 0.05) {
          pl.body.setTranslation(want, true);
        }
        pl.ctl.computeColliderMovement(pl.collider, delta, R.QueryFilterFlags.EXCLUDE_SENSORS, groups(G.PLAYER, ALL & ~G.FLOOR));
        const mv = pl.ctl.computedMovement();
        const next = new THREE.Vector3(want.x + mv.x, want.y + mv.y, want.z + mv.z);
        pl.body.setNextKinematicTranslation(next);
        return new THREE.Vector3(next.x, next.y - centerY + eye, next.z);
      },
      place: (p) => {
        const pl = this.player;
        if (!pl) return;
        const at = { x: p.x, y: p.y - eye + centerY, z: p.z };
        pl.body.setTranslation(at, true);
        pl.body.setNextKinematicTranslation(at);
      },
    };
    this.viewer.controls.mover = mover;
  }

  // ------------------------------------------------------------ per frame

  step(dt: number) {
    const world = this.world;
    if (!world || !this.R) return;
    this.time += dt;
    this.syncFollowers();
    this.acc = Math.min(this.acc + dt, STEP * MAX_STEPS);
    let stepped = false;
    while (this.acc >= STEP) {
      this.acc -= STEP;
      this.applyGrab();
      world.step(this.events!);
      this.keepUpright();
      stepped = true;
      this.events!.drainCollisionEvents((h1, h2, started) => {
        if (started) this.impact(h1, h2);
      });
    }
    if (stepped) this.sync();
    this.drawDebug();
    this.saveClock += dt;
    if (this.dirty && this.saveClock > 1.5) {
      this.saveClock = 0;
      this.save();
    }
  }

  /**
   * Planar objects stay upright on the floor. Rapier's axis locks leak when a
   * body with a skewed inertia (a chair of many boxes) spins, so the pose is
   * also projected back after every step.
   */
  private keepUpright() {
    for (const l of this.loose) {
      if (!l.src.def.planar) continue;
      const b = l.bodies[0];
      if (b.isSleeping()) continue;
      const r = b.rotation(), w = b.angvel(), t = b.translation();
      if (Math.abs(r.x) + Math.abs(r.z) + Math.abs(w.x) + Math.abs(w.z) < 1e-6 && Math.abs(t.y - l.rest[0].p.y) < 1e-6) continue;
      // heading of the body's x axis, flattened
      const ax = new THREE.Vector3(1, 0, 0).applyQuaternion(new THREE.Quaternion(r.x, r.y, r.z, r.w));
      const yaw = Math.atan2(-ax.z, ax.x);
      b.setRotation({ x: 0, y: Math.sin(yaw / 2), z: 0, w: Math.cos(yaw / 2) }, false);
      b.setTranslation({ x: t.x, y: l.rest[0].p.y, z: t.z }, false);
      b.setAngvel({ x: 0, y: w.y, z: 0 }, false);
      const v = b.linvel();
      b.setLinvel({ x: v.x, y: 0, z: v.z }, false);
    }
  }

  /** Followers take their objects' current pose. */
  private syncFollowers() {
    for (const f of this.followers) {
      const mw = f.object.matrixWorld;
      if (mw.equals(f.last)) continue;
      f.last.copy(mw);
      const p = new THREE.Vector3(), q = new THREE.Quaternion();
      mw.decompose(p, q, new THREE.Vector3());
      f.body.setNextKinematicTranslation(p);
      f.body.setNextKinematicRotation(q);
    }
  }

  /** Loose objects' poses into the scene. */
  private sync() {
    let moving = false;
    for (const l of this.loose) {
      const body = l.bodies[0];
      if (body.isSleeping()) continue;
      moving = true;
      const t = body.translation(), r = body.rotation();
      const p = new THREE.Vector3(t.x, t.y, t.z), q = new THREE.Quaternion(r.x, r.y, r.z, r.w);
      placeWorld(l.src.parts[l.src.parts.length - 1].object, p, q);
      if (l.base) placeWorld(l.base.object, l.base.offset.clone().applyQuaternion(q).add(p), l.base.quat);
    }
    if (moving) this.dirty = true;
    this.moving = moving || this.moving;
  }

  private impact(h1: number, h2: number) {
    for (const h of [h1, h2]) {
      const thing = this.owners.get(h);
      if (thing?.kind !== 'loose') continue;
      const l = thing.loose;
      const body = l.bodies[thing.part];
      const v = body.linvel();
      const speed = Math.hypot(v.x, v.y, v.z);
      if (speed < (l.ball ? 0.5 : 0.35) || this.time - l.lastSound < 0.06) continue;
      l.lastSound = this.time;
      const t = body.translation();
      this.onImpact?.(new THREE.Vector3(t.x, t.y, t.z), Math.min(1, speed / (l.ball ? 7 : 2)), l.ball ? 'ball' : 'chair');
    }
  }

  /** Call once per frame after reading `moving`. */
  clearMoving() {
    this.moving = false;
  }

  // ------------------------------------------------------------ picking and grabbing

  /** The nearest collider along a ray (not the walker); `onlyThings`: only things that move. */
  raycast(origin: THREE.Vector3, dir: THREE.Vector3, maxDist: number, onlyThings = false): PhysicsHit | null {
    const world = this.world, R = this.R;
    if (!world || !R) return null;
    const hit = world.castRay(
      new R.Ray(origin, dir), maxDist, true,
      R.QueryFilterFlags.EXCLUDE_SENSORS, undefined, undefined, this.player?.body,
      onlyThings ? (c) => this.owners.has(c.handle) : undefined,
    );
    if (!hit) return null;
    return {
      thing: this.owners.get(hit.collider.handle) ?? null,
      dist: hit.timeOfImpact,
      point: origin.clone().addScaledVector(dir, hit.timeOfImpact),
    };
  }

  /** Starts holding a loose object or a monitor at a world point. */
  startGrab(thing: Thing, point: THREE.Vector3): boolean {
    if (thing.kind === 'loose') {
      const body = thing.loose.bodies[thing.part];
      const t = body.translation(), r = body.rotation();
      const q = new THREE.Quaternion(r.x, r.y, r.z, r.w).invert();
      const local = point.clone().sub(new THREE.Vector3(t.x, t.y, t.z)).applyQuaternion(q);
      if (thing.loose.ball) {
        local.set(0, 0, 0); // hold a ball by its centre
        body.setGravityScale(0, true);
      }
      this.grab = { thing, local, target: point.clone() };
      body.wakeUp();
      return true;
    }
    if (thing.kind === 'monitor') {
      this.grab = { thing, local: new THREE.Vector3(), target: point.clone(), t0: thing.side.t.clone(), p0: point.clone() };
      return true;
    }
    return false;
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

  /** Lets go; a held ball keeps its speed (a throw). */
  endGrab() {
    const g = this.grab;
    this.grab = null;
    if (g?.thing.kind === 'loose' && g.thing.loose.ball) g.thing.loose.bodies[g.thing.part].setGravityScale(1, true);
  }

  /** A click on a loose object: a kick for the ball, a nudge for the rest. */
  poke(thing: Thing, point: THREE.Vector3, dir: THREE.Vector3) {
    if (thing.kind !== 'loose') return;
    const body = thing.loose.bodies[thing.part];
    const l = thing.loose;
    const j = dir.clone().setY(0).normalize().multiplyScalar(l.ball ? 2.2 : 0.06 * l.mass);
    if (l.ball) j.y = 1.6;
    body.applyImpulseAtPoint(j, point, true);
  }

  private applyGrab() {
    const g = this.grab;
    if (!g || g.thing.kind !== 'loose') return;
    const l = g.thing.loose;
    const body = l.bodies[g.thing.part];
    const t = body.translation(), r = body.rotation();
    const anchor = g.local.clone().applyQuaternion(new THREE.Quaternion(r.x, r.y, r.z, r.w)).add(new THREE.Vector3(t.x, t.y, t.z));
    const x = g.target.clone().sub(anchor);
    if (x.length() > 1.6) {
      this.endGrab(); // lost hold of it
      return;
    }
    if (l.ball) {
      // follow the hand closely; the speed it has when let go is the throw
      const v = x.multiplyScalar(14);
      if (v.length() > 9) v.setLength(9);
      body.setLinvel(v, true);
      const w = body.angvel();
      body.setAngvel({ x: w.x * 0.9, y: w.y * 0.9, z: w.z * 0.9 }, true);
      return;
    }
    // a spring on the grab point, horizontal (the chair rolls and turns)
    x.y = 0;
    const vp = body.velocityAtPoint(anchor);
    const k = 60, c = 2 * Math.sqrt(k);
    const f = new THREE.Vector3(x.x * k - vp.x * c, 0, x.z * k - vp.z * c).multiplyScalar(l.mass);
    const maxF = 25 * l.mass;
    if (f.length() > maxF) f.setLength(maxF);
    body.applyImpulseAtPoint(f.multiplyScalar(STEP), anchor, true);
  }

  private dragMonitor(g: Grab) {
    if (g.thing.kind !== 'monitor' || !g.t0 || !g.p0) return;
    const { arm, side } = g.thing;
    const want = g.t0.clone().add(arm.dirToLocal(g.target.clone().sub(g.p0)));
    // ease towards the hand: it feels like a gas spring arm, not a cursor
    const step = want.sub(side.t).multiplyScalar(0.35).add(side.t);
    const mb = this.monitorBodies.get(side);
    const moved = arm.move(side, step, mb && this.monitorCtl ? (d) => this.slideMonitor(mb.collider, d) : undefined);
    if (moved && mb) {
      const p = arm.monitorAt(side, side.t);
      mb.body.setTranslation(p, true);
      this.dirty = true;
      this.moving = true;
    }
  }

  private slideMonitor(collider: Collider, delta: THREE.Vector3): THREE.Vector3 {
    const R = this.R!;
    const own = collider.parent()?.handle;
    // against the room and the other monitor; it pushes balls and chairs aside
    this.monitorCtl!.computeColliderMovement(
      collider, delta, R.QueryFilterFlags.EXCLUDE_SENSORS,
      groups(G.MONITOR, G.STATIC | G.FLOOR | G.FOLLOW | G.MONITOR),
      (c) => c.parent()?.handle !== own,
    );
    const m = this.monitorCtl!.computedMovement();
    return new THREE.Vector3(m.x, m.y, m.z);
  }

  // ------------------------------------------------------------ for the rest of the viewer

  /** Spheres standing in for loose objects and monitors in the ambient occlusion. */
  occluders(): THREE.Vector4[] {
    const out: THREE.Vector4[] = [];
    for (const l of this.loose) {
      if (l.ball) {
        const c = ballCentre(l);
        out.push(new THREE.Vector4(c.x, c.y, c.z, l.radius));
      } else {
        const p = l.src.parts[l.src.parts.length - 1].object.getWorldPosition(new THREE.Vector3());
        out.push(new THREE.Vector4(p.x, p.y + 0.33, p.z, 0.3));
      }
    }
    for (const mb of this.monitorBodies.values()) {
      const t = mb.body.translation();
      out.push(new THREE.Vector4(t.x + mb.offset.x, t.y + mb.offset.y, t.z + mb.offset.z, 0.2));
    }
    return out;
  }

  /** Capsules the curtains get pushed by: the walker, loose objects. */
  touchers(): Toucher[] {
    const out: Toucher[] = [];
    const pl = this.player;
    if (pl) {
      const t = pl.body.translation();
      out.push({ a: new THREE.Vector3(t.x, t.y - pl.half, t.z), b: new THREE.Vector3(t.x, t.y + pl.half, t.z), r: pl.r });
    }
    for (const l of this.loose) {
      if (l.ball) {
        const c = ballCentre(l);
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
    for (const l of this.loose) {
      const b = l.bodies[0];
      b.setTranslation(l.rest[0].p, true);
      b.setRotation(l.rest[0].q, true);
      b.setLinvel({ x: 0, y: 0, z: 0 }, true);
      b.setAngvel({ x: 0, y: 0, z: 0 }, true);
    }
    for (const arm of this.arms) {
      arm.reset();
      for (const side of arm.sides) this.monitorBodies.get(side)?.body.setTranslation(arm.monitorAt(side, side.t), true);
    }
    this.grab = null;
    this.sync();
    this.moving = true;
    try {
      localStorage.removeItem(SAVE_KEY);
    } catch {
      /* private mode */
    }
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
    if (!this.world || !this.dirty) return;
    this.dirty = false;
    const data: { rest: string; loose: Record<string, number[][]>; arms: Record<string, number[][]> } = { rest: this.restKey, loose: {}, arms: {} };
    for (const l of this.loose) {
      data.loose[l.src.path] = l.bodies.map((b) => {
        const t = b.translation(), q = b.rotation();
        return [t.x, t.y, t.z, q.x, q.y, q.z, q.w].map((v) => Math.round(v * 1e5) / 1e5);
      });
    }
    for (const a of this.arms) data.arms[a.entry.path] = a.sides.map((s) => [s.t.x, s.t.y, s.t.z, s.E.x, s.E.z]);
    try {
      localStorage.setItem(SAVE_KEY, JSON.stringify(data));
    } catch {
      /* storage full or blocked: positions just aren't remembered */
    }
  }

  private load() {
    let data: { rest?: string; loose?: Record<string, number[][]>; arms?: Record<string, number[][]> } | null = null;
    try {
      data = JSON.parse(localStorage.getItem(SAVE_KEY) ?? 'null');
    } catch {
      data = null;
    }
    if (!data || data.rest !== this.restKey) return;
    for (const l of this.loose) {
      const saved = data.loose?.[l.src.path];
      if (!saved || saved.length !== l.bodies.length) continue;
      l.bodies.forEach((b, i) => {
        const [x, y, z, qx, qy, qz, qw] = saved[i];
        b.setTranslation({ x, y, z }, true);
        b.setRotation({ x: qx, y: qy, z: qz, w: qw }, true);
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
        this.monitorBodies.get(s)?.body.setTranslation(a.monitorAt(s, s.t), true);
      });
    }
    // the monitors moved: so did their followers' matrices
    this.room?.root.updateMatrixWorld(true);
  }

  // ------------------------------------------------------------ debug

  /** With the helpers on (B key): the colliders as wireframes. */
  private drawDebug() {
    const helpers = this.viewer.helpers;
    if (!helpers.visible || !this.world) {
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
    const { vertices, colors } = this.world.debugRender();
    const geo = this.debugLines.geometry;
    geo.setAttribute('position', new THREE.BufferAttribute(vertices, 3));
    geo.setAttribute('color', new THREE.BufferAttribute(colors, 4));
  }
}

function ballCentre(l: Loose) {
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
