import * as THREE from 'three';
import type Jolt from 'jolt-physics/wasm';
import { wireOf as buildWire } from './debugWire';
import type { JoltApi } from './jolt';

type V3 = [number, number, number];

/**
 * A character's ragdoll as `humangen` writes it into the .glb (`asset.extras.ragdoll`, see
 * human/ragdoll.yaml): body parts parent first, in the character's frame (metres, Y up,
 * facing +z, feet on y = 0). Each part's body sits at the head of its lead bone, unrotated;
 * its shape is relative to that point. Joints are Jolt swing-twist constraints in world
 * space at that rest pose.
 */
export interface RagdollData {
  version: 1;
  mass: number;
  parts: RagdollPartData[];
}

export interface RagdollPartData {
  name: string;
  /** Mixamo bones that move with the part; the first leads (the part follows it). */
  bones: string[];
  parent: number;
  mass: number;
  position: V3;
  shape: { type: 'capsule'; a: V3; b: V3; r: number } | { type: 'box'; center: V3; rotation: [number, number, number, number]; half: V3 };
  joint?: {
    position: V3;
    twist1: V3;
    plane1: V3;
    twist2: V3;
    plane2: V3;
    twistMin: number;
    twistMax: number;
    planeHalfCone: number;
    normalHalfCone: number;
    /** A hinge's bend in the rest pose (degrees from straight). */
    restBend?: number;
    /**
     * The body terms of human/ragdoll.yaml as axes (character frame, rest pose): turning the
     * part about one by +x degrees, relative to its parent, moves it +x in that term. A ball
     * joint has flex, abduct (away from the middle) and twist (outward); a hinge has bend.
     */
    axes: { flex?: V3; abduct?: V3; twist?: V3; bend?: V3 };
  };
}

/** Reads and checks the ragdoll in a glTF's `asset.extras`; null if it has none. */
export function ragdollOf(extras: unknown): RagdollData | null {
  const r = (extras as { ragdoll?: RagdollData } | undefined)?.ragdoll;
  if (!r || r.version !== 1 || !Array.isArray(r.parts) || !r.parts.length) return null;
  r.parts.forEach((p, i) => {
    if (p.parent >= i || (p.parent < 0) !== (i === 0) || (p.parent >= 0 && !p.joint)) throw new Error(`ragdoll part ${p.name}: bad parent`);
  });
  return r;
}

/** How a ragdoll feels. */
export const RAGDOLL = {
  friction: 0.8,
  restitution: 0.05,
  linearDamping: 0.05,
  angularDamping: 0.6,
  /** Joint friction per kg of the part below the joint (N·m/kg): limp, but not jelly. */
  jointFriction: 0.6,
  /** Solver iterations for its island (Jolt's defaults: 10 and 2): hanging 87 kg from a hand stretches less. */
  velocitySteps: 16,
  positionSteps: 6,
};

/**
 * Its muscles: each joint's motor springs towards the target pose (Hz, damping ratio: Jolt
 * scales them by what the joint moves), with a torque cap of `strength` times what holds the
 * limbs below the joint straight out against gravity, times `torque`.
 */
export const MUSCLES = {
  hz: 8,
  damping: 1,
  torque: 1.6,
};

const v3 = (a: V3) => new THREE.Vector3(a[0], a[1], a[2]);

/**
 * A Jolt ragdoll built from `RagdollData`, placed at a spawn transform (the character's
 * frame in the world: feet on its y, facing its +z). Node-safe.
 */
const T_Q = new THREE.Quaternion();
const T_W = new THREE.Vector3(), T_V = new THREE.Vector3(), T_C = new THREE.Vector3(), T_C2 = new THREE.Vector3();

export class RagdollRig {
  readonly ragdoll: Jolt.Ragdoll;
  readonly bodies: Jolt.Body[] = [];
  /** Body ids (Jolt index and sequence), to find a part from a contact or a ray hit. */
  readonly ids: number[] = [];
  /** Wireframe of each part's shape in its body's frame, for the debug view. */
  readonly wires: Float32Array[] = [];
  /** Per part: the swing-twist joint to its parent (null for the root). */
  readonly joints: (Jolt.SwingTwistConstraint | null)[] = [];
  /** Per part: the torque (N·m) that holds it and everything below it out level against gravity. */
  readonly holdTorque: number[] = [];
  /** Per part: its centre of mass relative to its body (the shape's middle). */
  readonly comOffset: THREE.Vector3[] = [];
  private strength: number[] = [];
  private spawn = new THREE.Matrix4();
  private bi: Jolt.BodyInterface;
  private v: Jolt.Vec3;
  private w: Jolt.Vec3;
  private r: Jolt.RVec3;
  private q: Jolt.Quat;

  constructor(private J: JoltApi, sys: Jolt.PhysicsSystem, readonly data: RagdollData, layer: number, spawn: THREE.Matrix4) {
    this.bi = sys.GetBodyInterface();
    const settings = new J.RagdollSettings();
    const skeleton = new J.Skeleton();
    for (const p of data.parts) {
      const name = new J.JPHString(p.name, p.name.length);
      skeleton.AddJoint(name, p.parent);
      J.destroy(name);
    }
    settings.mSkeleton = skeleton; // the settings hold it
    settings.mParts.resize(data.parts.length);
    const v = new J.Vec3(), r = new J.RVec3(), q = new J.Quat(0, 0, 0, 1);
    const rest = new J.ArrayMat44();
    data.parts.forEach((p, i) => {
      const part = settings.mParts.at(i);
      const shapeSettings = this.shapeSettings(p);
      const res = shapeSettings.Create();
      if (res.HasError()) throw new Error(`ragdoll part ${p.name}: ${res.GetError().c_str()}`);
      part.SetShape(res.Get()); // the part holds it
      J.destroy(shapeSettings);
      r.Set(...p.position);
      part.mPosition = r;
      part.mRotation = q;
      part.mMotionType = J.EMotionType_Dynamic;
      part.mObjectLayer = layer;
      part.mFriction = RAGDOLL.friction;
      part.mRestitution = RAGDOLL.restitution;
      part.mLinearDamping = RAGDOLL.linearDamping;
      part.mAngularDamping = RAGDOLL.angularDamping;
      part.mMotionQuality = J.EMotionQuality_LinearCast; // thrown at 9 m/s, a hand is 9 cm across
      part.mNumVelocityStepsOverride = RAGDOLL.velocitySteps;
      part.mNumPositionStepsOverride = RAGDOLL.positionSteps;
      part.mOverrideMassProperties = J.EOverrideMassProperties_CalculateInertia;
      const mp = new J.MassProperties();
      mp.mMass = p.mass;
      part.mMassPropertiesOverride = mp;
      J.destroy(mp);
      if (p.joint) part.mToParent = this.joint(p);
      v.Set(...p.position);
      const m = J.Mat44.prototype.sTranslation(v);
      rest.push_back(m);
      this.wires.push(wireOf(p));
    });
    J.destroy(v);
    J.destroy(r);
    J.destroy(q);
    settings.Stabilize(); // evens out the mass ratios across joints Jolt can't solve well
    // no collisions between neighbours, nor between parts that overlap in the rest pose (thigh and belly)
    settings.DisableParentChildCollisions(rest.data(), 0.02);
    J.destroy(rest);
    settings.CalculateBodyIndexToConstraintIndex();
    settings.CalculateConstraintIndexToBodyIdxPair();
    this.ragdoll = settings.CreateRagdoll(1, 0, sys);
    this.ragdoll.AddToPhysicsSystem(J.EActivation_Activate);
    const ids = this.ragdoll.GetBodyIDs();
    const lock = sys.GetBodyLockInterfaceNoLock();
    for (let i = 0; i < ids.size(); i++) {
      const body = lock.TryGetBody(ids.at(i));
      this.bodies.push(body);
      this.ids.push(body.GetID().GetIndexAndSequenceNumber());
    }
    this.v = new J.Vec3();
    this.w = new J.Vec3();
    this.r = new J.RVec3();
    this.q = new J.Quat(0, 0, 0, 1);
    // joints: Jolt makes one per part with a parent, in part order
    let c = 0;
    data.parts.forEach((p, i) => {
      if (!p.joint) {
        this.joints.push(null);
        return;
      }
      const joint = J.castObject(this.ragdoll.GetConstraint(c++), J.SwingTwistConstraint);
      if (joint.GetBody2().GetID().GetIndexAndSequenceNumber() !== this.ids[i]) throw new Error(`ragdoll: joint ${c - 1} is not part ${p.name}'s`);
      this.joints.push(joint);
    });
    this.measure();
    this.setStrength(0);
    this.place(spawn);
  }

  /** Centres of mass, and what each joint has to hold up. */
  private measure() {
    const parts = this.data.parts;
    for (const p of parts) {
      const s = p.shape;
      this.comOffset.push(s.type === 'capsule' ? v3(s.a).add(v3(s.b)).multiplyScalar(0.5) : v3(s.center));
    }
    parts.forEach((p, i) => {
      if (!p.joint) {
        this.holdTorque.push(0);
        return;
      }
      // the part and everything below it: mass, and how far its centre is from the joint
      let mass = 0;
      const com = new THREE.Vector3();
      parts.forEach((q, k) => {
        let a = k;
        while (a >= 0 && a !== i) a = parts[a].parent;
        if (a !== i) return;
        mass += q.mass;
        com.addScaledVector(v3(q.position).add(this.comOffset[k]), q.mass);
      });
      com.divideScalar(mass);
      this.holdTorque.push(mass * 9.81 * Math.max(0.05, com.distanceTo(v3(p.joint.position))));
    });
  }

  /**
   * How hard the muscles pull, 0 (limp: motors off, just the joint friction) to 1 (holds the
   * pose against gravity with some to spare), per part or for all.
   */
  setStrength(strength: number | number[]) {
    const J = this.J;
    this.joints.forEach((joint, i) => {
      if (!joint) return;
      const k = typeof strength === 'number' ? strength : strength[i] ?? 0;
      if (k === this.strength[i]) return;
      this.strength[i] = k;
      const off = k <= 0;
      joint.SetSwingMotorState(off ? J.EMotorState_Off : J.EMotorState_Position);
      joint.SetTwistMotorState(off ? J.EMotorState_Off : J.EMotorState_Position);
      if (off) return;
      const limit = k * this.holdTorque[i] * MUSCLES.torque;
      for (const ms of [joint.GetSwingMotorSettings(), joint.GetTwistMotorSettings()]) {
        const spring = ms.mSpringSettings;
        spring.mMode = J.ESpringMode_FrequencyAndDamping;
        spring.mFrequency = MUSCLES.hz;
        spring.mDamping = MUSCLES.damping;
        ms.mSpringSettings = spring;
        ms.mMinTorqueLimit = -limit;
        ms.mMaxTorqueLimit = limit;
      }
    });
  }

  /** Muscle targets: per part, its rotation relative to its parent's (identity: the rest pose). */
  drive(targets: THREE.Quaternion[]) {
    this.joints.forEach((joint, i) => {
      if (!joint || !(this.strength[i] > 0)) return;
      const t = targets[i];
      this.q.Set(t.x, t.y, t.z, t.w);
      joint.SetTargetOrientationBS(this.q);
    });
  }

  /** A part's linear and angular velocity (world). */
  velocity(i: number, lin: THREE.Vector3, ang?: THREE.Vector3) {
    const id = this.bodies[i].GetID();
    const v = this.bi.GetLinearVelocity(id);
    lin.set(v.GetX(), v.GetY(), v.GetZ());
    if (ang) {
      const w = this.bi.GetAngularVelocity(id);
      ang.set(w.GetX(), w.GetY(), w.GetZ());
    }
  }

  /** A force (N) on a part over the next step, at its centre of mass or at a world point. */
  addForce(i: number, f: THREE.Vector3, at?: THREE.Vector3) {
    const id = this.bodies[i].GetID();
    this.v.Set(f.x, f.y, f.z);
    if (at) {
      this.r.Set(at.x, at.y, at.z);
      this.bi.AddForce(id, this.v, this.r, this.J.EActivation_Activate);
    } else this.bi.AddForce(id, this.v, this.J.EActivation_Activate);
  }

  /** A torque (N·m) on a part over the next step. */
  addTorque(i: number, t: THREE.Vector3) {
    this.v.Set(t.x, t.y, t.z);
    this.bi.AddTorque(this.bodies[i].GetID(), this.v, this.J.EActivation_Activate);
  }

  /**
   * Moves a part towards a world pose (its body's, as `pose` gives it) over the next `dt` by
   * setting its velocities, at most `maxLin` m/s and `maxAng` rad/s. It stays dynamic: it
   * still collides, and what it hits pushes back.
   */
  track(i: number, p: THREE.Vector3, q: THREE.Quaternion, dt: number, maxLin = 6, maxAng = 20) {
    const body = this.bodies[i], id = body.GetID();
    const t = body.GetPosition(), r = body.GetRotation(), c = body.GetCenterOfMassPosition();
    // the turn from where it is to q, as an angular velocity
    const d = q.clone().multiply(T_Q.set(r.GetX(), r.GetY(), r.GetZ(), r.GetW()).invert());
    if (d.w < 0) d.set(-d.x, -d.y, -d.z, -d.w);
    const angle = 2 * Math.acos(Math.min(1, d.w)), s = Math.sqrt(Math.max(0, 1 - d.w * d.w));
    const w = s > 1e-6 ? T_W.set(d.x / s, d.y / s, d.z / s).multiplyScalar(Math.min(angle / dt, maxAng)) : T_W.set(0, 0, 0);
    // the body's origin to p; Jolt's velocity is its centre of mass's: v + w x (com - origin)
    const v = T_V.set(p.x - t.GetX(), p.y - t.GetY(), p.z - t.GetZ()).divideScalar(dt);
    if (v.length() > maxLin) v.setLength(maxLin);
    v.add(T_C2.copy(w).cross(T_C.set(c.GetX() - t.GetX(), c.GetY() - t.GetY(), c.GetZ() - t.GetZ())));
    this.v.Set(v.x, v.y, v.z);
    this.w.Set(w.x, w.y, w.z);
    this.bi.SetLinearAndAngularVelocity(id, this.v, this.w);
    this.bi.ActivateBody(id);
  }

  /** Updates the saved spawn transform without moving the bodies. */
  setSpawn(spawn: THREE.Matrix4) {
    this.spawn.copy(spawn);
  }

  /** The last spawn transform passed to `place` or `setSpawn`. */
  getSpawn(): THREE.Matrix4 {
    return this.spawn;
  }

  /** Back to the rest pose (or posed by local joint `targets`) at `spawn` (or the last spawn), still. */
  place(spawn?: THREE.Matrix4, targets?: THREE.Quaternion[]) {
    if (spawn) this.spawn.copy(spawn);
    const rootP = new THREE.Vector3(...this.data.parts[0].position).applyMatrix4(this.spawn);
    const rootQ = new THREE.Quaternion();
    this.spawn.decompose(new THREE.Vector3(), rootQ, new THREE.Vector3());
    if (targets) {
      const positions: THREE.Vector3[] = [];
      const rotations: THREE.Quaternion[] = [];
      const off = new THREE.Vector3();
      this.data.parts.forEach((part, i) => {
        const p = new THREE.Vector3();
        const q = new THREE.Quaternion();
        if (part.parent < 0) {
          p.copy(rootP);
          q.copy(rootQ);
        } else {
          const pp = positions[part.parent], pq = rotations[part.parent], rest = this.data.parts[part.parent].position;
          off.set(part.position[0] - rest[0], part.position[1] - rest[1], part.position[2] - rest[2]).applyQuaternion(pq);
          p.copy(pp).add(off);
          q.copy(pq).multiply(targets[i]);
        }
        positions.push(p);
        rotations.push(q);
      });
      this.placePose(positions, rotations, true);
      return;
    }
    const J = this.J;
    const p = new THREE.Vector3();
    const r = new J.RVec3(), jq = new J.Quat(rootQ.x, rootQ.y, rootQ.z, rootQ.w), zero = new J.Vec3(0, 0, 0);
    this.data.parts.forEach((part, i) => {
      p.set(...part.position).applyMatrix4(this.spawn);
      r.Set(p.x, p.y, p.z);
      const id = this.bodies[i].GetID();
      this.bi.SetPositionAndRotation(id, r, jq, J.EActivation_Activate);
      this.bi.SetLinearAndAngularVelocity(id, zero, zero);
    });
    this.ragdoll.ResetWarmStart();
    J.destroy(r);
    J.destroy(jq);
    J.destroy(zero);
  }

  /** Teleports every part directly into a world pose, still (optionally activating bodies for dynamic standing). */
  placePose(positions: THREE.Vector3[], rotations: THREE.Quaternion[], activate = true) {
    const J = this.J;
    const r = this.r, jq = this.q, zero = this.v;
    const mode = activate ? J.EActivation_Activate : J.EActivation_DontActivate;
    zero.Set(0, 0, 0);
    for (let i = 0; i < this.bodies.length; i++) {
      const p = positions[i], q = rotations[i];
      r.Set(p.x, p.y, p.z);
      jq.Set(q.x, q.y, q.z, q.w);
      const id = this.bodies[i].GetID();
      this.bi.SetPositionAndRotation(id, r, jq, mode);
      this.bi.SetLinearAndAngularVelocity(id, zero, zero);
      if (!activate && this.bodies[i].IsActive()) this.bi.DeactivateBody(id);
    }
    this.ragdoll.ResetWarmStart();
  }

  /** Teleports every part directly into a world pose, still and deactivated (e.g. starting seated without sweeping through walls). */
  snap(positions: THREE.Vector3[], rotations: THREE.Quaternion[]) {
    this.placePose(positions, rotations, false);
  }

  /** The part whose body has this id (Jolt index and sequence), or -1. */
  partOf(id: number) {
    return this.ids.indexOf(id);
  }

  /** A part's body position and rotation (world). */
  pose(i: number, p: THREE.Vector3, q: THREE.Quaternion) {
    const id = this.bodies[i].GetID();
    const t = this.bi.GetPosition(id), r = this.bi.GetRotation(id);
    p.set(t.GetX(), t.GetY(), t.GetZ());
    q.set(r.GetX(), r.GetY(), r.GetZ(), r.GetW());
  }

  /** Puts it to sleep where it is (contacts, a grab or a push wake it). */
  sleep() {
    for (const b of this.bodies) this.bi.DeactivateBody(b.GetID());
  }

  get awake() {
    return this.ragdoll.IsActive();
  }

  /** Removes it from the world (before the world is destroyed). */
  destroy() {
    for (const o of [this.v, this.w, this.r, this.q]) this.J.destroy(o);
    this.ragdoll.RemoveFromPhysicsSystem();
    this.J.destroy(this.ragdoll); // its bodies and constraints, and the settings with them
  }

  private shapeSettings(p: RagdollPartData): Jolt.ShapeSettings {
    const J = this.J;
    const s = p.shape;
    let inner: Jolt.ShapeSettings;
    const at = new THREE.Vector3(), rot = new THREE.Quaternion();
    if (s.type === 'capsule') {
      const a = v3(s.a), b = v3(s.b);
      const len = a.distanceTo(b);
      at.addVectors(a, b).multiplyScalar(0.5);
      if (len < 1e-4) inner = new J.SphereShapeSettings(s.r);
      else {
        inner = new J.CapsuleShapeSettings(len / 2, s.r);
        rot.setFromUnitVectors(new THREE.Vector3(0, 1, 0), b.clone().sub(a).normalize()); // Jolt's capsules lie along y
      }
    } else {
      const half = new J.Vec3(...s.half);
      inner = new J.BoxShapeSettings(half, Math.min(0.01, ...s.half.map((h) => h * 0.5)));
      J.destroy(half);
      at.set(...s.center);
      rot.set(...s.rotation);
    }
    const jv = new J.Vec3(at.x, at.y, at.z), jq = new J.Quat(rot.x, rot.y, rot.z, rot.w);
    const out = new J.RotatedTranslatedShapeSettings(jv, jq, inner); // holds `inner`
    J.destroy(jv);
    J.destroy(jq);
    return out;
  }

  private joint(p: RagdollPartData): Jolt.SwingTwistConstraintSettings {
    const J = this.J;
    const j = p.joint!;
    const c = new J.SwingTwistConstraintSettings();
    c.mSpace = J.EConstraintSpace_WorldSpace;
    const r = new J.RVec3(...j.position), v = new J.Vec3();
    c.mPosition1 = r;
    c.mPosition2 = r;
    c.mTwistAxis1 = (v.Set(...j.twist1), v);
    c.mPlaneAxis1 = (v.Set(...j.plane1), v);
    c.mTwistAxis2 = (v.Set(...j.twist2), v);
    c.mPlaneAxis2 = (v.Set(...j.plane2), v);
    J.destroy(r);
    J.destroy(v);
    c.mTwistMinAngle = j.twistMin;
    c.mTwistMaxAngle = j.twistMax;
    c.mPlaneHalfConeAngle = j.planeHalfCone;
    c.mNormalHalfConeAngle = j.normalHalfCone;
    c.mMaxFrictionTorque = RAGDOLL.jointFriction * p.mass;
    return c;
  }
}

/** Line segments (x, y, z pairs) outlining a part's shape in its body's frame. */
function wireOf(p: RagdollPartData): Float32Array {
  const s = p.shape;
  if (s.type === 'capsule') {
    const a = v3(s.a), b = v3(s.b);
    const len = a.distanceTo(b);
    const quat = len > 1e-4 ? new THREE.Quaternion().setFromUnitVectors(new THREE.Vector3(0, 1, 0), b.clone().sub(a).normalize()) : new THREE.Quaternion();
    return buildWire({ kind: 'capsule', r: s.r, hh: len / 2, at: a.clone().add(b).multiplyScalar(0.5), quat });
  }
  return buildWire({ kind: 'box', half: v3(s.half), center: v3(s.center), quat: new THREE.Quaternion(...s.rotation) });
}
