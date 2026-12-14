// npm run motions: retargets Mixamo clips onto the character's ragdoll, as joint targets per
// part per frame, into public/humans/<name>.motions.json (what `BehaviourController` plays).
//
// The clips are Mixamo FBX files ("FBX Binary", "Without Skin", 30 fps) in human/clips/, which
// git ignores: Mixamo's licence lets the site use the motion but not hand out the files.
// Download them yourself (names in CLIPS) to rebuild.
//
// Retargeting: Mixamo's skeleton has the same bone names as ours but stands in a T-pose with
// its own bone axes; ours stands in Anny's A-pose. For each part's lead bone, its body turns
// by  clip world * T-pose world^-1 * A,  where A swings our rest limb onto the T-pose's (along
// the bone, to its next bone). The trunk and head stand upright in both, so they take only
// the clip's motion (A = 1) and keep Anny's own spine. A part's joint target is its body's
// rotation relative to its parent's, as `RagdollRig.drive` takes them. Each frame also has the
// pelvis's world pose (`root`: x y z in metres, scaled to our hip height, then x y z w), for
// clips that move the whole body (getting up). Our limbs aren't X Bot's, so the hips' height
// alone would put feet through the floor: a `ground` clip is lowered or raised, frame by
// frame, until its lowest point rests on the floor (something always does, getting up).
// A `cycle` clip (walking) moves forward as it plays: its pelvis track keeps only the bob and
// sway (the travel taken out), and the file has its speed, for the walker to move it along a path.
import { readFileSync, writeFileSync, existsSync } from 'node:fs';
import { dirname, resolve } from 'node:path';
import { fileURLToPath } from 'node:url';
import * as THREE from 'three';
import { FBXLoader } from 'three/examples/jsm/loaders/FBXLoader.js';
import { ragdollOf, type RagdollData } from '../src/physics/ragdoll';
import { worldPose } from '../src/character/motion';

const ROOT = resolve(dirname(fileURLToPath(import.meta.url)), '..');
const NAME = process.argv[2] ?? 'harishankar';
const GLB = resolve(ROOT, `public/humans/${NAME}.glb`);
const OUT = resolve(ROOT, `public/humans/${NAME}.motions.json`);

/**
 * name in the output: Mixamo file in human/clips/ (the clip's name and description on
 * mixamo.com), loops, fps kept, and the seconds kept (`from`, `to`: the get-ups lie still
 * for a while first).
 */
const CLIPS: Record<string, { file: string; mixamo: string; loop: boolean; fps: number; from?: number; to?: number; ground?: boolean; cycle?: boolean }> = {
  idle: { file: 'breathing-idle.fbx', mixamo: 'Breathing Idle', loop: true, fps: 15 },
  flail: { file: 'falling-idle.fbx', mixamo: 'Falling Idle', loop: true, fps: 30 },
  getupBack: { file: 'getup-back.fbx', mixamo: 'Getting Up (Getting Up From Back)', loop: false, fps: 30, from: 1.8, to: 6.8, ground: true },
  getupFront: { file: 'getup-front.fbx', mixamo: 'Getting Up (Getting Up From Stomach)', loop: false, fps: 30, from: 0.9, to: 7.2, ground: true },
  turnLeft: { file: 'turn-left.fbx', mixamo: 'Left Turn 90 (Standing Left Turn)', loop: false, fps: 30 },
  turnRight: { file: 'turn-right.fbx', mixamo: 'Right Turn 90 (Standing Right Turn)', loop: false, fps: 30 },
  walk: { file: 'walking.fbx', mixamo: 'Walking', loop: true, fps: 30, cycle: true, ground: true },
};

/** The bone each limb's lead bone points at (its direction at rest); the others are trunk. */
const NEXT: Record<string, string> = {
  Arm: 'ForeArm', ForeArm: 'Hand', Hand: 'HandMiddle1',
  UpLeg: 'Leg', Leg: 'Foot', Foot: 'ToeBase',
};
const key = (name: string) => name.replace(/^mixamorig:?/, '');
const nextOf = (name: string) => {
  const k = key(name), side = k.match(/^(Left|Right)/)?.[0] ?? '';
  const n = NEXT[k.slice(side.length)];
  return n ? side + n : null;
};

interface GltfNode {
  name?: string;
  translation?: [number, number, number];
  rotation?: [number, number, number, number];
  scale?: [number, number, number];
  children?: number[];
}

/** Our skeleton at rest, from the glb's nodes: world position and rotation per bone (by key). */
function readGlb() {
  const buf = readFileSync(GLB);
  const len = buf.readUInt32LE(12);
  const json = JSON.parse(buf.subarray(20, 20 + len).toString('utf8')) as {
    asset?: { extras?: unknown };
    nodes: GltfNode[];
  };
  const data = ragdollOf(json.asset?.extras);
  if (!data) throw new Error(`${GLB} has no ragdoll`);
  const objs: THREE.Object3D[] = json.nodes.map((n) => {
    const o = new THREE.Object3D();
    o.name = n.name ?? '';
    if (n.translation) o.position.fromArray(n.translation);
    if (n.rotation) o.quaternion.fromArray(n.rotation);
    if (n.scale) o.scale.fromArray(n.scale);
    return o;
  });
  json.nodes.forEach((n, i) => (n.children ?? []).forEach((c) => objs[i].add(objs[c])));
  const rest = new Map<string, { p: THREE.Vector3; q: THREE.Quaternion }>();
  for (const o of objs) {
    if (o.parent) continue;
    o.updateMatrixWorld(true);
    o.traverse((b) => rest.set(key(b.name), { p: b.getWorldPosition(new THREE.Vector3()), q: b.getWorldQuaternion(new THREE.Quaternion()) }));
  }
  return { data, rest };
}

function loadFbx(file: string) {
  const buf = readFileSync(file);
  const group = new FBXLoader().parse(buf.buffer.slice(buf.byteOffset, buf.byteOffset + buf.byteLength) as ArrayBuffer, '');
  const bones = new Map<string, THREE.Object3D>();
  group.traverse((o) => (o as THREE.Bone).isBone && bones.set(key(o.name), o));
  const clip = group.animations[0];
  if (!clip) throw new Error(`${file} has no animation`);
  // the T-pose: the file's own bone transforms, before the clip plays
  group.updateMatrixWorld(true);
  const tpose = new Map<string, { p: THREE.Vector3; q: THREE.Quaternion }>();
  for (const [k, b] of bones) tpose.set(k, { p: b.getWorldPosition(new THREE.Vector3()), q: b.getWorldQuaternion(new THREE.Quaternion()) });
  return { group, bones, clip, tpose };
}

const round = (x: number) => Math.round(x * 1e4) / 1e4;

/** The lowest point of the ragdoll's shapes in a pose. */
function lowest(data: RagdollData, rootP: THREE.Vector3, rootQ: THREE.Quaternion, joints: THREE.Quaternion[]) {
  const P: THREE.Vector3[] = [], Q: THREE.Quaternion[] = [];
  worldPose(data, rootP, rootQ, joints, P, Q);
  let low = Infinity;
  const v = new THREE.Vector3();
  data.parts.forEach((part, i) => {
    const s = part.shape;
    if (s.type === 'capsule') {
      for (const e of [s.a, s.b]) low = Math.min(low, v.set(...e).applyQuaternion(Q[i]).add(P[i]).y - s.r);
    } else {
      const r = new THREE.Quaternion(...s.rotation);
      for (let k = 0; k < 8; k++) {
        v.set(k & 1 ? s.half[0] : -s.half[0], k & 2 ? s.half[1] : -s.half[1], k & 4 ? s.half[2] : -s.half[2]).applyQuaternion(r).add(new THREE.Vector3(...s.center));
        low = Math.min(low, v.applyQuaternion(Q[i]).add(P[i]).y);
      }
    }
  });
  return low;
}

/** Floor clearance of a grounded clip's lowest point (m). */
const CLEARANCE = 0.005;

function main() {
  const { data, rest } = readGlb();
  const lead = data.parts.map((p) => key(p.bones[0]));
  const out: { parts: string[]; motions: Record<string, { mixamo: string; fps: number; loop: boolean; frames: number[][]; root: number[][]; speed?: number }> } = {
    parts: data.parts.map((p) => p.name),
    motions: {},
  };
  for (const [name, spec] of Object.entries(CLIPS)) {
    const file = resolve(ROOT, 'human/clips', spec.file);
    if (!existsSync(file)) throw new Error(`motions: ${file} is missing: download "${spec.mixamo}" from mixamo.com (FBX Binary, Without Skin, 30 fps)`);
    const { group, bones, clip, tpose } = loadFbx(file);
    // A per part: swings our rest bone direction onto the T-pose's
    const align = lead.map((b) => {
      const n = nextOf(b);
      if (!n) return new THREE.Quaternion();
      const ours = rest.get(n)!.p.clone().sub(rest.get(b)!.p).normalize();
      const theirs = tpose.get(n)!.p.clone().sub(tpose.get(b)!.p).normalize();
      return new THREE.Quaternion().setFromUnitVectors(ours, theirs);
    });
    const tInv = lead.map((b) => {
      if (!bones.has(b)) throw new Error(`motions: ${spec.file} has no bone ${b}`);
      return tpose.get(b)!.q.clone().invert();
    });
    const mixer = new THREE.AnimationMixer(group);
    mixer.clipAction(clip).play();
    const from = spec.from ?? 0, to = Math.min(spec.to ?? clip.duration, clip.duration);
    const count = Math.max(1, Math.round((to - from) * spec.fps));
    // the hips' height: X Bot's in its T-pose to ours
    const scale = data.parts[0].position[1] / (tpose.get('Hips')!.p.y / 100);
    const hips = bones.get('Hips')!, hp = new THREE.Vector3();
    // a cycle's travel over one loop (m), taken out of its pelvis track below
    const travel = new THREE.Vector3();
    if (spec.cycle) {
      const at = (t: number) => {
        mixer.setTime(t);
        group.updateMatrixWorld(true);
        return hips.getWorldPosition(new THREE.Vector3()).multiplyScalar(scale / 100);
      };
      travel.copy(at(clip.duration - 1e-4)).sub(at(0)).setY(0);
      if (Math.abs(travel.x) > 0.1 * travel.z) throw new Error(`motions: ${spec.file} doesn't walk along +z`);
    }
    const frames: number[][] = [], roots: number[][] = [];
    const body = lead.map(() => new THREE.Quaternion());
    const prev: THREE.Quaternion[] = [];
    const q = new THREE.Quaternion();
    for (let f = 0; f < count; f++) {
      mixer.setTime(Math.min(from + f / spec.fps, clip.duration - 1e-4));
      group.updateMatrixWorld(true);
      lead.forEach((b, i) => bones.get(b)!.getWorldQuaternion(body[i]).multiply(tInv[i]).multiply(align[i]));
      const row: number[] = [];
      data.parts.forEach((p, i) => {
        if (p.parent < 0) return; // the root has no joint
        q.copy(body[p.parent]).invert().multiply(body[i]).normalize();
        if (prev[i] && prev[i].dot(q) < 0) q.set(-q.x, -q.y, -q.z, -q.w); // keep the sign continuous
        (prev[i] ??= new THREE.Quaternion()).copy(q);
        row.push(round(q.x), round(q.y), round(q.z), round(q.w));
      });
      frames.push(row);
      hips.getWorldPosition(hp).multiplyScalar(scale / 100);
      if (spec.cycle) hp.addScaledVector(travel, -f / count);
      const r = body[0];
      if (spec.ground) {
        const joints = data.parts.map((part, i) => (part.parent < 0 ? new THREE.Quaternion() : body[part.parent].clone().invert().multiply(body[i])));
        hp.y += CLEARANCE - lowest(data, hp, r, joints);
      }
      if (roots.length && new THREE.Quaternion().fromArray(roots[roots.length - 1], 3).dot(r) < 0) r.set(-r.x, -r.y, -r.z, -r.w);
      roots.push([hp.x, hp.y, hp.z, r.x, r.y, r.z, r.w].map(round));
    }
    out.motions[name] = { mixamo: spec.mixamo, fps: spec.fps, loop: spec.loop, frames, root: roots };
    if (spec.cycle) out.motions[name].speed = round(travel.length() / (count / spec.fps));
    console.log(`${name}: ${spec.mixamo}, ${count} frames at ${spec.fps} fps${spec.cycle ? `, ${out.motions[name].speed} m/s` : ''}`);
  }
  writeFileSync(OUT, JSON.stringify(out) + '\n');
  console.log(`wrote ${OUT} (${(readFileSync(OUT).length / 1024).toFixed(0)} KiB)`);
}

main();
