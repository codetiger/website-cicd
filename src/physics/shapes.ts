import * as THREE from 'three';
import type { BuiltRoom } from '../builder/build';
import { armRigs, type ArmRig } from '../builder/generators/ldtDualArm';
import type { PhysicsDef } from '../room/schema';

/**
 * What the physics needs from a built room, read before the viewer merges its
 * meshes (it needs them one by one). Plain three.js data, so it is ready
 * before the physics engine has loaded.
 */

export interface BoxShape {
  kind: 'box';
  center: THREE.Vector3;
  quat: THREE.Quaternion;
  half: THREE.Vector3;
}
export interface HullShape {
  kind: 'hull';
  points: Float32Array;
}
export interface MeshShape {
  kind: 'mesh';
  vertices: Float32Array;
  indices: Uint32Array;
}
export type Shape = BoxShape | HullShape | MeshShape;

/** A part of a loose object: one rigid body, its boxes in the part's frame. */
export interface BodyPart {
  object: THREE.Object3D;
  boxes: BoxShape[];
  /** The part's box in its own frame (all meshes). */
  bounds: THREE.Box3;
}

export interface LooseObject {
  path: string;
  node: THREE.Object3D;
  def: PhysicsDef;
  /** One part, or base + swivel for a `swivel` object. */
  parts: BodyPart[];
}

/** Something that moves on its own (drawer, rotor, vane, monitor): a kinematic body that follows it. */
export interface Follower {
  object: THREE.Object3D;
  boxes: BoxShape[];
}

export interface ArmEntry {
  path: string;
  node: THREE.Object3D;
  root: THREE.Object3D;
  rig: ArmRig;
  monitors: (THREE.Object3D | null)[];
}

export interface RoomShapes {
  statics: { shape: Shape; floor: boolean }[];
  followers: Follower[];
  loose: LooseObject[];
  arms: ArmEntry[];
}

const TINY = 0.02; // static meshes smaller than this (largest side, m) don't collide
const TINY_PART = 0.03; // nor do such small parts of loose objects

const moves = (o: THREE.Object3D) => !!o.userData.movable || !!o.userData.animated;

/** The object's world rotation + translation (no scale), and its inverse. */
function frameOf(o: THREE.Object3D) {
  const p = new THREE.Vector3(), q = new THREE.Quaternion(), s = new THREE.Vector3();
  o.matrixWorld.decompose(p, q, s);
  const m = new THREE.Matrix4().compose(p, q, new THREE.Vector3(1, 1, 1));
  return { m, inv: m.clone().invert() };
}

/** The mesh's bounding box as an oriented box in the frame `inv` maps world into. */
function meshBox(mesh: THREE.Mesh, inv: THREE.Matrix4 | null, minSide: number): BoxShape | null {
  const geo = mesh.geometry;
  if (!geo?.getAttribute('position')) return null;
  if (!geo.boundingBox) geo.computeBoundingBox();
  const bb = geo.boundingBox!;
  if (bb.isEmpty()) return null;
  const m = inv ? new THREE.Matrix4().multiplyMatrices(inv, mesh.matrixWorld) : mesh.matrixWorld.clone();
  const p = new THREE.Vector3(), q = new THREE.Quaternion(), s = new THREE.Vector3();
  m.decompose(p, q, s);
  const size = bb.getSize(new THREE.Vector3()).multiply(s.set(Math.abs(s.x), Math.abs(s.y), Math.abs(s.z)));
  if (Math.max(size.x, size.y, size.z) < minSide) return null;
  const half = size.multiplyScalar(0.5).max(new THREE.Vector3(0.002, 0.002, 0.002));
  return { kind: 'box', center: bb.getCenter(new THREE.Vector3()).applyMatrix4(m), quat: q, half };
}

/** Every mesh under `o`, not crossing into subtrees that move on their own. */
function staticMeshes(o: THREE.Object3D, out: THREE.Mesh[] = [], top = true): THREE.Mesh[] {
  if (!o.visible || (!top && moves(o))) return out;
  if ((o as THREE.Mesh).isMesh) out.push(o as THREE.Mesh);
  for (const c of o.children) staticMeshes(c, out, false);
  return out;
}

/** One shape for a whole subtree (`collider: box | hull | mesh`). */
function groupShape(o: THREE.Object3D, kind: 'box' | 'hull' | 'mesh'): Shape | null {
  const meshes = staticMeshes(o);
  if (kind === 'box') {
    const { m, inv } = frameOf(o);
    const box = new THREE.Box3();
    const tmp = new THREE.Box3();
    for (const mesh of meshes) {
      if (!mesh.geometry.boundingBox) mesh.geometry.computeBoundingBox();
      box.union(tmp.copy(mesh.geometry.boundingBox!).applyMatrix4(new THREE.Matrix4().multiplyMatrices(inv, mesh.matrixWorld)));
    }
    if (box.isEmpty()) return null;
    const q = new THREE.Quaternion().setFromRotationMatrix(m);
    return { kind: 'box', center: box.getCenter(new THREE.Vector3()).applyMatrix4(m), quat: q, half: box.getSize(new THREE.Vector3()).multiplyScalar(0.5) };
  }
  const verts: number[] = [];
  const idx: number[] = [];
  const v = new THREE.Vector3();
  for (const mesh of meshes) {
    const pos = mesh.geometry.getAttribute('position');
    if (!pos) continue;
    const base = verts.length / 3;
    const step = kind === 'hull' ? Math.max(1, Math.floor(pos.count / 2000)) : 1;
    for (let i = 0; i < pos.count; i += step) {
      v.fromBufferAttribute(pos, i).applyMatrix4(mesh.matrixWorld);
      verts.push(v.x, v.y, v.z);
    }
    if (kind === 'mesh') {
      const index = mesh.geometry.index;
      const n = index ? index.count : pos.count;
      for (let i = 0; i < n; i++) idx.push(base + (index ? index.getX(i) : i));
    }
  }
  if (verts.length < 12) return null;
  return kind === 'hull'
    ? { kind: 'hull', points: Float32Array.from(verts) }
    : { kind: 'mesh', vertices: Float32Array.from(verts), indices: Uint32Array.from(idx) };
}

function partOf(object: THREE.Object3D): BodyPart {
  const { inv } = frameOf(object);
  const boxes: BoxShape[] = [];
  const bounds = new THREE.Box3();
  const tmp = new THREE.Box3();
  object.traverse((o) => {
    const mesh = o as THREE.Mesh;
    if (!mesh.isMesh || !o.visible) return;
    const b = meshBox(mesh, inv, TINY_PART);
    if (b) boxes.push(b);
    if (!mesh.geometry.boundingBox) mesh.geometry.computeBoundingBox();
    bounds.union(tmp.copy(mesh.geometry.boundingBox!).applyMatrix4(new THREE.Matrix4().multiplyMatrices(inv, mesh.matrixWorld)));
  });
  return { object, boxes, bounds };
}

/** Reads the colliders, loose objects, followers and arms of a freshly built room. */
export function collectShapes(room: BuiltRoom): RoomShapes {
  const out: RoomShapes = { statics: [], followers: [], loose: [], arms: [] };
  room.root.updateMatrixWorld(true);

  const visit = (o: THREE.Object3D, floor: boolean) => {
    if (!o.visible) return;
    const ud = o.userData;
    if (ud.collider === 'none') return;
    floor ||= ud.path === 'floor';
    if (ud.physics) {
      const def = ud.physics as PhysicsDef;
      const base = def.swivel ? o.getObjectByName('base') : undefined;
      const swivel = def.swivel ? o.getObjectByName('swivel') : undefined;
      const parts = base && swivel ? [partOf(base), partOf(swivel)] : [partOf(o)];
      out.loose.push({ path: ud.path as string, node: o, def, parts });
      return;
    }
    if (ud.cloth) return; // simulated cloth: pushed by things, never pushes back
    if (moves(o)) {
      const { inv } = frameOf(o);
      const boxes: BoxShape[] = [];
      const inner = (c: THREE.Object3D, top: boolean) => {
        if (!c.visible || c.userData.collider === 'none') return;
        if (!top && (moves(c) || c.userData.physics)) {
          visit(c, floor); // its own follower
          return;
        }
        const mesh = c as THREE.Mesh;
        if (mesh.isMesh) {
          const b = meshBox(mesh, inv, TINY);
          if (b) boxes.push(b);
        }
        for (const k of c.children) inner(k, false);
      };
      inner(o, true);
      if (boxes.length) out.followers.push({ object: o, boxes });
      return;
    }
    if (ud.collider === 'box' || ud.collider === 'hull' || ud.collider === 'mesh') {
      const s = groupShape(o, ud.collider);
      if (s) out.statics.push({ shape: s, floor });
      // whatever moves inside it still gets its own body
      o.traverse((c) => {
        if (c !== o && moves(c) && c.parent && !moves(c.parent)) visit(c, false);
      });
      return;
    }
    const mesh = o as THREE.Mesh;
    if (mesh.isMesh) {
      const b = meshBox(mesh, null, TINY);
      if (b) out.statics.push({ shape: b, floor });
    }
    for (const c of o.children) visit(c, floor);
  };
  visit(room.root, false);

  for (const [path, node] of room.registry) {
    const it = node.userData.interact as { action?: string } | undefined;
    if (it?.action !== 'arm') continue;
    let root: THREE.Object3D | null = null;
    node.traverse((o) => {
      if (!root && armRigs.has(o)) root = o;
    });
    if (!root) continue;
    const monitors = ((node.userData.armHolds as string[] | undefined) ?? []).map((p) => room.registry.get(p) ?? null);
    out.arms.push({ path, node, root, rig: armRigs.get(root)!, monitors });
  }
  return out;
}

/** Box3 of an object in its own rotation + translation frame. */
export function localBounds(o: THREE.Object3D): THREE.Box3 {
  return partOf(o).bounds;
}

export { frameOf };
