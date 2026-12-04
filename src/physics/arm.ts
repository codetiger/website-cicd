import * as THREE from 'three';
import { ARM_BONES, armFrames, solveArm, type ArmBone, type ArmCfg } from '../builder/generators/ldtDualArm';
import type { ArmEntry } from './shapes';

/** How strongly a dragged arm keeps its elbow where it was (so it doesn't flip between the two solutions). */
const STICK = 20;

export interface ArmSide {
  s: number;
  name: string;
  bones: Record<ArmBone, THREE.Object3D>;
  /** VESA plate centre and elbow, now (generator frame). */
  t: THREE.Vector3;
  E: THREE.Vector3;
  tRest: THREE.Vector3;
  ERest: THREE.Vector3;
  monitor: THREE.Object3D | null;
  monitorRest: THREE.Vector3; // world
}

/**
 * Runtime side of an ldtDualArm: moves a VESA plate (and the monitor on it)
 * and re-solves the chain with the generator's own solver, within what the
 * real arm can do. The monitors keep facing the same way (pure translation).
 */
export class ArmDrive {
  readonly cfg: ArmCfg;
  readonly sides: ArmSide[];
  private root: THREE.Object3D;
  private rootQuat = new THREE.Quaternion();
  private rootInv = new THREE.Matrix4();

  constructor(readonly entry: ArmEntry) {
    this.root = entry.root;
    this.cfg = entry.rig.cfg;
    this.root.updateWorldMatrix(true, true);
    this.rootInv.copy(this.root.matrixWorld).invert();
    this.root.matrixWorld.decompose(new THREE.Vector3(), this.rootQuat, new THREE.Vector3());
    this.sides = entry.rig.arms.map((a, i) => {
      const monitor = entry.monitors[i] ?? null;
      return {
        s: a.s,
        name: a.name,
        bones: a.bones,
        t: a.t.clone(),
        E: a.E.clone(),
        tRest: a.t.clone(),
        ERest: a.E.clone(),
        monitor,
        monitorRest: monitor ? monitor.getWorldPosition(new THREE.Vector3()) : new THREE.Vector3(),
      };
    });
  }

  /** World point -> generator frame. */
  toLocal(p: THREE.Vector3) {
    return p.clone().applyMatrix4(this.rootInv);
  }

  /** Generator-frame direction -> world. */
  dirToWorld(d: THREE.Vector3) {
    return d.clone().applyQuaternion(this.rootQuat);
  }

  dirToLocal(d: THREE.Vector3) {
    return d.clone().applyQuaternion(this.rootQuat.clone().invert());
  }

  /** Where the monitor's origin is for a plate position `t` (world). */
  monitorAt(side: ArmSide, t: THREE.Vector3) {
    return side.monitorRest.clone().add(this.dirToWorld(t.clone().sub(side.tRest)));
  }

  /**
   * Asks for the plate at `want` (generator frame). The target is first moved
   * into the arm's reach; `limit` may then shorten the move (collisions, as a
   * world-space delta of the monitor). A move the real arm can't make (elbow
   * into the wall, arms crossing) slides instead: the parts of it along the
   * height, depth and width are tried one at a time. Returns whether it moved.
   */
  move(side: ArmSide, want: THREE.Vector3, limit?: (worldDelta: THREE.Vector3) => THREE.Vector3): boolean {
    if (this.tryMove(side, want, limit)) return true;
    const delta = want.clone().sub(side.t);
    let moved = false;
    for (const axis of ['y', 'x', 'z'] as const) {
      if (Math.abs(delta[axis]) < 1e-6) continue;
      const w = side.t.clone();
      w[axis] += delta[axis];
      if (this.tryMove(side, w, limit)) moved = true;
    }
    return moved;
  }

  private tryMove(side: ArmSide, want: THREE.Vector3, limit?: (worldDelta: THREE.Vector3) => THREE.Vector3): boolean {
    let sol = solveArm(this.cfg, side.s, want, side.E, STICK);
    let t = sol.t;
    if (limit) {
      const d = limit(this.dirToWorld(t.clone().sub(side.t)));
      t = side.t.clone().add(this.dirToLocal(d));
      sol = solveArm(this.cfg, side.s, t, side.E, STICK);
      t = sol.t;
    }
    // never into a pose the real arm can't take (but a pose that already was
    // one, from an older save, may move as long as it doesn't get worse)
    if (sol.bad.length > this.badness(side)) return false;
    if (t.distanceToSquared(side.t) < 1e-10 && sol.E.distanceToSquared(side.E) < 1e-10) return false;
    side.t.copy(t);
    side.E.copy(sol.E);
    this.pose(side);
    return true;
  }

  private badness(side: ArmSide) {
    return solveArm(this.cfg, side.s, side.t, side.E, STICK).bad.length;
  }

  /** Puts the bones and the monitor where the side's `t` / `E` say. */
  pose(side: ArmSide) {
    const sol = solveArm(this.cfg, side.s, side.t, side.E);
    sol.E.copy(side.E); // keep the branch we are on
    const frames = armFrames(this.cfg, side.s, sol);
    for (const b of ARM_BONES) frames[b].decompose(side.bones[b].position, side.bones[b].quaternion, side.bones[b].scale);
    if (side.monitor?.parent) {
      side.monitor.position.copy(side.monitor.parent.worldToLocal(this.monitorAt(side, side.t)));
    }
  }

  reset() {
    for (const side of this.sides) {
      side.t.copy(side.tRest);
      side.E.copy(side.ERest);
      this.pose(side);
    }
  }
}
