import * as THREE from 'three';
import type { RagdollData } from '../physics/ragdoll';

/** public/humans/<name>.motions.json, made by `npm run motions` (scripts/motions.ts). */
export interface MotionsFile {
  parts: string[];
  /** `speed`: a walk's, along +z (m/s); its `root` keeps only the bob and sway. */
  motions: Record<string, { mixamo: string; fps: number; loop: boolean; frames: number[][]; root?: number[][]; speed?: number }>;
}

/**
 * A retargeted clip: joint targets per part per frame (every part but the root, x y z w),
 * sampled with slerp between frames for `RagdollRig.drive`, and the pelvis's pose in the
 * clip's world (`root`) for clips that move the whole body.
 */
export class Motion {
  readonly duration: number;
  private a = new THREE.Quaternion();
  private b = new THREE.Quaternion();

  constructor(
    readonly fps: number,
    readonly loop: boolean,
    private frames: number[][],
    /** Per ragdoll part: its offset in a frame's row, or -1 (the root). */
    private slot: number[],
    private root?: number[][],
    /** A walk's speed along +z at its own pace (m/s); 0 for the rest. */
    readonly speed = 0,
  ) {
    this.duration = frames.length / fps;
  }

  private at(t: number) {
    const n = this.frames.length;
    let f = Math.max(0, t * this.fps);
    if (this.loop) f %= n;
    else f = Math.min(f, n - 1);
    const i = Math.floor(f);
    return { i, j: this.loop ? (i + 1) % n : Math.min(i + 1, n - 1), k: f - i };
  }

  /** The pelvis's pose at `t` in the clip's world (its floor at y = 0); false if the clip has none. */
  rootAt(t: number, p: THREE.Vector3, q: THREE.Quaternion) {
    if (!this.root) return false;
    const { i, j, k } = this.at(t);
    const a = this.root[i], b = this.root[j];
    p.set(a[0] + (b[0] - a[0]) * k, a[1] + (b[1] - a[1]) * k, a[2] + (b[2] - a[2]) * k);
    q.slerpQuaternions(this.a.fromArray(a, 3), this.b.fromArray(b, 3), k);
    return true;
  }

  /** Targets at `t` seconds (looping, or held at the end), into `out`. */
  sample(t: number, out: THREE.Quaternion[]) {
    const { i, j, k } = this.at(t);
    const r0 = this.frames[i], r1 = this.frames[j];
    this.slot.forEach((s, part) => {
      const q = (out[part] ??= new THREE.Quaternion());
      if (s < 0) return void q.identity();
      this.a.fromArray(r0, s);
      this.b.fromArray(r1, s);
      q.slerpQuaternions(this.a, this.b, k);
    });
    return out;
  }
}

/** Reads a motions file for a ragdoll; the parts must match it (rebuild the file if not). */
export function motionsFor(file: MotionsFile, data: RagdollData): Record<string, Motion> {
  const names = data.parts.map((p) => p.name);
  if (file.parts.join() !== names.join()) throw new Error('character: motions are for other ragdoll parts (npm run motions)');
  let at = 0;
  const slot = data.parts.map((p) => (p.parent < 0 ? -1 : (at += 4) - 4));
  const out: Record<string, Motion> = {};
  for (const [name, m] of Object.entries(file.motions)) {
    if (m.frames.some((row) => row.length !== at)) throw new Error(`character: motion ${name} has rows of the wrong length`);
    out[name] = new Motion(m.fps, m.loop, m.frames, slot, m.root, m.speed ?? 0);
  }
  return out;
}

/**
 * Every part's world pose from the root's and the joint targets (forward kinematics): a part
 * turns by its target from its parent's turn, about its joint, which sits at its body's origin.
 */
export function worldPose(data: RagdollData, rootP: THREE.Vector3, rootQ: THREE.Quaternion, targets: THREE.Quaternion[], outP: THREE.Vector3[], outQ: THREE.Quaternion[]) {
  const off = new THREE.Vector3();
  data.parts.forEach((part, i) => {
    const p = (outP[i] ??= new THREE.Vector3()), q = (outQ[i] ??= new THREE.Quaternion());
    if (part.parent < 0) {
      p.copy(rootP);
      q.copy(rootQ);
      return;
    }
    const pp = outP[part.parent], pq = outQ[part.parent], rest = data.parts[part.parent].position;
    off.set(part.position[0] - rest[0], part.position[1] - rest[1], part.position[2] - rest[2]).applyQuaternion(pq);
    p.copy(pp).add(off);
    q.copy(pq).multiply(targets[i]);
  });
}
