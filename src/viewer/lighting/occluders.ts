import * as THREE from 'three';

/**
 * Boxes standing in for the things that move (drawers, doors, the chair, the ball,
 * the monitors, the fan's blades) in the lighting, since the bake leaves them out:
 * each darkens the ambient light around it (the exact cosine-weighted solid angle it
 * covers, clipped at the surface's horizon) and casts a soft shadow from each room
 * light (how much of the light's disc it hides). See roomOccluders in roomShaders.ts.
 *
 * They are fitted once, before the static merge, while each mesh is still its own:
 * one oriented box per mesh, in the frame of the moving object it rides on, then
 * the boxes of one object merged while their parts still fill the merged box seen
 * along each of its axes (a drawer's five panels make one box; a chair's seat and
 * back stay two). Left out: what spins (the fan's blades are one mesh, and a box
 * round them would be a solid disc) and what bends (cables).
 */

/** Most boxes the shader takes (the data texture's height). */
export const MAX_OCCLUDER_BOXES = 96;
/** Texels a box takes in the data texture (see OccluderSet). */
export const OCCLUDER_TEXELS = 5;
/** Boxes smaller than this on every side are left out (knobs, handles, rockers). */
const MIN_HALF = 0.015;
/** Boxes merge while their parts cover at least this much of the merged box's faces. */
const MERGE_FILL = 0.7;

/** A box in its object's frame: centre, three unit axes, half sizes; sphere: half[0] is its radius. */
interface LocalBox {
  center: THREE.Vector3;
  axes: [THREE.Vector3, THREE.Vector3, THREE.Vector3];
  half: THREE.Vector3;
  sphere: boolean;
  /** The fitted boxes it was merged from (itself, unmerged). */
  parts: LocalBox[];
}

interface Owner {
  object: THREE.Object3D;
  boxes: LocalBox[];
}

const movesAtRuntime = (o: THREE.Object3D) => !!o.userData?.animated || !!o.userData?.movable;

/** The occluder boxes of everything that moves in `root`; call before optimizeStaticMeshes. */
export function collectOccluders(root: THREE.Object3D): OccluderSet {
  root.updateMatrixWorld(true);
  const owners = new Map<THREE.Object3D, Owner>();
  const rel = new THREE.Matrix4();
  const inv = new THREE.Matrix4();

  const visit = (obj: THREE.Object3D, bone: THREE.Object3D | null) => {
    if (!obj.visible) return;
    if (obj.userData.cloth || obj.userData.dynamicGeometry || obj.userData.skinBones) return;
    if (obj.userData.animated) return; // spins: the fan's rotor, the AC's vane
    if (obj.userData.physics) return; // the chair and the ball: casterShadows.ts
    if (movesAtRuntime(obj)) bone = obj;
    const mesh = obj as THREE.Mesh;
    if (bone && mesh.isMesh && mesh.castShadow && mesh.layers.mask !== 0 && !(mesh as THREE.SkinnedMesh).isSkinnedMesh && mesh.geometry) {
      const geo = mesh.geometry;
      if (!geo.boundingBox) geo.computeBoundingBox();
      const bb = geo.boundingBox!;
      if (!bb.isEmpty()) {
        inv.copy(bone.matrixWorld).invert();
        rel.multiplyMatrices(inv, mesh.matrixWorld);
        const box = toLocalBox(bb, rel, geo.type === 'SphereGeometry');
        if (Math.max(box.half.x, box.half.y, box.half.z) >= MIN_HALF) {
          let owner = owners.get(bone);
          if (!owner) owners.set(bone, (owner = { object: bone, boxes: [] }));
          owner.boxes.push(box);
        }
      }
    }
    for (const c of obj.children) visit(c, bone);
  };
  visit(root, null);

  const list = [...owners.values()];
  for (const o of list) {
    // a drawer or a door is a box (a drawer's five panels can only be joined in the right order)
    if (interactOf(o.object, root)) o.boxes = [o.boxes.reduce((a, b) => unionBox(a, b))];
    else o.boxes = prune(mergeBoxes(o.boxes, MERGE_FILL));
  }
  // over budget: merge with less fill, then drop the smallest
  let total = list.reduce((n, o) => n + o.boxes.length, 0);
  for (let f = MERGE_FILL * 0.8; total > MAX_OCCLUDER_BOXES && f > 0.2; f *= 0.8) {
    for (const o of list) o.boxes = prune(mergeBoxes(o.boxes, f));
    total = list.reduce((n, o) => n + o.boxes.length, 0);
  }
  if (total > MAX_OCCLUDER_BOXES) {
    const all = list.flatMap((o) => o.boxes.map((b) => ({ o, b, size: area(b) })));
    all.sort((a, b) => b.size - a.size);
    const keep = new Set(all.slice(0, MAX_OCCLUDER_BOXES).map((e) => e.b));
    for (const o of list) o.boxes = o.boxes.filter((b) => keep.has(b));
  }
  return new OccluderSet(list.filter((o) => o.boxes.length > 0));
}

/** The drawer or door action the object belongs to, if any. */
function interactOf(o: THREE.Object3D, root: THREE.Object3D): string | null {
  for (let a: THREE.Object3D | null = o; a && a !== root; a = a.parent) {
    const action = (a.userData.interact as { action?: string } | undefined)?.action;
    if (action === 'drawer' || action === 'door') return action;
  }
  return null;
}

function toLocalBox(bb: THREE.Box3, m: THREE.Matrix4, sphere: boolean): LocalBox {
  const c = bb.getCenter(new THREE.Vector3()).applyMatrix4(m);
  const size = bb.getSize(new THREE.Vector3()).multiplyScalar(0.5);
  const e = m.elements;
  const cols = [0, 1, 2].map((k) => new THREE.Vector3(e[k * 4], e[k * 4 + 1], e[k * 4 + 2]));
  // Gram-Schmidt, in case of shear: x stays, y and z are squared up to it
  const sx = cols[0].length(), sy = cols[1].length(), sz = cols[2].length();
  const ax = cols[0].clone().normalize();
  const ay = cols[1].clone().addScaledVector(ax, -cols[1].dot(ax)).normalize();
  const az = new THREE.Vector3().crossVectors(ax, ay);
  const half = new THREE.Vector3(size.x * sx, size.y * sy, size.z * sz);
  if (sphere) {
    const r = Math.max(half.x, half.y, half.z);
    half.set(r, r, r);
  }
  const box: LocalBox = { center: c, axes: [ax, ay, az], half, sphere, parts: [] };
  box.parts.push(box);
  return box;
}

function area(b: LocalBox): number {
  const h = b.half;
  return 8 * (h.x * h.y + h.y * h.z + h.z * h.x);
}

/** The corners of a box (in its object's frame). */
function corners(b: LocalBox): THREE.Vector3[] {
  const out: THREE.Vector3[] = [];
  for (let i = 0; i < 8; i++) {
    const p = b.center.clone();
    p.addScaledVector(b.axes[0], i & 1 ? b.half.x : -b.half.x);
    p.addScaledVector(b.axes[1], i & 2 ? b.half.y : -b.half.y);
    p.addScaledVector(b.axes[2], i & 4 ? b.half.z : -b.half.z);
    out.push(p);
  }
  return out;
}

/** The box around a and b, along a's axes, b's or the object's, whichever is smallest. */
function unionBox(a: LocalBox, b: LocalBox): LocalBox {
  const pts = [...corners(a), ...corners(b)];
  const fit = (axes: [THREE.Vector3, THREE.Vector3, THREE.Vector3]): LocalBox => {
    const lo = [Infinity, Infinity, Infinity];
    const hi = [-Infinity, -Infinity, -Infinity];
    for (const p of pts) {
      for (let k = 0; k < 3; k++) {
        const d = p.dot(axes[k]);
        lo[k] = Math.min(lo[k], d);
        hi[k] = Math.max(hi[k], d);
      }
    }
    const center = new THREE.Vector3();
    for (let k = 0; k < 3; k++) center.addScaledVector(axes[k], (lo[k] + hi[k]) / 2);
    return {
      center,
      axes: [axes[0].clone(), axes[1].clone(), axes[2].clone()],
      half: new THREE.Vector3((hi[0] - lo[0]) / 2, (hi[1] - lo[1]) / 2, (hi[2] - lo[2]) / 2),
      sphere: false,
      parts: [...a.parts, ...b.parts],
    };
  };
  const candidates = [fit(a.axes), fit(b.axes), fit([new THREE.Vector3(1, 0, 0), new THREE.Vector3(0, 1, 0), new THREE.Vector3(0, 0, 1)])];
  return candidates.reduce((best, c) => (area(c) < area(best) ? c : best));
}

/** Area of a box's shadow on a plane across unit direction u. */
function projectedArea(b: LocalBox, u: THREE.Vector3): number {
  const h = b.half;
  return 4 * (h.y * h.z * Math.abs(b.axes[0].dot(u)) + h.x * h.z * Math.abs(b.axes[1].dot(u)) + h.x * h.y * Math.abs(b.axes[2].dot(u)));
}

/** How well a merged box's parts fill it: the least, over its three axes, of the share of its face their shadows cover. */
function fill(u: LocalBox): number {
  let least = 1;
  for (let k = 0; k < 3; k++) {
    const face = projectedArea(u, u.axes[k]);
    if (face <= 0) continue;
    let covered = 0;
    for (const p of u.parts) covered += projectedArea(p, u.axes[k]);
    least = Math.min(least, covered / face);
  }
  return least;
}

/** Greedily merges the pair whose merged box its parts fill best, while they fill at least `minFill`. */
function mergeBoxes(boxes: LocalBox[], minFill: number): LocalBox[] {
  const out = boxes.slice();
  for (;;) {
    let best = -1, bestJ = -1, bestFill = minFill;
    let bestBox: LocalBox | null = null;
    for (let i = 0; i < out.length; i++) {
      for (let j = i + 1; j < out.length; j++) {
        if (out[i].sphere || out[j].sphere) continue;
        const u = unionBox(out[i], out[j]);
        const f = fill(u);
        if (f >= bestFill) {
          bestFill = f;
          best = i;
          bestJ = j;
          bestBox = u;
        }
      }
    }
    if (!bestBox) return out;
    out.splice(bestJ, 1);
    out[best] = bestBox;
  }
}

/** Drops the boxes that lie inside another of the same object (a ball's seams inside the ball). */
function prune(boxes: LocalBox[]): LocalBox[] {
  const inside = (b: LocalBox, a: LocalBox) =>
    a.sphere
      ? b.center.distanceTo(a.center) <= a.half.x && Math.max(b.half.x, b.half.y, b.half.z) <= a.half.x * 1.1
      : corners(b).every((p) => {
          const d = p.clone().sub(a.center);
          return [0, 1, 2].every((k) => Math.abs(d.dot(a.axes[k])) <= a.half.getComponent(k) * 1.05 + 0.005);
        });
  return boxes.filter((b, i) => !boxes.some((a, j) => j !== i && inside(b, a) && (area(a) > area(b) || (area(a) === area(b) && j < i))));
}

/**
 * The fitted boxes, put in the world each frame (`update`) and packed for the shader:
 * a row of five RGBA32F texels a box, (centre, bounding radius), (x axis, half x),
 * (y axis, half y), (z axis, half z; negative: a sphere of radius half x), (weight).
 * Only the boxes with some weight are written, first.
 */
export class OccluderSet {
  readonly texture: THREE.DataTexture;
  readonly data: Float32Array;
  count = 0;
  private boxCount: number;
  private m3 = new THREE.Matrix3();
  private v = new THREE.Vector3();
  private c = new THREE.Vector3();

  constructor(private owners: Owner[]) {
    this.boxCount = owners.reduce((n, o) => n + o.boxes.length, 0);
    this.data = new Float32Array(OCCLUDER_TEXELS * 4 * MAX_OCCLUDER_BOXES);
    this.texture = new THREE.DataTexture(this.data, OCCLUDER_TEXELS, MAX_OCCLUDER_BOXES, THREE.RGBAFormat, THREE.FloatType);
    this.texture.minFilter = this.texture.magFilter = THREE.NearestFilter;
    this.texture.needsUpdate = true;
  }

  get size(): number {
    return this.boxCount;
  }

  /**
   * Puts the boxes where their objects are now, weighted by `userData.occluderWeight`
   * on the object or an ancestor (drawers and doors: 0 shut, where the bake already
   * has the carcass they sit in). Returns whether anything changed.
   */
  update(): boolean {
    const d = this.data;
    let k = 0;
    let changed = false;
    const set = (i: number, x: number) => {
      const f = Math.fround(x); // as the Float32Array holds it
      if (d[i] !== f) {
        d[i] = f;
        changed = true;
      }
    };
    for (const o of this.owners) {
      let w = 1;
      for (let a: THREE.Object3D | null = o.object; a; a = a.parent) {
        const ow = a.userData.occluderWeight as number | undefined;
        if (ow !== undefined) {
          w = ow;
          break;
        }
      }
      if (w <= 0) continue;
      o.object.updateWorldMatrix(true, false); // moved this frame, not drawn yet
      const mw = o.object.matrixWorld;
      this.m3.setFromMatrix4(mw);
      for (const b of o.boxes) {
        if (k >= MAX_OCCLUDER_BOXES) break;
        const base = k * OCCLUDER_TEXELS * 4;
        this.c.copy(b.center).applyMatrix4(mw);
        set(base, this.c.x);
        set(base + 1, this.c.y);
        set(base + 2, this.c.z);
        let r2 = 0;
        for (let a = 0; a < 3; a++) {
          this.v.copy(b.axes[a]).multiplyScalar(b.half.getComponent(a)).applyMatrix3(this.m3);
          const len = this.v.length();
          r2 += len * len;
          const s = len > 0 ? 1 / len : 0;
          set(base + 4 + a * 4, this.v.x * s);
          set(base + 5 + a * 4, this.v.y * s);
          set(base + 6 + a * 4, this.v.z * s);
          set(base + 7 + a * 4, b.sphere && a === 2 ? -len : len);
        }
        set(base + 3, b.sphere ? Math.sqrt(r2 / 3) : Math.sqrt(r2));
        set(base + 16, w);
        k++;
      }
    }
    if (k !== this.count) changed = true;
    this.count = k;
    if (changed) this.texture.needsUpdate = true;
    return changed;
  }

  /** The owners and their box counts, for logging. */
  describe(): string {
    return this.owners.map((o) => `${o.object.name || o.object.type}:${o.boxes.length}`).join(' ');
  }
}
