import * as THREE from 'three';
import type { CurtainLayout } from '../builder/generators/curtain';

/** A box the cloth cannot enter, in the collider's own frame. */
export interface ClothCollider {
  object: THREE.Object3D;
  box: THREE.Box3;
}

/** A moving capsule (sphere when a = b) that pushes the cloth: the walker, the ball (world). */
export interface ClothToucher {
  a: THREE.Vector3;
  b: THREE.Vector3;
  r: number;
}

/**
 * A collider box in the half's frame: `m` maps the half's frame into the box's, `inv` back,
 * `reach` is where it can be (half frame). One that moves (a cupboard door) follows its
 * object and remembers which face each particle was last outside of (`side`, -1 none), so
 * the cloth is pushed out on the side it came from: a thin door sweeping through a fold, or
 * the folds pulling back against it, never pass it through. `wallFace` is the face that looks
 * at the wall (-1 none): the cloth hangs in front of the wall, so it is never pushed out
 * through that one, behind the box (a curtain at rest dipping into a headrest).
 */
interface ColBox {
  m: number[];
  inv: number[];
  box: THREE.Box3;
  reach: THREE.Box3;
  wallFace: number;
  moving?: { object: THREE.Object3D; last: THREE.Matrix4; here: THREE.Box3; side: Int8Array };
}

const SUBSTEPS = 2;
/** Round a moving collider: particles this near keep track of which side of it they are on. */
const SIDE_MARGIN = 0.05;
const ITERATIONS = 5;
const THICKNESS = 0.008; // keeps the cloth this far off surfaces
const DRAW_TIME = 2.4; // seconds to draw a half fully open or closed
const DRAG = 3; // air drag (1/s): heavy curtain fabric loses a swing in about a second
const SLEEP_DRIFT = 0.001; // it sleeps once it keeps within this of where it came to rest for half a second

/**
 * Position-based cloth for one curtain half (the curtain generator's grid).
 *
 * - The top row hangs from the hooks: it is pinned to the generator's
 *   tailored shape at the current `draw`, which slides along the rail.
 * - Particles are held by inextensible links (across at the fabric spacing,
 *   down at the row spacing): cloth cannot stretch but buckles freely. Each
 *   particle is also kept within its hanging length of the hook above it
 *   (a long-range attachment), so the weight of the fabric below never
 *   stretches it and it does not bounce up and down like elastic.
 * - Gravity pulls it down and air drag slows it. A soft pull draws it back
 *   into the tailored folds, firm under the hooks and loose at the hem; it
 *   moves the cloth without adding speed, so it settles into neat pleats
 *   instead of springing past them.
 * - It collides with the wall behind (always) and with collider boxes, which
 *   may move (a cupboard door swinging into it: `followColliders`).
 * - It sleeps when still, so a curtain at rest costs nothing.
 * - Things moving through it (the walker, a thrown ball: `touch`) push it
 *   aside, and any point of it can be grabbed and pulled (`grab`); either one
 *   wakes it, and it swings back when let go.
 *
 * Every other column is simulated; the columns in between are rebuilt from
 * their neighbours plus the tailored fold offset, which keeps the pleats
 * smooth at half the cost. Works in the half's local frame (generator frame:
 * rail along x, +z into the room, y up).
 */
export class ClothSim {
  private cols: number; // simulated columns
  private rows: number;
  private pos: Float32Array;
  private prev: Float32Array;
  private start: Float32Array; // pos when it last moved more than SLEEP_DRIFT, to tell real motion
  private out: Float32Array; // the mesh's position attribute (full grid)
  private normals: Float32Array;
  private normalSign = 1;
  private hooks: THREE.Mesh | null;
  private target: Float32Array; // tailored shape (full grid)
  private cons: Int32Array;
  private rest: Float32Array;
  private pull: Float32Array;
  private hang: Float32Array; // per row: fabric length from the hooks
  private gravity = new THREE.Vector3();
  private toCol: ColBox[] = [];
  private wallZ: number;
  private still = 0;
  private halfInv = new THREE.Matrix4();
  private touch: { a: THREE.Vector3; b: THREE.Vector3; r: number }[] = [];
  private lastTouch = new Map<number, THREE.Vector3>();
  private cc = [0, 0, 0]; // scratch: a particle in a collider's frame
  private bounds = new THREE.Box3();
  private held = -1;
  private heldTarget = new THREE.Vector3();
  private heldRest = new THREE.Vector3();
  private from = 0;
  private to = 0;
  private t = 1;
  awake = false;
  draw: number;

  constructor(
    readonly half: THREE.Object3D,
    readonly mesh: THREE.Mesh,
    readonly layout: CurtainLayout,
    colliders: ClothCollider[],
  ) {
    const { ys, colRest } = layout;
    const rows = (this.rows = layout.rows);
    const cols = (this.cols = (layout.cols - 1) / 2 + 1);
    const attr = mesh.geometry.getAttribute('position') as THREE.BufferAttribute;
    attr.setUsage(THREE.DynamicDrawUsage);
    this.out = attr.array as Float32Array;
    this.target = new Float32Array(this.out.length);
    this.pos = new Float32Array(cols * rows * 3);
    for (let j = 0; j < rows; j++) {
      for (let i = 0; i < cols; i++) {
        const s = (j * cols + i) * 3, r = (j * layout.cols + 2 * i) * 3;
        this.pos[s] = this.out[r];
        this.pos[s + 1] = this.out[r + 1];
        this.pos[s + 2] = this.out[r + 2];
      }
    }
    this.prev = Float32Array.from(this.pos);
    this.hooks = (half.getObjectByName('hooks') as THREE.Mesh | undefined) ?? null;
    this.start = Float32Array.from(this.pos);
    this.draw = this.from = this.to = layout.draw;

    const c: number[] = [], r: number[] = [];
    for (let j = 0; j < rows; j++) {
      for (let i = 0; i < cols; i++) {
        const a = j * cols + i;
        if (i + 1 < cols) c.push(a, a + 1), r.push(2 * colRest);
        if (j + 1 < rows) c.push(a, a + cols), r.push(ys[j] - ys[j + 1]);
      }
    }
    this.cons = Int32Array.from(c);
    this.rest = Float32Array.from(r);

    this.hang = new Float32Array(rows);
    for (let j = 0; j < rows; j++) this.hang[j] = ys[0] - ys[j];

    this.pull = new Float32Array(rows);
    for (let j = 0; j < rows; j++) this.pull[j] = 9 - 6.5 * Math.sqrt(j / (rows - 1));

    // The instance frame has the wall at z = 0; the half sits at its standoff.
    this.wallZ = -half.position.z;

    half.updateWorldMatrix(true, false);
    const halfWorld = half.matrixWorld;
    this.halfInv.copy(halfWorld).invert();
    this.updateBounds();
    this.gravity.set(0, -9.81, 0).applyMatrix4(new THREE.Matrix4().extractRotation(halfWorld).invert());
    for (const col of colliders) {
      col.object.updateWorldMatrix(true, false);
      const m = new THREE.Matrix4().copy(col.object.matrixWorld).invert().multiply(halfWorld); // half -> collider
      const inv = m.clone().invert();
      const box = col.box.clone().expandByScalar(THICKNESS);
      // the face whose outward normal points at the wall (-z in the half's frame)
      let wallFace = -1;
      const n = new THREE.Vector3();
      for (let f = 0; f < 6; f++) {
        n.set(0, 0, 0).setComponent(f >> 1, f & 1 ? 1 : -1).transformDirection(inv);
        if (n.z < -0.7) wallFace = f;
      }
      const c: ColBox = { m: m.elements.slice(), inv: inv.elements.slice(), box, reach: box.clone().applyMatrix4(inv), wallFace };
      let moves = false;
      for (let a: THREE.Object3D | null = col.object; a; a = a.parent) if (a.userData.movable) moves = true;
      if (moves) {
        c.reach.expandByScalar(SIDE_MARGIN);
        c.moving = { object: col.object, last: col.object.matrixWorld.clone(), here: c.reach.clone(), side: new Int8Array(cols * rows).fill(-1) };
      }
      this.toCol.push(c);
    }
    // a cloth that starts out dipping into something (a stack drawn back over the
    // headrest) settles out of it when the room opens
    if (this.toCol.some((c) => !c.moving && this.dipsInto(c))) this.awake = true;

    // Grid normals from neighbour differences (much cheaper than computeVertexNormals);
    // match the sign of the generator's normals once.
    const nAttr = mesh.geometry.getAttribute('normal') as THREE.BufferAttribute;
    nAttr.setUsage(THREE.DynamicDrawUsage);
    this.normals = nAttr.array as Float32Array;
    const ref = Array.from(this.normals.slice(0, 3 * layout.cols * 2));
    this.gridNormals();
    let dot = 0;
    for (let i = 0; i < ref.length; i++) dot += ref[i] * this.normals[i];
    if (dot < 0) {
      this.normalSign = -1;
      this.gridNormals();
    }
  }

  get open() {
    return this.to > 0.5;
  }

  /** Draw the half open (1) or closed (0). */
  setOpen(open: boolean) {
    this.from = this.draw;
    this.to = open ? 1 : 0;
    this.t = 0;
    this.awake = true;
    this.still = 0;
  }

  /**
   * Moving capsules this frame (world). Those that reach the cloth push it,
   * and wake it if they moved.
   */
  setTouchers(list: ClothToucher[]) {
    this.touch.length = 0;
    const reach = this.bounds;
    list.forEach((t, i) => {
      const a = t.a.clone().applyMatrix4(this.halfInv), b = t.b.clone().applyMatrix4(this.halfInv);
      const box = new THREE.Box3().setFromPoints([a, b]).expandByScalar(t.r + THICKNESS);
      if (!box.intersectsBox(reach)) {
        this.lastTouch.delete(i);
        return;
      }
      this.touch.push({ a, b, r: t.r + THICKNESS });
      const mid = a.clone().add(b).multiplyScalar(0.5);
      const prev = this.lastTouch.get(i);
      if (!prev || prev.distanceToSquared(mid) > 1e-6) this.wake();
      this.lastTouch.set(i, mid);
    });
  }

  /**
   * Call every frame, before `update`, with the colliders' world matrices current: the
   * colliders that move follow their objects, and one that moved near the cloth wakes it.
   */
  followColliders() {
    for (const c of this.toCol) {
      const mv = c.moving;
      if (!mv) continue;
      const mw = mv.object.matrixWorld;
      if (mw.equals(mv.last)) {
        c.reach.copy(mv.here);
        continue;
      }
      mv.last.copy(mw);
      const m = new THREE.Matrix4().copy(mw).invert().multiply(this.half.matrixWorld);
      const inv = m.clone().invert();
      c.m = m.elements.slice();
      c.inv = inv.elements.slice();
      // where it is now, and everywhere it swept through since the last frame
      const here = c.box.clone().applyMatrix4(inv).expandByScalar(SIDE_MARGIN);
      c.reach.copy(here).union(mv.here);
      mv.here.copy(here);
      if (c.reach.intersectsBox(this.bounds)) this.wake();
    }
  }

  /** Takes hold of the cloth nearest to a world point; returns whether it could. */
  grab(world: THREE.Vector3): boolean {
    const p = world.clone().applyMatrix4(this.halfInv);
    let best = -1, bestD = 0.25 * 0.25;
    for (let k = this.cols; k < this.cols * this.rows; k++) {
      const d = (this.pos[k * 3] - p.x) ** 2 + (this.pos[k * 3 + 1] - p.y) ** 2 + (this.pos[k * 3 + 2] - p.z) ** 2;
      if (d < bestD) {
        bestD = d;
        best = k;
      }
    }
    if (best < 0) return false;
    this.held = best;
    this.heldRest.set(this.pos[best * 3], this.pos[best * 3 + 1], this.pos[best * 3 + 2]);
    this.heldTarget.copy(this.heldRest);
    this.wake();
    return true;
  }

  /** Where the held point should go (world); it can't be pulled far from where it hangs. */
  drag(world: THREE.Vector3) {
    if (this.held < 0) return;
    const p = world.clone().applyMatrix4(this.halfInv);
    const d = p.sub(this.heldRest);
    if (d.length() > 0.45) d.setLength(0.45);
    this.heldTarget.copy(this.heldRest).add(d);
    this.wake();
  }

  release() {
    this.held = -1;
  }

  private wake() {
    this.awake = true;
    this.still = 0;
  }

  private updateBounds() {
    const b = this.bounds.makeEmpty();
    const v = new THREE.Vector3();
    for (let k = 0; k < this.pos.length; k += 3) b.expandByPoint(v.set(this.pos[k], this.pos[k + 1], this.pos[k + 2]));
    b.expandByScalar(0.05);
  }

  /** Advances the cloth; returns true while it is moving. */
  update(dt: number): boolean {
    if (!this.awake) return false;
    dt = Math.min(dt, 1 / 30);
    if (this.t < 1) {
      this.t = Math.min(1, this.t + dt / (DRAW_TIME * Math.max(0.35, Math.abs(this.to - this.from))));
      const e = this.t < 0.5 ? 4 * this.t ** 3 : 1 - (-2 * this.t + 2) ** 3 / 2;
      this.draw = this.from + (this.to - this.from) * e;
      this.layout.placeHooks(this.draw);
      if (this.hooks) this.hooks.geometry.computeBoundingBox();
    }
    this.layout.shapeAt(this.draw, this.target);

    const { pos, prev, target, cons, rest, cols, rows } = this;
    const fullCols = this.layout.cols;
    const h = dt / SUBSTEPS;
    const gx = this.gravity.x * h * h, gy = this.gravity.y * h * h, gz = this.gravity.z * h * h;
    const damp = Math.exp(-DRAG * h);
    for (let s = 0; s < SUBSTEPS; s++) {
      for (let j = 0; j < rows; j++) {
        const k = 1 - Math.exp(-h * this.pull[j]);
        for (let i = 0; i < cols; i++) {
          const p = (j * cols + i) * 3, q = (j * fullCols + 2 * i) * 3;
          if (j === 0) {
            // hooks: follow the rail
            prev[p] = pos[p] = target[q];
            prev[p + 1] = pos[p + 1] = target[q + 1];
            prev[p + 2] = pos[p + 2] = target[q + 2];
            continue;
          }
          if (p === this.held * 3) {
            // in the hand: eases to where it is pulled
            const ht = this.heldTarget;
            prev[p] = pos[p];
            prev[p + 1] = pos[p + 1];
            prev[p + 2] = pos[p + 2];
            pos[p] += (ht.x - pos[p]) * 0.5;
            pos[p + 1] += (ht.y - pos[p + 1]) * 0.5;
            pos[p + 2] += (ht.z - pos[p + 2]) * 0.5;
            continue;
          }
          const vx = (pos[p] - prev[p]) * damp, vy = (pos[p + 1] - prev[p + 1]) * damp, vz = (pos[p + 2] - prev[p + 2]) * damp;
          // the pull towards the folds moves both, so it shifts the cloth without giving it speed
          const px = (target[q] - pos[p]) * k, py = (target[q + 1] - pos[p + 1]) * k, pz = (target[q + 2] - pos[p + 2]) * k;
          prev[p] = pos[p] + px;
          prev[p + 1] = pos[p + 1] + py;
          prev[p + 2] = pos[p + 2] + pz;
          pos[p] = prev[p] + vx + gx;
          pos[p + 1] = prev[p + 1] + vy + gy;
          pos[p + 2] = prev[p + 2] + vz + gz;
        }
      }
      // inextensible links: only pull together when stretched
      for (let it = 0; it < ITERATIONS; it++) {
        for (let c = 0; c < rest.length; c++) {
          const a = cons[c * 2], b = cons[c * 2 + 1];
          const pa = a * 3, pb = b * 3;
          const dx = pos[pb] - pos[pa], dy = pos[pb + 1] - pos[pa + 1], dz = pos[pb + 2] - pos[pa + 2];
          const len2 = dx * dx + dy * dy + dz * dz;
          const r = rest[c];
          if (len2 <= r * r) continue;
          const len = Math.sqrt(len2);
          if (b === this.held) {
            const f = (len - r) / len;
            pos[pa] += dx * f;
            pos[pa + 1] += dy * f;
            pos[pa + 2] += dz * f;
          } else if (a < cols || a === this.held) {
            const f = (len - r) / len;
            pos[pb] -= dx * f;
            pos[pb + 1] -= dy * f;
            pos[pb + 2] -= dz * f;
          } else {
            const f = (0.5 * (len - r)) / len;
            pos[pa] += dx * f;
            pos[pa + 1] += dy * f;
            pos[pa + 2] += dz * f;
            pos[pb] -= dx * f;
            pos[pb + 1] -= dy * f;
            pos[pb + 2] -= dz * f;
          }
        }
      }
      this.attach();
      this.collide();
    }
    // how far it has really moved since it last came to rest (pos - prev also holds the
    // corrections of a cloth at rest): it sleeps after keeping within SLEEP_DRIFT for a
    // while, even when a fold pressed into a corner keeps trembling by a fraction of that
    let moved = 0;
    for (let p = cols * 3; p < pos.length; p++) {
      const d = Math.abs(pos[p] - this.start[p]);
      if (d > moved) moved = d;
    }

    this.writeMesh();
    if (this.held < 0 && this.t >= 1 && moved < SLEEP_DRIFT) this.still += dt;
    else {
      this.still = 0;
      this.start.set(pos);
    }
    this.updateBounds();
    if (this.still > 0.5) this.awake = false;
    return true;
  }

  /** Long-range attachments: no particle may be further from its column's hook than the fabric between them. */
  private attach() {
    const { pos, cols, rows, hang } = this;
    for (let j = 1; j < rows; j++) {
      const r = hang[j];
      for (let i = 0; i < cols; i++) {
        const p = (j * cols + i) * 3, t = i * 3;
        if (p === this.held * 3) continue;
        const dx = pos[p] - pos[t], dy = pos[p + 1] - pos[t + 1], dz = pos[p + 2] - pos[t + 2];
        const len2 = dx * dx + dy * dy + dz * dz;
        if (len2 <= r * r) continue;
        const f = r / Math.sqrt(len2);
        pos[p] = pos[t] + dx * f;
        pos[p + 1] = pos[t + 1] + dy * f;
        pos[p + 2] = pos[t + 2] + dz * f;
      }
    }
  }

  /** Simulated columns go straight in; the ones between follow the tailored fold. */
  private writeMesh() {
    const { pos, out, target, cols, rows } = this;
    const fc = this.layout.cols;
    for (let j = 0; j < rows; j++) {
      for (let i = 0; i < cols; i++) {
        const s = (j * cols + i) * 3, r = (j * fc + 2 * i) * 3;
        out[r] = pos[s];
        out[r + 1] = pos[s + 1];
        out[r + 2] = pos[s + 2];
        if (i + 1 < cols) {
          const s2 = s + 3, r1 = r + 3, r2 = r + 6;
          for (let a = 0; a < 3; a++) out[r1 + a] = 0.5 * (pos[s + a] + pos[s2 + a]) + target[r1 + a] - 0.5 * (target[r + a] + target[r2 + a]);
        }
      }
    }
    const geo = this.mesh.geometry;
    geo.getAttribute('position').needsUpdate = true;
    this.gridNormals();
    geo.getAttribute('normal').needsUpdate = true;
    // picking tests a ray against the box first: it must follow the cloth, or only
    // where the curtain hung at load could be clicked
    geo.computeBoundingBox();
  }

  private gridNormals() {
    const { out: pos, normals: nr } = this;
    const { cols, rows } = this.layout;
    const sg = this.normalSign;
    for (let j = 0; j < rows; j++) {
      const j0 = Math.max(0, j - 1), j1 = Math.min(rows - 1, j + 1);
      for (let i = 0; i < cols; i++) {
        const i0 = Math.max(0, i - 1), i1 = Math.min(cols - 1, i + 1);
        const a = (j * cols + i0) * 3, b = (j * cols + i1) * 3, c = (j0 * cols + i) * 3, d = (j1 * cols + i) * 3;
        const ux = pos[b] - pos[a], uy = pos[b + 1] - pos[a + 1], uz = pos[b + 2] - pos[a + 2];
        const vx = pos[d] - pos[c], vy = pos[d + 1] - pos[c + 1], vz = pos[d + 2] - pos[c + 2];
        const nx = uy * vz - uz * vy, ny = uz * vx - ux * vz, nz = ux * vy - uy * vx;
        const l = (Math.sqrt(nx * nx + ny * ny + nz * nz) || 1) * sg;
        const p = (j * cols + i) * 3;
        nr[p] = nx / l;
        nr[p + 1] = ny / l;
        nr[p + 2] = nz / l;
      }
    }
  }

  /** Whether any of the cloth is inside a collider box. */
  private dipsInto(col: ColBox): boolean {
    const { pos } = this;
    const e = col.m, lo = col.box.min, hi = col.box.max;
    for (let p = this.cols * 3; p < pos.length; p += 3) {
      const x = pos[p], y = pos[p + 1], z = pos[p + 2];
      const cx = e[0] * x + e[4] * y + e[8] * z + e[12];
      const cy = e[1] * x + e[5] * y + e[9] * z + e[13];
      const cz = e[2] * x + e[6] * y + e[10] * z + e[14];
      if (cx > lo.x && cx < hi.x && cy > lo.y && cy < hi.y && cz > lo.z && cz < hi.z) return true;
    }
    return false;
  }

  private collide() {
    const { pos, prev, wallZ } = this;
    const minZ = wallZ + THICKNESS;
    for (let p = this.cols * 3; p < pos.length; p += 3) {
      // moving capsules push it out of their way
      for (const t of this.touch) {
        const abx = t.b.x - t.a.x, aby = t.b.y - t.a.y, abz = t.b.z - t.a.z;
        const ab2 = abx * abx + aby * aby + abz * abz;
        let u = ab2 > 0 ? ((pos[p] - t.a.x) * abx + (pos[p + 1] - t.a.y) * aby + (pos[p + 2] - t.a.z) * abz) / ab2 : 0;
        u = Math.max(0, Math.min(1, u));
        const cx = t.a.x + abx * u, cy = t.a.y + aby * u, cz = t.a.z + abz * u;
        const dx = pos[p] - cx, dy = pos[p + 1] - cy, dz = pos[p + 2] - cz;
        const d2 = dx * dx + dy * dy + dz * dz;
        if (d2 >= t.r * t.r) continue;
        const d = Math.sqrt(d2) || 1e-6;
        const k = (t.r - d) / d;
        pos[p] += dx * k;
        pos[p + 1] += dy * k;
        pos[p + 2] += dz * k;
      }
      if (pos[p + 2] < minZ) {
        pos[p + 2] = minZ;
        // friction against the wall
        prev[p] += (pos[p] - prev[p]) * 0.5;
        prev[p + 1] += (pos[p + 1] - prev[p + 1]) * 0.5;
      }
      for (const col of this.toCol) {
        const R = col.reach;
        const x = pos[p], y = pos[p + 1], z = pos[p + 2];
        if (x < R.min.x || x > R.max.x || y < R.min.y || y > R.max.y || z < R.min.z || z > R.max.z) continue;
        const e = col.m;
        const c = this.cc;
        c[0] = e[0] * x + e[4] * y + e[8] * z + e[12];
        c[1] = e[1] * x + e[5] * y + e[9] * z + e[13];
        c[2] = e[2] * x + e[6] * y + e[10] * z + e[14];
        const lo = col.box.min, hi = col.box.max;
        const inside = c[0] >= lo.x && c[0] <= hi.x && c[1] >= lo.y && c[1] <= hi.y && c[2] >= lo.z && c[2] <= hi.z;
        // a moving box: the face it was last outside of
        const mv = col.moving;
        let side = mv ? mv.side[p / 3] : -1;
        if (!inside) {
          if (!mv) continue;
          // outside: remember the face (the axis it is furthest out along), unless it just
          // went right through the box (a thin door in one frame): then back to where it was
          let out = 0, now = -1;
          for (let k = 0; k < 3; k++) {
            const l = lo.getComponent(k), h = hi.getComponent(k);
            if (c[k] < l && l - c[k] > out) (out = l - c[k]), (now = 2 * k);
            if (c[k] > h && c[k] - h > out) (out = c[k] - h), (now = 2 * k + 1);
          }
          const k = side >> 1, a = (k + 1) % 3, b = (k + 2) % 3;
          const through = side >= 0 && now === (side ^ 1) &&
            c[a] >= lo.getComponent(a) && c[a] <= hi.getComponent(a) && c[b] >= lo.getComponent(b) && c[b] <= hi.getComponent(b);
          if (!through) {
            mv.side[p / 3] = now;
            continue;
          }
        }
        if (side < 0) {
          // push out through the nearest face, never the one facing the wall
          const d = [c[0] - lo.x, hi.x - c[0], c[1] - lo.y, hi.y - c[1], c[2] - lo.z, hi.z - c[2]];
          side = col.wallFace === 0 ? 1 : 0;
          for (let k = side + 1; k < 6; k++) if (k !== col.wallFace && d[k] < d[side]) side = k;
        }
        c[side >> 1] = side & 1 ? hi.getComponent(side >> 1) : lo.getComponent(side >> 1);
        const v = col.inv;
        pos[p] = v[0] * c[0] + v[4] * c[1] + v[8] * c[2] + v[12];
        pos[p + 1] = v[1] * c[0] + v[5] * c[1] + v[9] * c[2] + v[13];
        pos[p + 2] = v[2] * c[0] + v[6] * c[1] + v[10] * c[2] + v[14];
        // friction: lose most of the sliding speed on contact
        prev[p] += (pos[p] - prev[p]) * 0.5;
        prev[p + 1] += (pos[p + 1] - prev[p + 1]) * 0.5;
        prev[p + 2] += (pos[p + 2] - prev[p + 2]) * 0.5;
      }
    }
  }
}
