import * as THREE from 'three';
import type { GLTFParser } from 'three/examples/jsm/loaders/GLTFLoader.js';
import type { RagdollData } from '../physics/ragdoll';

/**
 * The character's clothes as cloth (see human/humangen/drape.py for the data).
 *
 * Each garment has a coarse proxy of nodes, about 2.5 cm apart, stepped as position-based
 * cloth like the curtains (`interaction/cloth.ts`):
 *
 * - Every node is bound to a skin triangle. Skinning that triangle's three vertices (on the
 *   CPU, a few thousand) gives the node's **anchor**, where it would be on a stiff garment,
 *   and the skin's surface under it.
 * - Gravity pulls a node, air drag slows it, and a soft pull draws it back to its anchor
 *   without adding speed (it hangs in the garment's own shape, sagging a little where loose).
 * - It may not wander further than its max distance from the anchor (millimetres at the
 *   collar and waistband, centimetres at a hem), nor go under the skin (the backstop).
 * - Links between nodes are inextensible (only pulled together when stretched), so the
 *   cloth buckles into folds instead of stretching like skin; links two apart resist sharp
 *   creases a little.
 * - Only part of the body's motion carries the cloth along (`CARRY`); the rest it feels as
 *   inertia, so hems and sleeves lag, swing and settle.
 * - A garment that hangs free of some bones (the T-shirt of the legs) is pushed by their
 *   ragdoll capsules instead: a stride lifts the hem.
 *
 * Each node's rotation is fitted to how its neighbours and the skin under it turned (shape
 * matching). The garment meshes follow the nodes on the GPU: each vertex blends up to four
 * nodes (position, rest position, rotation) and adds its small offset from that blended
 * rest point, turned. The nodes go to the shader as a float texture, three texels each
 * (position, rotation, rest position).
 *
 * The cloth sleeps when it and the body under it are still.
 */

/** The cloth proxies in a humangen .glb (`asset.extras.cloth`, accessors in its buffer). */
export interface ClothData {
  /** Each garment's nodes, and the bones whose ragdoll capsules push it. */
  garments: { name: string; start: number; count: number; pushedBy?: string[] }[];
  nodes: number;
  position: Float32Array;
  tri: Uint32Array;
  bary: Float32Array;
  offset: Float32Array;
  maxDistance: Float32Array;
  pull: Float32Array;
  backstop: Float32Array;
  /** 0: anchored by its skin triangle, 1: by skinning with `joints`/`weights` (far from the skin). */
  skinning: Float32Array;
  joints: Uint16Array;
  weights: Float32Array;
  edges: Uint32Array;
  bends: Uint32Array;
}

interface ClothExtras {
  version: number;
  garments: ClothData['garments'];
  nodes: number;
  position: number;
  tri: number;
  bary: number;
  offset: number;
  maxDistance: number;
  pull: number;
  backstop: number;
  skinning: number;
  joints: number;
  weights: number;
  edges: number;
  bends: number;
}

/** Reads the cloth proxies from a loaded .glb; null if it has none. */
export async function clothOf(parser: GLTFParser): Promise<ClothData | null> {
  const c = (parser.json.asset?.extras as { cloth?: ClothExtras } | undefined)?.cloth;
  if (!c || c.version !== 1) return null;
  const get = async (i: number) => ((await parser.getDependency('accessor', i)) as THREE.BufferAttribute).array;
  return {
    garments: c.garments,
    nodes: c.nodes,
    position: (await get(c.position)) as Float32Array,
    tri: (await get(c.tri)) as Uint32Array,
    bary: (await get(c.bary)) as Float32Array,
    offset: (await get(c.offset)) as Float32Array,
    maxDistance: (await get(c.maxDistance)) as Float32Array,
    pull: (await get(c.pull)) as Float32Array,
    backstop: (await get(c.backstop)) as Float32Array,
    skinning: (await get(c.skinning)) as Float32Array,
    joints: (await get(c.joints)) as Uint16Array,
    weights: (await get(c.weights)) as Float32Array,
    edges: (await get(c.edges)) as Uint32Array,
    bends: (await get(c.bends)) as Uint32Array,
  };
}

const SUBSTEPS = 2;
const ITERATIONS = 3;
const GRAVITY = -9.81;
const DRAG = 2.5; // air drag (1/s)
const CARRY = 0.7; // share of the body's motion the cloth simply follows; the rest is inertia
const BEND = 0.3; // stiffness of the links two apart (0..1 per substep)
const PINNED = 0.0025; // nodes this tight just follow their anchor
const TELEPORT = 0.5; // an anchor jumping this far in a frame resets the cloth (respawn)
const SETTLED = 0.006; // m/s: slower than this for half a second (and a still body), it sleeps
const TEX_W = 768; // texels per row of the node texture (3 per node)
const PUSH_GAP = 0.012; // a pushing capsule keeps the cloth this far off (the jeans between)

/** A garment vertex's place: the weighted sum over its nodes of the node plus its turned rest offset. */
const CLOTH_PARS = /* glsl */ `
uniform highp sampler2D clothTex;
uniform mat4 clothToLocal;
attribute vec4 clothNodes;
attribute vec4 clothWeights;
vec4 clothTexel(int i) { return texelFetch(clothTex, ivec2(i % ${TEX_W}, i / ${TEX_W}), 0); }
vec3 clothTurn(vec4 q, vec3 v) { return v + 2.0 * cross(q.xyz, cross(q.xyz, v) + q.w * v); }
`;
// The vertex follows the surface its nodes span: their blended position, plus its small rest
// offset from their blended rest position turned by their blended rotation. (Turning each
// node's own offset to the vertex instead swings centimetre-long levers: where bunched cloth
// gives neighbouring nodes different turns, the mesh tears into spikes.)
const CLOTH_BLEND = /* glsl */ `
  vec3 clothP = vec3(0.0), clothR = vec3(0.0);
  vec4 clothQ = vec4(0.0), clothQ0 = vec4(0.0);
  for (int c = 0; c < 4; c++) {
    float w = clothWeights[c];
    if (w <= 0.0) continue;
    int n = 3 * int(clothNodes[c] + 0.5);
    vec4 q = clothTexel(n + 1);
    if (c == 0) clothQ0 = q;
    clothQ += w * (dot(q, clothQ0) < 0.0 ? -q : q);
    clothP += w * clothTexel(n).xyz;
    clothR += w * clothTexel(n + 2).xyz;
  }
  clothQ = normalize(clothQ);
`;
const CLOTH_POSITION = /* glsl */ `
{
${CLOTH_BLEND}
  transformed = (clothToLocal * vec4(clothP + clothTurn(clothQ, position - clothR), 1.0)).xyz;
}
`;
const CLOTH_NORMAL = /* glsl */ `
{
${CLOTH_BLEND}
  objectNormal = normalize(mat3(clothToLocal) * clothTurn(clothQ, normal));
}
`;

/** Makes a material place its vertices from the cloth nodes instead of skinning them. */
function clothShader(mat: THREE.Material, uniforms: { clothTex: { value: THREE.Texture }; clothToLocal: { value: THREE.Matrix4 } }, normals: boolean) {
  const prev = mat.onBeforeCompile;
  mat.onBeforeCompile = (shader, renderer) => {
    prev?.call(mat, shader, renderer);
    Object.assign(shader.uniforms, uniforms);
    shader.vertexShader = shader.vertexShader
      .replace('#include <common>', `#include <common>\n${CLOTH_PARS}`)
      .replace('#include <skinning_vertex>', CLOTH_POSITION);
    if (normals) shader.vertexShader = shader.vertexShader.replace('#include <skinnormal_vertex>', CLOTH_NORMAL);
  };
  const key = mat.customProgramCacheKey.bind(mat);
  mat.customProgramCacheKey = () => `${key()}|cloth`;
  mat.needsUpdate = true;
}

export class Garments {
  private body: THREE.SkinnedMesh;
  private meshes: THREE.SkinnedMesh[] = [];
  private n: number;
  // skinning the body vertices the nodes are bound to
  private used: Uint32Array; // body vertex indices
  private usedRest: Float32Array;
  private usedJoints: Uint16Array;
  private usedWeights: Float32Array;
  private skinned: Float32Array;
  private slot = new Map<number, number>(); // body vertex -> index in `used`
  private triSlot: Uint32Array; // per node, its triangle's three slots
  private boneMats: Float32Array;
  // per node
  private anchor: Float32Array;
  private lastAnchor: Float32Array;
  private onSkin: Float32Array;
  private skinNormal: Float32Array;
  private pos: Float32Array;
  private prev: Float32Array;
  private start: Float32Array; // pos at the start of the step, to tell real motion
  private inv: Float32Array; // 1 free, 0 pinned to its anchor
  private quat: Float32Array;
  private restNormal: Float32Array;
  private nbrStart: Uint32Array;
  private nbr: Uint32Array;
  private edgeRest: Float32Array;
  private bendRest: Float32Array;
  private tex: THREE.DataTexture;
  private texData: Float32Array;
  private uniforms: { clothTex: { value: THREE.Texture }; clothToLocal: { value: THREE.Matrix4 } };
  private fresh = true;
  private still = 0;
  /** Per garment, the ragdoll parts (capsules) that push it. */
  private pushers: { start: number; end: number; parts: number[] }[] = [];
  private capsules: Float32Array = new Float32Array(0); // per part: a, b (world), r
  awake = true;
  /** Where a ragdoll part's body is (the physics), for the capsules that push the cloth. */
  partPose?: (part: number, p: THREE.Vector3, q: THREE.Quaternion) => boolean;

  constructor(
    root: THREE.Object3D,
    readonly data: ClothData,
    private ragdoll?: RagdollData,
  ) {
    const meshes: THREE.SkinnedMesh[] = [];
    root.traverse((o) => {
      const m = o as THREE.SkinnedMesh;
      if (m.isSkinnedMesh) meshes.push(m);
    });
    const names = new Set(data.garments.map((g) => g.name));
    const body = meshes.find((m) => (m.material as THREE.Material).name === 'skin');
    if (!body) throw new Error('garments: no skin mesh');
    this.body = body;
    this.meshes = meshes.filter((m) => names.has((m.material as THREE.Material).name));
    const n = (this.n = data.nodes);

    // the body vertices the nodes hang on
    const used: number[] = [];
    this.triSlot = new Uint32Array(n * 3);
    for (let k = 0; k < n * 3; k++) {
      const v = data.tri[k];
      let s = this.slot.get(v);
      if (s === undefined) {
        s = used.length;
        this.slot.set(v, s);
        used.push(v);
      }
      this.triSlot[k] = s;
    }
    this.used = Uint32Array.from(used);
    const geo = body.geometry;
    const P = geo.getAttribute('position') as THREE.BufferAttribute;
    const J = geo.getAttribute('skinIndex') as THREE.BufferAttribute;
    const W = geo.getAttribute('skinWeight') as THREE.BufferAttribute;
    const u = used.length;
    this.usedRest = new Float32Array(u * 3);
    this.usedJoints = new Uint16Array(u * 4);
    this.usedWeights = new Float32Array(u * 4);
    used.forEach((v, s) => {
      this.usedRest.set([P.getX(v), P.getY(v), P.getZ(v)], s * 3);
      this.usedJoints.set([J.getX(v), J.getY(v), J.getZ(v), J.getW(v)], s * 4);
      this.usedWeights.set([W.getX(v), W.getY(v), W.getZ(v), W.getW(v)], s * 4);
    });
    this.skinned = new Float32Array(u * 3);
    this.boneMats = new Float32Array(body.skeleton.bones.length * 16);

    this.anchor = new Float32Array(n * 3);
    this.lastAnchor = new Float32Array(n * 3);
    this.onSkin = new Float32Array(n * 3);
    this.skinNormal = new Float32Array(n * 3);
    this.pos = new Float32Array(n * 3);
    this.prev = new Float32Array(n * 3);
    this.start = new Float32Array(n * 3);
    this.inv = new Float32Array(n);
    for (let i = 0; i < n; i++) this.inv[i] = data.maxDistance[i] <= PINNED ? 0 : 1;
    this.quat = new Float32Array(n * 4);
    for (let i = 0; i < n; i++) this.quat[i * 4 + 3] = 1;

    // rest: the skin's normal under each node, link lengths, neighbours for shape matching
    this.restNormal = new Float32Array(n * 3);
    this.frames(this.usedRest, this.restNormal, null, null);
    const rp = data.position;
    const len = (a: number, b: number) => Math.hypot(rp[a * 3] - rp[b * 3], rp[a * 3 + 1] - rp[b * 3 + 1], rp[a * 3 + 2] - rp[b * 3 + 2]);
    this.edgeRest = new Float32Array(data.edges.length / 2);
    for (let c = 0; c < this.edgeRest.length; c++) this.edgeRest[c] = len(data.edges[c * 2], data.edges[c * 2 + 1]);
    this.bendRest = new Float32Array(data.bends.length / 2);
    for (let c = 0; c < this.bendRest.length; c++) this.bendRest[c] = len(data.bends[c * 2], data.bends[c * 2 + 1]);
    const lists: number[][] = Array.from({ length: n }, () => []);
    for (let c = 0; c < data.edges.length; c += 2) {
      lists[data.edges[c]].push(data.edges[c + 1]);
      lists[data.edges[c + 1]].push(data.edges[c]);
    }
    this.nbrStart = new Uint32Array(n + 1);
    lists.forEach((l, i) => (this.nbrStart[i + 1] = this.nbrStart[i] + l.length));
    this.nbr = Uint32Array.from(lists.flat());

    // the capsules that push each garment
    if (ragdoll) {
      const name = (b: string) => THREE.PropertyBinding.sanitizeNodeName(b);
      for (const g of data.garments) {
        const want = new Set((g.pushedBy ?? []).map(name));
        const parts = ragdoll.parts.flatMap((p, i) => (want.has(name(p.bones[0])) && p.shape.type === 'capsule' ? [i] : []));
        if (parts.length) this.pushers.push({ start: g.start, end: g.start + g.count, parts });
      }
      this.capsules = new Float32Array(ragdoll.parts.length * 7);
    }

    // the nodes' texture, and the garment materials reading it
    const rows = Math.ceil((n * 3) / TEX_W);
    this.texData = new Float32Array(TEX_W * rows * 4);
    this.tex = new THREE.DataTexture(this.texData, TEX_W, rows, THREE.RGBAFormat, THREE.FloatType);
    this.tex.magFilter = this.tex.minFilter = THREE.NearestFilter;
    this.uniforms = { clothTex: { value: this.tex }, clothToLocal: { value: new THREE.Matrix4() } };
    for (const m of this.meshes) {
      const g = m.geometry;
      const nodes = g.getAttribute('_cloth_nodes');
      const weights = g.getAttribute('_cloth_weights');
      if (!nodes || !weights) throw new Error('garments: the mesh has no _CLOTH_NODES / _CLOTH_WEIGHTS');
      g.setAttribute('clothNodes', nodes);
      g.setAttribute('clothWeights', weights);
      clothShader(m.material as THREE.Material, this.uniforms, true);
      const depth = new THREE.MeshDepthMaterial({ depthPacking: THREE.RGBADepthPacking });
      clothShader(depth, this.uniforms, false);
      m.customDepthMaterial = depth;
      const distance = new THREE.MeshDistanceMaterial();
      clothShader(distance, this.uniforms, false);
      m.customDistanceMaterial = distance;
    }
  }

  /** Lets it move again (the body under it moved). */
  wake() {
    this.awake = true;
    this.still = 0;
  }

  /** Back to hanging still in the garment's shape, wherever the body is now. */
  reset() {
    this.fresh = true;
    this.wake();
  }

  /** Skins the bound body vertices with the skeleton as it is now (world space). */
  private skinBody() {
    const body = this.body;
    const sk = body.skeleton;
    const m = new THREE.Matrix4();
    const pre = new THREE.Matrix4().multiplyMatrices(body.matrixWorld, body.bindMatrixInverse);
    for (let b = 0; b < sk.bones.length; b++) {
      m.multiplyMatrices(sk.bones[b].matrixWorld, sk.boneInverses[b]).premultiply(pre).multiply(body.bindMatrix);
      this.boneMats.set(m.elements, b * 16);
    }
    const { usedRest: r, usedJoints: J, usedWeights: W, skinned: out, boneMats: M } = this;
    for (let s = 0; s < this.used.length; s++) {
      const x = r[s * 3], y = r[s * 3 + 1], z = r[s * 3 + 2];
      let ox = 0, oy = 0, oz = 0;
      for (let c = 0; c < 4; c++) {
        const w = W[s * 4 + c];
        if (w === 0) continue;
        const e = J[s * 4 + c] * 16;
        ox += w * (M[e] * x + M[e + 4] * y + M[e + 8] * z + M[e + 12]);
        oy += w * (M[e + 1] * x + M[e + 5] * y + M[e + 9] * z + M[e + 13]);
        oz += w * (M[e + 2] * x + M[e + 6] * y + M[e + 10] * z + M[e + 14]);
      }
      out[s * 3] = ox;
      out[s * 3 + 1] = oy;
      out[s * 3 + 2] = oz;
    }
  }

  /**
   * From body vertex positions (`v`, per used slot): each node's skin normal, and if asked
   * its point on the skin and its anchor (that point plus its offset in the triangle's frame).
   */
  private frames(v: Float32Array, normal: Float32Array, onSkin: Float32Array | null, anchor: Float32Array | null) {
    const { triSlot, data } = this;
    const { bary, offset } = data;
    for (let i = 0; i < this.n; i++) {
      const a = triSlot[i * 3] * 3, b = triSlot[i * 3 + 1] * 3, c = triSlot[i * 3 + 2] * 3;
      const abx = v[b] - v[a], aby = v[b + 1] - v[a + 1], abz = v[b + 2] - v[a + 2];
      const acx = v[c] - v[a], acy = v[c + 1] - v[a + 1], acz = v[c + 2] - v[a + 2];
      let nx = aby * acz - abz * acy, ny = abz * acx - abx * acz, nz = abx * acy - aby * acx;
      const nl = Math.hypot(nx, ny, nz) || 1;
      nx /= nl;
      ny /= nl;
      nz /= nl;
      normal[i * 3] = nx;
      normal[i * 3 + 1] = ny;
      normal[i * 3 + 2] = nz;
      if (!onSkin || !anchor) continue;
      const tl = Math.hypot(abx, aby, abz) || 1;
      const tx = abx / tl, ty = aby / tl, tz = abz / tl;
      const sx = ny * tz - nz * ty, sy = nz * tx - nx * tz, sz = nx * ty - ny * tx;
      const u0 = bary[i * 3], u1 = bary[i * 3 + 1], u2 = bary[i * 3 + 2];
      const px = u0 * v[a] + u1 * v[b] + u2 * v[c];
      const py = u0 * v[a + 1] + u1 * v[b + 1] + u2 * v[c + 1];
      const pz = u0 * v[a + 2] + u1 * v[b + 2] + u2 * v[c + 2];
      onSkin[i * 3] = px;
      onSkin[i * 3 + 1] = py;
      onSkin[i * 3 + 2] = pz;
      const o0 = offset[i * 3], o1 = offset[i * 3 + 1], o2 = offset[i * 3 + 2];
      anchor[i * 3] = px + tx * o0 + sx * o1 + nx * o2;
      anchor[i * 3 + 1] = py + ty * o0 + sy * o1 + ny * o2;
      anchor[i * 3 + 2] = pz + tz * o0 + sz * o1 + nz * o2;
    }
  }

  /** The pushing parts' capsules in the world now; false if there are none. */
  private placeCapsules(): boolean {
    if (!this.pushers.length || !this.ragdoll || !this.partPose) return false;
    const p = new THREE.Vector3(), q = new THREE.Quaternion(), v = new THREE.Vector3();
    const c = this.capsules;
    for (const g of this.pushers) {
      for (const i of g.parts) {
        const s = this.ragdoll.parts[i].shape;
        if (s.type !== 'capsule' || !this.partPose(i, p, q)) return false;
        v.fromArray(s.a).applyQuaternion(q).add(p).toArray(c, i * 7);
        v.fromArray(s.b).applyQuaternion(q).add(p).toArray(c, i * 7 + 3);
        c[i * 7 + 6] = s.r + PUSH_GAP;
      }
    }
    return true;
  }

  /** Pushes each garment's nodes out of the capsules that push it. */
  private push() {
    const { pos, inv, capsules: c } = this;
    for (const g of this.pushers) {
      for (const k of g.parts) {
        const o = k * 7;
        const ax = c[o], ay = c[o + 1], az = c[o + 2];
        const bx = c[o + 3] - ax, by = c[o + 4] - ay, bz = c[o + 5] - az;
        const r = c[o + 6], bb = bx * bx + by * by + bz * bz || 1;
        for (let i = g.start; i < g.end; i++) {
          if (inv[i] === 0) continue;
          const p = i * 3;
          const px = pos[p] - ax, py = pos[p + 1] - ay, pz = pos[p + 2] - az;
          const t = Math.min(1, Math.max(0, (px * bx + py * by + pz * bz) / bb));
          const dx = px - bx * t, dy = py - by * t, dz = pz - bz * t;
          const d2 = dx * dx + dy * dy + dz * dz;
          if (d2 >= r * r || d2 < 1e-12) continue;
          const d = Math.sqrt(d2), g2 = (r - d) / d;
          pos[p] += dx * g2;
          pos[p + 1] += dy * g2;
          pos[p + 2] += dz * g2;
        }
      }
    }
  }

  /** Nodes far from the skin: anchored (partly) by skinning their rest position instead. */
  private skinAnchors() {
    const { anchor, boneMats: M, n } = this;
    const { skinning, joints: J, weights: W, position: r } = this.data;
    for (let i = 0; i < n; i++) {
      const s = skinning[i];
      if (s <= 0) continue;
      const x = r[i * 3], y = r[i * 3 + 1], z = r[i * 3 + 2];
      let ox = 0, oy = 0, oz = 0;
      for (let c = 0; c < 4; c++) {
        const w = W[i * 4 + c];
        if (w === 0) continue;
        const e = J[i * 4 + c] * 16;
        ox += w * (M[e] * x + M[e + 4] * y + M[e + 8] * z + M[e + 12]);
        oy += w * (M[e + 1] * x + M[e + 5] * y + M[e + 9] * z + M[e + 13]);
        oz += w * (M[e + 2] * x + M[e + 6] * y + M[e + 10] * z + M[e + 14]);
      }
      const p = i * 3;
      anchor[p] += (ox - anchor[p]) * s;
      anchor[p + 1] += (oy - anchor[p + 1]) * s;
      anchor[p + 2] += (oz - anchor[p + 2]) * s;
    }
  }

  /** Steps the cloth after the skeleton has been posed; returns true while it moves. */
  update(dt: number): boolean {
    if (!this.awake) return false;
    dt = Math.min(dt, 1 / 30);
    this.skinBody();
    const { anchor, lastAnchor, pos, prev, n } = this;
    lastAnchor.set(anchor);
    this.frames(this.skinned, this.skinNormal, this.onSkin, anchor);
    this.skinAnchors();

    let bodyMoved = 0;
    for (let k = 0; k < n * 3; k++) {
      const d = Math.abs(anchor[k] - lastAnchor[k]);
      if (d > bodyMoved) bodyMoved = d;
    }
    if (this.fresh || bodyMoved > TELEPORT) {
      pos.set(anchor);
      prev.set(anchor);
      for (let i = 0; i < n; i++) this.quat.set([0, 0, 0, 1], i * 4);
      this.fresh = false;
      this.fitRotations(12);
      this.upload();
      this.still = 0;
      return true;
    }

    // the body carries the cloth part of the way; the rest is felt as inertia
    for (let k = 0; k < n * 3; k++) {
      const d = (anchor[k] - lastAnchor[k]) * CARRY;
      pos[k] += d;
      prev[k] += d;
    }
    const start = this.start;
    start.set(pos);

    const pushing = this.placeCapsules();
    const h = dt / SUBSTEPS;
    for (let s = 0; s < SUBSTEPS; s++) {
      const f = (s + 1) / SUBSTEPS; // the anchors part way through the frame
      this.integrate(h, f);
      this.solveBends();
      for (let it = 0; it < ITERATIONS; it++) {
        this.solveEdges();
        this.limit(f);
        if (pushing) this.push();
      }
    }

    // how far the cloth really moved, apart from being carried
    let moved = 0;
    for (let k = 0; k < n * 3; k++) {
      const d = Math.abs(pos[k] - start[k]);
      if (d > moved) moved = d;
    }
    this.fitRotations(1); // warm-started from the last frame's
    this.upload();
    if (bodyMoved < 1e-5 && moved < SETTLED * dt) this.still += dt;
    else this.still = 0;
    if (this.still > 0.5) this.awake = false;
    return true;
  }

  /** Gravity, drag, and the pull back to the anchors (at fraction f of the frame). */
  private integrate(h: number, f: number) {
    const { anchor, lastAnchor, pos, prev, inv, n } = this;
    const pull = this.data.pull;
    const gy = GRAVITY * h * h;
    const damp = Math.exp(-DRAG * h);
    for (let i = 0; i < n; i++) {
      const p = i * 3;
      const ax = lastAnchor[p] + (anchor[p] - lastAnchor[p]) * f;
      const ay = lastAnchor[p + 1] + (anchor[p + 1] - lastAnchor[p + 1]) * f;
      const az = lastAnchor[p + 2] + (anchor[p + 2] - lastAnchor[p + 2]) * f;
      if (inv[i] === 0) {
        prev[p] = pos[p] = ax;
        prev[p + 1] = pos[p + 1] = ay;
        prev[p + 2] = pos[p + 2] = az;
        continue;
      }
      const vx = (pos[p] - prev[p]) * damp, vy = (pos[p + 1] - prev[p + 1]) * damp, vz = (pos[p + 2] - prev[p + 2]) * damp;
      // the pull back to the anchor moves both, so it shifts the cloth without giving it speed
      const k = 1 - Math.exp(-h * pull[i]);
      prev[p] = pos[p] + (ax - pos[p]) * k;
      prev[p + 1] = pos[p + 1] + (ay - pos[p + 1]) * k;
      prev[p + 2] = pos[p + 2] + (az - pos[p + 2]) * k;
      pos[p] = prev[p] + vx;
      pos[p + 1] = prev[p + 1] + vy + gy;
      pos[p + 2] = prev[p + 2] + vz;
    }
  }

  /** Inextensible links: only pulled together when stretched. */
  private solveEdges() {
    const { pos, inv, edgeRest } = this;
    const edges = this.data.edges;
    for (let c = 0; c < edgeRest.length; c++) {
      const a = edges[c * 2], b = edges[c * 2 + 1];
      const wa = inv[a], wb = inv[b], w = wa + wb;
      if (w === 0) continue;
      const pa = a * 3, pb = b * 3;
      const dx = pos[pb] - pos[pa], dy = pos[pb + 1] - pos[pa + 1], dz = pos[pb + 2] - pos[pa + 2];
      const l2 = dx * dx + dy * dy + dz * dz, r = edgeRest[c];
      if (l2 <= r * r) continue;
      const l = Math.sqrt(l2);
      const g = (l - r) / (l * w);
      pos[pa] += dx * g * wa;
      pos[pa + 1] += dy * g * wa;
      pos[pa + 2] += dz * g * wa;
      pos[pb] -= dx * g * wb;
      pos[pb + 1] -= dy * g * wb;
      pos[pb + 2] -= dz * g * wb;
    }
  }

  /** Links two apart: soft both ways, so creases stay rounded. */
  private solveBends() {
    const { pos, inv, bendRest } = this;
    const bends = this.data.bends;
    for (let c = 0; c < bendRest.length; c++) {
      const a = bends[c * 2], b = bends[c * 2 + 1];
      const wa = inv[a], wb = inv[b], w = wa + wb;
      if (w === 0) continue;
      const pa = a * 3, pb = b * 3;
      const dx = pos[pb] - pos[pa], dy = pos[pb + 1] - pos[pa + 1], dz = pos[pb + 2] - pos[pa + 2];
      const l = Math.sqrt(dx * dx + dy * dy + dz * dz) || 1;
      const g = (BEND * (l - bendRest[c])) / (l * w);
      pos[pa] += dx * g * wa;
      pos[pa + 1] += dy * g * wa;
      pos[pa + 2] += dz * g * wa;
      pos[pb] -= dx * g * wb;
      pos[pb + 1] -= dy * g * wb;
      pos[pb + 2] -= dz * g * wb;
    }
  }

  /** Within reach of the anchor (at fraction f of the frame), and never under the skin. */
  private limit(f: number) {
    const { anchor, lastAnchor, pos, inv, onSkin, skinNormal, n } = this;
    const { maxDistance, backstop } = this.data;
    for (let i = 0; i < n; i++) {
      if (inv[i] === 0) continue;
      const p = i * 3;
      const ax = lastAnchor[p] + (anchor[p] - lastAnchor[p]) * f;
      const ay = lastAnchor[p + 1] + (anchor[p + 1] - lastAnchor[p + 1]) * f;
      const az = lastAnchor[p + 2] + (anchor[p + 2] - lastAnchor[p + 2]) * f;
      const dx = pos[p] - ax, dy = pos[p + 1] - ay, dz = pos[p + 2] - az;
      const m = maxDistance[i], l2 = dx * dx + dy * dy + dz * dz;
      if (l2 > m * m) {
        const g = m / Math.sqrt(l2);
        pos[p] = ax + dx * g;
        pos[p + 1] = ay + dy * g;
        pos[p + 2] = az + dz * g;
      }
      const nx = skinNormal[p], ny = skinNormal[p + 1], nz = skinNormal[p + 2];
      const under = backstop[i] - ((pos[p] - onSkin[p]) * nx + (pos[p + 1] - onSkin[p + 1]) * ny + (pos[p + 2] - onSkin[p + 2]) * nz);
      if (under > 0) {
        pos[p] += nx * under;
        pos[p + 1] += ny * under;
        pos[p + 2] += nz * under;
      }
    }
  }

  /**
   * Each node's rotation since rest: the one that best turns its links to its neighbours, and
   * the skin's normal under it, into where they are now (Müller et al. 2016, warm-started).
   */
  private fitRotations(iterations: number) {
    const { pos, quat, nbr, nbrStart, restNormal, skinNormal, n } = this;
    const rp = this.data.position;
    const A = new Float64Array(9);
    for (let i = 0; i < n; i++) {
      A.fill(0);
      const p = i * 3;
      let scale = 0;
      for (let k = nbrStart[i]; k < nbrStart[i + 1]; k++) {
        const j = nbr[k] * 3;
        const cx = pos[j] - pos[p], cy = pos[j + 1] - pos[p + 1], cz = pos[j + 2] - pos[p + 2];
        const rx = rp[j] - rp[p], ry = rp[j + 1] - rp[p + 1], rz = rp[j + 2] - rp[p + 2];
        // A = sum cur * rest^T (row-major)
        A[0] += cx * rx; A[1] += cx * ry; A[2] += cx * rz;
        A[3] += cy * rx; A[4] += cy * ry; A[5] += cy * rz;
        A[6] += cz * rx; A[7] += cz * ry; A[8] += cz * rz;
        scale += rx * rx + ry * ry + rz * rz;
      }
      // the skin's normal fixes the turn out of the cloth's plane
      const s = Math.max(scale, 1e-4) * 0.5;
      const cx = skinNormal[p], cy = skinNormal[p + 1], cz = skinNormal[p + 2];
      const rx = restNormal[p], ry = restNormal[p + 1], rz = restNormal[p + 2];
      A[0] += s * cx * rx; A[1] += s * cx * ry; A[2] += s * cx * rz;
      A[3] += s * cy * rx; A[4] += s * cy * ry; A[5] += s * cy * rz;
      A[6] += s * cz * rx; A[7] += s * cz * ry; A[8] += s * cz * rz;

      const q = i * 4;
      let qx = quat[q], qy = quat[q + 1], qz = quat[q + 2], qw = quat[q + 3];
      for (let it = 0; it < iterations; it++) {
        // R from q (columns r0, r1, r2)
        const xx = qx * qx, yy = qy * qy, zz = qz * qz, xy = qx * qy, xz = qx * qz, yz = qy * qz, wx = qw * qx, wy = qw * qy, wz = qw * qz;
        const r00 = 1 - 2 * (yy + zz), r10 = 2 * (xy + wz), r20 = 2 * (xz - wy);
        const r01 = 2 * (xy - wz), r11 = 1 - 2 * (xx + zz), r21 = 2 * (yz + wx);
        const r02 = 2 * (xz + wy), r12 = 2 * (yz - wx), r22 = 1 - 2 * (xx + yy);
        // omega = sum_c r_c x a_c / |sum_c r_c . a_c|
        const a0x = A[0], a0y = A[3], a0z = A[6], a1x = A[1], a1y = A[4], a1z = A[7], a2x = A[2], a2y = A[5], a2z = A[8];
        const ox = r10 * a0z - r20 * a0y + (r11 * a1z - r21 * a1y) + (r12 * a2z - r22 * a2y);
        const oy = r20 * a0x - r00 * a0z + (r21 * a1x - r01 * a1z) + (r22 * a2x - r02 * a2z);
        const oz = r00 * a0y - r10 * a0x + (r01 * a1y - r11 * a1x) + (r02 * a2y - r12 * a2x);
        const dot = Math.abs(r00 * a0x + r10 * a0y + r20 * a0z + r01 * a1x + r11 * a1y + r21 * a1z + r02 * a2x + r12 * a2y + r22 * a2z) + 1e-9;
        const wxv = ox / dot, wyv = oy / dot, wzv = oz / dot;
        const angle = Math.hypot(wxv, wyv, wzv);
        if (angle < 1e-7) break;
        const h = Math.sin(angle / 2) / angle, c = Math.cos(angle / 2);
        const dx = wxv * h, dy = wyv * h, dz = wzv * h;
        // q = dq * q
        const nx = c * qx + dx * qw + dy * qz - dz * qy;
        const ny = c * qy - dx * qz + dy * qw + dz * qx;
        const nz = c * qz + dx * qy - dy * qx + dz * qw;
        const nw = c * qw - dx * qx - dy * qy - dz * qz;
        const l = Math.hypot(nx, ny, nz, nw) || 1;
        qx = nx / l;
        qy = ny / l;
        qz = nz / l;
        qw = nw / l;
      }
      quat[q] = qx;
      quat[q + 1] = qy;
      quat[q + 2] = qz;
      quat[q + 3] = qw;
    }
  }

  /** The nodes to the GPU: position, rotation, rest position. */
  private upload() {
    const { pos, quat, texData: t, n } = this;
    const rp = this.data.position;
    for (let i = 0; i < n; i++) {
      const o = i * 12;
      t[o] = pos[i * 3];
      t[o + 1] = pos[i * 3 + 1];
      t[o + 2] = pos[i * 3 + 2];
      t[o + 4] = quat[i * 4];
      t[o + 5] = quat[i * 4 + 1];
      t[o + 6] = quat[i * 4 + 2];
      t[o + 7] = quat[i * 4 + 3];
      t[o + 8] = rp[i * 3];
      t[o + 9] = rp[i * 3 + 1];
      t[o + 10] = rp[i * 3 + 2];
    }
    this.tex.needsUpdate = true;
    // the meshes' own frame (the character's scene stays at the origin, but be exact)
    const m = this.meshes[0];
    if (m) this.uniforms.clothToLocal.value.copy(m.matrixWorld).invert();
  }
}
