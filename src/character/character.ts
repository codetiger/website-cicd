import * as THREE from 'three';
import { GLTFLoader } from 'three/examples/jsm/loaders/GLTFLoader.js';
import type { Interactions } from '../interaction/interactions';
import type { Physics } from '../physics/physics';
import { ragdollOf, type RagdollData } from '../physics/ragdoll';
import type { Viewer } from '../viewer/viewer';
import { BehaviourController, type BehaviourMotions } from './controller';
import { Face } from './face';
import { clothOf, Garments } from './garment';
import { motionsFor, type MotionsFile } from './motion';
import { Personality } from './personality';
import { PoseSpace, STAND } from './pose';
import { Voice } from './voice';
import { findPath } from './walk';

/**
 * The character's mesh, posed by its ragdoll. A `humangen` .glb (Mixamo skeleton) with the
 * ragdoll in `asset.extras.ragdoll`: each part's lead bone follows its body, the part's
 * other bones (fingers, the second spine bone, the head on the neck) keep their rest pose
 * relative to it.
 */
export class CharacterView {
  readonly root: THREE.Object3D;
  readonly data: RagdollData;
  /** Every bone, parents first. */
  private bones: THREE.Bone[] = [];
  /** Per bone: the ragdoll part it leads, or -1. */
  private lead: number[] = [];
  /** Per bone: its parent's index in `bones`, or -1. */
  private parent: number[] = [];
  /** Per bone: rest rotation in the character's frame, and rest transform relative to its parent. */
  private restRot: THREE.Quaternion[] = [];
  private restLocal: THREE.Matrix4[] = [];
  private world: THREE.Matrix4[] = [];
  /** The head part, and the eyes' centre in its body's frame (from the mesh's eye vertices at rest). */
  readonly head: number;
  readonly eyeOffset = new THREE.Vector3();
  /** Its clothes as cloth, if the .glb has cloth proxies (otherwise they are skinned). */
  garments: Garments | null = null;
  /** Shared world-space bounding sphere centered on the pelvis so Three.js can frustum-cull the character. */
  private bounds = new THREE.Sphere(new THREE.Vector3(0, 1, 0), 1.35);
  private pelvis: number;

  constructor(scene: THREE.Object3D, data: RagdollData) {
    this.root = scene;
    this.data = data;
    scene.updateMatrixWorld(true);
    const name = (n: string) => THREE.PropertyBinding.sanitizeNodeName(n); // as GLTFLoader names nodes ("mixamorigHips")
    const partOf = new Map(data.parts.map((p, i) => [name(p.bones[0]), i]));
    scene.traverse((o) => {
      if ((o as THREE.Bone).isBone) {
        const i = this.bones.length;
        this.bones.push(o as THREE.Bone);
        this.parent.push(this.bones.indexOf(o.parent as THREE.Bone));
        this.lead.push(partOf.get(o.name) ?? -1);
        this.restRot.push(o.getWorldQuaternion(new THREE.Quaternion()));
        this.restLocal.push(o.matrix.clone());
        this.world.push(new THREE.Matrix4());
        if (this.parent[i] < 0 && this.lead[i] < 0) throw new Error(`character: root bone ${o.name} leads no ragdoll part`);
      }
      const mesh = o as THREE.SkinnedMesh;
      if (mesh.isMesh) {
        mesh.castShadow = mesh.receiveShadow = true;
        mesh.frustumCulled = true;
        if (mesh.isSkinnedMesh) mesh.boundingSphere = this.bounds;
        for (const m of [mesh.material].flat()) {
          if (m.side === THREE.DoubleSide) m.side = THREE.FrontSide;
        }
      }
    });
    const found = new Set(this.lead);
    data.parts.forEach((p, i) => {
      if (!found.has(i)) throw new Error(`character: no bone ${p.bones[0]} for ragdoll part ${p.name}`);
    });
    // the eyes: the middle of the vertices the eye material draws (the body sits at its lead bone's head, unrotated at rest)
    this.pelvis = Math.max(0, data.parts.findIndex((p) => p.name === 'pelvis'));
    this.head = data.parts.findIndex((p) => p.name === 'head');
    let eye: THREE.Mesh | undefined;
    scene.traverse((o) => {
      const m = o as THREE.Mesh;
      if (m.isMesh && (m.material as THREE.Material).name === 'eye') eye = m;
    });
    const at = new THREE.Vector3(...data.parts[this.head].position);
    if (eye?.geometry.index) {
      const pos = eye.geometry.attributes.position, idx = eye.geometry.index, box = new THREE.Box3(), v = new THREE.Vector3();
      for (let i = 0; i < idx.count; i++) box.expandByPoint(v.fromBufferAttribute(pos, idx.getX(i)));
      box.getCenter(this.eyeOffset).sub(at);
    } else this.eyeOffset.set(0, 0.15, 0.09);
  }

  /** Poses the bones from the ragdoll's bodies. */
  update(physics: Physics) {
    for (let i = 0; i < this.bones.length; i++) {
      const w = this.world[i], parent = this.parent[i];
      if (this.lead[i] >= 0) {
        // the body sits at the bone's head, unrotated at rest: bone = body * rest rotation
        if (!physics.characterPose(this.lead[i], _p, _q)) return;
        if (this.lead[i] === this.pelvis) this.bounds.center.copy(_p);
        w.compose(_p, _q.multiply(this.restRot[i]), _one);
        // the root's parent is the glTF scene, kept at the world's origin
        _local.copy(w);
        if (parent >= 0) _local.premultiply(_inv.copy(this.world[parent]).invert());
        _local.decompose(this.bones[i].position, this.bones[i].quaternion, this.bones[i].scale);
      } else {
        // Non-lead bones keep their constant restLocal relative to their parent.
        w.multiplyMatrices(this.world[parent], this.restLocal[i]);
      }
    }
    this.root.updateMatrixWorld(true);
  }
}

const _p = new THREE.Vector3();
const _q = new THREE.Quaternion();
const _one = new THREE.Vector3(1, 1, 1);
const _inv = new THREE.Matrix4();
const _local = new THREE.Matrix4();

const DEFAULT_CHARACTER = 'harishankar';

/** The character's clips (made by `npm run motions`); none if the file is missing or stale. */
async function loadMotions(name: string, data: RagdollData): Promise<BehaviourMotions> {
  try {
    const res = await fetch(`${import.meta.env.BASE_URL}humans/${name}.motions.json`);
    if (!res.ok) throw new Error(`humans/${name}.motions.json: ${res.status}`);
    const m = motionsFor((await res.json()) as MotionsFile, data);
    return m as BehaviourMotions; // by name: idle, flail, getupBack, getupFront, turnLeft, turnRight, walk
  } catch (e) {
    console.warn('[room] character: no motions, procedural poses instead:', e);
    return {};
  }
}

/** Loads a character .glb; it must carry a ragdoll. */
export async function loadCharacter(url: string): Promise<CharacterView> {
  const gltf = await new GLTFLoader().loadAsync(url);
  const data = ragdollOf(gltf.parser.json.asset?.extras);
  if (!data) throw new Error(`${url} has no ragdoll (build it with export: { ragdoll: true })`);
  const view = new CharacterView(gltf.scene, data);
  const cloth = await clothOf(gltf.parser);
  if (cloth) view.garments = new Garments(gltf.scene, cloth, data);
  return view;
}

/**
 * Where to stand the character: on clear floor in front of the camera (the nearest of a
 * few spots about `ahead` metres away, straight ahead first), facing it. Prefers extra
 * radial clearance (38 cm) so arms and hands stay well clear of walls and cupboards.
 */
export function standInFront(camera: THREE.Camera, canStand: (at: THREE.Vector3, radius?: number) => boolean, ahead = 1.4): THREE.Matrix4 {
  const fwd = camera.getWorldDirection(new THREE.Vector3()).setY(0);
  if (fwd.lengthSq() < 1e-6) fwd.set(0, 0, -1);
  fwd.normalize();
  const eye = camera.getWorldPosition(new THREE.Vector3()).setY(0.01);
  let at: THREE.Vector3 | null = null, dir = fwd;
  search: for (const radius of [0.38, 0.25]) {
    for (const dist of [ahead, ahead + 0.4, ahead - 0.3, ahead - 0.6, ahead + 0.8, ahead + 1.2]) {
      for (const deg of [0, 20, -20, 40, -40, 60, -60, 80, -80, 110, -110, 140, -140, 180]) {
        const d = fwd.clone().applyAxisAngle(new THREE.Vector3(0, 1, 0), THREE.MathUtils.degToRad(deg));
        const p = eye.clone().addScaledVector(d, dist);
        if (canStand(p, radius)) {
          at = p;
          dir = d;
          break search;
        }
      }
    }
  }
  at ??= eye.clone(); // nowhere clear ahead: place where the viewer stands (inside the room)
  const facing = new THREE.Quaternion().setFromAxisAngle(new THREE.Vector3(0, 1, 0), Math.atan2(-dir.x, -dir.z)); // its +z towards the camera
  return new THREE.Matrix4().compose(at, facing, new THREE.Vector3(1, 1, 1));
}

/**
 * Creates a cached seat-pose reader for the desk chair (`chair` -> moving `swivel` child)
 * so 60 Hz physics steps avoid traversing the entire scene graph or allocating scratch math objects.
 */
function createChairSeatSource(scene: THREE.Scene): () => { spawn: THREE.Matrix4; position: THREE.Vector3; yaw: number; atDesk: boolean } | null {
  let chair: THREE.Object3D | undefined;
  let swivel: THREE.Object3D | undefined;
  const restPos = new THREE.Vector3();
  const restQuat = new THREE.Quaternion();
  const restFwd = new THREE.Vector3();
  const livePos = new THREE.Vector3();
  const liveQuat = new THREE.Quaternion();
  const liveFwd = new THREE.Vector3();
  const facing = new THREE.Quaternion();
  const up = new THREE.Vector3(0, 1, 0);
  const position = new THREE.Vector3();
  const spawnPos = new THREE.Vector3();
  const spawn = new THREE.Matrix4();
  const result = { spawn, position, yaw: 0, atDesk: false };

  return () => {
    // Re-resolve only if missing or detached (e.g., after a room hot-reload).
    if (!chair || !chair.parent) {
      chair = scene.getObjectByName('chair') ?? undefined;
      swivel = chair ? (chair.getObjectByName('swivel') ?? chair) : undefined;
    }
    if (!chair || !swivel) return null;

    chair.updateWorldMatrix(true, false);
    if (swivel !== chair) swivel.updateWorldMatrix(true, false);

    chair.getWorldPosition(restPos);
    chair.getWorldQuaternion(restQuat);
    restFwd.set(0, 0, 1).applyQuaternion(restQuat).setY(0).normalize();

    swivel.getWorldPosition(livePos);
    swivel.getWorldQuaternion(liveQuat);
    liveFwd.set(0, 0, 1).applyQuaternion(liveQuat).setY(0);
    if (liveFwd.lengthSq() < 1e-6) liveFwd.copy(restFwd);
    liveFwd.normalize();

    const dist = Math.hypot(livePos.x - restPos.x, livePos.z - restPos.z);
    const facingCos = liveFwd.dot(restFwd);
    const atDesk = dist < 0.28 && facingCos > Math.cos(THREE.MathUtils.degToRad(35));

    const yaw = Math.atan2(liveFwd.x, liveFwd.z);
    facing.setFromAxisAngle(up, yaw);
    // Seat top is 46 cm above floor; place pelvis ~57 cm above floor and 9 cm forward on the cushion
    // so thighs rest cleanly on the seat and hands reach the keyboard and mouse on the pulled-out tray.
    position.set(livePos.x, restPos.y + 0.57, livePos.z).addScaledVector(liveFwd, 0.09);
    spawnPos.set(position.x, restPos.y, position.z);
    spawn.compose(spawnPos, facing, _one);
    result.yaw = yaw;
    result.atDesk = atDesk;
    return result;
  };
}

/**
 * Dev sandbox (`?character`): the character starts seated on the desk chair typing on the
 * keyboard (or standing in front of you if there is no chair). Drag it to pick it up and
 * throw it, click to poke it, C to stand it in front of you, R resets it back onto the chair.
 * Click the floor while captured and standing to walk there (tap on touch devices).
 * `window.buddy` is its controller.
 */
export async function startSandbox(viewer: Viewer, interactions: Interactions) {
  const { physics, sound } = interactions;
  const mode = new URLSearchParams(location.search).get('character');
  const isMode = mode === null || mode === '' || mode === 'limp' || mode === 'procedural';
  const charName = isMode ? DEFAULT_CHARACTER : mode;
  const view = await loadCharacter(`${import.meta.env.BASE_URL}humans/${charName}.glb`);
  // Keep hidden until physics poses the ragdoll into its normal pose (never flash the glTF T-pose at origin)
  view.root.visible = false;
  viewer.addDynamic(view.root);
  physics.onCharacterMoved = () => {
    view.update(physics);
    view.garments?.wake();
  };
  // the clothes, after the room's frame has posed the body
  const garments = view.garments;
  if (garments) {
    garments.partPose = (part, p, q) => physics.characterPose(part, p, q);
    Object.assign(window, { buddyCloth: garments });
    viewer.addFrameListener((dt) => {
      if (!garments.update(dt)) return false;
      viewer.invalidateShadows();
      return true;
    });
  }
  while (!physics.ready) await new Promise((r) => setTimeout(r, 100));
  const controller = mode === 'limp' ? undefined : new BehaviourController(mode === 'procedural' ? {} : await loadMotions(charName, view.data));
  if (controller) {
    controller.eyeOffset.copy(view.eyeOffset);
    const face = new Face(view.root);
    const personality = new Personality(controller, face, new Voice(sound), physics, view.head, view.eyeOffset);
    controller.onState = (state, from) => {
      console.info(`[room] character: ${from} -> ${state}`);
      personality.onState(state, from);
    };
    controller.onPoke = () => personality.onPoke();
    // after the room's frame (physics included): where it looks, its face; frames while the face changes
    viewer.addFrameListener((dt) => personality.update(dt, viewer.camera));
    Object.assign(window, { buddy: controller, buddyFace: face });

    // walking: where a click on the floor or the furniture is, then the nearest floor it can
    // reach (a ring on the floor marks it until it gets there)
    const marker = new THREE.Mesh(
      new THREE.RingGeometry(0.11, 0.15, 40).rotateX(-Math.PI / 2),
      new THREE.MeshBasicMaterial({ color: 0xf0a14a, transparent: true, opacity: 0.85, depthWrite: false }),
    );
    marker.visible = false;
    marker.renderOrder = 2;
    viewer.addDynamic(marker);
    controller.planner = (from, to) => {
      const path = findPath(from, to, from.y, (at) => physics.canStand(at));
      if (path) marker.position.copy(path[path.length - 1]).setY(from.y + 0.004);
      marker.visible = !!path;
      return path;
    };
    controller.onArrive = () => {
      marker.visible = false;
      viewer.requestRender();
    };
    interactions.onGroundClick = (ray) => {
      const hit = physics.raycast(ray.origin, ray.direction, 30);
      if (!hit || hit.thing?.kind === 'character' || !['standing', 'walking', 'stumble'].includes(controller.state)) return false;
      controller.goTo(hit.point);
      viewer.requestRender();
      return true;
    };
  }
  const seatSource = createChairSeatSource(viewer.scene);
  const restTargets = new PoseSpace(view.data).targets(STAND, []);
  const canStand = (at: THREE.Vector3, radius?: number) => physics.canStand(at, radius);
  const spawnInitial = () => {
    const seated = controller ? seatSource() : null;
    // Always register seatSource so pressing R (reset) sits the character back on the chair once it resets to the desk
    if (controller) controller.sitAt(seatSource);
    const spawn = seated?.atDesk ? seated.spawn : standInFront(viewer.camera, canStand);
    physics.setCharacter({ data: view.data, spawn, hint: 'Harishankar', controller, restTargets });
    view.root.visible = true;
    view.garments?.reset();
  };
  const spawnStanding = () => {
    controller?.standUp();
    physics.setCharacter({ data: view.data, spawn: standInFront(viewer.camera, canStand), hint: 'Harishankar', controller, restTargets });
    view.root.visible = true;
    view.garments?.reset();
  };
  spawnInitial();
  viewer.requestRender();
  window.addEventListener('keydown', (e) => {
    if (e.code !== 'KeyC' || e.metaKey || e.ctrlKey || e.altKey) return;
    if (!viewer.controls.locked && e.target instanceof Element && e.target.closest('a, button, input, select, textarea, [contenteditable]')) return;
    spawnStanding();
    viewer.requestRender();
  });
  console.info(`[room] character: ${view.data.parts.length} ragdoll parts, ${view.data.mass} kg (C: stand it in front of you)`);
}
