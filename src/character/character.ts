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
        mesh.frustumCulled = false; // its bounds are the rest pose's; the ragdoll goes anywhere
      }
    });
    const found = new Set(this.lead);
    data.parts.forEach((p, i) => {
      if (!found.has(i)) throw new Error(`character: no bone ${p.bones[0]} for ragdoll part ${p.name}`);
    });
    // the eyes: the middle of the vertices the eye material draws (the body sits at its lead bone's head, unrotated at rest)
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
    const p = new THREE.Vector3(), q = new THREE.Quaternion(), one = new THREE.Vector3(1, 1, 1);
    const inv = new THREE.Matrix4(), local = new THREE.Matrix4();
    for (let i = 0; i < this.bones.length; i++) {
      const w = this.world[i], parent = this.parent[i];
      if (this.lead[i] >= 0) {
        // the body sits at the bone's head, unrotated at rest: bone = body * rest rotation
        if (!physics.characterPose(this.lead[i], p, q)) return;
        w.compose(p, q.multiply(this.restRot[i]), one);
      } else {
        w.multiplyMatrices(this.world[parent], this.restLocal[i]);
      }
      // the root's parent is the glTF scene, kept at the world's origin
      local.copy(w);
      if (parent >= 0) local.premultiply(inv.copy(this.world[parent]).invert());
      local.decompose(this.bones[i].position, this.bones[i].quaternion, this.bones[i].scale);
    }
    this.root.updateMatrixWorld(true);
  }
}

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
 * few spots about `ahead` metres away, straight ahead first), facing it.
 */
export function standInFront(camera: THREE.Camera, canStand: (at: THREE.Vector3) => boolean, ahead = 1.4): THREE.Matrix4 {
  const fwd = camera.getWorldDirection(new THREE.Vector3()).setY(0);
  if (fwd.lengthSq() < 1e-6) fwd.set(0, 0, -1);
  fwd.normalize();
  const eye = camera.getWorldPosition(new THREE.Vector3()).setY(0.01);
  let at: THREE.Vector3 | null = null, dir = fwd;
  search: for (const dist of [ahead, ahead + 0.4, ahead - 0.3, ahead + 0.8, ahead + 1.2]) {
    for (const deg of [0, 20, -20, 40, -40, 60, -60, 80, -80]) {
      const d = fwd.clone().applyAxisAngle(new THREE.Vector3(0, 1, 0), THREE.MathUtils.degToRad(deg));
      const p = eye.clone().addScaledVector(d, dist);
      if (canStand(p)) {
        at = p;
        dir = d;
        break search;
      }
    }
  }
  at ??= eye.clone().addScaledVector(fwd, ahead); // nowhere clear: straight ahead, it'll be pushed out
  const facing = new THREE.Quaternion().setFromAxisAngle(new THREE.Vector3(0, 1, 0), Math.atan2(-dir.x, -dir.z)); // its +z towards the camera
  return new THREE.Matrix4().compose(at, facing, new THREE.Vector3(1, 1, 1));
}

/**
 * Dev sandbox (`?character`): the character standing in front of you once the room's
 * physics is up, on its muscles (`BehaviourController`, playing the Mixamo clips in
 * humans/buddy.motions.json; `?character=procedural` for the hand-made poses instead,
 * `?character=limp` for the bare ragdoll). Drag it to pick it up and throw it, click to poke it, C to stand it in front of
 * you again, R puts it back with everything else. Click the floor and it walks there (or as
 * near as it can get); click furniture and it walks to the floor beside it. `window.buddy` is
 * its controller.
 */
export async function startSandbox(viewer: Viewer, interactions: Interactions) {
  const { physics, sound } = interactions;
  const view = await loadCharacter(`${import.meta.env.BASE_URL}humans/${DEFAULT_CHARACTER}.glb`);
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
    const roomFrame = viewer.onFrame;
    viewer.onFrame = (dt) => {
      const room = roomFrame?.(dt) ?? false;
      if (!garments.update(dt)) return room;
      viewer.invalidateShadows();
      return true;
    };
  }
  while (!physics.ready) await new Promise((r) => setTimeout(r, 100));
  const mode = new URLSearchParams(location.search).get('character');
  const controller = mode === 'limp' ? undefined : new BehaviourController(mode === 'procedural' ? {} : await loadMotions(DEFAULT_CHARACTER, view.data));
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
    const roomFrame = viewer.onFrame;
    viewer.onFrame = (dt) => {
      const room = roomFrame?.(dt) ?? false;
      const changing = personality.update(dt, viewer.camera);
      return room || changing;
    };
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
  const spawn = () => {
    physics.setCharacter({ data: view.data, spawn: standInFront(viewer.camera, (at) => physics.canStand(at)), hint: 'Harishankar', controller });
    view.garments?.reset();
  };
  spawn();
  viewer.requestRender();
  window.addEventListener('keydown', (e) => {
    if (e.code !== 'KeyC' || e.metaKey || e.ctrlKey || e.altKey || (e.target as HTMLElement)?.tagName === 'INPUT') return;
    spawn();
    viewer.requestRender();
  });
  console.info(`[room] character: ${view.data.parts.length} ragdoll parts, ${view.data.mass} kg (C: stand it in front of you)`);
}
