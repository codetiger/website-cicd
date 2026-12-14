import type * as THREE from 'three';
import type { ClothDef, DeviceDef, InteractDef, LinkDef, PhysicsDef } from './schema';

/** Resolved `InteractDef` attached to built nodes (expression `Num` fields evaluated to numbers). */
export type ResolvedInteractDef = Omit<InteractDef, 'travel' | 'pull' | 'back' | 'swing'> & {
  travel?: number;
  pull?: number;
  back?: number;
  swing?: number;
};

/** Typed cross-module contract for `Object3D.userData` set by the builder and read by runtime subsystems. */
export interface RoomObjectUserData {
  path?: string;
  interact?: ResolvedInteractDef;
  collider?: boolean | 'mesh' | 'hull';
  cloth?: ClothDef | boolean;
  clothColliders?: THREE.Object3D[];
  armHolds?: string[];
  movable?: boolean;
  animated?: boolean;
  device?: DeviceDef;
  physics?: PhysicsDef;
  link?: LinkDef;
  model?: string;
  skinBones?: THREE.Bone[];
  dynamicGeometry?: boolean;
  mirrorDirty?: boolean;
  lightDir?: THREE.Vector3;
  isRoomLight?: boolean;
  giGroup?: string;
  baseIntensity?: number;
  occluderWeight?: number;
  planSide?: THREE.Side;
}

/** Typed cross-module contract for `Material.userData`. */
export interface RoomMaterialUserData {
  boxUV?: boolean;
  glass?: boolean;
  roomShaderPatched?: boolean;
}

/** Typed accessor for `Object3D.userData`. */
export function roomData(o: THREE.Object3D): RoomObjectUserData {
  return o.userData as RoomObjectUserData;
}

/** Typed accessor for `Material.userData`. */
export function materialData(m: THREE.Material): RoomMaterialUserData {
  return m.userData as RoomMaterialUserData;
}

/** Planar mirror mesh produced by `src/builder/generators/mirror.ts` (Three.js `Reflector`). */
export interface ReflectorLike extends THREE.Mesh {
  isReflector: true;
  dispose(): void;
}

/** Runtime type guard for Three.js `Reflector` meshes. */
export function isReflector(o: THREE.Object3D): o is ReflectorLike {
  return Boolean((o as { isReflector?: boolean }).isReflector);
}

/** Runtime type guard for `THREE.Mesh`. */
export function isMesh(o: THREE.Object3D): o is THREE.Mesh {
  return Boolean((o as THREE.Mesh).isMesh);
}
