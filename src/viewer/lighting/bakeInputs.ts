import * as THREE from 'three';
import type { EnvironmentDef } from '../../room/schema';
import type { BakeHashInputs } from './bakeCache';
import { sunSite } from './giAtlas';
import { serializeLightGroups, type SurfaceAtlasPrep } from './surfaceBake';
import type { GiLightGroup } from './volumeGi';
import type { BakeBuffers } from './volumeBake';

/** Inner room bounds for parallax-corrected reflections & 3D BVH volumes. */
export function computeInnerBox(box: THREE.Box3): THREE.Box3 {
  const inner = box.clone();
  const size = box.getSize(new THREE.Vector3());
  if (size.x > 1.5 && size.z > 1.5) {
    inner.min.x += 0.15;
    inner.max.x -= 0.15;
    inner.min.z += 0.15;
    inner.max.z -= 0.15;
  }
  return inner;
}

/** Assembles the canonical bake inputs shared by the browser live baker, cache hash, and CLI baker. */
export function buildBakeInputs(
  buffers: BakeBuffers,
  innerBox: THREE.Box3,
  prep: SurfaceAtlasPrep,
  giGroups: GiLightGroup[],
  env: EnvironmentDef | undefined,
  opts?: { atlasSize?: number; cloneGiRasterTris?: boolean },
): BakeHashInputs {
  return {
    positions: buffers.positions,
    albedo: buffers.albedo,
    uv: buffers.uv,
    textureId: buffers.textureId,
    textures: buffers.textures,
    boundsMin: [innerBox.min.x, innerBox.min.y, innerBox.min.z],
    boundsMax: [innerBox.max.x, innerBox.max.y, innerBox.max.z],
    atlasSize: opts?.atlasSize ?? prep.atlasSize,
    rasterTris: prep.rasterTris,
    giAtlasSize: prep.giAtlasSize,
    giRasterTris: opts?.cloneGiRasterTris ? prep.giRasterTris.slice() : prep.giRasterTris,
    giSamplePositions: prep.giSamplePositions,
    giSampleNormals: prep.giSampleNormals,
    curvedPositions: prep.curvedPositions,
    curvedNormals: prep.curvedNormals,
    lightGroups: serializeLightGroups(giGroups),
    skyColor: env?.background ?? '#a9cdee',
    sun: sunSite(env),
  };
}
