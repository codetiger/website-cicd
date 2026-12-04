import * as THREE from 'three';
import { RoundedBoxGeometry } from 'three/addons/geometries/RoundedBoxGeometry.js';

/**
 * RoundedBoxGeometry is slow to build (per-vertex UVs and normals) and the room
 * repeats the same few sizes many times (237 boxes, 65 distinct). Each distinct
 * one is built once and handed out as an exact copy; callers own (and may
 * transform or dispose) the copy. Templates are never rendered, so they hold no
 * GPU memory; the cache survives rebuilds, which also speeds up live reload.
 */
const MAX_TEMPLATES = 512;
const roundedBoxes = new Map<string, RoundedBoxGeometry>();

export function roundedBoxGeometry(width: number, height: number, depth: number, segments: number, radius: number): THREE.BufferGeometry {
  // exact number formatting: only identical parameters share a template
  const key = `${width},${height},${depth},${segments},${radius}`;
  let template = roundedBoxes.get(key);
  if (!template) {
    template = new RoundedBoxGeometry(width, height, depth, segments, radius);
    if (roundedBoxes.size >= MAX_TEMPLATES) roundedBoxes.delete(roundedBoxes.keys().next().value!);
    roundedBoxes.set(key, template);
  }
  // BufferGeometry.copy (not clone(), which would first build a default RoundedBoxGeometry)
  const copy = new THREE.BufferGeometry().copy(template);
  Object.assign(copy, { type: template.type, parameters: { ...template.parameters } });
  return copy;
}
