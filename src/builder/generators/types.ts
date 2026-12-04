import type * as THREE from 'three';
import type { Scope } from '../../room/expr';
import type { MaterialLibrary } from '../materials';

/**
 * Escape hatch for content that is awkward to describe declaratively.
 * A generator receives the node's resolved variables and a seeded RNG and
 * returns an Object3D whose origin is bottom-centre.
 */
export interface GeneratorCtx {
  params: Scope;
  rng: () => number;
  materials: MaterialLibrary;
  /** Report a problem with the params (shown in the overlay and by `npm run check`). */
  warn: (message: string) => void;
}
export type Generator = (ctx: GeneratorCtx) => THREE.Object3D;

/** Reads a numeric param with a default. */
export const p = (s: Scope, k: string, d: number) => (k in s ? s[k] : d);

/** A named material from the room/component files, or the fallback definition. */
export const named = (m: MaterialLibrary, name: string, fallback: Parameters<MaterialLibrary['get']>[0]) =>
  m.get(m.has(name) ? name : fallback);
