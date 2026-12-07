/**
 * Loads Jolt Physics (WebAssembly, ~2 MB) once. Its .wasm goes through Vite, so
 * it lands in /assets with a content hash and the year-long cache. Kept apart
 * from physics.ts so Node scripts can hand the physics their own Jolt instead.
 */
import initJolt from 'jolt-physics/wasm';
import wasmUrl from 'jolt-physics/jolt-physics.wasm.wasm?url';

export type JoltApi = Awaited<ReturnType<typeof initJolt>>;

let jolt: Promise<JoltApi> | null = null;

export function loadJolt(): Promise<JoltApi> {
  jolt ??= initJolt({ locateFile: () => wasmUrl });
  return jolt;
}
