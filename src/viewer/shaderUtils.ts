import * as THREE from 'three';

/** Replaces `from` (which must occur exactly once) in a GLSL shader string. */
export function replaceOnce(src: string, from: string, to: string, context = 'shader patch'): string {
  const at = src.indexOf(from);
  if (at < 0 || src.indexOf(from, at + 1) >= 0) {
    throw new Error(`[room] ${context}: expected one "${from.slice(0, 60)}"`);
  }
  return src.slice(0, at) + to + src.slice(at + from.length);
}

let exteriorLightsBegin: string | null = null;

/**
 * Strips interior room light loops (SpotLights, PointLights, RectAreaLights) from a
 * Three.js material so exterior/city geometry is lit only by the sun and hemisphere light.
 */
export function stripInteriorLights<T extends THREE.Material>(mat: T): T {
  exteriorLightsBegin ??= THREE.ShaderChunk.lights_fragment_begin
    .replace('#if ( NUM_POINT_LIGHTS > 0 ) && defined( RE_Direct )', '#if 0')
    .replace('#if ( NUM_SPOT_LIGHTS > 0 ) && defined( RE_Direct )', '#if 0')
    .replace('#if ( NUM_RECT_AREA_LIGHTS > 0 ) && defined( RE_Direct_RectArea )', '#if 0');
  const prevCompile = mat.onBeforeCompile;
  const prevKey = mat.customProgramCacheKey.bind(mat);
  mat.customProgramCacheKey = () => `${prevKey()}|ext-sun-only`;
  mat.onBeforeCompile = (shader, renderer) => {
    prevCompile?.call(mat, shader, renderer);
    shader.fragmentShader = replaceOnce(
      shader.fragmentShader,
      '#include <lights_fragment_begin>',
      exteriorLightsBegin!,
      'stripInteriorLights',
    );
  };
  return mat;
}
