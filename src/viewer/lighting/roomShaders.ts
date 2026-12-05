import * as THREE from 'three';
import { MAX_GI_GROUPS } from './volumeGi';

export const MAX_SPOT_SHADOW_LIGHTS = 16;
export const MAX_RECT_SHADOW_LIGHTS = 8;
/** Spheres standing in for moving objects in the ambient occlusion (see setOccluders). */
export const MAX_OCCLUDERS = 8;

export interface RoomShaderUniforms {
  uRoomBoxMin: { value: THREE.Vector3 };
  uRoomBoxMax: { value: THREE.Vector3 };
  uRoomProbePos: { value: THREE.Vector3 };
  uRoomBoxEnabled: { value: number };
  uRoomAoMap: { value: THREE.Data3DTexture };
  uRoomAoEnabled: { value: number };
  uRoomAoNormalBias: { value: number };
  uRoomSurfaceAoMap: { value: THREE.DataTexture };
  uRoomSurfaceAoEnabled: { value: number };
  uRoomShadowMask0: { value: THREE.DataTexture };
  uRoomShadowMask1: { value: THREE.DataTexture };
  uRoomShadowMaskEnabled: { value: number };
  uSpotShadowChan: { value: Int32Array };
  uRectShadowChan: { value: Int32Array };
  uRoomGiMap: { value: THREE.Data3DTexture };
  uRoomGiEnabled: { value: number };
  uRoomGiBoxMin: { value: THREE.Vector3 };
  uRoomGiBoxMax: { value: THREE.Vector3 };
  uRoomGiDims: { value: THREE.Vector3 };
  uRoomGiNormalBias: { value: number };
  uRoomGiGroupCount: { value: number };
  uRoomGiWeights: { value: Float32Array };
  uRoomGiSkyWeight: { value: number };
  uRoomGiIntensity: { value: number };
  /** xyz centre, w radius (world), for objects the bake doesn't know about because they move. */
  uRoomOccluders: { value: THREE.Vector4[] };
  uRoomOccluderCount: { value: number };
}

function createDummyVolume(format: THREE.PixelFormat, data: Uint8Array | Uint16Array): THREE.Data3DTexture {
  const tex = new THREE.Data3DTexture(data, 1, 1, 1);
  tex.format = format;
  tex.type = format === THREE.RGBAFormat ? THREE.HalfFloatType : THREE.UnsignedByteType;
  tex.minFilter = THREE.LinearFilter;
  tex.magFilter = THREE.LinearFilter;
  tex.unpackAlignment = 1;
  tex.needsUpdate = true;
  return tex;
}

function createDummy2D(r: number, g: number, b: number, a: number): THREE.DataTexture {
  const tex = new THREE.DataTexture(new Uint8Array([r, g, b, a]), 1, 1, THREE.RGBAFormat);
  tex.type = THREE.UnsignedByteType;
  tex.minFilter = THREE.LinearFilter;
  tex.magFilter = THREE.LinearFilter;
  tex.colorSpace = THREE.NoColorSpace;
  tex.needsUpdate = true;
  return tex;
}

/** Shared uniform block updated once per room / probe capture / bake for all patched materials. */
export function createRoomShaderUniforms(): RoomShaderUniforms {
  const spotChan = new Int32Array(MAX_SPOT_SHADOW_LIGHTS).fill(-1);
  const rectChan = new Int32Array(MAX_RECT_SHADOW_LIGHTS).fill(-1);
  return {
    uRoomBoxMin: { value: new THREE.Vector3(0, 0, 0) },
    uRoomBoxMax: { value: new THREE.Vector3(1, 1, 1) },
    uRoomProbePos: { value: new THREE.Vector3(0.5, 0.5, 0.5) },
    uRoomBoxEnabled: { value: 0 },
    uRoomAoMap: { value: createDummyVolume(THREE.RedFormat, new Uint8Array([255])) },
    uRoomAoEnabled: { value: 0 },
    uRoomAoNormalBias: { value: 0.08 },
    uRoomSurfaceAoMap: { value: createDummy2D(128, 255, 128, 255) },
    uRoomSurfaceAoEnabled: { value: 0 },
    uRoomShadowMask0: { value: createDummy2D(255, 255, 255, 255) },
    uRoomShadowMask1: { value: createDummy2D(255, 255, 255, 255) },
    uRoomShadowMaskEnabled: { value: 0 },
    uSpotShadowChan: { value: spotChan },
    uRectShadowChan: { value: rectChan },
    uRoomGiMap: { value: createDummyVolume(THREE.RGBAFormat, new Uint16Array([0, 0, 0, 0])) },
    uRoomGiEnabled: { value: 0 },
    uRoomGiBoxMin: { value: new THREE.Vector3(0, 0, 0) },
    uRoomGiBoxMax: { value: new THREE.Vector3(1, 1, 1) },
    uRoomGiDims: { value: new THREE.Vector3(1, 1, 1) },
    uRoomGiNormalBias: { value: 0.08 },
    uRoomGiGroupCount: { value: 0 },
    uRoomGiWeights: { value: new Float32Array(MAX_GI_GROUPS) },
    uRoomGiSkyWeight: { value: 1 },
    uRoomGiIntensity: { value: 1 },
    uRoomOccluders: { value: Array.from({ length: MAX_OCCLUDERS }, () => new THREE.Vector4()) },
    uRoomOccluderCount: { value: 0 },
  };
}

/** Replaces `from` (which must occur exactly once) in a three.js shader chunk. */
function replaceOnce(src: string, from: string, to: string): string {
  const at = src.indexOf(from);
  if (at < 0 || src.indexOf(from, at + 1) >= 0) {
    throw new Error(`[room] shader patch: expected one "${from.slice(0, 60)}…" in three's lights_fragment_begin`);
  }
  return src.slice(0, at) + to + src.slice(at + from.length);
}

/**
 * three's spot and rect-area light loops, with:
 *  - each light scaled by its circuit's baked shadowmask, and
 *  - the BRDF skipped wherever that light adds nothing: masked out, outside the spot
 *    cone, or (rect lights) behind the strip or below the surface's horizon.
 *
 * Every light is otherwise evaluated for every pixel, and the lights are most of the
 * frame (M2 Pro, Safari, 2880x1497: 33 -> 50 fps with these skips, same image). three's
 * own back-side test sits inside LTC_Evaluate, after the LTC table lookups, and saves
 * almost nothing.
 */
function patchLightLoops(): string {
  let chunk = THREE.ShaderChunk.lights_fragment_begin;
  const direct = 'RE_Direct( directLight, geometryPosition, geometryNormal, geometryViewDir, geometryClearcoatNormal, material, reflectedLight );';
  const spotStart = chunk.indexOf('getSpotLightInfo( spotLight, geometryPosition, directLight );');
  const spotCall = spotStart < 0 ? -1 : chunk.indexOf(direct, spotStart);
  if (spotCall < 0) throw new Error("[room] shader patch: no spot light loop in three's lights_fragment_begin");
  // after the spot light map and shadow map (if any) have scaled the colour
  chunk =
    chunk.slice(0, spotCall) +
    `directLight.color *= sampleRoomShadowMask( uSpotShadowChan[ i ] );
\t\tdirectLight.visible = directLight.visible && any( greaterThan( directLight.color, vec3( 0.0 ) ) )
\t\t\t&& roomFacesLight( geometryNormal, geometryClearcoatNormal, directLight.direction );
\t\tif ( directLight.visible ) ` +
    chunk.slice(spotCall);
  const rectCall = 'RE_Direct_RectArea( rectAreaLight, geometryPosition, geometryNormal, geometryViewDir, geometryClearcoatNormal, material, reflectedLight );';
  return replaceOnce(
    chunk,
    rectCall,
    `rectAreaLight.color *= sampleRoomShadowMask( uRectShadowChan[ i ] );
\t\tif ( any( greaterThan( rectAreaLight.color, vec3( 0.0 ) ) ) && roomRectReaches( rectAreaLight.position,
\t\t\trectAreaLight.halfWidth, rectAreaLight.halfHeight, geometryPosition, geometryNormal, geometryClearcoatNormal ) )
\t\t\t${rectCall}`,
  );
}

/**
 * Patches all MeshStandardMaterial / MeshPhysicalMaterial instances under `root`
 * with:
 *  1. Parallax-corrected (box-projected) PMREM reflections aligned to the room box.
 *  2. High-resolution UV2 baked surface AO + world-space Bent Normals (with
 *     per-vertex AO for curved static meshes and 3D volume AO for dynamic/movable meshes).
 *  3. Per-circuit baked soft shadowmasks for switchable SpotLights & RectAreaLights,
 *     and no BRDF work where a light adds nothing (see patchLightLoops).
 *  4. Baked L1 sky + per-light-group L0 bounce irradiance, added to indirect diffuse.
 */
export function patchRoomMaterials(root: THREE.Object3D, uniforms: RoomShaderUniforms) {
  const giGroups = Math.max(0, Math.min(MAX_GI_GROUPS, Math.round(uniforms.uRoomGiGroupCount.value)));
  const giMax = MAX_GI_GROUPS;

  const patchedLightsBegin = patchLightLoops();

  const seen = new Set<THREE.Material>();
  root.traverse((o) => {
    const mats = (o as THREE.Mesh).material as THREE.Material | THREE.Material[] | undefined;
    if (!mats) return;
    for (const mat of [mats].flat()) {
      if (seen.has(mat)) continue;
      seen.add(mat);
      if (!(mat as THREE.MeshStandardMaterial).isMeshStandardMaterial) continue;
      if (mat.userData.roomShaderPatched) continue;
      mat.userData.roomShaderPatched = true;

      const prevCompile = mat.onBeforeCompile;
      mat.onBeforeCompile = (shader, renderer) => {
        prevCompile?.call(mat, shader, renderer);
        Object.assign(shader.uniforms, uniforms);

        // Pass world-space position and lightmap UV from vertex to fragment shader.
        shader.vertexShader = shader.vertexShader
          .replace(
            '#include <common>',
            `#include <common>
attribute vec2 aRoomLmUv;
varying vec3 vRoomWorldPos;
varying vec2 vRoomLmUv;`,
          )
          .replace(
            '#include <project_vertex>',
            `#include <project_vertex>
vRoomWorldPos = ( modelMatrix * vec4( transformed, 1.0 ) ).xyz;
vRoomLmUv = aRoomLmUv;`,
          );

        // Declare uniforms, varying, and shadowmask helper in fragment shader.
        shader.fragmentShader = shader.fragmentShader
          .replace(
            '#include <common>',
            `#include <common>
varying vec3 vRoomWorldPos;
varying vec2 vRoomLmUv;
uniform vec3 uRoomBoxMin;
uniform vec3 uRoomBoxMax;
uniform vec3 uRoomProbePos;
uniform float uRoomBoxEnabled;
uniform mediump sampler3D uRoomAoMap;
uniform float uRoomAoEnabled;
uniform float uRoomAoNormalBias;
uniform sampler2D uRoomSurfaceAoMap;
uniform float uRoomSurfaceAoEnabled;
uniform sampler2D uRoomShadowMask0;
uniform sampler2D uRoomShadowMask1;
uniform float uRoomShadowMaskEnabled;
uniform int uSpotShadowChan[ ${MAX_SPOT_SHADOW_LIGHTS} ];
uniform int uRectShadowChan[ ${MAX_RECT_SHADOW_LIGHTS} ];
uniform highp sampler3D uRoomGiMap;
uniform float uRoomGiEnabled;
uniform vec3 uRoomGiBoxMin;
uniform vec3 uRoomGiBoxMax;
uniform vec3 uRoomGiDims;
uniform float uRoomGiNormalBias;
uniform float uRoomGiWeights[ ${giMax} ];
uniform float uRoomGiSkyWeight;
uniform float uRoomGiIntensity;
uniform vec4 uRoomOccluders[ ${MAX_OCCLUDERS} ];
uniform int uRoomOccluderCount;
#define ROOM_GI_GROUPS ${giGroups}
#define ROOM_GI_MAX ${giMax}

// Ambient occlusion of a sphere (the classic analytic form), faded out inside
// it so the object it stands for doesn't darken itself.
float roomOccluderAo( vec3 p, vec3 n ) {
  float ao = 1.0;
  for ( int i = 0; i < ${MAX_OCCLUDERS}; i++ ) {
    if ( i >= uRoomOccluderCount ) break;
    vec4 s = uRoomOccluders[ i ];
    vec3 d = s.xyz - p;
    float l = length( d );
    float c = max( dot( n, d / max( l, 1e-4 ) ), 0.0 ) * ( s.w * s.w ) / max( l * l, 1e-6 );
    c *= smoothstep( s.w * 1.0, s.w * 1.12, l );
    ao *= 1.0 - 0.75 * clamp( c, 0.0, 1.0 );
  }
  return ao;
}

// Whether a light arriving from direction l lights either lobe (base or clearcoat) at all.
bool roomFacesLight( vec3 n, vec3 ccN, vec3 l ) {
#ifdef USE_CLEARCOAT
  return dot( n, l ) > 0.0 || dot( ccN, l ) > 0.0;
#else
  return dot( n, l ) > 0.0;
#endif
}

// Whether any part of a rectangle (centre c, half axes hw, hh) is above the plane through p with normal n.
bool roomRectAbove( vec3 p, vec3 n, vec3 c, vec3 hw, vec3 hh ) {
  return dot( n, c - p ) + abs( dot( n, hw ) ) + abs( dot( n, hh ) ) > 0.0;
}

// Whether a rect area light can light this point: it is on the emitting side (the
// light shines along its local -z, as LTC_Evaluate assumes) and the rectangle is not
// entirely below the horizon of the base or clearcoat normal.
bool roomRectReaches( vec3 c, vec3 hw, vec3 hh, vec3 p, vec3 n, vec3 ccN ) {
  if ( dot( cross( hw, hh ), p - c ) > 0.0 ) return false;
#ifdef USE_CLEARCOAT
  return roomRectAbove( p, n, c, hw, hh ) || roomRectAbove( p, ccN, c, hw, hh );
#else
  return roomRectAbove( p, n, c, hw, hh );
#endif
}

float sampleRoomShadowMask( int chan ) {
  if ( uRoomShadowMaskEnabled < 0.5 || vRoomLmUv.y < 0.0 || chan < 0 ) return 1.0;
  vec4 m = chan < 4 ? texture2D( uRoomShadowMask0, vRoomLmUv ) : texture2D( uRoomShadowMask1, vRoomLmUv );
  int c = chan < 4 ? chan : chan - 4;
  if ( c == 0 ) return m.r;
  if ( c == 1 ) return m.g;
  if ( c == 2 ) return m.b;
  return m.a;
}`,
          )
          // 1. Box-projected (parallax-corrected) reflection lookup in getIBLRadiance.
          .replace(
            'reflectVec = transformDirectionByInverseViewMatrix( reflectVec, viewMatrix );',
            `reflectVec = transformDirectionByInverseViewMatrix( reflectVec, viewMatrix );
if ( uRoomBoxEnabled > 0.5 ) {
  vec3 safeDir = mix( reflectVec, vec3( 1e-5 ), lessThan( abs( reflectVec ), vec3( 1e-5 ) ) );
  vec3 invDir = 1.0 / safeDir;
  vec3 tMin = ( uRoomBoxMin - vRoomWorldPos ) * invDir;
  vec3 tMax = ( uRoomBoxMax - vRoomWorldPos ) * invDir;
  vec3 tFar = max( tMin, tMax );
  float hitDist = min( min( tFar.x, tFar.y ), tFar.z );
  vec3 hitPos = vRoomWorldPos + reflectVec * max( hitDist, 0.0 );
  reflectVec = normalize( hitPos - uRoomProbePos );
}`,
          )
          // 2. Inject per-circuit baked shadowmasks into SpotLight & RectAreaLight loops.
          .replace('#include <lights_fragment_begin>', patchedLightsBegin)
          // 3. The probe keeps supplying specular; the baked GI replaces its diffuse term.
          .replace(
            'iblIrradiance += getIBLIrradiance( geometryNormal );',
            'iblIrradiance += getIBLIrradiance( geometryNormal ) * ( 1.0 - uRoomGiEnabled );',
          )
          // 4. Add baked sky L1 + per-group L0 bounce to the irradiance that
          //    RE_IndirectDiffuse consumes, steered by baked bent normals where available.
          .replace(
            '#include <lights_fragment_maps>',
            `#include <lights_fragment_maps>
if ( uRoomGiEnabled > 0.5 ) {
  vec3 giWorldN = normalize( transformNormalByInverseViewMatrix( normal, viewMatrix ) );
  if ( uRoomSurfaceAoEnabled > 0.5 && vRoomLmUv.y >= 0.0 ) {
    vec3 bentN = texture2D( uRoomSurfaceAoMap, vRoomLmUv ).rgb * 2.0 - 1.0;
    float bl = length( bentN );
    if ( bl > 0.1 ) giWorldN = normalize( mix( giWorldN, bentN / bl, 0.45 ) );
  }
  vec3 giSize = max( uRoomGiBoxMax - uRoomGiBoxMin, vec3( 0.001 ) );
  vec3 giPos = clamp( vRoomWorldPos + giWorldN * uRoomGiNormalBias, uRoomGiBoxMin, uRoomGiBoxMax );
  vec2 giUv = clamp( ( giPos.xy - uRoomGiBoxMin.xy ) / giSize.xy, vec2( 0.0 ), vec2( 1.0 ) );
  float giGz = clamp( ( giPos.z - uRoomGiBoxMin.z ) / giSize.z, 0.5 / uRoomGiDims.z, 1.0 - 0.5 / uRoomGiDims.z );
  float giSlice = giGz * uRoomGiDims.z;
  float giDepth = uRoomGiDims.z * ( 4.0 + float( ROOM_GI_GROUPS ) );
  vec3 gi = vec3( 0.0 );
  for ( int g = 0; g < ROOM_GI_MAX; g++ ) {
    if ( g >= ROOM_GI_GROUPS ) break;
    float giW = ( float( 4 + g ) * uRoomGiDims.z + giSlice ) / giDepth;
    vec3 giL0 = texture( uRoomGiMap, vec3( giUv, giW ) ).rgb;
    gi += 0.886227 * giL0 * uRoomGiWeights[ g ];
  }
  vec3 giC0 = texture( uRoomGiMap, vec3( giUv, ( 0.0 * uRoomGiDims.z + giSlice ) / giDepth ) ).rgb;
  vec3 giC1 = texture( uRoomGiMap, vec3( giUv, ( 1.0 * uRoomGiDims.z + giSlice ) / giDepth ) ).rgb;
  vec3 giC2 = texture( uRoomGiMap, vec3( giUv, ( 2.0 * uRoomGiDims.z + giSlice ) / giDepth ) ).rgb;
  vec3 giC3 = texture( uRoomGiMap, vec3( giUv, ( 3.0 * uRoomGiDims.z + giSlice ) / giDepth ) ).rgb;
  vec3 giSky = max( vec3( 0.0 ), 0.886227 * giC0 + 1.023328 * ( giC1 * giWorldN.y + giC2 * giWorldN.z + giC3 * giWorldN.x ) );
  gi += giSky * uRoomGiSkyWeight;
  irradiance += gi * uRoomGiIntensity;
}`,
          )
          // 5. High-res Surface AO / Per-Vertex AO / 3D Volume AO + Lagarde specular occlusion.
          .replace(
            '#include <lights_fragment_end>',
            `#include <lights_fragment_end>
{
  float aoVal = 1.0;
  bool hasSurfaceAo = false;
  if ( uRoomSurfaceAoEnabled > 0.5 && vRoomLmUv.y >= 0.0 ) {
    aoVal = texture2D( uRoomSurfaceAoMap, vRoomLmUv ).a;
    hasSurfaceAo = true;
  } else if ( uRoomSurfaceAoEnabled > 0.5 && vRoomLmUv.x >= 0.0 ) {
    aoVal = vRoomLmUv.x;
    hasSurfaceAo = true;
  } else if ( uRoomAoEnabled > 0.5 ) {
    vec3 aoWorldN = normalize( transformNormalByInverseViewMatrix( normal, viewMatrix ) );
    vec3 aoPos = vRoomWorldPos + aoWorldN * uRoomAoNormalBias;
    vec3 aoSize = max( uRoomBoxMax - uRoomBoxMin, vec3( 0.001 ) );
    vec3 aoUv = clamp( ( aoPos - uRoomBoxMin ) / aoSize, vec3( 0.005 ), vec3( 0.995 ) );
    aoVal = texture( uRoomAoMap, aoUv ).r;
  }
  float occAo = 1.0;
  if ( uRoomOccluderCount > 0 ) {
    occAo = roomOccluderAo( vRoomWorldPos, normalize( transformNormalByInverseViewMatrix( normal, viewMatrix ) ) );
  }
  if ( hasSurfaceAo || uRoomAoEnabled > 0.5 || occAo < 0.999 ) {
    aoVal *= occAo;
    float aoStrength = hasSurfaceAo ? ( uRoomGiEnabled > 0.5 ? 0.78 : 1.0 ) : ( uRoomGiEnabled > 0.5 ? 0.65 : 1.0 );
    float aoDiffuse = mix( 1.0, aoVal, aoStrength );
    reflectedLight.indirectDiffuse *= aoDiffuse;
    float ndv = clamp( dot( normal, geometryViewDir ), 0.0, 1.0 );
    float specAo = clamp( pow( ndv + aoVal, exp2( -16.0 * material.roughness - 1.0 ) ) - 1.0 + aoVal, 0.0, 1.0 );
    reflectedLight.indirectSpecular *= mix( 1.0, specAo, 0.85 );
  }
}`,
          );
      };
      mat.customProgramCacheKey = () => `room-box-env-surf-ao-sm-gi-occ-v5-${giGroups}`;
      mat.needsUpdate = true;
    }
  });
}
