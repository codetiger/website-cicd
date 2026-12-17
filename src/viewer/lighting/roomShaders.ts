import * as THREE from 'three';
import { replaceOnce } from '../shaderUtils';
import { MAX_GI_GROUPS } from './volumeGi';
import { CASTER_LAYER, casterGlsl, createCasterUniforms, type CasterUniforms } from './casterShadows';

export const MAX_SPOT_SHADOW_LIGHTS = 16;
export const MAX_RECT_SHADOW_LIGHTS = 8;
/** Spheres standing in for the character in the ambient occlusion (see setOccluders). */
export const MAX_OCCLUDERS = 8;

export interface RoomShaderUniforms extends CasterUniforms {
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
  /** The bounced-light atlas (giAtlas.ts): layers sky, each light group, the sun grid. */
  uRoomGiAtlas: { value: THREE.DataArrayTexture };
  uRoomGiAtlasEnabled: { value: number };
  /** Layers of the four sun-grid directions around the sun (-1: none), their weights, and the sun's colour x intensity. */
  uRoomGiSunLayer: { value: THREE.Vector4 };
  uRoomGiSunWeight: { value: THREE.Vector4 };
  uRoomGiSunColor: { value: THREE.Color };
  /** Slices a z-cell of the GI volume has: 4 sky, then one a light group and a sun-grid direction. */
  uRoomGiBlocks: { value: number };
  /** xyz centre, w radius (world), for objects the bake doesn't know about because they move. */
  uRoomOccluders: { value: THREE.Vector4[] };
  uRoomOccluderCount: { value: number };
  /**
   * The moving things, in one texture array (a sampler spared: there are 16): layers 0
   * and 1 their shading of the atlas surfaces (occlusionMap.ts: the drawers and doors, and
   * the loose things), in the surface atlas's layout, (ambient left, light group 0, 1, 2),
   * (group 3, 4, 5, 6); then the loose things' pictures (casterShadows.ts), for the
   * surfaces outside the atlas.
   */
  uRoomMovingTex: { value: THREE.Texture | null };
  uRoomOccMapEnabled: { value: number };
  /** Tiling grain for untextured materials (see createDetailNoise). */
  uRoomDetailNoise: { value: THREE.Data3DTexture };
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

/** How much of the surface AO darkens the bounced-light atlas's light (it holds the coarse occlusion itself). */
const ATLAS_AO_STRENGTH = 0.5;

/** Texels along each side of the detail noise (DETAIL_TILE metres). */
const DETAIL_SIZE = 64;
/** Metres one repeat of the detail noise spans (2 mm a texel). */
const DETAIL_TILE = 0.128;

/**
 * Fine grain for untextured materials: a 64³ tiling 3D noise, two independent
 * channels (colour, roughness), one random value per texel; the texture's linear
 * filtering smooths between them. Mipmapped: further away it averages out to flat
 * instead of shimmering. Seeded (xorshift), so every load draws the same grain;
 * ~1/2 M values, a few ms.
 */
function createDetailNoise(): THREE.Data3DTexture {
  const n = DETAIL_SIZE;
  const data = new Uint8Array(n * n * n * 2);
  let x = 0x9e3779b9;
  for (let i = 0; i < data.length; i++) {
    x ^= x << 13;
    x ^= x >>> 17;
    x ^= x << 5;
    // uniform 0..255 squeezed to a standard deviation of ~1/6 round the middle
    data[i] = 128 + Math.round(((x & 255) - 127.5) * 0.577);
  }
  const tex = new THREE.Data3DTexture(data, n, n, n);
  tex.format = THREE.RGFormat;
  tex.type = THREE.UnsignedByteType;
  tex.wrapS = tex.wrapT = tex.wrapR = THREE.RepeatWrapping;
  tex.magFilter = THREE.LinearFilter;
  tex.minFilter = THREE.LinearMipmapLinearFilter;
  tex.generateMipmaps = true;
  tex.unpackAlignment = 1;
  tex.colorSpace = THREE.NoColorSpace;
  tex.needsUpdate = true;
  return tex;
}

function createDummyArray(): THREE.DataArrayTexture {
  const tex = new THREE.DataArrayTexture(new Uint16Array(3), 1, 1, 1);
  tex.format = THREE.RGBFormat;
  tex.type = THREE.HalfFloatType;
  tex.internalFormat = 'RGB16F';
  tex.unpackAlignment = 2;
  tex.needsUpdate = true;
  return tex;
}

/** Shared uniform block updated once per room / probe capture / bake for all patched materials. */
export function createRoomShaderUniforms(): RoomShaderUniforms {
  const spotChan = new Int32Array(MAX_SPOT_SHADOW_LIGHTS).fill(-1);
  const rectChan = new Int32Array(MAX_RECT_SHADOW_LIGHTS).fill(-1);
  return {
    ...createCasterUniforms(),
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
    uRoomGiAtlas: { value: createDummyArray() },
    uRoomGiAtlasEnabled: { value: 0 },
    uRoomGiSunLayer: { value: new THREE.Vector4(-1, -1, -1, -1) },
    uRoomGiSunWeight: { value: new THREE.Vector4() },
    uRoomGiSunColor: { value: new THREE.Color(0, 0, 0) },
    uRoomGiBlocks: { value: 4 },
    uRoomOccluders: { value: Array.from({ length: MAX_OCCLUDERS }, () => new THREE.Vector4()) },
    uRoomOccluderCount: { value: 0 },
    uRoomMovingTex: { value: null },
    uRoomOccMapEnabled: { value: 0 },
    uRoomDetailNoise: { value: createDetailNoise() },
  };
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
/**
 * Roughness from which a material counts as matte (ROOM_MATTE): its direct light from
 * the spots and strips is worked out without the specular lobe's shape. At this
 * roughness the lobe is wide and weak (a dielectric reflects ~4%), so it is taken as
 * a Lambertian layer of the same strength: the light is the same, only its slight lean
 * towards grazing views is lost. Saves GGX for each spot and, for each strip, the LTC
 * specular (two texture reads and a polygon integral); the diffuse integral is kept,
 * so the strips still light as long lines.
 */
const MATTE_ROUGHNESS = 0.7;

/** Whether a material can take ROOM_MATTE: rough, dielectric, a single layer. */
function isMatte(mat: THREE.MeshStandardMaterial): boolean {
  const pm = mat as THREE.MeshPhysicalMaterial;
  return (
    mat.roughness >= MATTE_ROUGHNESS &&
    mat.metalness <= 0.05 &&
    !mat.roughnessMap &&
    !mat.metalnessMap &&
    !mat.userData.glass &&
    !(pm.clearcoat > 0) &&
    !(pm.sheen > 0) &&
    !(pm.transmission > 0) &&
    !(pm.iridescence > 0) &&
    !(pm.anisotropy > 0)
  );
}

const MATTE_GLSL = /* glsl */ `
#ifdef ROOM_MATTE
// A light's irradiance on a matte surface: the base takes what the coat doesn't reflect.
void roomMatteDirect( vec3 irradiance, const in PhysicalMaterial material, inout ReflectedLight reflectedLight ) {
  reflectedLight.directDiffuse += irradiance * BRDF_Lambert( material.diffuseContribution * ( 1.0 - material.specularColor ) );
  reflectedLight.directSpecular += irradiance * BRDF_Lambert( material.specularColor );
}
#if NUM_RECT_AREA_LIGHTS > 0
// A strip on a matte surface: its exact form factor, as three's diffuse term.
void roomMatteRect( const in RectAreaLight light, vec3 p, vec3 n, vec3 v, const in PhysicalMaterial material, inout ReflectedLight reflectedLight ) {
  vec3 q[ 4 ];
  q[ 0 ] = light.position + light.halfWidth - light.halfHeight;
  q[ 1 ] = light.position - light.halfWidth - light.halfHeight;
  q[ 2 ] = light.position - light.halfWidth + light.halfHeight;
  q[ 3 ] = light.position + light.halfWidth + light.halfHeight;
  vec3 e = light.color * LTC_Evaluate( n, v, p, mat3( 1.0 ), q );
  reflectedLight.directDiffuse += e * material.diffuseContribution;
  reflectedLight.directSpecular += e * material.specularColor;
}
#endif
#endif
`;

function patchLightLoops(): string {
  // the loose things' shadows on this pixel are worked out here: a static surface off the
  // atlas (on it they are in the occlusion map; moving things don't take them). Here the
  // downlights count as one wide light overhead, at the ceiling: once a pixel, not once
  // a light (a copy of that code for each light made every such program slow).
  let chunk = `#ifdef ROOM_CASTERS
bool roomCastersHere = uRoomCasterCount > 0 && vRoomLmUv.y < 0.0 && vRoomStatic > 0.5;
float roomCastersDown = roomCastersHere
  ? roomCastersVis( vRoomWorldPos, vec3( vRoomWorldPos.x, uRoomBoxMax.y, vRoomWorldPos.z ), ROOM_CASTER_OVERHEAD ) : 1.0;
#endif
bool roomHasLm = vRoomLmUv.y >= 0.0;
vec4 roomOcc0 = ( uRoomOccMapEnabled > 0.5 && roomHasLm ) ? textureLod( uRoomMovingTex, vec3( vRoomLmUv, 0.0 ), 0.0 ) : vec4( 1.0 );
vec4 roomOcc1 = ( uRoomOccMapEnabled > 0.5 && roomHasLm ) ? textureLod( uRoomMovingTex, vec3( vRoomLmUv, 1.0 ), 0.0 ) : vec4( 1.0 );
vec4 roomSm0 = ( uRoomShadowMaskEnabled > 0.5 && roomHasLm ) ? texture2D( uRoomShadowMask0, vRoomLmUv ) : vec4( 1.0 );
vec4 roomSm1 = ( uRoomShadowMaskEnabled > 0.5 && roomHasLm ) ? texture2D( uRoomShadowMask1, vRoomLmUv ) : vec4( 1.0 );
` + THREE.ShaderChunk.lights_fragment_begin;
  const direct = 'RE_Direct( directLight, geometryPosition, geometryNormal, geometryViewDir, geometryClearcoatNormal, material, reflectedLight );';
  const spotStart = chunk.indexOf('getSpotLightInfo( spotLight, geometryPosition, directLight );');
  const spotCall = spotStart < 0 ? -1 : chunk.indexOf(direct, spotStart);
  if (spotCall < 0) throw new Error("[room] shader patch: no spot light loop in three's lights_fragment_begin");
  // after the spot light map and shadow map (if any) have scaled the colour
  chunk =
    chunk.slice(0, spotCall) +
    `directLight.color *= roomSelectShadowMask( uSpotShadowChan[ i ], roomSm0, roomSm1, roomOcc0, roomOcc1 );
\t\tdirectLight.visible = directLight.visible && any( greaterThan( directLight.color, vec3( 0.0 ) ) )
\t\t\t&& roomFacesLight( geometryNormal, geometryClearcoatNormal, directLight.direction );
#ifdef ROOM_CASTERS
\t\tdirectLight.color *= roomCastersDown;
#endif
#ifdef ROOM_MATTE
\t\tif ( directLight.visible ) roomMatteDirect( directLight.color * saturate( dot( geometryNormal, directLight.direction ) ), material, reflectedLight );
#else
\t\tif ( directLight.visible ) ` +
    direct +
    '\n#endif' +
    chunk.slice(spotCall + direct.length);
  const rectCall = 'RE_Direct_RectArea( rectAreaLight, geometryPosition, geometryNormal, geometryViewDir, geometryClearcoatNormal, material, reflectedLight );';
  return replaceOnce(
    chunk,
    rectCall,
    `rectAreaLight.color *= roomSelectShadowMask( uRectShadowChan[ i ], roomSm0, roomSm1, roomOcc0, roomOcc1 );
\t\tif ( any( greaterThan( rectAreaLight.color, vec3( 0.0 ) ) ) && roomRectReaches( rectAreaLight.position,
\t\t\trectAreaLight.halfWidth, rectAreaLight.halfHeight, geometryPosition, geometryNormal, geometryClearcoatNormal ) ) {
#ifdef ROOM_MATTE
\t\t\troomMatteRect( rectAreaLight, geometryPosition, geometryNormal, geometryViewDir, material, reflectedLight );
#else
\t\t\t${rectCall}
#endif
\t\t}`,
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
 *  4. Bounced light, added to indirect diffuse: on the atlas surfaces the bounced-light
 *     atlas (giAtlas.ts: sky, each light group, the sun blended from its grid); elsewhere
 *     (curved and moving things) the GI volume, gathered from the same solution:
 *     L1 sky, L0 for each light group and sun-grid direction.
 *  5. Rounded box edges by shading (geometry.ts setBoxBevel), faded out where they
 *     are under about a pixel wide.
 *  6. Untextured, non-glass materials: a fine grain (2 mm) in colour and roughness,
 *     as real paint and laminate have (createDetailNoise).
 *  7. Specular anti-aliasing (Tokuyoshi & Kaplanyan): what the normal map or the
 *     rounded edges bend the normal by within a pixel widens the roughness, so
 *     small highlights blur instead of sparkling.
 *  8. The loose things' shadows and AO (casterShadows.ts) where the occlusion map can't
 *     hold them: on static surfaces outside the atlas (the mattress, the cushions), from
 *     the downlights as one light overhead. Only the materials drawn on such surfaces
 *     get that code (ROOM_CASTERS).
 *  9. Matte materials (walls, ceiling, curtains, rubber, paper): cheaper direct light
 *     from the spots and strips, their specular taken as Lambertian (ROOM_MATTE).
 */
export function patchRoomMaterials(root: THREE.Object3D, uniforms: RoomShaderUniforms) {
  const giGroups = Math.max(0, Math.min(MAX_GI_GROUPS, Math.round(uniforms.uRoomGiGroupCount.value)));
  const giMax = MAX_GI_GROUPS;

  const patchedLightsBegin = patchLightLoops();

  // Materials drawn on large upward-facing static surfaces outside the atlas (mattress,
  // cushions, cot, desk mats): only they follow rays to the loose things (ROOM_CASTERS).
  // Requiring a minimum off-atlas upward area below ceiling height prevents tiny curved
  // hardware/bevels on shared materials (laminate, floorTile, plateWhite, etc.) from
  // tainting 20+ shader programs with unused caster raymarching.
  const outsideArea = new Map<THREE.Material, number>();
  const _p0 = new THREE.Vector3(), _p1 = new THREE.Vector3(), _p2 = new THREE.Vector3();
  const _e1 = new THREE.Vector3(), _e2 = new THREE.Vector3(), _cr = new THREE.Vector3();
  root.traverse((o) => {
    const mesh = o as THREE.Mesh;
    if (!mesh.isMesh || !mesh.visible || mesh.layers.mask === 0 || (mesh as THREE.SkinnedMesh).isSkinnedMesh) return;
    const g = mesh.geometry;
    const lm = g?.getAttribute('aRoomLmUv');
    const pos = g?.getAttribute('position');
    if (!lm || !pos) return;
    const idx = g.index;
    const triCount = (idx ? idx.count : pos.count) / 3;
    let upArea = 0;
    for (let t = 0; t < triCount; t++) {
      const a = idx ? idx.getX(t * 3) : t * 3;
      const b = idx ? idx.getX(t * 3 + 1) : t * 3 + 1;
      const c = idx ? idx.getX(t * 3 + 2) : t * 3 + 2;
      if (lm.getY(a) >= 0 && lm.getY(b) >= 0 && lm.getY(c) >= 0) continue;
      _p0.fromBufferAttribute(pos, a).applyMatrix4(mesh.matrixWorld);
      _p1.fromBufferAttribute(pos, b).applyMatrix4(mesh.matrixWorld);
      _p2.fromBufferAttribute(pos, c).applyMatrix4(mesh.matrixWorld);
      if ((_p0.y + _p1.y + _p2.y) / 3 > 1.8) continue;
      _e1.subVectors(_p1, _p0);
      _e2.subVectors(_p2, _p0);
      _cr.crossVectors(_e1, _e2);
      const area = 0.5 * _cr.length();
      if (area > 0 && _cr.y / (2 * area) > 0.25) upArea += area;
    }
    if (upArea > 0) {
      for (const m of [mesh.material].flat()) {
        outsideArea.set(m, (outsideArea.get(m) ?? 0) + upArea);
      }
    }
  });
  const outsideAtlas = new Set<THREE.Material>();
  for (const [m, area] of outsideArea) {
    if (area >= 0.1) outsideAtlas.add(m);
  }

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

      const casters = outsideAtlas.has(mat);
      const matte = isMatte(mat as THREE.MeshStandardMaterial);
      const defines = `${casters ? '#define ROOM_CASTERS\n' : ''}${matte ? '#define ROOM_MATTE\n' : ''}`;
      const prevCompile = mat.onBeforeCompile;
      mat.onBeforeCompile = (shader, renderer) => {
        prevCompile?.call(mat, shader, renderer);
        Object.assign(shader.uniforms, uniforms);

        // Pass world-space position and lightmap UV from vertex to fragment shader.
        shader.vertexShader = shader.vertexShader
          .replace(
            '#include <common>',
            `#include <common>
${defines}attribute vec2 aRoomLmUv;
attribute vec2 aRoomGiUv;
attribute vec4 aRoomBevel;
varying vec3 vRoomWorldPos;
varying vec2 vRoomLmUv;
varying vec2 vRoomGiUv;
varying vec4 vRoomBevel;
#ifndef USE_MAP
varying vec3 vRoomObjPos;
#endif
#ifdef ROOM_CASTERS
varying float vRoomStatic;
#endif`,
          )
          .replace(
            '#include <project_vertex>',
            `#include <project_vertex>
vRoomWorldPos = ( modelMatrix * vec4( transformed, 1.0 ) ).xyz;
vRoomLmUv = aRoomLmUv;
vRoomGiUv = aRoomGiUv;
vRoomBevel = aRoomBevel;
#ifndef USE_MAP
// before skinning: moving things keep their pattern
vRoomObjPos = position;
#endif
#ifdef ROOM_CASTERS
// (three defines USE_SKINNING in the vertex shader only)
#ifdef USE_SKINNING
vRoomStatic = 0.0;
#else
vRoomStatic = 1.0;
#endif
#endif`,
          );

        // Declare uniforms, varying, and shadowmask helper in fragment shader.
        shader.fragmentShader = shader.fragmentShader
          .replace(
            '#include <common>',
            `#include <common>
${defines}varying vec3 vRoomWorldPos;
varying vec2 vRoomLmUv;
varying vec2 vRoomGiUv;
varying vec4 vRoomBevel;
#ifndef USE_MAP
varying vec3 vRoomObjPos;
#endif
#ifdef ROOM_CASTERS
varying float vRoomStatic;
#endif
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
uniform mediump sampler2DArray uRoomGiAtlas;
uniform float uRoomGiAtlasEnabled;
uniform vec4 uRoomGiSunLayer;
uniform vec4 uRoomGiSunWeight;
uniform vec3 uRoomGiSunColor;
uniform float uRoomGiBlocks;
uniform vec4 uRoomOccluders[ ${MAX_OCCLUDERS} ];
uniform int uRoomOccluderCount;
uniform highp sampler2DArray uRoomMovingTex;
uniform float uRoomOccMapEnabled;
#ifdef ROOM_CASTERS
${casterGlsl('uRoomMovingTex', CASTER_LAYER, true)}
// the downlights as one (roomCastersDown): about half their spread
#define ROOM_CASTER_OVERHEAD 0.75
#endif
#define ROOM_GI_GROUPS ${giGroups}
#define ROOM_GI_MAX ${giMax}
#define ROOM_ATLAS_AO ${ATLAS_AO_STRENGTH.toFixed(2)}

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

// One in-plane axis of a rounded box edge (see setBoxBevel): s, the coordinate along
// the axis, and h, the half size, in units of the radius; g, the view-space gradient
// of s (pointing along the axis, length 1 / radius). Returns the normal's tilt
// towards that edge, 45 degrees on the edge itself, faded out below ~a pixel.
vec3 roomBevelAxis( float s, float h, vec3 g, float pixel ) {
  float t = 1.0 - ( h - abs( s ) );
  if ( t <= 0.0 ) return vec3( 0.0 );
  float gl = length( g );
  if ( gl < 1e-6 ) return vec3( 0.0 );
  t = min( t, 1.0 );
  float k = smoothstep( 0.5, 2.0, 1.0 / ( gl * pixel ) );
  return sign( s ) * ( g / gl ) * tan( 0.7853982 * t ) * k;
}

// Normal offset of the rounded box edges, in view space, on a face with normal n.
vec3 roomBevelOffset( vec3 n ) {
  if ( vRoomBevel.z <= 0.0 ) return vec3( 0.0 );
  vec3 p = - vViewPosition;
  vec3 dpx = dFdx( p ), dpy = dFdy( p );
  vec2 sx = dFdx( vRoomBevel.xy ), sy = dFdy( vRoomBevel.xy );
  if ( vRoomBevel.z - abs( vRoomBevel.x ) >= 1.0 && vRoomBevel.w - abs( vRoomBevel.y ) >= 1.0 ) return vec3( 0.0 );
  // surface gradients (Mikkelsen): screen derivatives of a value -> its gradient along the face
  vec3 r1 = cross( dpy, n ), r2 = cross( n, dpx );
  float det = dot( dpx, r1 );
  if ( abs( det ) < 1e-20 ) return vec3( 0.0 );
  vec3 gA = ( sx.x * r1 + sy.x * r2 ) / det;
  vec3 gB = ( sx.y * r1 + sy.y * r2 ) / det;
  float pixel = max( length( dpx ), length( dpy ) );
  return roomBevelAxis( vRoomBevel.x, vRoomBevel.z, gA, pixel ) + roomBevelAxis( vRoomBevel.y, vRoomBevel.w, gB, pixel );
}

#ifndef USE_MAP
uniform mediump sampler3D uRoomDetailNoise;
#endif

// Select a light group's pre-sampled shadowmask and moving-thing occlusion from hoisted registers.
float roomSelectShadowMask( int chan, vec4 sm0, vec4 sm1, vec4 occ0, vec4 occ1 ) {
  if ( chan < 0 ) return 1.0;
  float occ = 1.0;
  if ( chan == 0 ) occ = occ0.g;
  else if ( chan == 1 ) occ = occ0.b;
  else if ( chan == 2 ) occ = occ0.a;
  else if ( chan == 3 ) occ = occ1.r;
  else if ( chan == 4 ) occ = occ1.g;
  else if ( chan == 5 ) occ = occ1.b;
  else if ( chan == 6 ) occ = occ1.a;
  float sm = 1.0;
  if ( chan == 0 ) sm = sm0.r;
  else if ( chan == 1 ) sm = sm0.g;
  else if ( chan == 2 ) sm = sm0.b;
  else if ( chan == 3 ) sm = sm0.a;
  else if ( chan == 4 ) sm = sm1.r;
  else if ( chan == 5 ) sm = sm1.g;
  else if ( chan == 6 ) sm = sm1.b;
  else if ( chan == 7 ) sm = sm1.a;
  return sm * occ;
}`,
          )
          // 6. Fine grain in colour: the tiling noise at 2 mm a texel, plus a second
          //    lookup ~3.7x coarser along swapped axes so the 12.8 cm repeat doesn't line up
          .replace(
            '#include <color_fragment>',
            `#include <color_fragment>
#ifndef USE_MAP
vec2 roomGrain = vec2( 0.0 );
if ( diffuseColor.a > 0.99 ) {
  roomGrain = texture( uRoomDetailNoise, vRoomObjPos * ${(1 / DETAIL_TILE).toFixed(4)} ).rg - 0.5;
  float roomGrainMid = texture( uRoomDetailNoise, vRoomObjPos.zxy * ${(1 / DETAIL_TILE / 3.7).toFixed(4)} + 0.37 ).r - 0.5;
  diffuseColor.rgb *= 1.0 + 0.08 * roomGrain.x + 0.05 * roomGrainMid;
}
#endif`,
          )
          // ...and roughness (its own channel)
          .replace(
            '#include <roughnessmap_fragment>',
            `#include <roughnessmap_fragment>
#ifndef USE_MAP
if ( diffuseColor.a > 0.99 ) {
  roughnessFactor = clamp( roughnessFactor + 0.1 * roomGrain.y, 0.0, 1.0 );
}
#endif`,
          )
          // 5. Rounded box edges bend the normal (and the clearcoat's)
          .replace(
            '#include <normal_fragment_maps>',
            `#include <normal_fragment_maps>
vec3 roomBevel = roomBevelOffset( nonPerturbedNormal );
if ( dot( roomBevel, roomBevel ) > 0.0 ) normal = normalize( normal + roomBevel );`,
          )
          .replace(
            '#include <clearcoat_normal_fragment_maps>',
            `#include <clearcoat_normal_fragment_maps>
#ifdef USE_CLEARCOAT
if ( dot( roomBevel, roomBevel ) > 0.0 ) clearcoatNormal = normalize( clearcoatNormal + roomBevel );
#endif`,
          )
          // 7. Specular anti-aliasing for what the normal map and the rounded edges add
          .replace(
            '#include <lights_physical_fragment>',
            `#include <lights_physical_fragment>
#ifdef USE_NORMALMAP
{
  vec3 roomDnx = dFdx( normal - nonPerturbedNormal ), roomDny = dFdy( normal - nonPerturbedNormal );
  float roomKernel = min( 0.5 * ( dot( roomDnx, roomDnx ) + dot( roomDny, roomDny ) ), 0.18 );
  float roomA = material.roughness * material.roughness;
  material.roughness = min( sqrt( sqrt( roomA * roomA + roomKernel ) ), 1.0 );
}
#else
if ( vRoomBevel.z > 0.0 ) {
  vec3 roomDnx = dFdx( normal - nonPerturbedNormal ), roomDny = dFdy( normal - nonPerturbedNormal );
  float roomKernel = min( 0.5 * ( dot( roomDnx, roomDnx ) + dot( roomDny, roomDny ) ), 0.18 );
  float roomA = material.roughness * material.roughness;
  material.roughness = min( sqrt( sqrt( roomA * roomA + roomKernel ) ), 1.0 );
}
#endif`,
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
          // 9. Matte materials: the direct light's specular as a second, Lambertian layer
          .replace('#include <lights_physical_pars_fragment>', `#include <lights_physical_pars_fragment>\n${MATTE_GLSL}`)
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
// on the atlas surfaces (a missing attribute reads 0: the character)
bool roomAtlasGi = uRoomGiEnabled > 0.5 && uRoomGiAtlasEnabled > 0.5 && vRoomGiUv.x > 0.0 && vRoomLmUv.y >= 0.0;
if ( roomAtlasGi ) {
  vec3 gi = texture( uRoomGiAtlas, vec3( vRoomGiUv, 0.0 ) ).rgb * uRoomGiSkyWeight;
  for ( int g = 0; g < ROOM_GI_GROUPS; g++ ) {
    if ( uRoomGiWeights[ g ] > 0.0 ) gi += texture( uRoomGiAtlas, vec3( vRoomGiUv, float( 1 + g ) ) ).rgb * uRoomGiWeights[ g ];
  }
  if ( uRoomGiSunLayer.x >= 0.0 ) {
    vec3 sun = texture( uRoomGiAtlas, vec3( vRoomGiUv, uRoomGiSunLayer.x ) ).rgb * uRoomGiSunWeight.x
      + texture( uRoomGiAtlas, vec3( vRoomGiUv, uRoomGiSunLayer.y ) ).rgb * uRoomGiSunWeight.y
      + texture( uRoomGiAtlas, vec3( vRoomGiUv, uRoomGiSunLayer.z ) ).rgb * uRoomGiSunWeight.z
      + texture( uRoomGiAtlas, vec3( vRoomGiUv, uRoomGiSunLayer.w ) ).rgb * uRoomGiSunWeight.w;
    gi += sun * uRoomGiSunColor;
  }
  irradiance += gi * uRoomGiIntensity;
} else if ( uRoomGiEnabled > 0.5 ) {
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
  float giDepth = uRoomGiDims.z * uRoomGiBlocks;
  vec3 gi = vec3( 0.0 );
  for ( int g = 0; g < ROOM_GI_GROUPS; g++ ) {
    if ( uRoomGiWeights[ g ] > 0.0 ) {
      float giW = ( float( 4 + g ) * uRoomGiDims.z + giSlice ) / giDepth;
      vec3 giL0 = texture( uRoomGiMap, vec3( giUv, giW ) ).rgb;
      gi += 0.886227 * giL0 * uRoomGiWeights[ g ];
    }
  }
  vec3 giC0 = texture( uRoomGiMap, vec3( giUv, ( 0.0 * uRoomGiDims.z + giSlice ) / giDepth ) ).rgb;
  vec3 giC1 = texture( uRoomGiMap, vec3( giUv, ( 1.0 * uRoomGiDims.z + giSlice ) / giDepth ) ).rgb;
  vec3 giC2 = texture( uRoomGiMap, vec3( giUv, ( 2.0 * uRoomGiDims.z + giSlice ) / giDepth ) ).rgb;
  vec3 giC3 = texture( uRoomGiMap, vec3( giUv, ( 3.0 * uRoomGiDims.z + giSlice ) / giDepth ) ).rgb;
  vec3 giSky = max( vec3( 0.0 ), 0.886227 * giC0 + 1.023328 * ( giC1 * giWorldN.y + giC2 * giWorldN.z + giC3 * giWorldN.x ) );
  gi += giSky * uRoomGiSkyWeight;
  // the sun: its four grid directions' slices (atlas layer 1 + groups + s is volume slice 4 + groups + s)
  if ( uRoomGiSunLayer.x >= 0.0 ) {
    vec4 sl = ( ( uRoomGiSunLayer + 3.0 ) * uRoomGiDims.z + giSlice ) / giDepth;
    vec3 sun = texture( uRoomGiMap, vec3( giUv, sl.x ) ).rgb * uRoomGiSunWeight.x
      + texture( uRoomGiMap, vec3( giUv, sl.y ) ).rgb * uRoomGiSunWeight.y
      + texture( uRoomGiMap, vec3( giUv, sl.z ) ).rgb * uRoomGiSunWeight.z
      + texture( uRoomGiMap, vec3( giUv, sl.w ) ).rgb * uRoomGiSunWeight.w;
    gi += 0.886227 * sun * uRoomGiSunColor;
  }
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
    // the bounced-light atlas already has the room-scale occlusion: the AO adds only the finer part
    float aoStrength = roomAtlasGi ? ROOM_ATLAS_AO : hasSurfaceAo ? ( uRoomGiEnabled > 0.5 ? 0.78 : 1.0 ) : ( uRoomGiEnabled > 0.5 ? 0.65 : 1.0 );
    float aoDiffuse = mix( 1.0, aoVal, aoStrength );
    reflectedLight.indirectDiffuse *= aoDiffuse;
    float ndv = clamp( dot( normal, geometryViewDir ), 0.0, 1.0 );
    float specAo = clamp( pow( ndv + aoVal, exp2( -16.0 * material.roughness - 1.0 ) ) - 1.0 + aoVal, 0.0, 1.0 );
    reflectedLight.indirectSpecular *= mix( 1.0, specAo, 0.85 );
  }
  // the moving things, which the bake leaves out: all of it
  if ( uRoomOccMapEnabled > 0.5 && roomHasLm ) {
    reflectedLight.indirectDiffuse *= roomOcc0.r;
    reflectedLight.indirectSpecular *= roomOcc0.r;
  }
#ifdef ROOM_CASTERS
  // the loose things, off the atlas (on it they are in the occlusion map)
  if ( roomCastersHere ) {
    float cao = roomCastersAo( vRoomWorldPos, normalize( transformNormalByInverseViewMatrix( normal, viewMatrix ) ) );
    reflectedLight.indirectDiffuse *= cao;
    reflectedLight.indirectSpecular *= cao;
  }
#endif
}`,
          );
      };
      mat.customProgramCacheKey = () => `room-box-env-surf-ao-sm-gi-occ-bevel-giatlas-occmap-v13-${giGroups}${casters ? '-casters' : ''}${matte ? '-matte' : ''}`;
      mat.needsUpdate = true;
    }
  });
}
