import * as THREE from 'three';
import { FullScreenQuad } from 'three/addons/postprocessing/Pass.js';
import { rasterizeAtlas } from './surfaceBake';
import type { OccluderSet } from './occluders';
import { casterGlsl, createCasterUniforms, type CasterUniforms } from './casterShadows';

/**
 * The moving things' shadows and ambient occlusion on the static surfaces, in the
 * surface atlas's layout (`aRoomLmUv`): two layers of the moving-things texture array,
 * (ambient left, light group 0, 1, 2) and (group 3, 4, 5, 6), each group's share
 * of its lights' direct light the moving things leave (weighted by how much each
 * light gives the texel). The room shader multiplies them into the baked AO and
 * shadowmasks: two texture reads a pixel. They are worked out here, a texel at a
 * time from its world position and normal, only when something has moved.
 *
 * The moving things are the boxes fitted to drawers and doors (occluders.ts) and the
 * loose things' pictures (casterShadows.ts): each of these takes away half what it
 * covers.
 *
 * Surfaces outside the atlas (curved meshes, moving things) get none of it.
 */

/** Most light samples (a spot light: one; a strip: three along it). */
const MAX_SAMPLES = 40;
// Each box occluder softens its AO (matching ROOM_ATLAS_AO = 0.5 / ROOM_CASTER_DARKNESS = 0.5)
// so surfaces close to an open drawer or door keep realistic room-bounce fill instead of going black.
const BOX_AO_STRENGTH = 0.45;
const BOX_SHADOW_STRENGTH = 0.75;
/** Radius of a downlight's glowing disc (m). */
const SPOT_RADIUS = 0.03;

export interface OcclusionLight {
  light: THREE.SpotLight | THREE.RectAreaLight;
  /** Its light group (the shadowmask channel), -1: none. */
  group: number;
}

const GLSL = /* glsl */ `
precision highp float;
precision highp sampler2D;
uniform sampler2D uPos;
uniform sampler2D uNor;
uniform sampler2D uRoomOccTex;
uniform int uRoomOccCount;
uniform int uPart;
uniform int uSampleCount;
uniform vec4 uSamplePos[ ${MAX_SAMPLES} ];  // world position, disc radius
uniform vec4 uSampleDir[ ${MAX_SAMPLES} ];  // the way it shines, cos of the outer cone (-2: a strip)
uniform vec4 uSampleInfo[ ${MAX_SAMPLES} ]; // group, intensity, cos of the inner cone
out vec4 outColor;
// (no arrays indexed by a variable, nor vector components: ANGLE on Metal makes those slow)
uniform highp sampler2DArray uRoomCasterTex;
${casterGlsl('uRoomCasterTex', 0)}

float roomSdBox( vec3 q, vec3 r ) {
  vec3 d = abs( q ) - r;
  return length( max( d, 0.0 ) ) + min( max( d.x, max( d.y, d.z ) ), 0.0 );
}

// One edge of a spherical polygon in Lambert's formula.
float roomEdge( vec3 a, vec3 b, vec3 n ) {
  vec3 c = cross( a, b );
  float s = length( c );
  return dot( n, c ) * ( s > 1e-7 ? atan( s, dot( a, b ) ) / s : 1.0 );
}

// An edge of the outline, clipped at the horizon: adds what is above it, and notes
// where the outline goes below it (outP) and comes back (inP).
void roomClipEdge( vec3 a, vec3 b, vec3 n, inout float sum, inout vec3 outP, inout vec3 inP ) {
  float da = dot( n, a );
  float db = dot( n, b );
  if ( da >= 0.0 && db >= 0.0 ) {
    sum += roomEdge( a, b, n );
  } else if ( da >= 0.0 || db >= 0.0 ) {
    vec3 x = normalize( ( b * da - a * db ) * sign( da - db ) );
    if ( da >= 0.0 ) {
      sum += roomEdge( a, x, n );
      outP = x;
    } else {
      sum += roomEdge( x, b, n );
      inP = x;
    }
  }
}

// The share of the light from the hemisphere above n (cosine-weighted) that a box
// hides from q (both in its frame, half sizes r): its outline as seen from q (a
// hexagon, after Quilez), clipped at the horizon, through Lambert's formula.
float roomBoxAo( vec3 q, vec3 n, vec3 r ) {
  vec3 f = r * vec3( q.x >= 0.0 ? 1.0 : -1.0, q.y >= 0.0 ? 1.0 : -1.0, q.z >= 0.0 ? 1.0 : -1.0 );
  vec3 s = vec3( r.x >= abs( q.x ) ? 1.0 : -1.0, r.y >= abs( q.y ) ? 1.0 : -1.0, r.z >= abs( q.z ) ? 1.0 : -1.0 );
  vec3 v0 = normalize( vec3( 1.0, 1.0, -1.0 ) * f - q );
  vec3 v1 = normalize( vec3( 1.0, s.x, s.x ) * f - q );
  vec3 v2 = normalize( vec3( 1.0, -1.0, 1.0 ) * f - q );
  vec3 v3 = normalize( vec3( s.z, s.z, 1.0 ) * f - q );
  vec3 v4 = normalize( vec3( -1.0, 1.0, 1.0 ) * f - q );
  vec3 v5 = normalize( vec3( s.y, 1.0, s.y ) * f - q );
  float sum = 0.0;
  vec3 outP = vec3( 0.0 );
  vec3 inP = vec3( 0.0 );
  roomClipEdge( v0, v1, n, sum, outP, inP );
  roomClipEdge( v1, v2, n, sum, outP, inP );
  roomClipEdge( v2, v3, n, sum, outP, inP );
  roomClipEdge( v3, v4, n, sum, outP, inP );
  roomClipEdge( v4, v5, n, sum, outP, inP );
  roomClipEdge( v5, v0, n, sum, outP, inP );
  if ( dot( outP, outP ) > 0.0 ) sum += roomEdge( outP, inP, n ); // along the horizon
  return abs( sum ) / 6.2831853;
}

// The same for a sphere (d: its centre from the point), after Quilez and Lagarde.
float roomSphereAo( vec3 d, float r, vec3 n ) {
  float l = length( d );
  float nl = dot( n, d / l );
  float h2 = ( l * l ) / ( r * r );
  float k2 = 1.0 - h2 * nl * nl;
  float res = max( 0.0, nl ) / h2;
  if ( k2 > 0.001 ) {
    res = nl * acos( -nl * sqrt( ( h2 - 1.0 ) / ( 1.0 - nl * nl ) ) ) - sqrt( k2 * ( h2 - 1.0 ) );
    res = ( res / h2 + atan( sqrt( k2 / ( h2 - 1.0 ) ) ) ) / 3.141593;
  }
  return res;
}

float roomCoverEdge( vec3 c0, vec3 c1, vec3 q, vec3 l, float d ) {
  vec3 nn = normalize( cross( c0 - q, c1 - q ) );
  return min( d, dot( nn, l ) * ( dot( nn, q ) > 0.0 ? -1.0 : 1.0 ) ); // the box on its positive side
}

// How much of a light's disc (direction l, angular radius a) a box hides from q (in its
// frame): from the angle between l and the box's outline, whose edges are the box edges
// with one face toward q and the other away.
float roomBoxCover( vec3 q, vec3 r, vec3 l, float a ) {
  bvec3 fp = greaterThan( q, r );
  bvec3 fn = lessThan( q, -r );
  float d = 1.0;
  // along x, between the y and z faces
  if ( fp.y != fp.z ) d = roomCoverEdge( vec3( -r.x, r.y, r.z ), vec3( r.x, r.y, r.z ), q, l, d );
  if ( fp.y != fn.z ) d = roomCoverEdge( vec3( -r.x, r.y, -r.z ), vec3( r.x, r.y, -r.z ), q, l, d );
  if ( fn.y != fp.z ) d = roomCoverEdge( vec3( -r.x, -r.y, r.z ), vec3( r.x, -r.y, r.z ), q, l, d );
  if ( fn.y != fn.z ) d = roomCoverEdge( vec3( -r.x, -r.y, -r.z ), vec3( r.x, -r.y, -r.z ), q, l, d );
  // along y, between the z and x faces
  if ( fp.z != fp.x ) d = roomCoverEdge( vec3( r.x, -r.y, r.z ), vec3( r.x, r.y, r.z ), q, l, d );
  if ( fp.z != fn.x ) d = roomCoverEdge( vec3( -r.x, -r.y, r.z ), vec3( -r.x, r.y, r.z ), q, l, d );
  if ( fn.z != fp.x ) d = roomCoverEdge( vec3( r.x, -r.y, -r.z ), vec3( r.x, r.y, -r.z ), q, l, d );
  if ( fn.z != fn.x ) d = roomCoverEdge( vec3( -r.x, -r.y, -r.z ), vec3( -r.x, r.y, -r.z ), q, l, d );
  // along z, between the x and y faces
  if ( fp.x != fp.y ) d = roomCoverEdge( vec3( r.x, r.y, -r.z ), vec3( r.x, r.y, r.z ), q, l, d );
  if ( fp.x != fn.y ) d = roomCoverEdge( vec3( r.x, -r.y, -r.z ), vec3( r.x, -r.y, r.z ), q, l, d );
  if ( fn.x != fp.y ) d = roomCoverEdge( vec3( -r.x, r.y, -r.z ), vec3( -r.x, r.y, r.z ), q, l, d );
  if ( fn.x != fn.y ) d = roomCoverEdge( vec3( -r.x, -r.y, -r.z ), vec3( -r.x, -r.y, r.z ), q, l, d );
  return smoothstep( -a, a, asin( clamp( d, -1.0, 1.0 ) ) );
}

float roomSphereCover( vec3 d, float r, vec3 l, float a ) {
  float dl = length( d );
  return smoothstep( -a, a, asin( min( 1.0, r / dl ) ) - acos( clamp( dot( l, d / dl ), -1.0, 1.0 ) ) );
}

// One moving thing, read from the texture: centre, bounding radius, axes (columns),
// half sizes, sphere or box, weight.
struct RoomOcc { vec3 c; float R; mat3 axes; vec3 r; bool sph; float w; };
RoomOcc roomOccAt( int i, vec4 t0 ) {
  vec4 t1 = texelFetch( uRoomOccTex, ivec2( 1, i ), 0 );
  vec4 t2 = texelFetch( uRoomOccTex, ivec2( 2, i ), 0 );
  vec4 t3 = texelFetch( uRoomOccTex, ivec2( 3, i ), 0 );
  float w = texelFetch( uRoomOccTex, ivec2( 4, i ), 0 ).x;
  return RoomOcc( t0.xyz, t0.w, mat3( t1.xyz, t2.xyz, t3.xyz ), vec3( t1.w, t2.w, abs( t3.w ) ), t3.w < 0.0, w );
}

// The share of the ambient light at p (normal n) the moving things leave.
float roomOccAo( vec3 p, vec3 n ) {
  float ao = 1.0;
  for ( int i = 0; i < uRoomOccCount; i++ ) {
    vec4 t0 = texelFetch( uRoomOccTex, ivec2( 0, i ), 0 );
    vec3 dc = t0.xyz - p;
    float d2 = dot( dc, dc );
    if ( dot( n, dc ) < -t0.w || d2 > 36.0 * t0.w * t0.w ) continue; // below the horizon, or far
    RoomOcc o = roomOccAt( i, t0 );
    vec3 q = -dc * o.axes;
    if ( ( o.sph ? sqrt( d2 ) - o.r.x : roomSdBox( q, o.r ) ) < 0.002 ) continue; // its own surface
    ao *= 1.0 - ${BOX_AO_STRENGTH.toFixed(2)} * o.w * clamp( o.sph ? roomSphereAo( dc, o.r.x, n ) : roomBoxAo( q, n * o.axes, o.r ), 0.0, 1.0 );
  }
  return ao;
}

// The share of a light (world position lp, disc radius lr) the moving things leave at p.
float roomOccShadow( vec3 p, vec3 lp, float lr ) {
  vec3 ld = lp - p;
  float D = length( ld );
  ld /= D;
  float a = max( atan( lr / D ), 1e-3 );
  float vis = 1.0;
  for ( int i = 0; i < uRoomOccCount; i++ ) {
    vec4 t0 = texelFetch( uRoomOccTex, ivec2( 0, i ), 0 );
    vec3 dc = t0.xyz - p;
    float R = t0.w;
    float along = dot( dc, ld );
    if ( along + R < 0.0 || along - R > D ) continue; // behind the point, or past the light
    float reach = R + lr * max( along + R, 0.0 ) / D; // the box, and the light's cone there
    if ( dot( dc, dc ) - along * along > reach * reach ) continue;
    RoomOcc o = roomOccAt( i, t0 );
    vec3 q = -dc * o.axes;
    if ( ( o.sph ? length( dc ) - o.r.x : roomSdBox( q, o.r ) ) < 0.002 ) continue; // its own surface
    vis *= 1.0 - ${BOX_SHADOW_STRENGTH.toFixed(2)} * o.w * ( o.sph ? roomSphereCover( dc, o.r.x, ld, a ) : roomBoxCover( q, o.r, ld * o.axes, a ) );
  }
  return uRoomCasterCount > 0 ? vis * roomCastersVis( p, lp, lr ) : vis;
}
void main() {
  ivec2 t = ivec2( gl_FragCoord.xy );
  vec4 P = texelFetch( uPos, t, 0 );
  if ( P.w < 0.5 ) { outColor = vec4( 1.0 ); return; }
  vec3 n = texelFetch( uNor, t, 0 ).xyz;
  vec3 p = P.xyz + n * 0.005;
  vec4 num = vec4( 0.0 );
  vec4 den = vec4( 0.0 );
  for ( int j = 0; j < uSampleCount; j++ ) {
    vec4 info = uSampleInfo[ j ];
    int slot = uPart == 0 ? int( info.x ) + 1 : int( info.x ) - 3;
    if ( slot < ( uPart == 0 ? 1 : 0 ) || slot > 3 ) continue;
    vec4 lp = uSamplePos[ j ];
    vec4 ld = uSampleDir[ j ];
    vec3 d = lp.xyz - p;
    float d2 = dot( d, d );
    vec3 l = d * inversesqrt( d2 );
    float cs = dot( n, l );
    if ( cs <= 0.0 ) continue;
    float cl = dot( -l, ld.xyz );
    float cone = ld.w < -1.5 ? max( cl, 0.0 ) : smoothstep( ld.w, info.z, cl );
    float e = info.y * cs * cone / d2;
    if ( e <= 0.0 ) continue;
    vec4 m = vec4( equal( ivec4( slot ), ivec4( 0, 1, 2, 3 ) ) );
    num += m * e * roomOccShadow( p, lp.xyz, lp.w );
    den += m * e;
  }
  vec4 vis = vec4( 1.0 );
  if ( den.x > 0.0 ) vis.x = num.x / den.x;
  if ( den.y > 0.0 ) vis.y = num.y / den.y;
  if ( den.z > 0.0 ) vis.z = num.z / den.z;
  if ( den.w > 0.0 ) vis.w = num.w / den.w;
  if ( uPart == 0 ) vis.x = roomOccAo( p, n ) * ( uRoomCasterCount > 0 ? roomCastersAo( p, n ) : 1.0 );
  outColor = vis;
}
`;

export class OcclusionMap {
  private quad: FullScreenQuad;
  private material: THREE.ShaderMaterial;
  private posTex: THREE.DataTexture;
  private norTex: THREE.DataTexture;

  readonly size: number;

  /**
   * Draws into layers 0 and 1 of `target` (the moving-things texture array). The loose
   * things: their uniforms (shared with the room shader) and pictures from layer 0.
   */
  constructor(
    private target: THREE.WebGLArrayRenderTarget,
    rasterTris: Float32Array,
    casters: CasterUniforms = createCasterUniforms(),
    casterTex: THREE.Texture | null = null,
  ) {
    const size = (this.size = target.width);
    const { pos, nor } = gbuffer(size, rasterTris);
    const posTex = new THREE.DataTexture(pos, size, size, THREE.RGBAFormat, THREE.FloatType);
    posTex.minFilter = posTex.magFilter = THREE.NearestFilter;
    posTex.needsUpdate = true;
    this.posTex = posTex;
    // Unit normals fit cleanly in FP16, halving normal G-buffer VRAM and fetch bandwidth.
    const norHalf = new Uint16Array(nor.length);
    for (let i = 0; i < nor.length; i++) norHalf[i] = THREE.DataUtils.toHalfFloat(nor[i]);
    const norTex = new THREE.DataTexture(norHalf, size, size, THREE.RGBAFormat, THREE.HalfFloatType);
    norTex.minFilter = norTex.magFilter = THREE.NearestFilter;
    norTex.needsUpdate = true;
    this.norTex = norTex;
    this.material = new THREE.ShaderMaterial({
      glslVersion: THREE.GLSL3,
      uniforms: {
        // the same objects as the room shader's: CasterShadows.update moves both
        uRoomCasterCount: casters.uRoomCasterCount,
        uRoomCasterToLocal: casters.uRoomCasterToLocal,
        uRoomCasterBox: casters.uRoomCasterBox,
        uRoomCasterSphere: casters.uRoomCasterSphere,
        uRoomCasterTex: { value: casterTex },
        uPos: { value: this.posTex },
        uNor: { value: this.norTex },
        uRoomOccTex: { value: null },
        uRoomOccCount: { value: 0 },
        uPart: { value: 0 },
        uSampleCount: { value: 0 },
        uSamplePos: { value: Array.from({ length: MAX_SAMPLES }, () => new THREE.Vector4()) },
        uSampleDir: { value: Array.from({ length: MAX_SAMPLES }, () => new THREE.Vector4()) },
        uSampleInfo: { value: Array.from({ length: MAX_SAMPLES }, () => new THREE.Vector4()) },
      },
      vertexShader: 'void main() { gl_Position = vec4( position.xy * 2.0, 0.0, 1.0 ); }',
      fragmentShader: GLSL,
      depthTest: false,
      depthWrite: false,
    });
    this.quad = new FullScreenQuad(this.material);
  }

  /** The room lights, each with its light group (as the shadowmask channels). */
  setLights(lights: OcclusionLight[]) {
    const u = this.material.uniforms;
    const pos = u.uSamplePos.value as THREE.Vector4[];
    const dir = u.uSampleDir.value as THREE.Vector4[];
    const info = u.uSampleInfo.value as THREE.Vector4[];
    const p = new THREE.Vector3();
    const t = new THREE.Vector3();
    const q = new THREE.Quaternion();
    const axis = new THREE.Vector3();
    let k = 0;
    for (const { light, group } of lights) {
      if (group < 0 || group > 6) continue;
      light.updateWorldMatrix(true, false);
      light.getWorldPosition(p);
      if ((light as THREE.SpotLight).isSpotLight) {
        if (k >= MAX_SAMPLES) break;
        const s = light as THREE.SpotLight;
        s.target.getWorldPosition(t);
        t.sub(p).normalize();
        pos[k].set(p.x, p.y, p.z, SPOT_RADIUS);
        dir[k].set(t.x, t.y, t.z, Math.cos(s.angle));
        info[k].set(group, (s.userData.baseIntensity ?? s.intensity) || 1, Math.cos(s.angle * (1 - s.penumbra)), 0);
        k++;
      } else {
        const r = light as THREE.RectAreaLight;
        r.getWorldQuaternion(q);
        t.set(0, 0, -1).applyQuaternion(q); // a RectAreaLight shines along its -z
        const wide = r.width >= r.height;
        axis.set(wide ? 1 : 0, wide ? 0 : 1, 0).applyQuaternion(q);
        const half = Math.max(r.width, r.height) / 2;
        const radius = Math.max(Math.min(r.width, r.height) / 2, half / 3);
        const strength = ((r.userData.baseIntensity ?? r.intensity) || 1) * r.width * r.height;
        for (let i = -1; i <= 1 && k < MAX_SAMPLES; i++, k++) {
          pos[k].set(p.x + axis.x * half * 0.667 * i, p.y + axis.y * half * 0.667 * i, p.z + axis.z * half * 0.667 * i, radius);
          dir[k].set(t.x, t.y, t.z, -2);
          info[k].set(group, strength / 3, 0, 0);
        }
      }
    }
    u.uSampleCount.value = k;
  }

  /** Works the two textures out again for the occluders and the loose things where they are now. */
  render(renderer: THREE.WebGLRenderer, occluders: OccluderSet) {
    const u = this.material.uniforms;
    u.uRoomOccTex.value = occluders.texture;
    u.uRoomOccCount.value = occluders.count;
    const prev = renderer.getRenderTarget();
    for (let part = 0; part < 2; part++) {
      u.uPart.value = part;
      renderer.setRenderTarget(this.target, part);
      this.quad.render(renderer);
    }
    renderer.setRenderTarget(prev);
  }

  dispose() {
    this.posTex.dispose();
    this.norTex.dispose();
    this.material.dispose();
    this.quad.dispose();
  }
}

/**
 * Each texel's world position and normal (w: 1 on a surface), with the empty texels
 * round each chart filled from their neighbours, so filtering at a chart's edge reads
 * values from the chart.
 */
function gbuffer(size: number, rasterTris: Float32Array): { pos: Float32Array; nor: Float32Array } {
  const g = rasterizeAtlas(size, rasterTris);
  const n = size * size;
  const pos = new Float32Array(n * 4);
  const nor = new Float32Array(n * 4);
  let filled = new Uint8Array(n);
  for (let i = 0; i < n; i++) {
    if (g.chartBuf[i] === 0) continue;
    filled[i] = 1;
    for (let c = 0; c < 3; c++) {
      pos[i * 4 + c] = g.posBuf[i * 3 + c];
      nor[i * 4 + c] = g.norBuf[i * 3 + c];
    }
    pos[i * 4 + 3] = 1;
  }
  for (let pass = 0; pass < 2; pass++) {
    const next = filled.slice();
    for (let y = 0; y < size; y++) {
      for (let x = 0; x < size; x++) {
        const i = y * size + x;
        if (filled[i]) continue;
        for (let dy = -1; dy <= 1 && !next[i]; dy++) {
          for (let dx = -1; dx <= 1; dx++) {
            const xx = x + dx, yy = y + dy;
            if (xx < 0 || yy < 0 || xx >= size || yy >= size) continue;
            const j = yy * size + xx;
            if (!filled[j]) continue;
            for (let c = 0; c < 4; c++) {
              pos[i * 4 + c] = pos[j * 4 + c];
              nor[i * 4 + c] = nor[j * 4 + c];
            }
            next[i] = 1;
            break;
          }
        }
      }
    }
    filled = next;
  }
  return { pos, nor };
}
