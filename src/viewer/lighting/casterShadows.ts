import * as THREE from 'three';

/**
 * Shadows of the loose things (`physics:`: the chair, the ball, the pillows) from the room lights,
 * from a top-down picture of each taken once, at load. The picture is the thing's
 * coverage seen from above in its own frame, in four height slices (RGBA), with
 * mipmaps for blur. A ray from a point to a light is followed through the slices,
 * reading each where the ray crosses it at the blur its penumbra calls for (sharp where
 * the thing nearly touches, soft higher up), so moving the thing moves only a matrix.
 * A swivel chair is two: its base and its seat, which turn apart. The ball is a sphere:
 * its picture is taken in the world's axes and follows only its centre, so it doesn't
 * turn as the ball rolls.
 *
 * Who follows the rays: on the atlas surfaces, the occlusion map (occlusionMap.ts), a
 * texel at a time when one of them has moved; the room shader only reads the result.
 * On the static surfaces outside the atlas (curved: the mattress, the cushions), the
 * room shader itself, a pixel and a light at a time, and only in the materials drawn on
 * them (ROOM_CASTERS in roomShaders.ts). Doing that on every surface was ~11 ms of a
 * 36 ms frame (M2 Pro, Chrome, 2880x1361, every light on).
 */

/** The pictures' first layer in the moving-things texture array (occlusionMap.ts has 0 and 1). */
export const CASTER_LAYER = 2;
export const MAX_CASTERS = 5;

interface Caster {
  object: THREE.Object3D;
  /** Follows only the object's position (a ball), not its turn. */
  centreOnly: boolean;
  /**
   * The picture's origin (centred across, at its lowest point): in the object's frame, or
   * (centreOnly) in the world's axes from the thing's centre.
   */
  local: THREE.Vector3;
  /** centreOnly: the thing's centre in the object's frame, which it rolls about. */
  centre: THREE.Vector3;
  /** World bounding sphere radius. */
  radius: number;
}

export interface CasterUniforms {
  uRoomCasterCount: { value: number };
  /** World to the picture's frame (x, z across it from its centre, y up from its lowest slice). */
  uRoomCasterToLocal: { value: THREE.Matrix4[] };
  /** Half the picture's width (m), one slice's height, a texel's size, the last mip level. */
  uRoomCasterBox: { value: THREE.Vector4[] };
  /** World centre and radius of each, for a quick test. */
  uRoomCasterSphere: { value: THREE.Vector4[] };
}

export function createCasterUniforms(): CasterUniforms {
  return {
    uRoomCasterCount: { value: 0 },
    uRoomCasterToLocal: { value: Array.from({ length: MAX_CASTERS }, () => new THREE.Matrix4()) },
    uRoomCasterBox: { value: Array.from({ length: MAX_CASTERS }, () => new THREE.Vector4()) },
    uRoomCasterSphere: { value: Array.from({ length: MAX_CASTERS }, () => new THREE.Vector4()) },
  };
}

/** Writes each fragment into its height slice's channel (max blending keeps any cover). */
const captureMaterial = () =>
  new THREE.ShaderMaterial({
    uniforms: { uHalf: { value: 1 }, uSlice: { value: 1 } },
    vertexShader: /* glsl */ `
      uniform float uHalf;
      varying float vY;
      void main() {
        vec4 p = modelMatrix * vec4( position, 1.0 ); // in the picture's frame
        vY = p.y;
        gl_Position = vec4( p.x / uHalf, p.z / uHalf, 0.5, 1.0 );
      }`,
    fragmentShader: /* glsl */ `
      uniform float uSlice;
      varying float vY;
      void main() {
        float k = clamp( floor( vY / uSlice ), 0.0, 3.0 );
        gl_FragColor = vec4( equal( vec4( k ), vec4( 0.0, 1.0, 2.0, 3.0 ) ) );
      }`,
    side: THREE.DoubleSide,
    depthTest: false,
    depthWrite: false,
    blending: THREE.CustomBlending,
    blendEquation: THREE.MaxEquation,
    blendSrc: THREE.OneFactor,
    blendDst: THREE.OneFactor,
  });

const _casterP = new THREE.Vector3();
const _casterCentre = new THREE.Vector3();
const _casterT = new THREE.Matrix4();
const _casterInv = new THREE.Matrix4();

export class CasterShadows {
  private casters: Caster[] = [];
  private uniforms: CasterUniforms;
  /**
   * The pictures again, a layer each from 0, for the occlusion map: it draws into the
   * moving-things array, so it can't read them there.
   */
  private own: THREE.WebGLArrayRenderTarget;
  private last: number[] = [];

  /**
   * Takes the pictures, into `target` from CASTER_LAYER (mipmapped) and into a texture
   * of their own; call before optimizeStaticMeshes (it reads the meshes where they are).
   */
  constructor(renderer: THREE.WebGLRenderer, root: THREE.Object3D, uniforms: CasterUniforms, target: THREE.WebGLArrayRenderTarget) {
    this.uniforms = uniforms;
    this.own = new THREE.WebGLArrayRenderTarget(target.width, target.height, MAX_CASTERS, {
      type: THREE.UnsignedByteType,
      minFilter: THREE.LinearMipmapLinearFilter,
      magFilter: THREE.LinearFilter,
      generateMipmaps: true,
      depthBuffer: false,
    });
    root.updateMatrixWorld(true);
    const parts: { object: THREE.Object3D; centreOnly: boolean }[] = [];
    root.traverse((o) => {
      const def = o.userData.physics as { swivel?: boolean; shape?: string } | undefined;
      if (!def || !o.visible) return;
      const base = def.swivel ? o.getObjectByName('base') : undefined;
      const swivel = def.swivel ? o.getObjectByName('swivel') : undefined;
      if (base && swivel) parts.push({ object: base, centreOnly: false }, { object: swivel, centreOnly: false });
      else parts.push({ object: o, centreOnly: def.shape === 'sphere' });
    });

    const material = captureMaterial();
    const scene = new THREE.Scene();
    const camera = new THREE.OrthographicCamera();
    const prevTarget = renderer.getRenderTarget();
    const prevClear = renderer.getClearColor(new THREE.Color());
    const prevAlpha = renderer.getClearAlpha();
    renderer.setClearColor(0x000000, 0);
    const frame = new THREE.Matrix4();
    const inv = new THREE.Matrix4();
    const box = new THREE.Box3();
    const tmp = new THREE.Box3();
    const SIZE = target.width;

    for (const { object, centreOnly } of parts.slice(0, MAX_CASTERS)) {
      const own: THREE.Mesh[] = [];
      object.traverse((c) => {
        const m = c as THREE.Mesh;
        if (m.isMesh && m.visible && m.castShadow && m.geometry) own.push(m);
      });
      // the frame: the object's own (upright), or the world's axes at its centre (a ball
      // rolls about its centre, wherever the object's origin is)
      inv.copy(object.matrixWorld).invert();
      const ownCentre = new THREE.Vector3();
      if (centreOnly) {
        box.makeEmpty();
        for (const m of own) {
          if (!m.geometry.boundingBox) m.geometry.computeBoundingBox();
          box.union(tmp.copy(m.geometry.boundingBox!).applyMatrix4(new THREE.Matrix4().multiplyMatrices(inv, m.matrixWorld)));
        }
        box.getCenter(ownCentre);
        frame.makeTranslation(ownCentre.clone().applyMatrix4(object.matrixWorld));
      } else {
        frame.copy(object.matrixWorld);
      }
      inv.copy(frame).invert();
      const meshes: THREE.Mesh[] = [];
      box.makeEmpty();
      for (const m of own) {
        if (!m.geometry.boundingBox) m.geometry.computeBoundingBox();
        const rel = new THREE.Matrix4().multiplyMatrices(inv, m.matrixWorld);
        box.union(tmp.copy(m.geometry.boundingBox!).applyMatrix4(rel));
        const copy = new THREE.Mesh(m.geometry, material);
        copy.matrixAutoUpdate = false;
        copy.matrix.copy(rel);
        copy.frustumCulled = false;
        meshes.push(copy);
      }
      if (box.isEmpty()) continue;
      const size = box.getSize(new THREE.Vector3());
      const centre = box.getCenter(new THREE.Vector3());
      // twice its width, so the blur fades out inside the picture
      const half = Math.max(size.x, size.z);
      const slice = Math.max(size.y, 0.01) / 4;
      // the picture's frame: centred on it across, its lowest point at 0
      const local = new THREE.Vector3(centre.x, box.min.y, centre.z);
      for (const m of meshes) {
        m.matrix.premultiply(new THREE.Matrix4().makeTranslation(-local.x, -local.y, -local.z));
        scene.add(m);
      }
      material.uniforms.uHalf.value = half;
      material.uniforms.uSlice.value = slice;
      const i = this.casters.length;
      for (const [t, layer] of [[target, CASTER_LAYER + i], [this.own, i]] as const) {
        renderer.setRenderTarget(t, layer);
        renderer.clear();
        renderer.render(scene, camera);
      }
      scene.clear();

      uniforms.uRoomCasterBox.value[i].set(half, slice, (2 * half) / SIZE, Math.log2(SIZE) - 2);
      this.casters.push({
        object,
        centreOnly,
        local,
        centre: ownCentre,
        radius: 0.5 * Math.hypot(size.x, size.y, size.z),
      });
    }
    renderer.setRenderTarget(prevTarget);
    renderer.setClearColor(prevClear, prevAlpha);
    material.dispose();
    // their mipmaps are made: later draws into the target (the occlusion map, at level 0)
    // needn't redo them (without pictures it isn't allocated yet: it needs its levels then)
    if (this.casters.length > 0) target.texture.generateMipmaps = false;

    uniforms.uRoomCasterCount.value = this.casters.length;
    this.update();
  }

  get count() {
    return this.casters.length;
  }

  /** The pictures from layer 0 (for the occlusion map). */
  get texture(): THREE.Texture {
    return this.own.texture;
  }

  describe() {
    return this.casters.map((c) => `${c.object.name || c.object.userData.path}${c.centreOnly ? ' (ball)' : ''}`).join(', ');
  }

  /** Follows the things; true if one moved (the image needs drawing). */
  update(): boolean {
    let changed = false;
    for (let i = 0; i < this.casters.length; i++) {
      const c = this.casters[i];
      c.object.updateWorldMatrix(true, false);
      const m = this.uniforms.uRoomCasterToLocal.value[i];
      const e = c.object.matrixWorld.elements;
      let key = 0;
      for (let k = 0; k < 16; k++) key += e[k] * (k + 1.37);
      if (this.last[i] === key) continue;
      this.last[i] = key;
      changed = true;
      if (c.centreOnly) {
        _casterP.copy(c.centre).applyMatrix4(c.object.matrixWorld).add(c.local);
        m.makeTranslation(-_casterP.x, -_casterP.y, -_casterP.z);
        _casterInv.makeTranslation(_casterP.x, _casterP.y, _casterP.z);
      } else {
        _casterInv.copy(c.object.matrixWorld).multiply(_casterT.makeTranslation(c.local.x, c.local.y, c.local.z));
        m.copy(_casterInv).invert();
      }
      // the sphere's centre: the picture's centre, half its height up
      const box = this.uniforms.uRoomCasterBox.value[i];
      _casterCentre.set(0, box.y * 2, 0).applyMatrix4(_casterInv);
      this.uniforms.uRoomCasterSphere.value[i].set(_casterCentre.x, _casterCentre.y, _casterCentre.z, c.radius);
    }
    return changed;
  }

  dispose() {
    this.casters = [];
    this.uniforms.uRoomCasterCount.value = 0;
    this.own.dispose();
  }
}

/**
 * The shader side: what the loose things leave of a light at a point. `sampler`, a
 * sampler2DArray declared by the shader, holds the pictures from layer `first`. `loop`:
 * the casters in a loop rather than written out, a smaller program (the room shader's:
 * it is drawn everywhere, and its size slows it; the occlusion map's keeps them written
 * out, ANGLE on Metal being slow with arrays indexed by a variable).
 */
export const casterGlsl = (sampler: string, first: number, loop = false) => /* glsl */ `
uniform int uRoomCasterCount;
uniform mat4 uRoomCasterToLocal[ ${MAX_CASTERS} ];
uniform vec4 uRoomCasterBox[ ${MAX_CASTERS} ];
uniform vec4 uRoomCasterSphere[ ${MAX_CASTERS} ];
// One slice (k: its middle, in slices; mask: its channel) of a caster, for the ray from
// a (in the picture's frame) along d to the light.
float roomCasterSlice( float layer, vec4 box, vec3 a, vec3 d, float slope, float r, float k, vec4 mask ) {
  float h = box.y * k;
  float t = ( h - a.y ) / d.y; // along the ray, to the slice's middle
  if ( h - a.y < 0.25 * box.y || t >= 1.0 ) return 1.0; // level with p, or past the light
  vec2 uv = ( a.xz + d.xz * t ) / ( 2.0 * box.x ) + 0.5;
  if ( any( lessThan( uv, vec2( 0.0 ) ) ) || any( greaterThan( uv, vec2( 1.0 ) ) ) ) return 1.0;
  // penumbra (from the light's size), and the slice's thickness seen along the ray
  float w = r * t / max( 1.0 - t, 1e-3 ) + 0.5 * box.y * slope;
  float lod = clamp( log2( max( w, box.z ) / box.z ), 0.0, box.w );
  return 1.0 - dot( textureLod( ${sampler}, vec3( uv, layer ), lod ), mask );
}

// What one caster leaves of the light from L (disc radius r) at p (world).
float roomCasterVis( float layer, mat4 toLocal, vec4 box, vec4 sph, vec3 p, vec3 L, float r ) {
  // quick test: the segment p-L (widened by the light's cone) misses its sphere
  vec3 ld = L - p;
  float D = length( ld );
  vec3 dc = sph.xyz - p;
  float along = dot( dc, ld ) / D;
  if ( along + sph.w < 0.0 || along - sph.w > D ) return 1.0;
  float reach = sph.w + r * max( along + sph.w, 0.0 ) / D;
  if ( dot( dc, dc ) - along * along > reach * reach ) return 1.0;

  vec3 a = ( toLocal * vec4( p, 1.0 ) ).xyz;
  vec3 d = ( toLocal * vec4( L, 1.0 ) ).xyz - a;
  // upside down (a pillow that landed on its back): the same picture, seen from below,
  // its slices in the other order
  vec4 m0 = vec4( 1.0, 0.0, 0.0, 0.0 ), m1 = vec4( 0.0, 1.0, 0.0, 0.0 );
  vec4 m2 = vec4( 0.0, 0.0, 1.0, 0.0 ), m3 = vec4( 0.0, 0.0, 0.0, 1.0 );
  if ( d.y < 0.0 ) {
    a.y = 4.0 * box.y - a.y;
    d.y = -d.y;
    m0 = m0.wzyx; m1 = m1.wzyx; m2 = m2.wzyx; m3 = m3.wzyx;
  }
  if ( d.y < 1e-3 ) return 1.0; // the light is level with it
  float slope = length( d.xz ) / d.y;
  return roomCasterSlice( layer, box, a, d, slope, r, 0.5, m0 )
    * roomCasterSlice( layer, box, a, d, slope, r, 1.5, m1 )
    * roomCasterSlice( layer, box, a, d, slope, r, 2.5, m2 )
    * roomCasterSlice( layer, box, a, d, slope, r, 3.5, m3 );
}

// Each takes away half what it covers (softer, as the bounce off the room would fill it in).
#define ROOM_CASTER_DARKNESS 0.5
float roomCastersVis( vec3 p, vec3 L, float r ) {
  float v = 1.0;
${loop ? `  for ( int i = 0; i < ${MAX_CASTERS}; i++ ) {
    if ( i >= uRoomCasterCount ) break;
    v *= 1.0 - ROOM_CASTER_DARKNESS * ( 1.0 - roomCasterVis( float( ${first} + i ), uRoomCasterToLocal[ i ], uRoomCasterBox[ i ], uRoomCasterSphere[ i ], p, L, r ) );
  }` : Array.from({ length: MAX_CASTERS }, (_, i) =>
  `  if ( uRoomCasterCount > ${i} ) v *= ( 1.0 - ROOM_CASTER_DARKNESS * ( 1.0 - roomCasterVis( ${(first + i).toFixed(1)}, uRoomCasterToLocal[ ${i} ], uRoomCasterBox[ ${i} ], uRoomCasterSphere[ ${i} ], p, L, r ) ) );`,
).join('\n')}
  return v;
}

// The ambient light they leave: a wide light up along the normal, tipped to the sky.
float roomCastersAo( vec3 p, vec3 n ) {
  vec3 dir = normalize( n + vec3( 0.0, 1.0, 0.0 ) );
  return roomCastersVis( p, p + dir * 4.0, 8.0 );
}
`;
