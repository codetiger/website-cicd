import * as THREE from 'three';
import { FullScreenQuad } from 'three/addons/postprocessing/Pass.js';
import { MAX_GI_GROUPS } from './volumeGi';
import type { RoomShaderUniforms } from './roomShaders';

const COMPOSITE_VERT = /* glsl */ `
void main() {
  gl_Position = vec4( position.xy * 2.0, 0.0, 1.0 );
}
`;

const COMPOSITE_FRAG = /* glsl */ `
precision highp float;
precision mediump sampler2DArray;
uniform mediump sampler2DArray uGiAtlas;
uniform float uRoomGiSkyWeight;
uniform float uRoomGiWeights[ ${MAX_GI_GROUPS} ];
uniform float uRoomGiGroupCount;
uniform vec4 uRoomGiSunLayer;
uniform vec4 uRoomGiSunWeight;
uniform vec3 uRoomGiSunColor;
uniform float uRoomGiIntensity;
out vec4 outColor;

void main() {
  ivec2 t = ivec2( gl_FragCoord.xy );
  vec3 gi = texelFetch( uGiAtlas, ivec3( t, 0 ), 0 ).rgb * uRoomGiSkyWeight;
  int groups = int( uRoomGiGroupCount + 0.5 );
  for ( int g = 0; g < ${MAX_GI_GROUPS}; g++ ) {
    if ( g >= groups ) break;
    if ( uRoomGiWeights[ g ] > 0.0 ) {
      gi += texelFetch( uGiAtlas, ivec3( t, 1 + g ), 0 ).rgb * uRoomGiWeights[ g ];
    }
  }
  if ( uRoomGiSunLayer.x >= 0.0 ) {
    vec3 sun = texelFetch( uGiAtlas, ivec3( t, int( uRoomGiSunLayer.x + 0.5 ) ), 0 ).rgb * uRoomGiSunWeight.x
      + texelFetch( uGiAtlas, ivec3( t, int( uRoomGiSunLayer.y + 0.5 ) ), 0 ).rgb * uRoomGiSunWeight.y
      + texelFetch( uGiAtlas, ivec3( t, int( uRoomGiSunLayer.z + 0.5 ) ), 0 ).rgb * uRoomGiSunWeight.z
      + texelFetch( uGiAtlas, ivec3( t, int( uRoomGiSunLayer.w + 0.5 ) ), 0 ).rgb * uRoomGiSunWeight.w;
    gi += sun * uRoomGiSunColor;
  }
  outColor = vec4( gi * uRoomGiIntensity, 1.0 );
}
`;

/**
 * Composites the active layers of the bounced-light atlas (sky + enabled light groups +
 * 4 sun-grid layers) into a single 2D RGBA16F texture whenever lighting weights change.
 * The room fragment shader then does 1 texture2D lookup per pixel instead of up to 10
 * sampler2DArray lookups.
 */
export class GiAtlasCompositor {
  private target: THREE.WebGLRenderTarget;
  private material: THREE.ShaderMaterial;
  private quad: FullScreenQuad;

  constructor(size: number, uniforms: RoomShaderUniforms) {
    this.target = new THREE.WebGLRenderTarget(size, size, {
      type: THREE.HalfFloatType,
      format: THREE.RGBAFormat,
      minFilter: THREE.LinearFilter,
      magFilter: THREE.LinearFilter,
      depthBuffer: false,
      stencilBuffer: false,
    });
    this.target.texture.wrapS = THREE.ClampToEdgeWrapping;
    this.target.texture.wrapT = THREE.ClampToEdgeWrapping;
    this.target.texture.colorSpace = THREE.NoColorSpace;
    this.target.texture.name = 'GiAtlasCompositor.result';

    this.material = new THREE.ShaderMaterial({
      glslVersion: THREE.GLSL3,
      uniforms: {
        uGiAtlas: { value: null },
        uRoomGiSkyWeight: uniforms.uRoomGiSkyWeight,
        uRoomGiWeights: uniforms.uRoomGiWeights,
        uRoomGiGroupCount: uniforms.uRoomGiGroupCount,
        uRoomGiSunLayer: uniforms.uRoomGiSunLayer,
        uRoomGiSunWeight: uniforms.uRoomGiSunWeight,
        uRoomGiSunColor: uniforms.uRoomGiSunColor,
        uRoomGiIntensity: uniforms.uRoomGiIntensity,
      },
      vertexShader: COMPOSITE_VERT,
      fragmentShader: COMPOSITE_FRAG,
      depthTest: false,
      depthWrite: false,
    });
    this.quad = new FullScreenQuad(this.material);
  }

  get texture(): THREE.Texture {
    return this.target.texture;
  }

  render(renderer: THREE.WebGLRenderer, atlas: THREE.DataArrayTexture) {
    this.material.uniforms.uGiAtlas.value = atlas;
    const prev = renderer.getRenderTarget();
    renderer.setRenderTarget(this.target);
    this.quad.render(renderer);
    renderer.setRenderTarget(prev);
  }

  dispose() {
    this.target.dispose();
    this.material.dispose();
    this.quad.dispose();
  }
}
