import * as THREE from 'three';
import { RoomEnvironment } from 'three/addons/environments/RoomEnvironment.js';
import { RectAreaLightUniformsLib } from 'three/addons/lights/RectAreaLightUniformsLib.js';
import { Sky } from 'three/addons/objects/Sky.js';
import { Reflector } from 'three/addons/objects/Reflector.js';
import type { BuiltRoom } from '../builder/build';
import { optimizeStaticMeshes } from '../builder/optimize';
import type { EnvironmentDef } from '../room/schema';
import { isReflector } from '../room/userData';
import { BoundedFpsControls } from './controls';
import {
  createRoomShaderUniforms,
  MAX_RECT_SHADOW_LIGHTS,
  MAX_SPOT_SHADOW_LIGHTS,
  patchRoomMaterials,
} from './lighting/roomShaders';
import { dateAtMinutes, sunAt } from './lighting/sun';
import { giLayerCount, sunGridWeights, sunSite } from './lighting/giAtlas';
import { GiAtlasCompositor } from './lighting/giComposite';
import { buildBakeInputs, computeInnerBox } from './lighting/bakeInputs';
import { collectOccluders, type OccluderSet } from './lighting/occluders';
import { OcclusionMap, type OcclusionLight } from './lighting/occlusionMap';
import { CasterShadows, CASTER_LAYER, MAX_CASTERS } from './lighting/casterShadows';
import { collectBakeBuffers, type BakeBuffers } from './lighting/volumeBake';
import { collectGiLightGroups, MAX_GI_GROUPS, type GiLightGroup } from './lighting/volumeGi';
import {
  ATLAS_SIZE,
  createSurfaceBakeTextures,
  prepareSurfaceAtlas,
  type SurfaceAtlasPrep,
  type SurfaceBakeTextures,
} from './lighting/surfaceBake';
import type { BakeWorkerMessage, BakeWorkerRequest, BakeWorkerResponse } from './lighting/bakeWorker';
import { hashBakeInputs, type PrebakedData } from './lighting/bakeCache';
import { GpuTimer } from './gpuTimer';
import { AdaptiveScale } from './renderScale';
// a phone or tablet: a slower GPU and less memory to spare
import { HANDHELD } from './device';
import { PostPipeline } from './postprocess';
import { ExteriorScene } from './exterior';
import { replaceOnce } from './shaderUtils';
import { bakeCodeHash } from 'virtual:bake-code-hash';

/**
 * Resolves after the browser has had a chance to paint (so loading status text shows).
 * The timeout keeps loading going in background tabs, where requestAnimationFrame is paused.
 */
export function nextPaint(): Promise<void> {
  return new Promise((resolve) => {
    const fallback = setTimeout(resolve, 100);
    requestAnimationFrame(() => setTimeout(() => {
      clearTimeout(fallback);
      resolve();
    }));
  });
}

/** Renders a built room with a time-of-day sun and bounded first-person navigation. */
/**
 * Render on demand: a frame is drawn only when the camera moved, something is
 * animating (`onFrame` returns true), or `requestRender()` was called. Then, while
 * nothing changes, still frames refine the image (`STILL_FRAMES`). Where they can't
 * (plan view, a reduced quality level) the view is redrawn this often (ms) while idle,
 * as a safety net for any change that forgot to ask for a frame (e.g. from the dev
 * console). A finished still image is not redrawn at all.
 */
const IDLE_REDRAW_MS = 500;

/**
 * Frames averaged once nothing changes (phones and tablets: fewer, their GPU is slower).
 * Each is drawn from a slightly different place, so the mean is the integral over it:
 * - the camera, by a sub-pixel offset (Halton 2,3): antialiasing, also of the shading
 *   and the specular highlights MSAA leaves alone;
 * - the sun, across its disc (0.53°): shadows as soft as the real ones at their edges,
 *   and the shadow map's texels and PCF pattern averaged away.
 * The first frame is the plain one, so the image doesn't jump when it starts.
 * `?still=N` sets N (0: off).
 */
const STILL_FRAMES = HANDHELD ? 16 : 32;
/** The sun's angular radius (rad). */
const SUN_RADIUS = (0.53 / 2) * THREE.MathUtils.DEG2RAD;

/**
 * Takes over drawing from the viewer (the hidden `?rt` path tracer). The viewer
 * still steps the controls and `onFrame`, then calls `frame` instead of rendering;
 * plan view draws normally.
 */
export interface RenderOverride {
  frame(cameraMoved: boolean): void;
  /** `setRoom` swapped in a new room (live reload). */
  roomChanged(texturesReady: Promise<void>): void;
}

/** How long after the mouse is captured or released a short page is taken as a browser banner (ms). */
const LOCK_SETTLE = 1500;


/** Portrait views widen to at least this much across (radians)... */
const PORTRAIT_MIN_HFOV = 50 * THREE.MathUtils.DEG2RAD;
/** ...but no taller than this (rectilinear stretch at the top and bottom). */
const PORTRAIT_MAX_VFOV = 90 * THREE.MathUtils.DEG2RAD;

export class Viewer {
  private lockChangedAt = -Infinity;
  readonly renderer: THREE.WebGLRenderer;
  readonly scene = new THREE.Scene();
  readonly camera = new THREE.PerspectiveCamera(60, 1, 0.05, 1600);
  readonly controls: BoundedFpsControls;
  private sun = new THREE.DirectionalLight('#ffffff', 0);
  private hemi = new THREE.HemisphereLight('#dfe8f5', '#6b5a48', 0.4);
  private room: BuiltRoom | null = null;
  /** Debug drawings shown with the B key (bounds; the physics adds its colliders). */
  readonly helpers = new THREE.Group();
  /** Interaction overlays (switchboard highlight frames); hidden from the reflection probe. */
  readonly overlay = new THREE.Group();
  /**
   * Called every animation frame (not in plan view) with the frame time in seconds,
   * whether or not a frame is drawn. Return true while anything is animating.
   */
  onFrame?: (dt: number) => boolean;
  private frameListeners = new Set<(dt: number) => boolean>();
  /** Register a per-frame simulation callback (runs in registration order while not in plan view). */
  addFrameListener(cb: (dt: number) => boolean): () => void {
    this.frameListeners.add(cb);
    return () => this.frameListeners.delete(cb);
  }
  private skyOpen = 1;
  private timer = new THREE.Timer();
  private env: EnvironmentDef = {};
  private envTexture: THREE.Texture;
  private minutes = 12 * 60;
  private daylight = 1;
  private plan: THREE.OrthographicCamera | null = null;
  /** Portal boxes (windows + mirrors) that can see the exterior from inside the room. */
  private exteriorPortals: THREE.Box3[] = [];
  /** Inner room bounds used to decide when window-portal culling applies. */
  private roomInnerBox = new THREE.Box3();
  private skyWanted = false;
  /** Sky dome seen through the windows (public for the `?rt` path tracer, which renders it to an environment map). */
  readonly sky = new Sky();
  /** Exterior tower facades and ground plane seen through the windows (kept outside room.root). */
  readonly exterior = new ExteriorScene();
  private override: RenderOverride | null = null;
  /** Scene -> HDR MSAA target -> bloom -> tone mapped canvas (see postprocess.ts). */
  private post: PostPipeline;
  // Reflection probe: 256px cube capture of the room used as the scene environment,
  // so glossy surfaces reflect the room (and update when time or light switches change).
  private pmrem: THREE.PMREMGenerator;
  private probeCube = new THREE.WebGLCubeRenderTarget(256, {
    type: THREE.HalfFloatType,
    generateMipmaps: true,
    minFilter: THREE.LinearMipmapLinearFilter,
  });
  private probeCamera = new THREE.CubeCamera(0.05, 1600, this.probeCube);
  private probeEnv: THREE.WebGLRenderTarget | null = null;
  private probeTimer = 0;
  /** Cached planar view of the room in the glossy floor. */
  private floorMirror: Reflector | null = null;
  private floorMirrorRenderedAt = -Infinity;
  private floorMirrorRefreshTimer = 0;
  private floorMirrorIntervalMs = 100;
  private roomUniforms = createRoomShaderUniforms();
  private volumeAoTex: THREE.Data3DTexture | null = null;
  private volumeGiTex: THREE.Data3DTexture | null = null;
  private surfaceTex: SurfaceBakeTextures | null = null;
  /** The bounced-light atlas and its pre-composited 2D result (giAtlas.ts, giComposite.ts). */
  private giAtlasTex: THREE.DataArrayTexture | null = null;
  private giComposite: GiAtlasCompositor | null = null;
  private giAtlasDirty = false;
  /** Boxes for the moving things in the lighting (occluders.ts), and their shadows on the atlas surfaces. */
  private occluders: OccluderSet | null = null;
  private occlusionMap: OcclusionMap | null = null;
  private occlusionLights: OcclusionLight[] = [];
  private occlusionDirty = false;
  private occlusionRenderedAt = -Infinity;
  private occlusionRefreshTimer = 0;
  /** Top-down pictures of the loose things, for their shadows (casterShadows.ts). */
  private casters: CasterShadows | null = null;
  /** The moving things' texture array: the occlusion map's two layers, then the loose things' pictures. */
  private movingTarget: THREE.WebGLArrayRenderTarget | null = null;
  private sunDir = new THREE.Vector3(0, 1, 0);
  private atlasPrep: SurfaceAtlasPrep | null = null;
  private bakeWorker: Worker | null = null;
  private bakeJobId = 0;
  private pendingBakeResolve: (() => void) | null = null;
  private renderEnabled = false;
  private giGroups: GiLightGroup[] = [];
  private statsEl: HTMLDivElement;
  private frameMs = 16.7;
  private statsClock = 0;
  private statsDraws = 0;
  private gpuTimer: GpuTimer;
  /** Pixel ratio and MSAA (2×; phones and tablets may drop both while moving); see renderScale.ts. */
  private scale = new AdaptiveScale(Math.min(window.devicePixelRatio, 1.5), HANDHELD);
  private needsRender = true;
  private lastRenderAt = 0;
  /** Camera world + projection matrices at the last drawn frame. */
  private lastCam = new Float32Array(32);
  /** Still frames to average (see STILL_FRAMES). */
  private stillFrames = STILL_FRAMES;

  constructor(private container: HTMLElement) {
    // The scene renders into the post-processing MSAA target, so the canvas default
    // framebuffer never draws geometry: canvas antialiasing is wasted memory.
    this.renderer = new THREE.WebGLRenderer({ antialias: false, powerPreference: 'high-performance' });
    this.renderer.setPixelRatio(this.scale.levels[0].pixelRatio);
    this.renderer.outputColorSpace = THREE.SRGBColorSpace;
    this.renderer.toneMapping = THREE.AgXToneMapping;
    this.renderer.shadowMap.enabled = true;
    this.renderer.shadowMap.type = THREE.PCFShadowMap;
    this.renderer.shadowMap.autoUpdate = false;
    // Count draw calls/triangles across every pass in a frame (main, mirror).
    this.renderer.info.autoReset = false;
    container.appendChild(this.renderer.domElement);
    this.statsEl = document.createElement('div');
    this.statsEl.className = 'stats';
    this.statsEl.hidden = true;
    container.appendChild(this.statsEl);
    this.gpuTimer = new GpuTimer(this.renderer.getContext() as WebGL2RenderingContext);
    RectAreaLightUniformsLib.init();

    // Physical sky dome visible through windows (hidden at night and in plan view).
    // Three's Sky shader outputs high-radiance outdoor values (~10-40+ linear, designed
    // for ~0.1-0.5 exposure); attenuate and soft-clamp it to match interior exposure
    // so windows don't bleach the reflection probe or trigger runaway bloom.
    this.sky.scale.setScalar(1200);
    // Sky vertex shader pins gl_Position.z = gl_Position.w (far plane); rendering after
    // opaque room (0) and exterior (10) lets hardware Early-Z reject occluded sky pixels.
    this.sky.renderOrder = 20;
    this.sky.frustumCulled = false;
    const skyU = this.sky.material.uniforms;
    skyU.turbidity.value = 3.5;
    skyU.rayleigh.value = 1.8;
    skyU.mieCoefficient.value = 0.004;
    skyU.mieDirectionalG.value = 0.8;
    if (skyU.showSunDisc) skyU.showSunDisc.value = 0;
    this.sky.material.fragmentShader = replaceOnce(
      this.sky.material.fragmentShader,
      'gl_FragColor = vec4( texColor, 1.0 );',
      'texColor *= 0.065; texColor = texColor / ( 1.0 + texColor * 0.35 ); gl_FragColor = vec4( texColor, 1.0 );',
      'Sky fragment shader',
    );
    this.sky.visible = false;
    this.scene.add(this.sky, this.exterior.root);
    this.exterior.loadCity(() => {
      this.needsRender = true;
      this.stillFrames = STILL_FRAMES;
    });

    // Post-processing: HDR MSAA target -> bloom -> AgX output. Screen-space GTAO is
    // retired in favour of high-res baked UV2 AO + Bent Normals.
    this.post = new PostPipeline(this.renderer, this.scale.levels[0].samples);
    this.post.setSize(Math.max(container.clientWidth, 1), Math.max(container.clientHeight, 1), this.renderer.getPixelRatio());

    this.pmrem = new THREE.PMREMGenerator(this.renderer);
    this.envTexture = this.pmrem.fromScene(new RoomEnvironment(), 0.04).texture;
    this.scene.environment = this.envTexture;

    this.sun.castShadow = true;
    this.sun.shadow.bias = -0.0003;
    this.sun.shadow.normalBias = 0.03;
    this.sun.shadow.radius = 3;
    this.scene.add(this.sun, this.sun.target, this.hemi, this.helpers, this.overlay);
    this.helpers.visible = false;

    this.controls = new BoundedFpsControls(this.camera, this.renderer.domElement);

    new ResizeObserver(() => this.resize()).observe(container);
    // Safari shows a banner while the mouse is captured, which briefly shortens the page
    document.addEventListener('pointerlockchange', () => {
      this.lockChangedAt = performance.now();
      setTimeout(() => this.resize(), LOCK_SETTLE + 100);
    });
    this.resize();
    this.renderer.setAnimationLoop(() => this.frame());
  }

  /**
   * Swap in a newly built room. `keepCamera` preserves the pose (used for live reload).
   * When `prebaked` is supplied, lighting textures are uploaded synchronously before
   * the first frame renders. Resolves once lighting and shaders are ready to display.
   */
  async setRoom(
    room: BuiltRoom,
    keepCamera: boolean,
    prebakedInput?: Promise<PrebakedData | null> | PrebakedData | null,
    onStatus?: (msg: string) => void,
  ): Promise<void> {
    if (!keepCamera) this.renderEnabled = false;
    if (this.pendingBakeResolve) {
      this.pendingBakeResolve();
      this.pendingBakeResolve = null;
    }
    if (this.room) {
      this.scene.remove(this.room.root);
      this.room.dispose();
    }
    this.room = room;
    this.requestRender();
    this.env = room.def.environment ?? {};
    // fitted while each mesh is still its own (the merge joins the moving ones too)
    this.occluders?.texture.dispose();
    this.occluders = collectOccluders(room.root);
    this.casters?.dispose();
    this.movingTarget?.dispose();
    const movingSize = HANDHELD ? 256 : 512;
    this.movingTarget = new THREE.WebGLArrayRenderTarget(movingSize, movingSize, CASTER_LAYER + MAX_CASTERS, {
      type: THREE.UnsignedByteType,
      minFilter: THREE.LinearMipmapLinearFilter,
      magFilter: THREE.LinearFilter,
      generateMipmaps: true,
      depthBuffer: false,
    });
    this.roomUniforms.uRoomMovingTex.value = this.movingTarget.texture;
    this.casters = new CasterShadows(this.renderer, room.root, this.roomUniforms, this.movingTarget);
    console.info(`[room] shadow pictures: ${this.casters.describe()}`);
    this.collectExteriorPortals(room.root);
    optimizeStaticMeshes(room.root);
    this.installFloorReflection(room);
    this.scene.add(room.root);
    this.sizeMirrors();
    this.controls.configure(room.camera, keepCamera);
    this.resize();
    this.renderer.toneMappingExposure = (this.env.exposure ?? 1) * 0.9;
    const a = this.env.ambient;
    this.hemi.color.set(a?.sky ?? '#dfe8f5');
    this.hemi.groundColor.set(a?.ground ?? '#6b5a48');

    // Sun shadow frustum covers the whole room.
    const box = new THREE.Box3().setFromObject(room.root);

    // Inner room bounds for parallax-corrected reflections & 3D BVH volumes.
    const innerBox = computeInnerBox(box);
    this.roomInnerBox.copy(innerBox).expandByScalar(0.2);
    this.roomUniforms.uRoomBoxMin.value.copy(innerBox.min);
    this.roomUniforms.uRoomBoxMax.value.copy(innerBox.max);
    this.roomUniforms.uRoomBoxEnabled.value = 0;

    this.disposeBakeTextures();
    this.roomUniforms.uRoomAoEnabled.value = 0;
    this.roomUniforms.uRoomSurfaceAoEnabled.value = 0;
    this.roomUniforms.uRoomShadowMaskEnabled.value = 0;
    this.roomUniforms.uRoomGiEnabled.value = 0;

    // Collect switchable light groups and map each live SpotLight / RectAreaLight
    // to its baked shadowmask channel. Static room SpotLights drop live shadow maps
    // in favour of the baked soft shadowmasks (sun keeps its live shadow map).
    this.giGroups = collectGiLightGroups(room.root);
    const groupIdx = new Map(this.giGroups.map((g, i) => [g.name, i]));
    const spotChans = this.roomUniforms.uSpotShadowChan.value;
    const rectChans = this.roomUniforms.uRectShadowChan.value;
    spotChans.fill(-1);
    rectChans.fill(-1);
    let spotI = 0;
    let rectI = 0;
    this.occlusionLights = [];
    room.root.traverse((o) => {
      const light = o as THREE.Light;
      if (!light.isLight || !light.userData?.isRoomLight) return;
      const gName = (light.userData.giGroup as string | undefined) ?? 'interior';
      const chan = groupIdx.get(gName) ?? -1;
      if ((light as THREE.SpotLight).isSpotLight) {
        // Retire per-spotlight shadow maps: static surfaces use baked soft shadowmasks.
        light.castShadow = false;
        if (spotI < MAX_SPOT_SHADOW_LIGHTS) spotChans[spotI++] = chan;
        this.occlusionLights.push({ light: light as THREE.SpotLight, group: chan });
      } else if ((light as THREE.RectAreaLight).isRectAreaLight) {
        if (rectI < MAX_RECT_SHADOW_LIGHTS) rectChans[rectI++] = chan;
        this.occlusionLights.push({ light: light as THREE.RectAreaLight, group: chan });
      }
    });

    this.roomUniforms.uRoomGiGroupCount.value = this.giGroups.length;
    this.updateGiWeights();

    // Prepare UV2 atlas on static meshes at the pre-baked atlas size (1024) right away
    // so material patching and shader compilation can overlap with downloading room-bake.bin.
    const PREBAKED_ATLAS_SIZE = 1024;
    const initialAtlasSize = prebakedInput ? PREBAKED_ATLAS_SIZE : ATLAS_SIZE;
    this.atlasPrep = prepareSurfaceAtlas(room.root, initialAtlasSize);
    const bakeBuffers = collectBakeBuffers(room.root);

    clearTimeout(this.occlusionRefreshTimer);
    this.occlusionRefreshTimer = 0;
    this.occlusionRenderedAt = -Infinity;
    this.occlusionMap?.dispose();
    this.occlusionMap = null;
    this.roomUniforms.uRoomOccMapEnabled.value = 0;

    patchRoomMaterials(room.root, this.roomUniforms);

    const sphere = box.getBoundingSphere(new THREE.Sphere());
    const r = Math.max(sphere.radius, 1);
    const cam = this.sun.shadow.camera;
    cam.left = cam.bottom = -r;
    cam.right = cam.top = r;
    cam.near = 0.1;
    cam.far = r * 4 + 10;
    cam.updateProjectionMatrix();
    // phones and tablets: a quarter of the shadow map memory (they lose the WebGL context when short of it)
    const size = Math.min(this.env.sun?.shadowMapSize ?? 2048, HANDHELD ? 1024 : Infinity);
    if (this.sun.shadow.mapSize.x !== size) {
      this.sun.shadow.mapSize.set(size, size);
      this.sun.shadow.map?.dispose();
      this.sun.shadow.map = null;
    }
    this.sun.target.position.copy(sphere.center);
    this.sun.userData.radius = r;

    this.rebuildHelpers();
    this.setTimeMinutes(this.minutes);
    if (this.plan) this.setPlanView(true);
    this.override?.roomChanged(room.texturesReady);

    const applyLighting = (prebaked: PrebakedData | null): Promise<void> | null => {
      let canUsePrebaked = false;
      if (prebaked && this.atlasPrep && bakeBuffers) {
        if (prebaked.atlasSize !== this.atlasPrep.atlasSize) {
          this.atlasPrep = prepareSurfaceAtlas(room.root, prebaked.atlasSize);
        }
        const hash = hashBakeInputs(
          buildBakeInputs(bakeBuffers, innerBox, this.atlasPrep, this.giGroups, this.env, { atlasSize: prebaked.atlasSize }),
          bakeCodeHash,
        );
        canUsePrebaked = hash === prebaked.inputsHash && prebaked.curvedAo.length === this.atlasPrep.curvedPositions.length / 3;
        if (!canUsePrebaked) {
          console.info(
            `[room] pre-baked lighting is for other bake inputs (${prebaked.inputsHash}, this room ${hash}): ` +
              'geometry, material colours, lights or bake code changed since npm run bake; baking live',
          );
        }
      }

      if (!canUsePrebaked && this.atlasPrep && this.atlasPrep.atlasSize !== ATLAS_SIZE) {
        this.atlasPrep = prepareSurfaceAtlas(room.root, ATLAS_SIZE);
      }

      // the moving things' shadows on the atlas surfaces (in the moving-things texture array)
      if (this.atlasPrep && this.occluders && this.casters && (this.occluders.size > 0 || this.casters.count > 0)) {
        const t0 = performance.now();
        this.occlusionMap = new OcclusionMap(this.movingTarget!, this.atlasPrep.rasterTris, this.roomUniforms, this.casters.texture);
        this.occlusionMap.setLights(this.occlusionLights);
        this.roomUniforms.uRoomOccMapEnabled.value = 1;
        this.occlusionDirty = true;
        console.info(`[room] ${this.occluders.size} boxes and ${this.casters.count} loose things for moving things, ${this.occlusionMap.size}px shadow map (${(performance.now() - t0).toFixed(0)} ms)`);
      }

      if (canUsePrebaked && prebaked) {
        const jobId = ++this.bakeJobId;
        this.applyBakeResponse({ ...prebaked, jobId }, true);
        return null;
      }
      if (bakeBuffers && this.atlasPrep) {
        return this.startBakeJob(bakeBuffers, innerBox, this.atlasPrep);
      }
      return null;
    };

    // On initial load, overlap shader compilation, procedural textures and the pre-baked
    // lighting download; then upload lighting, capture the probe, and paint frame 1.
    if (!keepCamera) {
      onStatus?.('Compiling shaders…');
      await nextPaint();
      if (this.room !== room) return;
      // KHR_parallel_shader_compile: the driver compiles while the page stays responsive
      // (without the extension this blocks on the first render, as compile() did).
      // Textures (workers) and room-bake.bin (network + gzip) finish in parallel.
      const tCompile = performance.now();
      const [, , prebaked] = await Promise.all([
        this.compileForPost(),
        room.texturesReady,
        Promise.resolve(prebakedInput ?? null),
      ]);
      if (this.room !== room) return;
      const tAfterParallel = performance.now();
      const liveBakePromise = applyLighting(prebaked);
      if (liveBakePromise) {
        onStatus?.('Baking room lighting…');
        await nextPaint();
        await liveBakePromise;
        if (this.room !== room) return;
      }
      clearTimeout(this.probeTimer);
      this.renderer.shadowMap.needsUpdate = true;
      console.info(
        `[room] shaders+textures+bake in ${(tAfterParallel - tCompile).toFixed(0)} ms (${this.renderer.info.programs?.length ?? 0} programs)`,
      );
      this.renderEnabled = true;
      this.frame();
      // Capture the 6-face reflection probe right after frame 1 paints (frame 1 uses the
      // neutral RoomEnvironment so the room reveals sooner without 6 extra scene renders).
      this.probeTimer = window.setTimeout(() => {
        if (this.room !== room) return;
        const tProbe = performance.now();
        this.captureProbe();
        console.info(`[room] probe captured in ${(performance.now() - tProbe).toFixed(0)} ms`);
      }, 50);
    } else {
      void this.compileForPost();
      void Promise.resolve(prebakedInput ?? null).then((prebaked) => {
        if (this.room !== room) return;
        applyLighting(prebaked);
      });
      // roomApp.ts waits for the textures before swapping rooms; this is a safety net
      void room.texturesReady.then(() => this.requestRender());
    }
  }

  /**
   * Precompiles the scene's shaders for the HDR post-processing target (linear output,
   * no tone mapping) — the same target parameters used by `captureProbe` and `post.render`.
   * Compiling with the default framebuffer (`null`) would bake AgX tone mapping and sRGB
   * encoding into every program, causing a 100% cache miss and synchronous recompile on
   * `captureProbe()`.
   */
  private compileForPost(): Promise<unknown> {
    const prev = this.renderer.getRenderTarget();
    this.renderer.setRenderTarget(this.post.target);
    let p: Promise<unknown>;
    try {
      p = this.renderer.compileAsync(this.scene, this.camera);
    } finally {
      this.renderer.setRenderTarget(prev);
    }
    return p.catch((e) => {
      console.warn('[room] shader precompile failed', e);
    });
  }

  private disposeBakeTextures() {
    this.volumeAoTex?.dispose();
    this.volumeAoTex = null;
    this.volumeGiTex?.dispose();
    this.volumeGiTex = null;
    this.giAtlasTex?.dispose();
    this.giAtlasTex = null;
    this.giComposite?.dispose();
    this.giComposite = null;
    this.giAtlasDirty = false;
    this.roomUniforms.uRoomGiAtlasEnabled.value = 0;
    if (this.surfaceTex) {
      this.surfaceTex.aoBentTex.dispose();
      this.surfaceTex.shadowMask0Tex.dispose();
      this.surfaceTex.shadowMask1Tex.dispose();
      this.surfaceTex = null;
    }
  }

  private startBakeJob(
    buffers: BakeBuffers,
    innerBox: THREE.Box3,
    prep: SurfaceAtlasPrep,
  ): Promise<void> {
    const jobId = ++this.bakeJobId;
    if (!this.bakeWorker) {
      this.bakeWorker = new Worker(new URL('./lighting/bakeWorker.ts', import.meta.url), { type: 'module' });
      this.bakeWorker.onmessage = (e: MessageEvent<BakeWorkerMessage>) => {
        if ('error' in e.data) {
          console.warn('[room] lighting bake worker error:', e.data.error);
          this.bakeWorker?.terminate();
          this.bakeWorker = null;
          this.pendingBakeResolve?.();
          this.pendingBakeResolve = null;
          return;
        }
        this.applyBakeResponse(e.data, false);
      };
      this.bakeWorker.onerror = (err) => {
        console.warn('[room] lighting bake worker error', err);
        this.bakeWorker?.terminate();
        this.bakeWorker = null;
        this.pendingBakeResolve?.();
        this.pendingBakeResolve = null;
      };
    }

    const done = new Promise<void>((resolve) => {
      this.pendingBakeResolve = resolve;
    });

    const req: BakeWorkerRequest = {
      jobId,
      ...buildBakeInputs(buffers, innerBox, prep, this.giGroups, this.env, { cloneGiRasterTris: true }),
    };

    this.bakeWorker.postMessage(req, [
      req.positions.buffer,
      req.albedo.buffer,
      req.uv.buffer,
      req.textureId.buffer,
      req.rasterTris.buffer,
      req.giRasterTris.buffer,
      req.giSamplePositions.buffer,
      req.giSampleNormals.buffer,
      req.curvedPositions.buffer,
      req.curvedNormals.buffer,
    ]);

    return done;
  }

  private applyBakeResponse(resp: BakeWorkerResponse, fromCache: boolean) {
    if (resp.jobId !== this.bakeJobId || !this.room) return;
    this.disposeBakeTextures();

    // 1. 3D Volume AO (for dynamic/movable meshes)
    const [ax, ay, az] = resp.aoVolDims;
    const aoTex = new THREE.Data3DTexture(resp.aoVolData, ax, ay, az);
    aoTex.format = THREE.RedFormat;
    aoTex.type = THREE.UnsignedByteType;
    aoTex.minFilter = THREE.LinearFilter;
    aoTex.magFilter = THREE.LinearFilter;
    aoTex.wrapS = aoTex.wrapT = aoTex.wrapR = THREE.ClampToEdgeWrapping;
    aoTex.unpackAlignment = 1;
    aoTex.needsUpdate = true;
    this.volumeAoTex = aoTex;
    this.roomUniforms.uRoomAoMap.value = aoTex;
    this.roomUniforms.uRoomAoNormalBias.value = resp.aoVolNormalBias;
    this.roomUniforms.uRoomAoEnabled.value = 1;

    // 2. 3D Volume GI (switchable per light group)
    const [gx, gy, gz] = resp.giVolDims;
    const giTex = new THREE.Data3DTexture(resp.giVolData, gx, gy, resp.giVolDepth);
    giTex.format = THREE.RGBAFormat;
    giTex.type = THREE.HalfFloatType;
    giTex.minFilter = THREE.LinearFilter;
    giTex.magFilter = THREE.LinearFilter;
    giTex.wrapS = giTex.wrapT = giTex.wrapR = THREE.ClampToEdgeWrapping;
    giTex.unpackAlignment = 1;
    giTex.colorSpace = THREE.NoColorSpace;
    giTex.needsUpdate = true;
    this.volumeGiTex = giTex;
    this.roomUniforms.uRoomGiMap.value = giTex;
    this.roomUniforms.uRoomGiBoxMin.value.set(...resp.giBoxMin);
    this.roomUniforms.uRoomGiBoxMax.value.set(...resp.giBoxMax);
    this.roomUniforms.uRoomGiDims.value.set(gx, gy, gz);
    this.roomUniforms.uRoomGiBlocks.value = resp.giVolDepth / gz;
    this.roomUniforms.uRoomGiNormalBias.value = resp.giVolNormalBias;
    this.roomUniforms.uRoomGiEnabled.value = 1;

    // 3. High-res UV2 Surface AO + Bent Normals + Per-Circuit Soft Shadowmasks
    this.surfaceTex = createSurfaceBakeTextures({
      atlasSize: resp.atlasSize,
      aoBentData: resp.aoBentData,
      shadowMask0: resp.shadowMask0,
      shadowMask1: resp.shadowMask1,
      curvedAo: resp.curvedAo,
      activeTexels: resp.activeTexels,
      ms: resp.totalMs,
    });
    this.roomUniforms.uRoomSurfaceAoMap.value = this.surfaceTex.aoBentTex;
    this.roomUniforms.uRoomSurfaceAoEnabled.value = 1;
    this.roomUniforms.uRoomShadowMask0.value = this.surfaceTex.shadowMask0Tex;
    this.roomUniforms.uRoomShadowMask1.value = this.surfaceTex.shadowMask1Tex;
    this.roomUniforms.uRoomShadowMaskEnabled.value = 1;
    this.atlasPrep?.applyCurvedAo(resp.curvedAo);

    // 4. The bounced-light atlas: sky, each light group, the sun's grid
    if (resp.giAtlasLayers === giLayerCount(this.giGroups.length, sunSite(this.env)) && resp.giAtlasData.length > 0) {
      const n = resp.giAtlasSize;
      const tex = new THREE.DataArrayTexture(resp.giAtlasData, n, n, resp.giAtlasLayers);
      tex.format = THREE.RGBFormat;
      tex.type = THREE.HalfFloatType;
      tex.internalFormat = 'RGB16F'; // three has no default for RGB half floats (it would pass unsized RGB)
      tex.minFilter = THREE.LinearFilter;
      tex.magFilter = THREE.LinearFilter;
      tex.wrapS = tex.wrapT = THREE.ClampToEdgeWrapping;
      tex.unpackAlignment = 2;
      tex.colorSpace = THREE.NoColorSpace;
      tex.needsUpdate = true;
      this.giAtlasTex = tex;
      this.giComposite = new GiAtlasCompositor(n, this.roomUniforms);
      this.roomUniforms.uRoomGiAtlas.value = this.giComposite.texture;
      this.roomUniforms.uRoomGiAtlasEnabled.value = 1;
      this.giAtlasDirty = true;
    }

    console.info(
      `[room] ${fromCache ? 'loaded pre-baked' : 'baked'} ${resp.atlasSize}x${resp.atlasSize} surface AO/shadowmasks ` +
        `(${(resp.activeTexels / 1000).toFixed(0)}k texels, ${this.atlasPrep?.texelsPerMeter.toFixed(0)} px/m) + ` +
        `GI (${this.giGroups.length} groups${this.giAtlasTex ? `, bounced light ${resp.giAtlasSize}px x ${resp.giAtlasLayers} layers` : ''})` +
        (fromCache ? '' : ` in ${resp.totalMs.toFixed(0)} ms`),
    );

    this.applyAmbientBalance();
    this.refreshLighting();
    this.pendingBakeResolve?.();
    this.pendingBakeResolve = null;
  }

  /**
   * Call whenever an interactive switchboard toggles a light or dimmer:
   * updates baked GI weights, marks planar mirrors dirty, and recaptures the reflection probe.
   */
  refreshLighting() {
    this.updateGiWeights();
    this.markMirrorsDirty();
    this.scheduleProbe();
  }

  get planView() {
    return !!this.plan;
  }

  /**
   * Adds something that isn't in the room file (the character): shaded like the room's
   * moving things (reflections, the baked light and AO volumes), casting and taking shadows.
   * It stays through room reloads.
   */
  addDynamic(obj: THREE.Object3D) {
    patchRoomMaterials(obj, this.roomUniforms);
    this.scene.add(obj);
    this.invalidateShadows();
  }

  /** Re-render the sun's shadow map on the next frame (something moved). */
  invalidateShadows() {
    if (this.sun.intensity > 0) this.renderer.shadowMap.needsUpdate = true;
    this.requestRender();
  }

  /** Hand drawing to `o` (the `?rt` path tracer), or take it back with null. */
  setRenderOverride(o: RenderOverride | null) {
    this.override = o;
    if (!o) {
      // the reflection probe was not kept up to date meanwhile
      this.scheduleProbe();
      this.markMirrorsDirty();
    }
    this.requestRender();
  }

  /** Draw the next frame even if the camera is still (render on demand). */
  requestRender() {
    this.needsRender = true;
  }

  /**
   * How open the window curtains are, 0..1. Scales the baked skylight (baked
   * with them open) and the daylight part of the ambient fill.
   */
  setSkyOpenness(open: number) {
    if (Math.abs(open - this.skyOpen) < 1e-4) return;
    this.skyOpen = THREE.MathUtils.clamp(open, 0, 1);
    this.applyAmbientBalance();
    this.scheduleProbe();
  }

  /**
   * Spheres (world xyz + radius) standing in for things that move (chair,
   * ball, monitors) in the ambient occlusion, since the bake leaves them out.
   */
  setOccluders(spheres: THREE.Vector4[]) {
    const u = this.roomUniforms;
    const n = Math.min(spheres.length, u.uRoomOccluders.value.length);
    let changed = n !== u.uRoomOccluderCount.value;
    for (let i = 0; i < n; i++) {
      if (!u.uRoomOccluders.value[i].equals(spheres[i])) changed = true;
      u.uRoomOccluders.value[i].copy(spheres[i]);
    }
    u.uRoomOccluderCount.value = n;
    if (changed) this.requestRender();
  }

  /** Marks all planar Reflectors dirty so they re-render on the next visible frame. */
  markMirrorsDirty() {
    this.room?.root.traverse((o) => {
      if (isReflector(o)) o.userData.mirrorDirty = true;
    });
    if (this.floorMirror) this.floorMirror.userData.mirrorDirty = true;
    this.requestRender();
  }

  /**
   * Top-down orthographic plan (top wall at the top of the screen). Like an
   * architectural plan, everything above `cutHeight` is clipped away; materials
   * render double-sided so cut walls appear solid.
   */
  setPlanView(on: boolean, cutHeight = 1.2) {
    this.requestRender();
    const setSides = (plan: boolean) =>
      this.room?.root.traverse((o) => {
        const mats = (o as THREE.Mesh).material as THREE.Material | THREE.Material[] | undefined;
        if (!mats) return;
        for (const mat of [mats].flat()) {
          if (plan && mat.userData.planSide === undefined) {
            mat.userData.planSide = mat.side;
            mat.side = THREE.DoubleSide;
            mat.needsUpdate = true;
          } else if (!plan && mat.userData.planSide !== undefined) {
            mat.side = mat.userData.planSide;
            delete mat.userData.planSide;
            mat.needsUpdate = true;
          }
        }
      });
    document.body.classList.toggle('plan', on);
    if (!on || !this.room) {
      setSides(false);
      this.plan = null;
      this.renderer.clippingPlanes = [];
      this.skyWanted = !!this.env.sun && this.daylight > 0.01;
      this.sky.visible = this.skyWanted;
      this.exterior.root.visible = true;
      return;
    }
    setSides(true);
    this.skyWanted = false;
    this.sky.visible = false;
    this.exterior.root.visible = false;
    const box = new THREE.Box3().setFromObject(this.room.root);
    const c = box.getCenter(new THREE.Vector3());
    const size = box.getSize(new THREE.Vector3());
    const cam = this.plan ?? new THREE.OrthographicCamera();
    cam.up.set(0, 0, -1);
    cam.position.set(c.x, box.max.y + 5, c.z);
    cam.lookAt(c.x, 0, c.z);
    cam.near = 0.1;
    cam.far = box.max.y + 10;
    cam.userData.extent = Math.max(size.x, size.z) * 0.58;
    this.plan = cam;
    this.renderer.clippingPlanes = [new THREE.Plane(new THREE.Vector3(0, -1, 0), cutHeight)];
    this.resize();
  }

  setTimeMinutes(minutes: number) {
    this.minutes = minutes;
    const reflections = this.env.reflections ?? 0.35;
    const day = new THREE.Color(this.env.background ?? '#9cc7ec');
    const night = new THREE.Color(this.env.nightBackground ?? '#0c1424');
    const dusk = new THREE.Color('#e9a46d');

    let daylight = 1;
    if (this.env.sun) {
      const s = sunAt(dateAtMinutes(minutes, this.env.sun), this.env.sun);
      daylight = s.daylight;
      const r = this.sun.userData.radius ?? 5;
      this.sun.position.copy(this.sun.target.position).addScaledVector(s.dir, r * 2 + 5);
      const low = 1 - THREE.MathUtils.smoothstep(s.altitudeDeg, 2, 25);
      this.sun.color.set('#fff6e8').lerp(new THREE.Color('#ff9a52'), low);
      this.sun.intensity = (this.env.sun.intensity ?? 3) * THREE.MathUtils.smoothstep(s.altitudeDeg, -1, 6);
      const bg = night.clone().lerp(day, daylight).lerp(dusk, low * daylight * 0.6);
      this.scene.background = bg;
      this.sky.material.uniforms.sunPosition.value.copy(s.dir);
      this.sunDir.copy(s.dir);
      this.skyWanted = !this.plan && daylight > 0.01;
      this.sky.visible = this.skyWanted;
      // Match horizon ground-fade color to the attenuated physical sky luminance
      // (deep night navy -> warm muted dusk -> soft midday sky blue, never bright grey)
      const skyDayHorizon = new THREE.Color('#5a7796');
      const skyDuskHorizon = new THREE.Color('#3b323b');
      const skyNightHorizon = new THREE.Color('#090f1b');
      const dayFactor = THREE.MathUtils.smoothstep(s.altitudeDeg, -2, 22);
      const duskFactor = Math.sin(THREE.MathUtils.clamp((s.altitudeDeg + 4) / 26, 0, 1) * Math.PI);
      const horizon = skyNightHorizon
        .clone()
        .lerp(skyDayHorizon, dayFactor)
        .lerp(skyDuskHorizon, duskFactor * 0.65);
      this.exterior.update(daylight, this.sunDir, this.sun.color, horizon);
    } else {
      this.sun.intensity = 0;
      this.scene.background = day;
      this.skyWanted = false;
      this.sky.visible = false;
      this.exterior.update(1, this.sunDir, this.sun.color, new THREE.Color('#5a7796'));
    }
    this.daylight = daylight;
    this.applyAmbientBalance();
    this.scene.environmentIntensity = reflections * (0.2 + 0.8 * daylight);
    this.renderer.shadowMap.needsUpdate = true;
    this.markMirrorsDirty();
    this.scheduleProbe();
  }

  private applyAmbientBalance() {
    const ambient = this.env.ambient?.intensity ?? 0.35;
    const gi = this.roomUniforms.uRoomGiEnabled.value > 0.5;
    // The baked GI replaces most of the flat ambient fill; keep a small
    // hemisphere term as a safety net for cavities the volume cannot resolve.
    // closed curtains block most of the sky (they still let some light through)
    const sky = this.daylight * (0.25 + 0.75 * this.skyOpen);
    this.hemi.intensity = ambient * (0.15 + 0.85 * sky) * (gi ? 0.2 : 1);
    this.roomUniforms.uRoomGiSkyWeight.value = gi ? Math.max(0, sky) : 0;
    this.giAtlasDirty = true;
    this.updateSunBounce();
    this.requestRender();
  }

  /**
   * The sun's share of the bounced-light atlas: the four sun-grid layers around
   * today's sun at this time, weighted, times the sun's colour and intensity, and
   * cut by the curtains (the bake has them open; the live sun shadow has them).
   */
  private updateSunBounce() {
    const u = this.roomUniforms;
    const site = sunSite(this.env);
    const color = u.uRoomGiSunColor.value.setRGB(0, 0, 0);
    u.uRoomGiSunLayer.value.set(-1, -1, -1, -1);
    if (!site || !this.giAtlasTex || this.sun.intensity <= 0) return;
    const { layers, weights } = sunGridWeights(site, this.sunDir);
    const first = 1 + this.giGroups.length;
    u.uRoomGiSunLayer.value.set(first + layers[0], first + layers[1], first + layers[2], first + layers[3]);
    u.uRoomGiSunWeight.value.set(...weights);
    color.copy(this.sun.color).multiplyScalar(this.sun.intensity * (0.1 + 0.9 * this.skyOpen));
    this.giAtlasDirty = true;
  }

  /** Re-composites the active GI atlas layers into a single 2D texture when lighting weights changed. */
  private syncGiAtlas() {
    if (!this.giAtlasDirty || !this.giAtlasTex || !this.giComposite) return;
    this.giAtlasDirty = false;
    this.giComposite.render(this.renderer, this.giAtlasTex);
  }

  /** Re-capture the reflection probe shortly after lighting changes (debounced for the slider). */
  private scheduleProbe() {
    clearTimeout(this.probeTimer);
    this.probeTimer = window.setTimeout(() => this.captureProbe(), 120);
  }

  private captureProbe() {
    if (!this.room || this.override) return; // nothing rasterised to reflect
    const box = new THREE.Box3().setFromObject(this.room.root);
    const c = box.getCenter(new THREE.Vector3());
    this.probeCamera.position.set(c.x, Math.min(box.max.y - 0.3, 1.3), c.z);
    // capture with the neutral environment (avoids feedback), no helpers, no plan clipping
    const clip = this.renderer.clippingPlanes;
    const helpers = this.helpers.visible;
    this.renderer.clippingPlanes = [];
    this.helpers.visible = false;
    this.overlay.visible = false;
    this.scene.environment = this.envTexture;
    this.roomUniforms.uRoomBoxEnabled.value = 0;
    const envIntensity = this.scene.environmentIntensity;
    const extVis = this.exterior.root.visible;
    const skyVis = this.sky.visible;
    this.exterior.root.visible = !this.plan;
    this.sky.visible = this.skyWanted;
    this.scene.environmentIntensity = 0.3; // fixed, neutral fill while capturing
    this.syncGiAtlas();
    this.probeCamera.update(this.renderer, this.scene);
    this.exterior.root.visible = extVis;
    this.sky.visible = skyVis;
    this.scene.environmentIntensity = envIntensity;
    this.renderer.clippingPlanes = clip;
    this.helpers.visible = helpers;
    this.overlay.visible = true;
    const next = this.pmrem.fromCubemap(this.probeCube.texture);
    this.probeEnv?.dispose();
    this.probeEnv = next;
    this.scene.environment = next.texture;
    this.roomUniforms.uRoomProbePos.value.copy(this.probeCamera.position);
    this.roomUniforms.uRoomBoxEnabled.value = 1;
    this.markMirrorsDirty();
  }

  toggleHelpers() {
    this.helpers.visible = !this.helpers.visible;
    this.requestRender();
    return this.helpers.visible;
  }

  /**
   * Scales each switchable light group's baked bounce by its current intensity.
   * Turning a light off (intensity 0 or visible false) therefore removes its GI
   * too, without re-baking the volume.
   */
  private updateGiWeights() {
    const weights = this.roomUniforms.uRoomGiWeights.value;
    let changed = false;
    for (let i = 0; i < MAX_GI_GROUPS; i++) {
      let next = 0;
      if (i < this.giGroups.length) {
        const group = this.giGroups[i];
        let now = 0;
        for (const light of group.lights) now += light.visible ? (light.intensity ?? 0) : 0;
        next = group.baseIntensity > 0 ? THREE.MathUtils.clamp(now / group.baseIntensity, 0, 1) : 0;
      }
      if (Math.abs(weights[i] - next) > 1e-5) {
        weights[i] = next;
        changed = true;
      }
    }
    if (changed) this.giAtlasDirty = true;
  }

  /** Show/hide the draw-call and frame-time readout (also `?stats` or the P key). */
  toggleStats() {
    this.statsEl.hidden = !this.statsEl.hidden;
    return !this.statsEl.hidden;
  }

  private rebuildHelpers() {
    this.helpers.children.forEach((h) => (h as THREE.Box3Helper).dispose?.());
    this.helpers.clear();
    if (!this.room) return;
    this.helpers.add(new THREE.Box3Helper(this.room.camera.bounds, new THREE.Color('#3ddc84')));
  }

  private resize() {
    this.requestRender();
    const w = this.container.clientWidth, h = this.container.clientHeight;
    // A browser banner about the captured mouse (Safari) only shortens the page for a while:
    // keep the view as it is and let the banner cover its edge instead of squashing it.
    const canvas = this.renderer.domElement;
    const cur = this.renderer.getSize(new THREE.Vector2());
    const aroundLock = !!document.pointerLockElement || performance.now() - this.lockChangedAt < LOCK_SETTLE;
    if (aroundLock && w === cur.x && h < cur.y && cur.y - h <= 120) {
      canvas.style.height = `${cur.y}px`;
      document.documentElement.style.setProperty('--view-h', `${cur.y}px`);
      return;
    }
    canvas.style.height = '';
    document.documentElement.style.removeProperty('--view-h');
    this.renderer.setSize(w, h, false);
    this.scale.setViewSize(w, h);
    const aspect = w / Math.max(h, 1);
    this.camera.aspect = aspect;
    // The room's fov spans the screen's longer axis. Three's fov is vertical, so a fixed
    // vertical fov on a wide window widens the horizontal view (64° -> ~96° at 16:9,
    // ~111° at 21:9), and rectilinear projection stretches the corners badly.
    // On a phone held upright (aspect ~0.46) that leaves ~39° across, about half the
    // landscape view: the opening shot loses the TV and a monitor. Narrow portrait views
    // widen until PORTRAIT_MIN_HFOV fits across, up to PORTRAIT_MAX_VFOV tall.
    const fov = (this.room?.camera.fov ?? 75) * THREE.MathUtils.DEG2RAD;
    const portraitFov = THREE.MathUtils.clamp(2 * Math.atan(Math.tan(PORTRAIT_MIN_HFOV / 2) / aspect), fov, Math.max(fov, PORTRAIT_MAX_VFOV));
    const vFov = aspect > 1 ? 2 * Math.atan(Math.tan(fov / 2) / aspect) : portraitFov;
    this.camera.fov = vFov * THREE.MathUtils.RAD2DEG;
    this.camera.updateProjectionMatrix();
    this.post.setSize(w, h, this.scale.levels[this.scale.applied].pixelRatio);
    this.sizeMirrors();
    if (this.plan) {
      const e = this.plan.userData.extent as number, a = w / Math.max(h, 1);
      const [hw, hh] = a > 1 ? [e * a, e] : [e, e / a];
      Object.assign(this.plan, { left: -hw, right: hw, top: hh, bottom: -hh });
      this.plan.updateProjectionMatrix();
    }
  }

  /** Planar mirrors (generators/mirror.ts) render at a uniform scaled resolution preserving aspect ratio. */
  private sizeMirrors() {
    const size = this.renderer.getDrawingBufferSize(new THREE.Vector2());
    const scale = Math.min(0.75, 1024 / Math.max(size.x, size.y, 1));
    const w = Math.max(128, Math.round(size.x * scale));
    const h = Math.max(128, Math.round(size.y * scale));
    this.room?.root.traverse((o) => {
      const r = o as THREE.Mesh & { isReflector?: boolean; getRenderTarget?: () => THREE.WebGLRenderTarget };
      if (r.isReflector && r.getRenderTarget) {
        r.getRenderTarget().setSize(w, h);
        r.userData.mirrorDirty = true;
        const uniforms = (r.material as THREE.ShaderMaterial)?.uniforms;
        if (uniforms?.uTexelSize) uniforms.uTexelSize.value.set(1 / w, 1 / h);
      }
    });
    if (this.floorMirror) {
      const w = Math.max(256, Math.min(1024, Math.round(size.x * 0.5)));
      const h = Math.max(256, Math.min(1024, Math.round(size.y * 0.5)));
      this.floorMirror.getRenderTarget().setSize(w, h);
      this.floorMirror.userData.mirrorDirty = true;
      const uniforms = (this.floorMirror.material as THREE.ShaderMaterial)?.uniforms;
      if (uniforms?.uFloorTexelSize) uniforms.uFloorTexelSize.value.set(1 / w, 1 / h);
    }
  }

  /** Add a half-resolution cached planar reflection to the room's glossy floor. */
  private installFloorReflection(room: BuiltRoom) {
    clearTimeout(this.floorMirrorRefreshTimer);
    this.floorMirrorRefreshTimer = 0;
    this.floorMirror?.dispose();
    this.floorMirror = null;
    const floor = room.registry.get('floor');
    if (!(floor instanceof THREE.Mesh)) return;
    const box = new THREE.Box3().setFromObject(floor);
    const width = box.max.x - box.min.x;
    const depth = box.max.z - box.min.z;
    if (width <= 0 || depth <= 0) return;
    const reflector = new Reflector(new THREE.PlaneGeometry(width, depth), {
      textureWidth: 512,
      textureHeight: 768,
      clipBias: 0.001,
      multisample: 0,
      color: 0xffffff,
    });
    reflector.name = 'floorReflection';
    reflector.position.set((box.min.x + box.max.x) * 0.5, box.max.y + 0.001, (box.min.z + box.max.z) * 0.5);
    reflector.rotation.x = -Math.PI / 2;
    reflector.renderOrder = 1;
    // Polished tile reflects only a small fraction of the room; a full-strength
    // reflector reads as a mirror and overwhelms the floor's own PBR response.
    const reflectionMaterial = reflector.material as THREE.ShaderMaterial;
    reflectionMaterial.uniforms.uFloorTexelSize = { value: new THREE.Vector2(1 / 512, 1 / 768) };
    reflectionMaterial.uniforms.uFloorBlur = { value: 1.25 };
    reflectionMaterial.fragmentShader = reflectionMaterial.fragmentShader.replace(
      'uniform sampler2D tDiffuse;',
      'uniform sampler2D tDiffuse;\n\t\tuniform vec2 uFloorTexelSize;\n\t\tuniform float uFloorBlur;',
    ).replace(
      'vec4 base = texture2DProj( tDiffuse, vUv );',
      `vec2 uv = vUv.xy / vUv.w;
\t\t\tvec2 step = uFloorTexelSize * uFloorBlur;
\t\t\tvec4 base = texture2D( tDiffuse, uv ) * 0.25;
\t\t\tbase += texture2D( tDiffuse, uv + vec2( step.x, 0.0 ) ) * 0.125;
\t\t\tbase += texture2D( tDiffuse, uv - vec2( step.x, 0.0 ) ) * 0.125;
\t\t\tbase += texture2D( tDiffuse, uv + vec2( 0.0, step.y ) ) * 0.125;
\t\t\tbase += texture2D( tDiffuse, uv - vec2( 0.0, step.y ) ) * 0.125;
\t\t\tbase += texture2D( tDiffuse, uv + step ) * 0.0625;
\t\t\tbase += texture2D( tDiffuse, uv - step ) * 0.0625;
\t\t\tbase += texture2D( tDiffuse, uv + vec2( step.x, -step.y ) ) * 0.0625;
\t\t\tbase += texture2D( tDiffuse, uv + vec2( -step.x, step.y ) ) * 0.0625;`,
    );
    reflectionMaterial.transparent = true;
    reflectionMaterial.opacity = 0.12;
    reflectionMaterial.depthWrite = false;
    // Reflector's stock shader hardcodes alpha to 1, bypassing material.opacity.
    // Write alpha explicitly so normal blending leaves most of the tile visible.
    reflectionMaterial.fragmentShader = reflectionMaterial.fragmentShader.replace(
      'gl_FragColor = vec4( blendOverlay( base.rgb, color ), 1.0 );',
      'gl_FragColor = vec4( blendOverlay( base.rgb, color ), 0.12 );',
    );
    reflectionMaterial.needsUpdate = true;
    const target = reflector.getRenderTarget();
    reflectionMaterial.uniforms.uFloorTexelSize.value.set(1 / target.width, 1 / target.height);
    reflector.userData.mirrorDirty = true;
    // Keep it out of the room-centre probe and prevent self-reflection.
    reflector.userData.floorReflection = true;
    // The reflection is subtle and blurred, so update it at most 10 Hz while the
    // camera moves. A trailing refresh keeps the settled image current.
    const renderReflection = reflector.onBeforeRender.bind(reflector);
    const lastReflectionCamera = new Float32Array(16);
    let hasReflectionCamera = false;
    reflector.onBeforeRender = (renderer, scene, camera, geometry, material, group) => {
      if (scene.overrideMaterial) return;
      if (scene.userData.renderingReflection) return;
      if (camera.parent instanceof THREE.CubeCamera) return;
      if ((camera as THREE.OrthographicCamera).isOrthographicCamera) return;
      // Still-frame AA jitters the projection matrix, but that should not make the
      // floor reflection wobble. Track only camera pose; lighting invalidation still
      // forces a refresh through mirrorDirty.
      const world = camera.matrixWorld.elements;
      let cameraMoved = !hasReflectionCamera;
      if (!cameraMoved) {
        for (let i = 0; i < 16; i++) {
          if (Math.abs(world[i] - lastReflectionCamera[i]) > 1e-5) {
            cameraMoved = true;
            break;
          }
        }
      }
      const dirty = !!reflector.userData.mirrorDirty;
      if (!cameraMoved && !dirty) return;
      const now = performance.now();
      const wait = !hasReflectionCamera ? 0 : this.floorMirrorIntervalMs - (now - this.floorMirrorRenderedAt);
      if (wait > 0) {
        if (!this.floorMirrorRefreshTimer) {
          this.floorMirrorRefreshTimer = window.setTimeout(() => {
            this.floorMirrorRefreshTimer = 0;
            this.requestRender();
          }, wait);
        }
        return;
      }
      this.floorMirrorRenderedAt = now;
      lastReflectionCamera.set(world);
      reflector.userData.mirrorDirty = false;
      hasReflectionCamera = true;
      scene.userData.renderingReflection = true;
      try {
        renderReflection(renderer, scene, camera, geometry, material, group);
      } finally {
        scene.userData.renderingReflection = false;
      }
    };
    this.floorMirror = reflector;
    this.scene.add(reflector);
  }

  private frame() {
    if (!this.renderEnabled || !this.room) return;
    this.timer.update();
    const dt = Math.min(this.timer.getDelta(), 0.1);
    this.updateGiWeights();

    // Simulation runs every animation frame; only the drawing is on demand.
    let active = false;
    if (!this.plan) {
      this.controls.update(dt);
      active = this.onFrame?.(dt) ?? false;
      for (const cb of this.frameListeners) {
        if (cb(dt)) active = true;
      }
    }
    const now = performance.now();
    // the moving things where they are now (drawn by the shadows they cast)
    if (this.casters?.update()) this.occlusionDirty = true;
    if (this.occluders?.update()) this.occlusionDirty = true;
    if (this.occlusionDirty && this.occluders && this.occlusionMap) {
      const wait = this.occlusionRenderedAt === -Infinity ? 0 : 50 - (now - this.occlusionRenderedAt);
      if (wait <= 0) {
        this.occlusionDirty = false;
        this.occlusionRenderedAt = now;
        this.occlusionMap.render(this.renderer, this.occluders);
        this.needsRender = true;
      } else if (!this.occlusionRefreshTimer) {
        this.occlusionRefreshTimer = window.setTimeout(() => {
          this.occlusionRefreshTimer = 0;
          this.requestRender();
        }, wait);
      }
    }
    const cam = this.plan ?? this.camera;
    const moved = this.cameraMoved(cam);
    if (this.override && !this.plan) {
      this.override.frame(moved);
      return;
    }
    let draw = active || moved || this.needsRender;
    const level = this.scale.levelFor(now, moved);
    if (level !== this.scale.applied) {
      this.applyScale(level);
      draw = true; // includes the full-quality redraw once the camera is still
    }
    // A frame that changed nothing refines the still image (a moving or animating one
    // is drawn plain, as before: the still image restarts once it stops), or, where
    // that's off, the safety net may redraw.
    const still = !this.plan && this.stillFrames > 0 && this.scale.applied === 0;
    const accumulate = still && !moved && !active;
    const sample = draw ? 0 : this.post.accumulated;
    if (!draw) draw = still ? sample < this.stillFrames : now - this.lastRenderAt >= IDLE_REDRAW_MS;

    if (draw) {
      this.needsRender = false;
      this.lastRenderAt = now;
      this.renderer.info.reset();
      const timeGpu = !this.statsEl.hidden;
      if (timeGpu) this.gpuTimer.begin();
      this.syncGiAtlas();
      if (this.plan) this.renderer.render(this.scene, this.plan);
      else this.drawView(sample, accumulate);
      if (timeGpu) this.gpuTimer.end();
      // CPU submit time per drawn frame (the GPU may still be working); useful for
      // spotting regressions without a browser profiler.
      this.frameMs += (Math.min(performance.now() - now, 1000) - this.frameMs) * 0.1;
      this.statsDraws++;
      if (moved) this.scale.recordMovingFrame(now);
    }

    this.gpuTimer.poll();
    this.statsClock += dt;
    if (this.statsClock >= 0.25) {
      if (!this.statsEl.hidden) {
        const info = this.renderer.info.render;
        const fps = Math.round(this.statsDraws / this.statsClock);
        this.statsEl.textContent =
          (this.statsDraws === 0 ? 'idle' : `${fps} fps`) +
          ` · ${this.frameMs.toFixed(1)} ms cpu · ` +
          (this.gpuTimer.supported ? (this.gpuTimer.ms === null ? '… gpu' : `${this.gpuTimer.ms.toFixed(1)} ms gpu`) : 'gpu n/a') +
          ` · ${info.calls} draws · ${(info.triangles / 1000).toFixed(0)}k tris` +
          ` · ${this.scale.levels[this.scale.applied].pixelRatio}× ${this.post.samples}xMSAA` +
          (this.post.accumulated > 0 ? ` · still ${this.post.accumulated}/${this.stillFrames}` : '');
      }
      this.statsClock = 0;
      this.statsDraws = 0;
    }
  }

  /**
   * Draws the view. With `accumulate`, frame `sample` of the still image: 0 is the
   * plain frame, later ones move the camera by a sub-pixel offset and the sun across
   * its disc (see STILL_FRAMES).
   */
  private drawView(sample: number, accumulate: boolean) {
    this.updateExteriorVisibility(this.camera);
    if (sample === 0 || !accumulate) {
      this.post.accumulated = 0; // the mean starts over from this frame
      this.post.render(this.scene, this.camera, accumulate);
      return;
    }
    const target = this.post.target;
    const w = target.width, h = target.height;
    this.camera.setViewOffset(w, h, halton(sample, 2) - 0.5, halton(sample, 3) - 0.5, w, h);
    const sunAt = this.sun.position;
    const sunWas = sunAt.clone();
    if (this.sun.intensity > 0 && this.sun.castShadow) {
      // a point on the disc, around the sun's direction, at the same distance
      const toSun = _v1.subVectors(sunAt, this.sun.target.position);
      const dist = toSun.length();
      const dir = toSun.divideScalar(dist);
      const side = _v2.set(0, 1, 0).cross(dir);
      if (side.lengthSq() < 1e-6) side.set(1, 0, 0);
      side.normalize();
      const up = _v3.crossVectors(dir, side);
      const r = Math.tan(SUN_RADIUS) * Math.sqrt(halton(sample, 5));
      const a = 2 * Math.PI * halton(sample, 7);
      sunAt
        .copy(dir)
        .addScaledVector(side, r * Math.cos(a))
        .addScaledVector(up, r * Math.sin(a))
        .normalize()
        .multiplyScalar(dist)
        .add(this.sun.target.position);
      this.renderer.shadowMap.needsUpdate = true;
    }
    this.post.render(this.scene, this.camera, true);
    sunAt.copy(sunWas);
    this.camera.clearViewOffset();
  }

  /**
   * Still frames to average once nothing changes (`?still=N`; 0 turns it off).
   */
  setStillFrames(n: number) {
    this.stillFrames = Math.max(0, Math.floor(n));
    this.requestRender();
  }

  /**
   * Adaptive quality while the camera moves (on by default). Off draws every
   * frame at full quality, for screenshots and like-for-like measurements (`?fullres`).
   */
  setAdaptiveResolution(on: boolean) {
    this.scale.enabled = on;
    this.requestRender();
  }

  /**
   * Switches the post-processing target to a level of `this.scale`. The canvas keeps
   * its full size and the output pass scales the image up into it: resizing the
   * canvas would stall Chrome's compositor ~100 ms the first time it sees each size.
   */
  private applyScale(i: number) {
    const { pixelRatio, samples } = this.scale.levels[i];
    this.scale.applied = i;
    this.post.setSamples(samples);
    this.post.setPixelRatio(pixelRatio);
  }

  /**
   * Collects world-space bounding boxes of openings/mirrors that can show the exterior
   * from inside the room (windows W1/W2 + any planar mirrors).
   */
  private collectExteriorPortals(root: THREE.Object3D) {
    this.exteriorPortals = [];
    root.updateMatrixWorld(true);
    root.traverse((o) => {
      if (isReflector(o) || /^window/i.test(o.name) || /^w[12]\b/i.test(o.name)) {
        const b = new THREE.Box3().setFromObject(o);
        if (!b.isEmpty()) this.exteriorPortals.push(b.expandByScalar(0.15));
      }
    });
  }

  /**
   * Hides the exterior tower, city, and sky when the camera is inside the room and
   * neither window nor any mirror is within the view frustum.
   */
  private updateExteriorVisibility(cam: THREE.Camera) {
    if (this.plan) {
      this.exterior.root.visible = false;
      this.sky.visible = false;
      return;
    }
    if (this.exteriorPortals.length === 0 || !this.roomInnerBox.containsPoint(cam.position)) {
      this.exterior.root.visible = true;
      this.sky.visible = this.skyWanted;
      return;
    }
    cam.updateMatrixWorld();
    _projScreen.multiplyMatrices(cam.projectionMatrix, cam.matrixWorldInverse);
    _frustum.setFromProjectionMatrix(_projScreen);
    let visible = false;
    for (const portal of this.exteriorPortals) {
      if (_frustum.intersectsBox(portal)) {
        visible = true;
        break;
      }
    }
    this.exterior.root.visible = visible;
    this.sky.visible = visible && this.skyWanted;
  }

  /** Whether the camera's pose or projection changed since the last drawn frame. */
  private cameraMoved(cam: THREE.Camera) {
    cam.updateMatrixWorld();
    const w = cam.matrixWorld.elements;
    const p = cam.projectionMatrix.elements;
    const last = this.lastCam;
    let moved = false;
    for (let i = 0; i < 16; i++) {
      if (Math.abs(w[i] - last[i]) > 1e-6 || Math.abs(p[i] - last[16 + i]) > 1e-6) {
        moved = true;
        break;
      }
    }
    if (moved) {
      last.set(w, 0);
      last.set(p, 16);
    }
    return moved;
  }
}

const _v1 = new THREE.Vector3();
const _v2 = new THREE.Vector3();
const _v3 = new THREE.Vector3();
const _projScreen = new THREE.Matrix4();
const _frustum = new THREE.Frustum();

/** The radical inverse of i in `base`: a low-discrepancy sequence in [0, 1). */
function halton(i: number, base: number) {
  let f = 1, r = 0;
  while (i > 0) {
    f /= base;
    r += f * (i % base);
    i = Math.floor(i / base);
  }
  return r;
}
