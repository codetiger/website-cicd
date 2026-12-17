import * as THREE from 'three';
import { WebGPURenderer } from 'three/webgpu';
import { WebGPUPathTracer } from 'three-gpu-pathtracer/webgpu';
import type { Viewer, RenderOverride } from '../viewer';
import { isReflector } from '../../room/userData';
import { SkyEquirect } from './skyEquirect';

/**
 * The hidden `?rt` mode: the room path traced, with no baked or faked lighting.
 *
 * Loaded on demand from roomApp.ts (its own chunk, so the page never downloads it
 * otherwise). A WebGPU canvas sits over the viewer's WebGL one and takes over
 * drawing: the viewer keeps running controls, physics and interactions, and
 * calls `frame()` instead of rendering. Changes to the camera, lights, emissive
 * materials, moved things and the curtains are noticed by polling the scene each
 * frame and restart the accumulation.
 *
 * Everything that moves (chair, ball, monitors, drawers, rockers) is merged by
 * optimizeStaticMeshes into skinned meshes sharing one skeleton: moving a thing
 * moves its bone, not a mesh. The tracer poses skinned geometry only when the
 * scene is captured, so moved bones (like rewritten curtain vertices) rebuild the
 * scene once they have been still for a moment.
 *
 * What it changes in the shared scene while active (undone by `exit()`):
 * the sky dome, interaction overlays and helpers leave the scene (WebGL
 * shaders/lines the tracer cannot read), the mirror's Reflector shader becomes a
 * metal material, spot lights get a bulb radius (soft shadows), and the
 * environment is the sky rendered to an equirect texture.
 */

/** Bulb radius given to spot lights (m): a point light casts razor-sharp shadows. */
const SPOT_RADIUS = 0.03;
/** Exposure step for [ and ] (stops). */
const EV_STEP = 0.5;
/** Moved things and rewritten geometry (curtains): rebuild once they have been still this long (ms). */
const POSE_SETTLE_MS = 300;
/**
 * While the camera moves, it is handed to the tracer at most once per this many
 * rendered frames. Every camera update restarts the render, and at full resolution
 * the wavefront tracer steps a path about one bounce per frame, so updating every
 * frame would leave no pixel ever finished (a black screen). Instead each pass gets
 * this many frames, unseen, and is shown whole just before the next one starts: a
 * sharp, noisy slideshow while moving, never black. Frames, not time: a faster GPU
 * does more bounces per frame.
 */
const MOTION_RESET_FRAMES = 12;
/**
 * Smallest change of a matrix element that counts as moved (m, or ~rad). A
 * disturbed physics body (the chair) can keep jittering by ~1e-5 for ever, which
 * would otherwise restart the render every frame or never let a rebuild settle.
 */
const MOVE_TOLERANCE = 5e-4;

export interface PathTraceOptions {
  /** Stop accumulating at this many samples per pixel. */
  maxSamples: number;
  /** Starting exposure on top of the viewer's (stops). */
  ev: number;
  /** Render resolution as a fraction of the canvas (CSS pixels); the image is interpolated up. */
  scale: number;
}

/** Starts the mode, or explains in the badge why it cannot run (no WebGPU). */
export async function startPathTrace(viewer: Viewer, container: HTMLElement, opts: PathTraceOptions) {
  const mode = new PathTraceMode(viewer, container, opts);
  try {
    await mode.init();
  } catch (err) {
    console.error('[rt] could not start the path tracer', err);
    mode.fail(err instanceof Error ? err.message : String(err));
    return null;
  }
  return mode;
}

class PathTraceMode implements RenderOverride {
  private canvas = document.createElement('canvas');
  private badge = document.createElement('div');
  private status = document.createElement('span');
  private toggleBtn = document.createElement('button');
  private saveBtn = document.createElement('button');
  private renderer!: WebGPURenderer;
  private tracer!: WebGPUPathTracer;
  private sky: SkyEquirect | null;
  private onKeyDown: (e: KeyboardEvent) => void;
  private ro: ResizeObserver | null = null;
  private active = false;
  /**
   * Exposure on top of the viewer's (stops). The raster image is brightened by a
   * hemisphere fill and baked GI the tracer has no use for: a real room in
   * daylight needs a longer exposure than the sky outside it.
   */
  ev: number;
  private lastStatus = '';
  private building: Promise<void> | null = null;

  // what prepareScene() changed, to put back
  private detached: { obj: THREE.Object3D; parent: THREE.Object3D }[] = [];
  private swappedMaterials: { mesh: THREE.Mesh; original: THREE.Material | THREE.Material[] }[] = [];
  private spotRadii: THREE.SpotLight[] = [];
  /** The viewer's environment (its reflection probe) while the sky texture stands in. */
  private savedEnvironment: THREE.Texture | null | undefined;
  private hasScene = false;

  // polled each frame
  private lights: THREE.Light[] = [];
  private meshes: THREE.Mesh[] = [];
  private materials: THREE.Material[] = [];
  private dynamic: THREE.Mesh[] = [];
  /** Bones of the merged moving meshes (one per movable thing). */
  private bones: THREE.Object3D[] = [];
  private lightWatch = new Watch();
  private materialWatch = new Watch();
  private transformWatch = new Watch(MOVE_TOLERANCE);
  private poseWatch = new Watch(MOVE_TOLERANCE);
  private envWatch = new Watch();
  private poseChangedAt = 0;
  private posePending = false;
  /** The camera moved since it was last handed to the tracer, and when that was. */
  private cameraPending = false;
  private framesSinceCamera = Infinity;

  constructor(
    private viewer: Viewer,
    private container: HTMLElement,
    private opts: PathTraceOptions,
  ) {
    this.canvas.className = 'rt-canvas';
    this.badge.className = 'rt-badge';
    this.toggleBtn.type = this.saveBtn.type = 'button';
    this.toggleBtn.title = 'Switch between the path tracer and the normal renderer (T)';
    this.saveBtn.textContent = 'save';
    this.saveBtn.title = 'Save the path traced image as a PNG';
    this.toggleBtn.onclick = () => this.toggle();
    this.saveBtn.onclick = () => this.save();
    this.badge.append(this.status, this.toggleBtn, this.saveBtn);
    this.setStatus('RT · starting…');
    this.updateButtons();
    container.append(this.canvas);
    document.body.append(this.badge);
    this.sky = new SkyEquirect(viewer.renderer, viewer.sky);
    this.ev = opts.ev;
    this.onKeyDown = (e) => {
      if ((e.target as HTMLElement)?.tagName === 'INPUT' || e.metaKey || e.ctrlKey || e.altKey) return;
      if (e.code === 'KeyT') this.toggle();
      if (e.code === 'BracketLeft') this.setEv(this.ev - EV_STEP);
      if (e.code === 'BracketRight') this.setEv(this.ev + EV_STEP);
    };
    window.addEventListener('keydown', this.onKeyDown);
  }

  async init() {
    if (!('gpu' in navigator)) throw new Error('this browser has no WebGPU');
    // timestamps let the tracer size its per-frame work to the GPU (adaptiveFrameBudget)
    this.renderer = new WebGPURenderer({ canvas: this.canvas, antialias: false, trackTimestamp: true });
    await this.renderer.init();
    if (!(this.renderer.backend as { isWebGPUBackend?: boolean }).isWebGPUBackend) {
      throw new Error('WebGPU is unavailable (three fell back to WebGL)');
    }
    // CSS pixels, then `scale` of those: converges far faster than the raster's retina size
    this.renderer.setPixelRatio(1);
    this.renderer.outputColorSpace = THREE.SRGBColorSpace;
    this.renderer.toneMapping = THREE.AgXToneMapping;
    this.ro = new ResizeObserver(() => this.resize());
    this.ro.observe(this.container);
    this.resize();

    this.tracer = new WebGPUPathTracer(this.renderer);
    this.tracer.maxSamples = this.opts.maxSamples;
    this.tracer.renderScale = this.opts.scale;
    // What is on screen is always the real accumulation at full render resolution: it
    // starts noisy and only gets cleaner, also while moving. No low-res preview (it
    // blurred the whole image on every move), no delay before sampling, no fade.
    // Pixels with no finished sample yet are transparent, over the black canvas.
    this.tracer.dynamicLowRes = false;
    this.tracer.renderDelay = 0;
    this.tracer.minSamples = 0;
    this.tracer.fadeDuration = 0;
    this.tracer.addEventListener('progress', (e) => this.onProgress(e as unknown as ProgressEvent));
    await this.enter();
  }

  /** Shown in the badge when the mode cannot start; the normal renderer carries on. */
  fail(message: string) {
    window.removeEventListener('keydown', this.onKeyDown);
    this.ro?.disconnect();
    this.ro = null;
    this.sky?.dispose();
    this.sky = null;
    this.canvas.remove();
    this.setStatus(`RT unavailable: ${message}`);
    this.toggleBtn.hidden = this.saveBtn.hidden = true;
  }

  /** viewer.setRoom swapped the room (live reload): capture the new one. */
  roomChanged(texturesReady: Promise<void>) {
    if (!this.active) return;
    this.restoreScene();
    void texturesReady.then(() => {
      if (this.active) this.build();
    });
  }

  /** Called by the viewer every animation frame instead of drawing. */
  frame(cameraMoved: boolean) {
    // while (re)building, the canvas keeps the last image (or shows the raster one through)
    if (this.building || !this.hasScene) return;
    const { scene, camera } = this.viewer;
    scene.updateMatrixWorld();
    const t = this.tracer;
    if (this.envChanged()) this.updateEnvironment();
    if (this.lightsChanged()) t.updateLights();
    if (this.materialsChanged()) t.updateMaterials();
    if (this.transformsChanged()) t.updateTransforms();
    this.renderer.toneMappingExposure = this.viewer.renderer.toneMappingExposure * 2 ** this.ev;
    if (cameraMoved) this.cameraPending = true;
    if (this.cameraPending && this.framesSinceCamera >= MOTION_RESET_FRAMES) {
      // the pass so far stays on screen while the next one renders unseen
      t.renderTo(null);
      this.cameraPending = false;
      this.framesSinceCamera = 0;
      camera.updateMatrixWorld();
      t.updateCamera();
    }
    if (this.poseChanged()) {
      this.poseChangedAt = performance.now();
      this.posePending = true;
    } else if (this.posePending && performance.now() - this.poseChangedAt > POSE_SETTLE_MS) {
      this.posePending = false;
      this.refitDynamic();
      this.build();
      return;
    }
    t.renderToCanvas = this.framesSinceCamera >= MOTION_RESET_FRAMES;
    t.renderSample();
    this.framesSinceCamera++;
  }

  // ------------------------------------------------------------ switching

  private toggle() {
    if (this.building) return;
    if (this.active) this.exit();
    else void this.enter();
  }

  private async enter() {
    this.active = true;
    this.canvas.hidden = false;
    document.body.classList.add('rt');
    this.viewer.setRenderOverride(this);
    this.updateButtons();
    await this.build();
  }

  private exit() {
    this.active = false;
    this.canvas.hidden = true;
    document.body.classList.remove('rt');
    this.restoreScene();
    this.viewer.setRenderOverride(null);
    this.setStatus('RT · off (raster)');
    this.updateButtons();
  }

  /** Prepares the scene and (re)builds the tracer's acceleration structures. */
  private build(): Promise<void> {
    const run = async () => {
      this.prepareScene();
      const { scene, camera } = this.viewer;
      const t0 = performance.now();
      await this.tracer.setScene(scene, camera);
      this.hasScene = true;
      this.updateEnvironment();
      console.info(`[rt] scene captured in ${(performance.now() - t0).toFixed(0)} ms (${this.meshes.length} meshes, ${this.bones.length} moving things, ${this.lights.length} lights)`);
    };
    const p = run()
      .catch((err) => {
        console.error('[rt] scene build failed', err);
        if (!this.hasScene) this.exit(); // nothing to show: hand drawing back to the viewer
        this.setStatus(`RT · failed: ${err instanceof Error ? err.message : err}`);
      })
      .finally(() => {
        if (this.building === p) this.building = null;
      });
    this.building = p;
    return p;
  }

  // ------------------------------------------------------------ scene

  private prepareScene() {
    const { scene, sky, overlay, helpers } = this.viewer;
    this.restoreScene();

    // WebGL-only things the tracer would see as plain white meshes
    for (const obj of [sky, overlay, helpers]) {
      if (obj.parent) {
        this.detached.push({ obj, parent: obj.parent });
        obj.removeFromParent();
      }
    }

    this.lights = [];
    this.meshes = [];
    this.dynamic = [];
    const bones = new Set<THREE.Object3D>();
    const materials = new Set<THREE.Material>();
    scene.traverse((o) => {
      if (isReflector(o)) {
        const shader = o.material as THREE.ShaderMaterial;
        const color = (shader.uniforms?.color?.value as THREE.Color | undefined) ?? new THREE.Color(0.9, 0.9, 0.9);
        this.swappedMaterials.push({ mesh: o, original: o.material });
        o.material = new THREE.MeshStandardMaterial({ color, metalness: 1, roughness: 0 });
      }
      const light = o as THREE.Light;
      if (light.isLight && !(light as THREE.HemisphereLight).isHemisphereLight && !(light as THREE.AmbientLight).isAmbientLight) {
        this.lights.push(light);
        const spot = light as THREE.SpotLight & { radius?: number };
        if (spot.isSpotLight && spot.radius === undefined) {
          spot.radius = SPOT_RADIUS;
          this.spotRadii.push(spot);
        }
      }
      const mesh = o as THREE.Mesh;
      if (mesh.isMesh) {
        if (!insideFanRotor(mesh)) this.meshes.push(mesh);
        if (mesh.userData.cloth || mesh.userData.dynamicGeometry || mesh.parent?.userData.cloth) this.dynamic.push(mesh);
        const skinned = mesh as THREE.SkinnedMesh;
        if (skinned.isSkinnedMesh) for (const b of skinned.skeleton.bones) if (!insideFanRotor(b)) bones.add(b);
        for (const m of [mesh.material].flat()) materials.add(m);
      }
    });
    this.materials = [...materials];
    this.bones = [...bones];

    this.savedEnvironment = scene.environment;
    this.envWatch.reset();
    this.envChanged(); // draws the sky texture
    if (this.sky) scene.environment = this.sky.texture;

    for (const w of [this.lightWatch, this.materialWatch, this.transformWatch, this.poseWatch]) w.reset();
    this.lightsChanged();
    this.materialsChanged();
    this.transformsChanged();
    this.poseChanged();
    this.posePending = false;
  }

  private restoreScene() {
    for (const { obj, parent } of this.detached) parent.add(obj);
    this.detached = [];
    for (const { mesh, original } of this.swappedMaterials) {
      (mesh.material as THREE.Material).dispose();
      mesh.material = original;
    }
    this.swappedMaterials = [];
    for (const spot of this.spotRadii) delete (spot as { radius?: number }).radius;
    this.spotRadii = [];
    if (this.savedEnvironment !== undefined) {
      this.viewer.scene.environment = this.savedEnvironment;
      this.savedEnvironment = undefined;
    }
  }

  /**
   * The sky lights the room: as the environment and, through the window, the
   * background. The viewer's own intensities are tuned for reflections over baked
   * lighting, so they are swapped out just for the tracer's (synchronous) read.
   */
  private updateEnvironment() {
    const { scene } = this.viewer;
    const keep = {
      background: scene.background,
      environmentIntensity: scene.environmentIntensity,
      backgroundIntensity: scene.backgroundIntensity,
    };
    if (this.sky) {
      scene.environment = this.sky.texture;
      scene.background = this.sky.texture;
    }
    scene.environmentIntensity = 1;
    scene.backgroundIntensity = 1;
    this.tracer.updateEnvironment();
    Object.assign(scene, keep);
  }

  /** Curtains are rewritten by the cloth sim: their BVHs must follow before a rebuild. */
  private refitDynamic() {
    for (const mesh of this.dynamic) {
      const geo = mesh.geometry;
      geo.computeBoundingBox();
      geo.computeBoundingSphere();
      geo.boundsTree?.refit();
    }
  }

  // ------------------------------------------------------------ change detection

  private envChanged() {
    const { sky } = this.viewer;
    const bg = this.background();
    const sun = sky.material.uniforms.sunPosition.value as THREE.Vector3;
    const changed = this.envWatch.sample((w) => {
      w(sky.visible ? 1 : 0);
      w(sun.x, sun.y, sun.z);
      w(bg.r, bg.g, bg.b);
    });
    if (changed) this.sky?.update(sky.visible, bg);
    return changed;
  }

  /** The viewer's background colour (it sets one for every time of day). */
  private background() {
    const bg = this.viewer.scene.background as THREE.Color | null;
    return bg?.isColor ? bg : new THREE.Color(0, 0, 0);
  }

  private lightsChanged() {
    return this.lightWatch.sample((w) => {
      for (const l of this.lights) {
        const e = l.matrixWorld.elements;
        w(visibleInScene(l) ? 1 : 0, l.intensity, l.color.r, l.color.g, l.color.b, e[12], e[13], e[14]);
        const spot = l as THREE.SpotLight;
        if (spot.isSpotLight) {
          const te = spot.target.matrixWorld.elements;
          w(spot.angle, spot.penumbra, te[12], te[13], te[14]);
        }
      }
    });
  }

  private materialsChanged() {
    return this.materialWatch.sample((w) => {
      for (const m of this.materials) {
        const s = m as THREE.MeshStandardMaterial & THREE.MeshPhysicalMaterial;
        w(m.visible ? 1 : 0, m.opacity);
        if (s.color) w(s.color.r, s.color.g, s.color.b);
        if (s.emissive) w(s.emissive.r, s.emissive.g, s.emissive.b, s.emissiveIntensity ?? 1);
        w(s.map?.version ?? -1, s.emissiveMap?.version ?? -1);
      }
    });
  }

  /**
   * Unmerged meshes moved or shown/hidden (the merged moving things are bones:
   * see poseChanged). The spinning fan rotor is left out: it would never converge.
   */
  private transformsChanged() {
    return this.transformWatch.sample((w) => {
      for (const mesh of this.meshes) {
        w(visibleInScene(mesh) ? 1 : 0);
        w(...mesh.matrixWorld.elements);
      }
    });
  }

  /** Things moved (their bones) or curtain vertices rewritten: both need a rebuild. */
  private poseChanged() {
    return this.poseWatch.sample((w) => {
      for (const mesh of this.dynamic) {
        const pos = mesh.geometry.getAttribute('position');
        w((pos as THREE.BufferAttribute).version ?? 0, pos.count);
      }
      for (const b of this.bones) w(...b.matrixWorld.elements);
    });
  }

  // ------------------------------------------------------------ ui

  private onProgress(e: ProgressEvent) {
    if (!this.active) return;
    if (e.stage === 'building') this.setStatus(`RT · building BVH${pct(e.progress)}`);
    else if (e.stage === 'compiling') this.setStatus(`RT · compiling kernels${pct(e.progress)}`);
    else if (e.stage === 'denoising') this.setStatus('RT · denoising');
    else if (e.samples) {
      const s = e.samples;
      const max = this.opts.maxSamples;
      this.setStatus(
        `RT ${this.renderSize()} · ${Math.floor(s.avg)}${max > 0 ? ` / ${max}` : ''} spp · ${(s.renderTime / 1000).toFixed(1)} s` +
          (max > 0 && s.min >= max ? ' · done' : ''),
      );
    }
  }

  private setStatus(text: string) {
    this.lastStatus = text;
    const ev = this.active ? ` · ${this.ev >= 0 ? '+' : ''}${this.ev.toFixed(1)} EV` : '';
    this.status.textContent = text + ev;
  }

  /** Display only: the accumulated samples are kept. */
  setEv(ev: number) {
    this.ev = Math.round(ev / EV_STEP) * EV_STEP;
    this.setStatus(this.lastStatus);
    if (this.hasScene && !this.building) this.tracer.renderTo(null);
  }

  private updateButtons() {
    this.toggleBtn.textContent = this.active ? 'raster' : 'path trace';
    this.saveBtn.disabled = !this.active;
  }

  /** The full-res image's size, as the tracer derives it from the canvas. */
  private renderSize() {
    const s = this.opts.scale;
    return `${Math.floor(s * this.canvas.width)}×${Math.floor(s * this.canvas.height)}`;
  }

  private resize() {
    const w = this.container.clientWidth, h = this.container.clientHeight;
    this.renderer?.setSize(w, h, false);
  }

  /** Draws the image into the canvas and grabs it in the same task (WebGPU canvases clear after presenting). */
  private save() {
    if (!this.active || this.building) return;
    this.tracer.renderTo(null);
    this.canvas.toBlob((blob) => {
      if (!blob) return;
      const a = document.createElement('a');
      a.href = URL.createObjectURL(blob);
      a.download = `room-rt-${new Date().toISOString().slice(0, 19).replace(/[:T]/g, '-')}.png`;
      a.click();
      setTimeout(() => URL.revokeObjectURL(a.href), 1000);
    }, 'image/png');
  }
}

interface ProgressEvent {
  stage: 'building' | 'compiling' | 'rendering' | 'denoising';
  progress: number | null;
  samples?: { min: number; max: number; avg: number; renderTime: number };
}

const pct = (p: number | null) => (p === null ? '…' : ` ${Math.round(p * 100)}%`);

function visibleInScene(o: THREE.Object3D) {
  for (let c: THREE.Object3D | null = o; c; c = c.parent) if (!c.visible) return false;
  return true;
}

function insideFanRotor(o: THREE.Object3D) {
  for (let c: THREE.Object3D | null = o; c; c = c.parent) if (c.name === 'fanRotor') return true;
  return false;
}

/**
 * Remembers a list of numbers and says when it changed by more than `tolerance`.
 * The comparison is against the values last reported as changed, not last frame's,
 * so a slow drift still adds up to a change.
 */
class Watch {
  private prev = new Float64Array(0);
  private next = new Float64Array(256);
  private n = 0;
  private fresh = true;

  constructor(private tolerance = 0) {}

  reset() {
    this.fresh = true;
  }

  sample(fill: (write: (...values: number[]) => void) => void): boolean {
    this.n = 0;
    fill(this.write);
    const changed = this.fresh || this.n !== this.prev.length || !this.same();
    if (changed) {
      if (this.n !== this.prev.length) this.prev = new Float64Array(this.n);
      this.prev.set(this.next.subarray(0, this.n));
    }
    this.fresh = false;
    return changed;
  }

  private write = (...values: number[]) => {
    if (this.n + values.length > this.next.length) {
      const grown = new Float64Array(Math.max(this.next.length * 2, this.n + values.length));
      grown.set(this.next);
      this.next = grown;
    }
    for (const v of values) this.next[this.n++] = v;
  };

  private same() {
    const tol = this.tolerance;
    for (let i = 0; i < this.n; i++) if (Math.abs(this.prev[i] - this.next[i]) > tol) return false;
    return true;
  }
}
