import * as THREE from 'three';
import { acceleratedRaycast, computeBoundsTree, disposeBoundsTree } from 'three-mesh-bvh';
import type { BuiltRoom } from '../builder/build';
import { curtainLayouts } from '../builder/generators/curtain';
import type { DeviceDef, LinkDef } from '../room/schema';
import type { Viewer } from '../viewer/viewer';
import { Physics, type Thing } from '../physics/physics';
import { ClothSim, type ClothCollider } from './cloth';
import { ElectricalState, FAN_STEPS } from './electrical';
import { LinkPopover } from './linkPopover';
import { BoardPanel, type PanelRow } from './panel';
import { Sound } from './sound';
import { HANDHELD } from '../viewer/device';

THREE.BufferGeometry.prototype.computeBoundsTree = computeBoundsTree;
THREE.BufferGeometry.prototype.disposeBoundsTree = disposeBoundsTree;
THREE.Mesh.prototype.raycast = acceleratedRaycast;

const REACH = 3.2; // metres: how far away things can be pointed at
const PANEL_CLOSE = REACH + 0.5; // walking this far from an open board closes its panel
const ACCENT = new THREE.Color('#f0b65a');
const DEG = Math.PI / 180;
/** Atomberg Renesa speeds 1..5 (rpm, approximate). */
const FAN_RPM = [0, 120, 175, 230, 285, 340];

/** A dynamically added interactive 3D prop (e.g. GameTiger handheld, Mini-Hari). */
export interface InteractiveProp {
  id: string;
  object: THREE.Object3D;
  title: string;
  action: string;
  onActivate: () => void;
}

type Target = (
  | { kind: 'board'; board: Board; dist: number }
  | { kind: 'drawer'; drawer: Drawer; dist: number }
  | { kind: 'door'; door: Door; dist: number }
  | { kind: 'curtain'; sim: ClothSim; dist: number; point: THREE.Vector3 }
  | { kind: 'thing'; thing: Thing & { kind: 'loose' | 'monitor' | 'character' }; dist: number; point: THREE.Vector3 }
  | { kind: 'link'; spot: LinkSpot; dist: number }
  | { kind: 'prop'; prop: InteractiveProp; dist: number }
  /** Something that only has a name (`model:`): pointing at it says what it is, a click does nothing. */
  | { kind: 'model'; dist: number }
) & {
  /** What is under the pointer, when it has a make and model. */
  model?: ModelSpot;
};

/** A press on something that can be held: it becomes a hold once the pointer moves or stays down. */
interface Press {
  id: number;
  x: number;
  y: number;
  moved: number;
  at: number;
  locked: boolean;
  target: Target & { kind: 'thing' | 'curtain' };
}
interface Hold {
  target: Target & { kind: 'thing' | 'curtain' };
  pointerId: number;
  locked: boolean;
  /** Distance from the eye to the held point (the mouse wheel changes it). */
  dist: number;
  /** Dragging a chair with a free pointer: it follows the pointer on the floor plane. */
  plane: THREE.Plane | null;
}
const HOLD_DELAY = 0.2; // s: a press (mouse or finger) held this long (or moved) takes hold
/** The middle of the view in NDC: what the crosshair (and the dot on touch screens) points at. */
const CENTRE = new THREE.Vector2(0, 0);

/** A hint's action for a finger: a click is a tap (a drag is a drag, as with the mouse). */
function touchWords(action: string) {
  return action.replace(/\b([Cc])lick\b/g, (_, c: string) => (c === 'C' ? 'Tap' : 'tap'));
}

interface Module {
  path: string;
  kind: 'switch' | 'regulator' | 'info' | 'socket';
  circuit: string;
  x: number;
}
/** A thing with a `model:`, found by where the pointer lands on it (the static ones are merged away). */
interface ModelSpot {
  node: THREE.Object3D;
  model: string;
  /** Its meshes' boxes, each in the frame of the nearest node that stays in the tree (so moving parts follow). */
  parts: { frame: THREE.Object3D; box: THREE.Box3 }[];
  /** Volume of all its parts: when several hold the point, the smallest wins (a webcam on a monitor). */
  volume: number;
}
/** Something that links to another page (`link:` in the room file): a click opens a popover to go there. */
interface LinkSpot {
  path: string;
  node: THREE.Object3D;
  link: LinkDef;
  /** Centre of its meshes and the direction it faces (its thinnest side), in the node's own frame. */
  center: THREE.Vector3;
  normal: THREE.Vector3;
  /** Click target for things that don't move; the monitors are found through their physics colliders. */
  proxy: THREE.Mesh | null;
}
interface Board {
  path: string;
  hint: string;
  short: string;
  node: THREE.Object3D;
  frame: THREE.Mesh<THREE.ShapeGeometry, THREE.MeshBasicMaterial>;
  proxy: THREE.Mesh;
  center: THREE.Vector3;
  normal: THREE.Vector3;
  halfH: number;
  modules: Module[];
  glow: number;
}

/** A lit material whose glow follows a level (0 off .. 1 on). */
class Glow {
  private color0: THREE.Color;
  private e0: number;
  constructor(
    readonly mat: THREE.MeshStandardMaterial,
    /** colour multiplier when off (null keeps the colour: diffusers, strips) */
    private dim: number | null,
  ) {
    this.color0 = mat.color.clone();
    this.e0 = mat.emissiveIntensity;
  }
  set(level: number) {
    this.mat.emissiveIntensity = this.e0 * level;
    if (this.dim !== null) this.mat.color.copy(this.color0).multiplyScalar(this.dim + (1 - this.dim) * level);
  }
}

interface LightCircuit {
  name: string;
  lights: { light: THREE.Light; base: number }[];
  glows: Glow[];
  level: number;
}
interface Fan {
  circuit: string;
  regulator?: string;
  rotor: THREE.Object3D;
  leds: Glow[];
  omega: number;
  pos: THREE.Vector3;
}
interface Rotating {
  obj: THREE.Object3D;
  axis: 'x' | 'z';
  angle: number;
  target: () => number;
  at: THREE.Vector3;
}
interface Device {
  path: string;
  def: DeviceDef;
  node: THREE.Object3D;
  at: THREE.Vector3;
  supplied: boolean;
  out: boolean;
  since: number;
  level: number;
  screen: Glow[];
  leds: Glow[];
  digits: Glow[];
  vane?: THREE.Object3D;
  vaneOpen: number;
  display?: Glow;
}
/** Something on a spring between two end stops, `lo` (default 0) and 1, heading for `target`. */
interface Sprung {
  x: number;
  v: number;
  target: number;
  lo?: number;
}
/** A drawer: x = 0 closed .. 1 out by `travel`; it is modelled at `x0` (1 pulled out, 0 closed). */
interface Drawer extends Sprung {
  root: THREE.Object3D;
  hint: string;
  travel: number;
  x0: number;
  parts: { obj: THREE.Object3D; base: THREE.Vector3; dir: THREE.Vector3; factor: number; solids: THREE.Box3[] }[];
  /** World direction it slides out along. */
  out: THREE.Vector3;
  /** Blocked: it runs up to x = `at` (heading `dir`), bumps and goes back to `back`. */
  stop?: { at: number; dir: number; back: number };
  /**
   * Pushed along by another drawer (a sliding door by the next one): it stays at
   * `start` until `by` reaches x = `from`, then moves `ratio` times as far as `by`, up to `end`.
   */
  follow?: { by: Drawer; from: number; ratio: number; start: number; end: number };
  at: THREE.Vector3;
  /** A tall thin panel sliding along its own plane (a wardrobe door): never in the way of light. */
  sliding: boolean;
}
/** One drawer's part in a slide: where it goes, and what pushes it there. */
type SlideMove = { to: number; by?: Drawer; from?: number; ratio?: number };
/** A hinged door: x = 0 closed (as modelled) .. 1 open by `swing`. */
interface Door extends Sprung {
  root: THREE.Object3D;
  hint: string;
  /** Radians about the parts' local y. */
  swing: number;
  parts: { obj: THREE.Object3D; base: THREE.Quaternion; factor: number }[];
  at: THREE.Vector3;
}
const Y_AXIS = new THREE.Vector3(0, 1, 0);

/**
 * Everything you can point at and use in the room: switchboards (a panel
 * floating in 3D), the circuits and appliances they control, the keyboard
 * drawer, the cupboard doors and the curtains.
 *
 * `attach(room)` must run before the viewer's static merge (it reads the
 * individual meshes and materials), `ready()` after it (picking BVHs).
 */
export class Interactions {
  readonly state: ElectricalState;
  private room: BuiltRoom | null = null;
  readonly sound = new Sound();
  private panel: BoardPanel;
  private linkPanel: LinkPopover;
  private boards: Board[] = [];
  private links: LinkSpot[] = [];
  private models: ModelSpot[] = [];
  private lights: LightCircuit[] = [];
  private indicators: { circuit: string; glow: Glow }[] = [];
  private fans: Fan[] = [];
  private rotating: Rotating[] = [];
  private devices: Device[] = [];
  private drawers: Drawer[] = [];
  private doors: Door[] = [];
  /** How each curtain starts (for resetAll). */
  private clothsOpen = new Map<ClothSim, boolean>();
  private cloths: ClothSim[] = [];
  private raycaster = new THREE.Raycaster();
  /**
   * A click on nothing that does something (the floor, the furniture): the ray through the
   * click. True if it was used (the character's sandbox walks it there).
   */
  onGroundClick?: (ray: THREE.Ray) => boolean;
  private hover: Target | null = null;
  private pointer: THREE.Vector2 | null = null; // NDC when the mouse is free
  private client: { x: number; y: number } | null = null; // the same in CSS px
  private hintEl: HTMLDivElement;
  private pickClock = 0;
  private wasChanging = false;
  private time = 0;
  private lastSubtleShadowAt = -Infinity;
  private lastSubtleMirrorAt = -Infinity;
  private screenImages = new Map<string, THREE.Texture>();
  private acDisplayTex: THREE.Texture | null = null;
  readonly physics: Physics;
  private press: Press | null = null;
  private hold: Hold | null = null;
  private holdPointer = new THREE.Vector2();
  private cachedRect: DOMRect | null = null;
  private props: InteractiveProp[] = [];
  /**
   * Touch screens: there is no hover, so what is in the middle of the view (at the
   * dot) is pointed at, as with a captured mouse, and its label is a button.
   */
  touchAim = false;

  /** Register a dynamic interactive 3D prop (e.g. a desk micro-game device). */
  registerProp(prop: InteractiveProp) {
    this.unregisterProp(prop.id);
    this.props.push(prop);
  }

  unregisterProp(id: string) {
    const i = this.props.findIndex((p) => p.id === id);
    if (i >= 0) this.props.splice(i, 1);
  }

  constructor(private viewer: Viewer, container: HTMLElement) {
    this.state = new ElectricalState('voxelroom:electrical:v1');
    this.panel = new BoardPanel(container, {
      toggle: (id) => this.toggleSwitch(id),
      step: (id, s) => this.setStep(id, s),
      close: () => this.closePanel(),
    }, HANDHELD); // phones and tablets: flat, see BoardPanel
    this.linkPanel = new LinkPopover(viewer.renderer.domElement, () => this.closePanel());
    this.hintEl = document.createElement('div');
    this.hintEl.className = 'pick-hint';
    this.hintEl.hidden = true;
    document.body.appendChild(this.hintEl);
    // touch: tapping the label of what is at the dot uses it (the label is under the dot)
    this.hintEl.addEventListener('click', (e) => {
      e.stopPropagation();
      if (!this.touchAim || this.viewer.controls.locked || this.pointer || !this.room) return;
      this.sound.unlock();
      const target = this.pick(CENTRE);
      if (target && target.kind !== 'model') this.act(target);
    });
    this.hintEl.addEventListener('keydown', (e) => {
      if (e.key === 'Enter' || e.key === ' ') {
        e.preventDefault();
        this.hintEl.click();
      }
      e.stopPropagation();
    });
    this.raycaster.far = REACH;
    this.raycaster.firstHitOnly = true;

    const canvas = viewer.renderer.domElement;
    const invalidateRect = () => { this.cachedRect = null; };
    new ResizeObserver(invalidateRect).observe(canvas);
    window.addEventListener('resize', invalidateRect, { passive: true });
    window.addEventListener('scroll', invalidateRect, { passive: true });
    canvas.addEventListener('pointermove', (e) => {
      if (e.pointerType !== 'mouse' || viewer.controls.locked) return;
      const r = this.canvasRect();
      this.pointer = new THREE.Vector2(((e.clientX - r.left) / r.width) * 2 - 1, -((e.clientY - r.top) / r.height) * 2 + 1);
      this.client = { x: e.clientX, y: e.clientY };
    });
    canvas.addEventListener('pointerleave', () => {
      this.pointer = null;
      this.client = null;
    });
    viewer.controls.onActivate = (e, locked) => this.activate(e, locked);
    viewer.controls.onPress = (e, locked) => this.onPress(e, locked);
    window.addEventListener('pointermove', (e) => this.onPointerMove(e));
    window.addEventListener('pointerup', (e) => this.onPointerUp(e));
    window.addEventListener('pointercancel', (e) => this.onPointerUp(e));
    canvas.addEventListener('wheel', (e) => this.onWheel(e), { passive: false });
    this.physics = new Physics(viewer);
    this.physics.onImpact = (at, strength, kind) =>
      kind === 'ball' ? this.sound.bounce(at, strength) : kind === 'soft' ? this.sound.flump(at, strength) : this.sound.thud(at, strength * (kind === 'body' ? 0.8 : 0.6));
    window.addEventListener('keydown', (e) => {
      this.sound.unlock();
      if (e.code === 'Escape' && (this.panel.isOpen || this.linkPanel.isOpen)) this.closePanel();
    });
    viewer.addFrameListener((dt) => this.update(dt));
  }

  // ------------------------------------------------------------ setup

  /** Read a freshly built room (before the viewer merges its static meshes). */
  attach(room: BuiltRoom) {
    this.closePanel();
    this.endHold();
    this.press = null;
    this.room = room;
    // colliders come from the individual meshes, so before the merge too
    this.physics.prepare(room);
    for (const b of this.boards) {
      b.frame.removeFromParent();
      b.frame.geometry.dispose();
      b.frame.material.dispose();
      b.proxy.geometry.dispose();
      (b.proxy.material as THREE.Material).dispose();
    }
    this.boards = [];
    for (const l of this.links) {
      if (l.proxy) {
        l.proxy.geometry.dispose();
        (l.proxy.material as THREE.Material).dispose();
      }
    }
    this.links = [];
    this.lights = [];
    this.indicators = [];
    this.fans = [];
    this.rotating = [];
    this.devices = [];
    this.drawers = [];
    this.doors = [];
    this.cloths = [];
    this.clothsOpen.clear();
    this.hover = null;
    const { registry } = room;
    this.state.configure(room.def.electrical);
    room.root.updateMatrixWorld(true);
    const worldPos = (o: THREE.Object3D) => o.getWorldPosition(new THREE.Vector3());

    // circuits: lights, indicators, fan
    for (const name of this.state.circuitNames()) {
      const c = this.state.circuit(name)!;
      for (const sw of c.switches ?? []) {
        registry.get(sw)?.traverse((o) => {
          const mat = litMaterial(o);
          if (mat) this.indicators.push({ circuit: name, glow: new Glow(mat, 0.3) });
        });
      }
      if (c.kind === 'light') {
        const lc: LightCircuit = { name, lights: [], glows: [], level: 1 };
        const mats = new Set<THREE.MeshStandardMaterial>();
        for (const l of c.loads ?? []) {
          registry.get(l)?.traverse((o) => {
            const light = o as THREE.Light;
            if (light.isLight) lc.lights.push({ light, base: (light.userData.baseIntensity as number) ?? light.intensity });
            const mat = litMaterial(o);
            if (mat) mats.add(mat);
          });
        }
        lc.glows = [...mats].map((m) => new Glow(m, null));
        this.lights.push(lc);
      }
      if (c.kind === 'fan') {
        const node = registry.get(c.loads?.[0] ?? '');
        const rotor = node?.getObjectByName('fanRotor');
        if (node && rotor) {
          const leds: Glow[] = [];
          for (let k = 0; k < 6; k++) {
            const mat = litMaterial(node.getObjectByName(`fanLed${k}`));
            if (mat) leds.push(new Glow(mat, 0.35));
          }
          this.fans.push({ circuit: name, regulator: c.regulator, rotor, leds, omega: 0, pos: worldPos(rotor) });
        }
      }
    }

    // rockers and regulator knobs
    for (const name of this.state.circuitNames()) {
      const c = this.state.circuit(name)!;
      for (const sw of c.switches ?? []) {
        const rocker = registry.get(`${sw}/rocker`);
        if (!rocker) continue;
        const tilt = Math.abs(rocker.rotation.x) || 3 * DEG;
        this.rotating.push({ obj: rocker, axis: 'x', angle: rocker.rotation.x, at: worldPos(rocker), target: () => (this.state.isDown(sw) ? tilt : -tilt) });
      }
      if (c.regulator) {
        const reg = c.regulator;
        const knob = registry.get(`${reg}/knob`);
        if (knob) this.rotating.push({ obj: knob, axis: 'z', angle: knob.rotation.z, at: worldPos(knob), target: () => -(this.state.step(reg) - 1) * 40 * DEG });
      }
    }

    // boards
    for (const [path, node] of registry) {
      const it = node.userData.interact as { action?: string; hint?: string } | undefined;
      if (it?.action === 'board') this.boards.push(this.makeBoard(path, node, it.hint ?? path));
    }

    // links
    for (const [path, node] of registry) {
      const link = node.userData.link as LinkDef | undefined;
      if (link) this.links.push(this.makeLink(path, node, link));
    }

    // things with a make and model, smallest first
    this.models = [];
    room.root.traverse((node) => {
      if (typeof node.userData.model === 'string') this.models.push(this.makeModel(node, node.userData.model));
    });
    this.models.sort((a, b) => a.volume - b.volume);

    // devices
    for (const [path, node] of registry) {
      const def = node.userData.device as DeviceDef | undefined;
      if (def) this.devices.push(this.makeDevice(path, node, def));
    }
    // supplies first, so what they feed sees their output in the same frame
    const rank = (d: Device) => (d.def.kind === 'stabiliser' || d.def.kind === 'ups' ? 0 : 1);
    this.devices.sort((a, b) => rank(a) - rank(b));

    // drawers, doors and curtains
    for (const [, node] of registry) {
      const it = node.userData.interact as { action?: string; hint?: string; travel?: number; pull?: number; back?: number; swing?: number } | undefined;
      if (it?.action === 'drawer') {
        const d = it.pull !== undefined ? this.makeDrawer(node, it.hint ?? 'Drawer', it.pull, 0) : this.makeDrawer(node, it.hint ?? 'Drawer', it.travel ?? 0.3, 1);
        if (it.pull && it.back) d.lo = -it.back / it.pull;
        this.drawers.push(d);
      }
      if (it?.action === 'door') this.doors.push(this.makeDoor(node, it.hint ?? 'Door', (it.swing ?? 100) * DEG));
      if (it?.action === 'curtain') {
        const fabric = node.getObjectByName('fabric') as THREE.Mesh | undefined;
        const layout = fabric && curtainLayouts.get(fabric);
        if (fabric && layout) {
          const sim = new ClothSim(node, fabric, layout, this.collidersFor(node));
          this.cloths.push(sim);
          this.clothsOpen.set(sim, sim.open);
        }
      }
    }

    // start in the remembered state, without transitions or sounds
    this.evaluate(0, true);
  }

  /** After the viewer has merged and placed the room: picking structures. */
  ready() {
    const room = this.room;
    if (!room) return;
    this.viewer.setSkyOpenness(this.skyOpenness());
    void this.physics.start();
    // Defer picking BVH construction past first paint so the loading overlay clears immediately.
    window.setTimeout(() => {
      if (this.room !== room) return;
      const t0 = performance.now();
      room.root.traverse((o) => {
        const mesh = o as THREE.Mesh;
        if (!mesh.isMesh || (mesh as THREE.SkinnedMesh).isSkinnedMesh || mesh.layers.mask === 0 || mesh.userData.cloth || mesh.parent?.userData.cloth || mesh.geometry.boundsTree) return;
        const tris = (mesh.geometry.index?.count ?? mesh.geometry.getAttribute('position')?.count ?? 0) / 3;
        if (tris > 64) mesh.geometry.computeBoundsTree({ indirect: true });
      });
      console.info(`[room] interaction BVHs in ${(performance.now() - t0).toFixed(0)} ms`);
    }, 0);
  }

  /**
   * Everything back as the room file starts it: the chair, the ball and the monitors,
   * the switches, drawers, doors and curtains, and no panel open.
   */
  resetAll() {
    this.closePanel();
    this.endHold();
    this.physics.reset();
    this.state.reset();
    for (const d of this.drawers) {
      d.stop = undefined;
      d.follow = undefined;
      d.target = d.x0; // as modelled
    }
    for (const d of this.doors) d.target = 0; // as modelled: closed
    for (const c of this.cloths) if (c.open !== this.clothsOpen.get(c)) c.setOpen(!!this.clothsOpen.get(c));
  }

  private makeBoard(path: string, node: THREE.Object3D, hint: string): Board {
    const inv = node.matrixWorld.clone().invert();
    const box = new THREE.Box3();
    const tmp = new THREE.Box3();
    node.traverse((o) => {
      const mesh = o as THREE.Mesh;
      if (!mesh.isMesh) return;
      mesh.geometry.computeBoundingBox();
      box.union(tmp.copy(mesh.geometry.boundingBox!).applyMatrix4(new THREE.Matrix4().multiplyMatrices(inv, mesh.matrixWorld)));
    });
    const size = box.getSize(new THREE.Vector3());
    const c = box.getCenter(new THREE.Vector3());

    // glowing rounded frame just round the plates, in front of them
    const m = 0.006, band = 0.0025, rad = 0.007;
    const outer = roundedRect(size.x + 2 * m, size.y + 2 * m, rad);
    outer.holes.push(roundedRect(size.x + 2 * m - 2 * band, size.y + 2 * m - 2 * band, rad - band));
    const frame = new THREE.Mesh(
      new THREE.ShapeGeometry(outer, 6),
      new THREE.MeshBasicMaterial({ color: ACCENT.clone().multiplyScalar(2.4), transparent: true, opacity: 0, depthWrite: false, toneMapped: false }),
    );
    frame.matrixAutoUpdate = false;
    frame.matrix.copy(node.matrixWorld).multiply(new THREE.Matrix4().makeTranslation(c.x, c.y, box.max.z + 0.0015));
    frame.visible = false;
    frame.renderOrder = 10;
    this.viewer.overlay.add(frame);

    // click target: the plates plus a margin, reaching out past plugs in the sockets (about 30 mm)
    const back = box.min.z - 0.01, front = box.max.z + 0.045;
    const proxy = new THREE.Mesh(new THREE.BoxGeometry(size.x + 0.014, size.y + 0.014, front - back));
    proxy.matrixAutoUpdate = false;
    proxy.matrixWorld.copy(node.matrixWorld).multiply(new THREE.Matrix4().makeTranslation(c.x, c.y, (front + back) / 2));

    const modules: Module[] = [];
    const local = new THREE.Vector3();
    node.traverse((o) => {
      const p = o.userData.path as string | undefined;
      if (!p || p === path) return;
      const x = node.worldToLocal(o.getWorldPosition(local)).x;
      const sw = this.state.circuitOfSwitch(p);
      const reg = this.state.circuitOfRegulator(p);
      const load = this.state.circuitOfLoad(p);
      if (sw) modules.push({ path: p, kind: 'switch', circuit: sw, x });
      else if (reg) modules.push({ path: p, kind: 'regulator', circuit: reg, x });
      else if (load && this.state.circuit(load)?.kind === 'signal') modules.push({ path: p, kind: 'info', circuit: load, x });
      else if (load && this.state.circuit(load)?.kind === 'power') modules.push({ path: p, kind: 'socket', circuit: load, x });
    });
    // a socket only gets its own row when no switch on this board controls it (E6, switched from E1)
    const switched = new Set(modules.filter((m) => m.kind === 'switch').map((m) => m.circuit));
    for (let i = modules.length - 1; i >= 0; i--) if (modules[i].kind === 'socket' && switched.has(modules[i].circuit)) modules.splice(i, 1);
    modules.sort((a, b) => a.x - b.x);

    return {
      path,
      hint,
      short: hint.split('·')[0].trim(),
      node,
      frame,
      proxy,
      center: c.clone().applyMatrix4(node.matrixWorld),
      normal: new THREE.Vector3(0, 0, 1).transformDirection(node.matrixWorld),
      halfH: size.y / 2,
      modules,
      glow: 0,
    };
  }

  private makeLink(path: string, node: THREE.Object3D, link: LinkDef): LinkSpot {
    const inv = node.matrixWorld.clone().invert();
    const box = new THREE.Box3();
    const tmp = new THREE.Box3();
    node.traverse((o) => {
      const mesh = o as THREE.Mesh;
      if (!mesh.isMesh) return;
      mesh.geometry.computeBoundingBox();
      box.union(tmp.copy(mesh.geometry.boundingBox!).applyMatrix4(new THREE.Matrix4().multiplyMatrices(inv, mesh.matrixWorld)));
    });
    const size = box.getSize(new THREE.Vector3());
    const center = box.getCenter(new THREE.Vector3());
    // it faces along its thinnest side: +y for a sheet lying on the desk, +z for a monitor
    const normal = size.y <= size.x && size.y <= size.z ? new THREE.Vector3(0, 1, 0) : size.x < size.z ? new THREE.Vector3(1, 0, 0) : new THREE.Vector3(0, 0, 1);
    let moves = false;
    for (let a: THREE.Object3D | null = node; a; a = a.parent) if (a.userData.movable) moves = true;
    let proxy: THREE.Mesh | null = null;
    if (!moves) {
      // a little bigger than the thing, and thick enough to point at easily even when it is a sheet of paper
      const pad = new THREE.Vector3(0.01, 0.01, 0.01).addScaledVector(normal, 0.004);
      proxy = new THREE.Mesh(new THREE.BoxGeometry(size.x + pad.x, size.y + pad.y, size.z + pad.z));
      proxy.matrixAutoUpdate = false;
      proxy.matrixWorld.copy(node.matrixWorld).multiply(new THREE.Matrix4().makeTranslation(center.x, center.y, center.z));
    }
    return { path, node, link, center, normal, proxy };
  }

  private makeModel(node: THREE.Object3D, model: string): ModelSpot {
    const parts: ModelSpot['parts'] = [];
    let volume = 0;
    node.traverse((o) => {
      const mesh = o as THREE.Mesh;
      if (!mesh.isMesh || !isShown(mesh)) return;
      // the merge takes static meshes out of the tree, but their groups stay: the
      // nearest movable one (a fan rotor, the keyboard tray) or the thing itself
      let frame: THREE.Object3D = node;
      for (let a = mesh.parent; a && a !== node; a = a.parent) {
        if (a.userData.movable) { frame = a; break; }
      }
      mesh.geometry.computeBoundingBox();
      const toFrame = new THREE.Matrix4().copy(frame.matrixWorld).invert().multiply(mesh.matrixWorld);
      // a hair bigger, so a hit on a face is surely inside
      const box = mesh.geometry.boundingBox!.clone().applyMatrix4(toFrame).expandByScalar(0.0005);
      const size = box.getSize(new THREE.Vector3());
      volume += size.x * size.y * size.z;
      parts.push({ frame, box });
    });
    return { node, model, parts, volume };
  }

  /**
   * The make and model at a world point: the smallest thing with a `model:` that has a
   * part within `tol` (m) of it. With `near`, only things it is part of or that are part
   * of it count (the résumé lies on the desk mat but is not the desk mat).
   */
  private modelAt(point: THREE.Vector3, tol: number, near: THREE.Object3D | null): ModelSpot | undefined {
    const inv = new THREE.Matrix4();
    const local = new THREE.Vector3();
    for (const m of this.models) {
      if (near && !isUnder(m.node, near) && !isUnder(near, m.node)) continue;
      let frame: THREE.Object3D | null = null;
      for (const p of m.parts) {
        if (p.frame !== frame) {
          frame = p.frame;
          local.copy(point).applyMatrix4(inv.copy(frame.matrixWorld).invert());
        }
        if (p.box.distanceToPoint(local) <= tol) return m;
      }
    }
    // a target that is itself a thing with a model (a monitor), wherever on it the ray landed
    return near ? this.models.find((m) => isUnder(near, m.node)) : undefined;
  }

  private makeDevice(path: string, node: THREE.Object3D, def: DeviceDef): Device {
    const d: Device = {
      path, def, node,
      at: new THREE.Box3().setFromObject(node).getCenter(new THREE.Vector3()),
      supplied: false, out: false, since: 0, level: 0,
      screen: [], leds: [], digits: [], vaneOpen: 0,
    };
    const screenNode = def.screen ? this.room!.registry.get(`${path}/${def.screen}`) : undefined;
    const screenMats = new Set<THREE.MeshStandardMaterial>();
    screenNode?.traverse((o) => {
      const mat = (o as THREE.Mesh).material as THREE.MeshStandardMaterial | undefined;
      if ((o as THREE.Mesh).isMesh && mat?.isMeshStandardMaterial) screenMats.add(mat);
    });
    for (const mat of screenMats) {
      if (def.image) {
        // still picture, shown through the emissive channel so the glass stays dark and glossy
        mat.emissive.set('#ffffff');
        mat.emissiveMap = this.screenImage(def.image);
        mat.emissiveIntensity = 0.95;
        mat.needsUpdate = true;
        d.screen.push(new Glow(mat, null));
      } else {
        d.screen.push(new Glow(mat, 0));
      }
    }
    node.traverse((o) => {
      if (screenNode && isUnder(o, screenNode)) return;
      const mat = litMaterial(o);
      if (!mat) return;
      if (def.kind === 'stabiliser' && o.name === 'digits') d.digits.push(new Glow(mat, 0.25));
      else d.leds.push(new Glow(mat, 0.3));
    });
    if (def.kind === 'ac') {
      d.vane = node.getObjectByName('vane');
      const display = node.getObjectByName('display') as THREE.Mesh | undefined;
      const mat = display?.material as THREE.MeshStandardMaterial | undefined;
      if (mat?.isMeshStandardMaterial) {
        mat.emissive.set('#ffffff');
        mat.emissiveMap = this.acDisplayTexture();
        mat.emissiveIntensity = 1.6;
        mat.needsUpdate = true;
        d.display = new Glow(mat, null);
      }
    }
    return d;
  }

  private makeDrawer(root: THREE.Object3D, hint: string, travel: number, x0: number): Drawer {
    const zWorld = new THREE.Vector3(0, 0, 1).transformDirection(root.matrixWorld);
    const parts = movingParts(root).map(({ obj, factor }) => {
      const parentRot = new THREE.Matrix4().extractRotation(obj.parent!.matrixWorld).invert();
      return { obj, base: obj.position.clone(), dir: zWorld.clone().applyMatrix4(parentRot).normalize(), factor, solids: solidBoxes(obj) };
    });
    const box = new THREE.Box3().setFromObject(root);
    const size = box.getSize(new THREE.Vector3());
    const thinX = size.x < size.z;
    const sliding = size.y > 1 && Math.min(size.x, size.z) < 0.06 && Math.abs(thinX ? zWorld.x : zWorld.z) < 0.3;
    return { root, hint, travel, x0, parts, out: zWorld, x: x0, v: 0, target: x0, at: box.getCenter(new THREE.Vector3()), sliding };
  }

  /**
   * How much each drawer and door stands in for itself in the lighting (occluders.ts):
   * nothing shut, where the bake already has the carcass it closes, all of it once
   * out by 8 cm or open by 15 degrees; a sliding wardrobe door never.
   */
  private weighOccluders() {
    const ramp = (x: number, a: number, b: number) => {
      const t = Math.min(1, Math.max(0, (x - a) / (b - a)));
      return t * t * (3 - 2 * t);
    };
    for (const d of this.drawers) d.root.userData.occluderWeight = d.sliding ? 0 : ramp(Math.abs(d.x) * d.travel, 0.01, 0.08);
    for (const d of this.doors) d.root.userData.occluderWeight = ramp(Math.abs(d.x * d.swing), 0.02, 0.26);
  }

  private makeDoor(root: THREE.Object3D, hint: string, swing: number): Door {
    const parts = movingParts(root).map(({ obj, factor }) => ({ obj, base: obj.quaternion.clone(), factor }));
    return { root, hint, swing, parts, x: 0, v: 0, target: 0, at: new THREE.Box3().setFromObject(root).getCenter(new THREE.Vector3()) };
  }

  /** Collider boxes for a cloth: `clothColliders` on it and its ancestors. */
  private collidersFor(half: THREE.Object3D): ClothCollider[] {
    const out: ClothCollider[] = [];
    for (let a: THREE.Object3D | null = half; a; a = a.parent) {
      for (const p of (a.userData.clothColliders as string[] | undefined) ?? []) {
        const object = this.room!.registry.get(p);
        if (!object) continue;
        const inv = object.matrixWorld.clone().invert();
        const box = new THREE.Box3();
        const tmp = new THREE.Box3();
        object.traverse((o) => {
          const mesh = o as THREE.Mesh;
          if (!mesh.isMesh) return;
          mesh.geometry.computeBoundingBox();
          box.union(tmp.copy(mesh.geometry.boundingBox!).applyMatrix4(new THREE.Matrix4().multiplyMatrices(inv, mesh.matrixWorld)));
        });
        if (!box.isEmpty()) out.push({ object, box });
      }
    }
    return out;
  }

  /** A device's still picture (one texture per image, shared by devices showing the same one). */
  private screenImage(url: string) {
    let tex = this.screenImages.get(url);
    if (!tex) {
      // loads asynchronously: ask for a frame once it arrives (render on demand)
      tex = new THREE.TextureLoader().load(`${import.meta.env.BASE_URL}${url}`, () => this.viewer.requestRender());
      tex.colorSpace = THREE.SRGBColorSpace;
      tex.anisotropy = Math.min(HANDHELD ? 4 : 8, this.viewer.renderer.capabilities.getMaxAnisotropy());
      this.screenImages.set(url, tex);
    }
    return tex;
  }

  /** LG-style set temperature, white on black (used as the emissive map). */
  private acDisplayTexture() {
    if (!this.acDisplayTex) {
      const c = document.createElement('canvas');
      c.width = 184;
      c.height = 80;
      const g = c.getContext('2d')!;
      g.fillStyle = '#000';
      g.fillRect(0, 0, c.width, c.height);
      g.fillStyle = '#fff';
      g.font = '600 58px ui-sans-serif, system-ui, sans-serif';
      g.textBaseline = 'middle';
      g.fillText('24', 30, 44);
      g.font = '500 26px ui-sans-serif, system-ui, sans-serif';
      g.fillText('°C', 102, 28);
      g.beginPath();
      g.arc(152, 58, 6, 0, Math.PI * 2);
      g.fill();
      const tex = new THREE.CanvasTexture(c);
      tex.colorSpace = THREE.SRGBColorSpace;
      this.acDisplayTex = tex;
    }
    return this.acDisplayTex;
  }

  // ------------------------------------------------------------ input

  /** Cached canvas bounding rect (invalidated on resize/scroll) to avoid per-frame layout reflows. */
  private canvasRect(): DOMRect {
    return (this.cachedRect ??= this.viewer.renderer.domElement.getBoundingClientRect());
  }

  /** Where a click is on screen (CSS px): the pointer, or the crosshair when the mouse is captured. */
  private screenPoint(e: { clientX: number; clientY: number }, locked: boolean) {
    if (!locked) return { x: e.clientX, y: e.clientY };
    const r = this.canvasRect();
    return { x: r.left + r.width / 2, y: r.top + r.height / 2 };
  }

  private activate(e: MouseEvent, locked: boolean): boolean {
    this.sound.unlock();
    // a click on an open panel that reached the canvas (always for the switchboard
    // panel, and with the mouse captured): the panel takes it
    const sp = this.screenPoint(e, locked);
    if (this.panel.clickAt(sp.x, sp.y) || this.linkPanel.clickAt(sp.x, sp.y)) return true;
    if (this.viewer.planView || !this.room) return false;
    // where the click is, not this.pointer: a tap's click comes after its pointerleave,
    // so keeping it there would leave a finger's hover stuck where it tapped
    const picked = this.pick(locked ? CENTRE : this.ndcOf(e));
    // something that only has a name does nothing when clicked
    const target = picked?.kind === 'model' ? null : picked;
    if (!target) {
      if (this.panel.isOpen || this.linkPanel.isOpen) {
        this.closePanel();
        return true; // a click that only closes the panel doesn't capture the mouse
      }
      // The first desktop click captures the mouse. Once captured, a click at
      // the crosshair can send the character walking. Touch keeps tap-to-walk.
      if ((locked || !this.viewer.controls.captureMouse) && this.onGroundClick?.(this.raycaster.ray.clone())) return true;
      return false; // let the click capture the mouse as usual
    }
    this.act(target);
    return true;
  }

  /** Uses what was clicked (or tapped, or the label of what is at the dot). `pick` just found it. */
  private act(target: Target) {
    const link = this.linkOf(target);
    if (link) this.openLink(link);
    else if (target.kind === 'board') this.openPanel(target.board);
    else if (target.kind === 'drawer') this.toggleDrawer(target.drawer);
    else if (target.kind === 'door') this.toggleDoor(target.door);
    else if (target.kind === 'curtain') this.toggleCurtain(target.sim);
    else if (target.kind === 'prop') target.prop.onActivate();
    else if (target.kind === 'thing') this.physics.poke(target.thing, target.point, this.raycaster.ray.direction);
  }

  // ------------------------------------------------------------ holding things

  private ndcOf(e: { clientX: number; clientY: number }) {
    const r = this.canvasRect();
    return new THREE.Vector2(((e.clientX - r.left) / r.width) * 2 - 1, -((e.clientY - r.top) / r.height) * 2 + 1);
  }

  private onPress(e: PointerEvent, locked: boolean): boolean {
    this.sound.unlock();
    // pressing on the open panel neither looks around nor grabs what is behind it
    const sp = this.screenPoint(e, locked);
    if (this.panel.contains(sp.x, sp.y) || this.linkPanel.contains(sp.x, sp.y)) return true;
    if (this.viewer.planView || !this.room || this.hold) return false;
    const ndc = locked ? CENTRE.clone() : this.ndcOf(e);
    const target = this.pick(ndc);
    if (!target || (target.kind !== 'thing' && target.kind !== 'curtain')) return false;
    // a finger as a mouse button: a press on something movable takes it, it doesn't look around
    this.press = { id: e.pointerId, x: e.clientX, y: e.clientY, moved: 0, at: performance.now(), locked, target };
    if (!locked) this.holdPointer.copy(ndc);
    return true;
  }

  private onPointerMove(e: PointerEvent) {
    const pr = this.press;
    if (pr && e.pointerId === pr.id && !this.hold) {
      pr.moved += pr.locked ? Math.hypot(e.movementX, e.movementY) : Math.hypot(e.clientX - pr.x, e.clientY - pr.y);
      pr.x = e.clientX;
      pr.y = e.clientY;
      if (pr.moved > 6) this.beginHold();
    }
    if (this.hold && e.pointerId === this.hold.pointerId && !this.hold.locked) this.holdPointer.copy(this.ndcOf(e));
  }

  private onPointerUp(e: PointerEvent) {
    if (this.hold && e.pointerId === this.hold.pointerId) {
      this.endHold();
      this.viewer.controls.cancelClick(); // a hold is not a click
    }
    if (this.press?.id === e.pointerId) this.press = null; // a short press: the click that follows uses it
  }

  private onWheel(e: WheelEvent) {
    const h = this.hold;
    if (!h) return;
    e.preventDefault();
    h.dist = THREE.MathUtils.clamp(h.dist - e.deltaY * 0.0015, 0.35, REACH);
    h.plane = null;
  }

  private beginHold() {
    const pr = this.press;
    if (!pr) return;
    this.press = null;
    const t = pr.target;
    const ok = t.kind === 'curtain' ? t.sim.grab(t.point) : this.physics.startGrab(t.thing, t.point);
    if (!ok) return;
    const chair = t.kind === 'thing' && t.thing.kind === 'loose' && !t.thing.loose.carry;
    this.hold = {
      target: t,
      pointerId: pr.id,
      locked: pr.locked,
      dist: t.dist,
      plane: chair && !pr.locked ? new THREE.Plane(new THREE.Vector3(0, 1, 0), -t.point.y) : null,
    };
    document.body.classList.add('holding');
    if (t.kind === 'curtain') this.sound.swish(t.point, 0.6);
  }

  private endHold() {
    const h = this.hold;
    this.hold = null;
    document.body.classList.remove('holding');
    if (!h) return;
    if (h.target.kind === 'curtain') h.target.sim.release();
    else this.physics.endGrab();
  }

  /** Moves what is held to where the pointer (or the crosshair) is. */
  private updateHold() {
    const pr = this.press;
    if (pr && !this.hold && (performance.now() - pr.at) / 1000 > HOLD_DELAY) this.beginHold();
    const h = this.hold;
    if (!h) return;
    if (h.target.kind === 'thing' && !this.physics.holding) {
      this.endHold(); // lost hold of it (stuck too far behind)
      return;
    }
    this.raycaster.setFromCamera(h.locked || this.viewer.controls.locked ? new THREE.Vector2(0, 0) : this.holdPointer, this.viewer.camera);
    const ray = this.raycaster.ray;
    let at: THREE.Vector3 | null = null;
    if (h.plane) {
      at = ray.intersectPlane(h.plane, new THREE.Vector3());
      if (at && at.distanceTo(ray.origin) > REACH + 0.5) at = null;
    }
    at ??= ray.origin.clone().addScaledVector(ray.direction, h.dist);
    if (h.target.kind === 'curtain') h.target.sim.drag(at);
    else this.physics.setGrabTarget(at);
  }

  private toggleSwitch(path: string) {
    this.state.toggle(path);
    const r = this.room?.registry.get(path);
    if (r) this.sound.click(r.getWorldPosition(new THREE.Vector3()));
  }

  private setStep(path: string, step: number) {
    if (step === this.state.step(path)) return;
    this.state.setStep(path, step);
    const r = this.room?.registry.get(path);
    if (r) this.sound.tick(r.getWorldPosition(new THREE.Vector3()));
  }

  private openPanel(board: Board) {
    if (this.panel.openPath === board.path) return;
    if (document.pointerLockElement) document.exitPointerLock();
    this.linkPanel.close();
    this.panel.open(board.path, board.hint, this.rowsFor(board), board.center, board.normal, board.halfH, this.viewer.camera);
  }

  /** The link a target leads to: a link spot, or a monitor that has one. */
  private linkOf(t: Target): LinkSpot | null {
    if (t.kind === 'link') return t.spot;
    if (t.kind === 'thing' && t.thing.kind === 'monitor') {
      const object = t.thing.object;
      return this.links.find((l) => l.node === object) ?? null;
    }
    return null;
  }

  /** Opens the "go there?" popover over a link (where it is now: monitors move). */
  private openLink(spot: LinkSpot) {
    if (this.linkPanel.openPath === spot.path) return;
    if (document.pointerLockElement) document.exitPointerLock();
    this.panel.close();
    const anchor = this.linkAnchor(spot);
    this.linkPanel.open(spot.path, spot.link, anchor, this.viewer.camera);
    this.sound.click(anchor);
  }

  /** A link's centre, a little out from its face (world). */
  private linkAnchor(spot: LinkSpot) {
    const normal = spot.normal.clone().transformDirection(spot.node.matrixWorld);
    return spot.center.clone().applyMatrix4(spot.node.matrixWorld).addScaledVector(normal, 0.05);
  }

  /** Closes whichever panel is open. */
  private closePanel() {
    this.panel.close();
    this.linkPanel.close();
  }

  private toggleDrawer(d: Drawer) {
    this.sound.slide(d.at);
    // the usual way, unless it can't move at all that way and can the other
    let to = d.target > 0.5 ? 0 : 1;
    if (this.reach(d, to) === d.x && this.reach(d, 1 - to) !== d.x) to = 1 - to;
    this.slide(d, to);
  }

  /** How far `d` gets towards `to`, pushing what it can (`d.x` when it can't move at all). */
  private reach(d: Drawer, to: number) {
    if (!this.planSlide(d, to).blocked) return to;
    let lo = d.x, hi = to;
    for (let i = 0; i < 20; i++) {
      const mid = (lo + hi) / 2;
      if (this.planSlide(d, mid).blocked) hi = mid;
      else lo = mid;
    }
    return Math.abs(lo - d.x) > 0.01 ? lo : d.x;
  }

  /**
   * Sends a drawer (or sliding door) to `to`. What it would run into that slides
   * the same way (the next door on its track, or one whose handles it meets) is
   * pushed along, from the moment they touch, just far enough to clear it. If
   * something can't be pushed far enough (it is at its end stop), it runs up to
   * the point where everything jams, knocks and stays there. Anything else in its
   * way (an open drawer behind a closing sliding door) stops it: it runs up to
   * it, bumps and slides back.
   */
  private slide(d: Drawer, to: number) {
    d.stop = undefined;
    d.follow = undefined;
    const plan = this.planSlide(d, to);
    if (!plan.blocked) {
      this.startSlide(d, plan.moves);
      return;
    }
    const lo = this.reach(d, to);
    const back = d.target;
    this.startSlide(d, this.planSlide(d, lo).moves);
    const jammed = plan.blocked === 'jammed' && Math.abs(lo - d.x) > 0.02;
    d.stop = { at: lo, dir: Math.sign(to - d.x) || 1, back: jammed ? lo : back };
    d.target = to;
  }

  /** Starts a slide: `d` springs to its target, what it pushes follows it. */
  private startSlide(d: Drawer, moves: Map<Drawer, SlideMove>) {
    for (const [e, m] of moves) {
      e.target = m.to;
      if (e === d) continue;
      e.stop = undefined;
      e.follow = { by: m.by!, from: m.from!, ratio: m.ratio!, start: e.x, end: m.to };
    }
  }

  /**
   * Where `d` and everything it pushes end up when `d` slides to `to`, or why it
   * can't: `obstacle` (something that slides another way is in its path) or
   * `jammed` (something it pushes would have to pass its end stop).
   */
  private planSlide(d: Drawer, to: number): { moves: Map<Drawer, SlideMove>; blocked: false | 'obstacle' | 'jammed' } {
    const moves = new Map<Drawer, SlideMove>([[d, { to }]]);
    const queue = [d];
    while (queue.length) {
      const a = queue.shift()!;
      const aTo = moves.get(a)!.to;
      if (aTo === a.x) continue;
      const swept = this.sweptBoxes(a, a.x, aTo);
      const end = this.sweptBoxes(a, aTo, aTo);
      for (const e of this.drawers) {
        if (moves.has(e)) continue;
        const along = a.out.dot(e.out);
        const across = Math.abs(along) < 0.9;
        // something that slides another way: in the way, or `a` would end up where each
        // keeps the other from closing (a door edge slid in behind an open drawer's front)
        if (across && !boxesMeet(swept, this.sweptBoxes(e, e.x, e.target))) {
          const eShuts = this.sweptBoxes(e, 0, Math.max(e.x, e.target));
          const aShuts = this.sweptBoxes(a, 0, aTo);
          if (boxesMeet(end, eShuts) && boxesMeet(aShuts, this.sweptBoxes(e, e.x, e.target))) return { moves, blocked: 'obstacle' };
          continue;
        }
        if (!boxesMeet(swept, this.sweptBoxes(e, e.x, e.target))) continue;
        if (across) return { moves, blocked: 'obstacle' };
        const at = (x: number) => this.sweptBoxes(e, x, x);
        if (!boxesMeet(swept, at(e.x))) continue; // it is moving out of the way
        const dir = Math.sign((aTo - a.x) * along);
        const limit = dir > 0 ? 1 : (e.lo ?? 0);
        if (boxesMeet(end, at(limit))) return { moves, blocked: 'jammed' };
        // just far enough to clear `a` where it stops
        let lo = e.x, hi = limit;
        for (let i = 0; i < 20; i++) {
          const mid = (lo + hi) / 2;
          if (boxesMeet(end, at(mid))) lo = mid;
          else hi = mid;
        }
        // where `a` touches it
        const still = at(e.x);
        let free = a.x, touch = aTo;
        for (let i = 0; i < 20; i++) {
          const mid = (free + touch) / 2;
          if (boxesMeet(this.sweptBoxes(a, mid, mid), still)) touch = mid;
          else free = mid;
        }
        moves.set(e, { to: hi, by: a, from: free, ratio: (a.travel * along) / e.travel });
        queue.push(e);
      }
    }
    return { moves, blocked: false };
  }

  /** World boxes of a drawer's solid parts over its slide from x = `from` to `to`. */
  private sweptBoxes(d: Drawer, from: number, to: number): THREE.Box3[] {
    const out: THREE.Box3[] = [];
    const a = new THREE.Vector3(), b = new THREE.Vector3();
    for (const p of d.parts) {
      p.obj.updateWorldMatrix(true, false);
      a.copy(d.out).multiplyScalar((from - d.x) * d.travel * p.factor);
      b.copy(d.out).multiplyScalar((to - d.x) * d.travel * p.factor);
      for (const s of p.solids) {
        const w = s.clone().applyMatrix4(p.obj.matrixWorld);
        out.push(w.clone().translate(a).union(w.translate(b)));
      }
    }
    return out;
  }

  private toggleDoor(d: Door) {
    d.target = d.target > 0.5 ? 0 : 1;
    if (d.target === 1) this.sound.hinge(d.at); // the soft-close hinge lets go
  }

  private toggleCurtain(sim: ClothSim) {
    sim.setOpen(!sim.open);
    this.sound.swish(sim.half.getWorldPosition(new THREE.Vector3()), 2.2);
  }

  // ------------------------------------------------------------ picking

  private pick(ndc: THREE.Vector2 | null): Target | null {
    const room = this.room;
    if (!room || !ndc) return null;
    this.raycaster.setFromCamera(ndc, this.viewer.camera);
    const hits = this.raycaster.intersectObject(room.root, true).filter((h) => isShown(h.object));
    const first = hits[0];
    let best: Target | null = null;
    // the nearest surface under the pointer, for what it is (its make and model)
    // (a mesh hit is exact; a physics collider can stand a few mm proud of its meshes)
    let at: { point: THREE.Vector3; dist: number; tol: number } | null = first ? { point: first.point, dist: first.distance, tol: 0 } : null;
    if (first) {
      for (let a: THREE.Object3D | null = first.object; a; a = a.parent) {
        const it = a.userData.interact as { action?: string } | undefined;
        if (!it) continue;
        if (it.action === 'drawer') {
          const drawer = this.drawers.find((d) => d.root === a);
          if (drawer) best = { kind: 'drawer', drawer, dist: first.distance };
        } else if (it.action === 'door') {
          const door = this.doors.find((d) => d.root === a);
          if (door) best = { kind: 'door', door, dist: first.distance };
        } else if (it.action === 'curtain') {
          const sim = this.cloths.find((c) => c.half === a);
          if (sim) best = { kind: 'curtain', sim, dist: first.distance, point: first.point.clone() };
        }
        break;
      }
    }
    // things that move (chair, ball, monitors, drawer, doors) are found through their colliders
    let firstDist = first?.distance ?? Infinity;
    const ray = this.raycaster.ray;
    const ph = this.physics.raycast(ray.origin, ray.direction, REACH, true);
    if (ph && ph.dist < firstDist) {
      firstDist = ph.dist;
      // the mesh just behind a collider is the same thing, and exact
      if (!first || first.distance - ph.dist > 0.03) at = { point: ph.point, dist: ph.dist, tol: 0.005 };
      best = null;
      const th = ph.thing;
      if (th?.kind === 'loose' || th?.kind === 'monitor' || th?.kind === 'character') best = { kind: 'thing', thing: th, dist: ph.dist, point: ph.point };
      else if (th?.kind === 'follower') {
        const drawer = this.drawers.find((d) => d.parts.some((p) => isUnder(th.object, p.obj)) || isUnder(th.object, d.root));
        if (drawer) best = { kind: 'drawer', drawer, dist: ph.dist };
        const door = drawer ? undefined : this.doors.find((d) => d.parts.some((p) => isUnder(th.object, p.obj)) || isUnder(th.object, d.root));
        if (door) best = { kind: 'door', door, dist: ph.dist };
      }
    }
    // boards: the inflated proxies stand out in front of the plates and their plugs
    for (const b of this.boards) {
      const h = this.raycaster.intersectObject(b.proxy, false)[0];
      if (h && h.distance <= firstDist + 0.004 && (!best || h.distance < best.dist)) best = { kind: 'board', board: b, dist: h.distance };
    }
    // links on things that don't move, the same way
    for (const l of this.links) {
      if (!l.proxy) continue;
      const h = this.raycaster.intersectObject(l.proxy, false)[0];
      if (h && h.distance <= firstDist + 0.004 && (!best || h.distance < best.dist)) best = { kind: 'link', spot: l, dist: h.distance };
    }
    // dynamic interactive props (e.g. GameTiger handheld on the desk)
    for (const p of this.props) {
      if (!p.object.visible) continue;
      const h = this.raycaster.intersectObject(p.object, true)[0];
      if (h && h.distance <= firstDist + 0.008 && (!best || h.distance < best.dist)) best = { kind: 'prop', prop: p, dist: h.distance };
    }
    if (!at) return best;
    const model = this.modelAt(at.point, at.tol, best && this.nodeOf(best));
    if (best) return model ? { ...best, model } : best;
    return model ? { kind: 'model', dist: at.dist, model } : null;
  }

  /** The node a target acts on. */
  private nodeOf(t: Target): THREE.Object3D | null {
    switch (t.kind) {
      case 'board': return t.board.node;
      case 'drawer': return t.drawer.root;
      case 'door': return t.door.root;
      case 'curtain': return t.sim.half;
      case 'link': return t.spot.node;
      case 'prop': return t.prop.object;
      case 'thing': return t.thing.kind === 'monitor' ? t.thing.object : t.thing.kind === 'loose' ? t.thing.loose.src.node : null;
      case 'model': return null;
    }
  }

  private hintFor(t: Target): { title: string; action: string } {
    if (t.kind === 'model') return { title: t.model?.model ?? '', action: '' };
    const link = this.linkOf(t);
    if (link) {
      const open = this.linkPanel.openPath === link.path;
      if (t.kind === 'thing') return { title: link.link.title, action: `${open ? 'Link open' : 'Click to visit'}, drag to move it on its arm` };
      return { title: link.link.title, action: open ? 'Link open' : 'Click to visit' };
    }
    if (t.kind === 'board') return { title: t.board.hint, action: this.panel.openPath === t.board.path ? 'Switches open' : 'Click for switches' };
    if (t.kind === 'drawer') return { title: t.drawer.hint, action: t.drawer.target > 0.5 ? 'Click to close' : 'Click to open' };
    if (t.kind === 'door') return { title: t.door.hint, action: t.door.target > 0.5 ? 'Click to close' : 'Click to open' };
    if (t.kind === 'thing') return { title: t.thing.hint, action: t.thing.action };
    if (t.kind === 'prop') return { title: t.prop.title, action: t.prop.action };
    if (t.kind === 'curtain') return { title: 'Curtain', action: `${t.sim.open ? 'Click to draw it closed' : 'Click to draw it open'}, drag to pull it` };
    return { title: t.spot.link.title, action: 'Click to visit' };
  }

  // ------------------------------------------------------------ panel rows

  private rowsFor(board: Board): PanelRow[] {
    const s = this.state;
    return board.modules.map((m): PanelRow => {
      const c = s.circuit(m.circuit)!;
      if (m.kind === 'regulator') {
        return { kind: 'regulator', id: m.path, label: 'Fan speed', step: s.step(m.path), steps: FAN_STEPS, on: s.isOn(m.circuit) };
      }
      if (m.kind === 'info') return { kind: 'info', label: c.label ?? m.circuit, sub: this.served(c.loads ?? []) };
      if (m.kind === 'socket') {
        const from = (c.switches ?? []).map((p) => this.boardOf(p)?.short ?? p).join(', ');
        const served = this.served([m.path]) || 'Nothing plugged in';
        return { kind: 'info', label: 'Socket', sub: from ? `${served} · switched on ${from}` : served, live: s.isOn(m.circuit) };
      }
      const sub: string[] = [];
      const others = (c.switches ?? []).filter((p) => p !== m.path);
      if (others.length) sub.push(`Two-way with ${others.map((p) => this.boardOf(p)?.short ?? p).join(', ')}`);
      if (c.kind === 'power') {
        const served = this.served(c.loads ?? []);
        sub.push(served || 'Nothing plugged in');
      }
      if (c.kind === 'fan' && c.regulator && !c.regulator.startsWith(`${board.path}/`)) sub.push(`Speed on ${this.boardOf(c.regulator)?.short ?? 'the regulator'}`);
      return { kind: 'switch', id: m.path, label: c.label ?? m.circuit, sub: sub.join(' · ') || undefined, on: s.isOn(m.circuit), down: s.isDown(m.path) };
    });
  }

  private boardOf(path: string) {
    return this.boards.find((b) => path.startsWith(`${b.path}/`));
  }

  /** What the given outlets feed, e.g. "UPS → Monitor ×2, Mac mini". */
  private served(paths: string[]): string {
    const describe = (p: string): string => {
      const dev = this.room?.registry.get(p)?.userData.device as DeviceDef | undefined;
      const name = dev?.label ?? dev?.kind ?? p.split('/').pop()!;
      const down = this.state.feedsOf(p);
      return down.length ? `${name} → ${group(down.map(describe))}` : name;
    };
    return group(paths.flatMap((p) => this.state.feedsOf(p)).map(describe));
  }

  // ------------------------------------------------------------ per frame

  /** Per animation frame; returns whether anything is animating (the viewer then draws). */
  private update(dt: number): boolean {
    if (!this.room) return false;
    this.time += dt;
    const cam = this.viewer.camera;
    this.sound.setListener(cam);

    // hover (about 30 times a second)
    this.pickClock += dt;
    if (this.viewer.planView || !this.viewer.controls.enabled) this.hover = null;
    else if (this.pickClock > 1 / 30) {
      this.pickClock = 0;
      const locked = this.viewer.controls.locked;
      // the crosshair, or on a touch screen the dot (a mouse moving over it still points itself)
      const centre = locked || (this.touchAim && !this.pointer);
      // over the open panel: it takes the hover (its buttons light up), not what is behind it
      const sp = centre ? this.screenPoint({ clientX: 0, clientY: 0 }, true) : this.client;
      // (a free pointer over the link popover is on the popover, not the canvas: the browser hovers it)
      // (a touch screen keeps :hover on whatever was tapped last, so not there)
      const onPanel = !this.touchAim && this.linkPanel.pointerOver
        ? 'panel'
        : sp
          ? (this.panel.isOpen ? this.panel.hoverAt(sp.x, sp.y) : null) ?? (this.linkPanel.isOpen ? this.linkPanel.hoverAt(sp.x, sp.y) : null)
          : null;
      document.body.classList.toggle('panel-hover', onPanel === 'control');
      if (onPanel) this.hover = null;
      else this.hover = centre ? this.pick(CENTRE) : this.pointer ? this.pick(this.pointer) : null;
    }
    this.updateHint();

    // physics: what is held, then the world; the curtains feel what moves through them
    this.updateHold();
    this.physics.step(dt);
    const physicsMoving = this.physics.moving;
    if (this.physics.moving) {
      const now = performance.now();
      if (this.physics.majorMoving) {
        this.viewer.invalidateShadows();
        this.viewer.markMirrorsDirty();
        this.lastSubtleShadowAt = now;
        this.lastSubtleMirrorAt = now;
      } else {
        // Seated character typing: throttle 2048² shadow-map and planar mirror redraws
        // while still rendering the main view smoothly every frame.
        if (now - this.lastSubtleShadowAt >= 250) {
          this.viewer.invalidateShadows();
          this.lastSubtleShadowAt = now;
        }
        if (now - this.lastSubtleMirrorAt >= 200) {
          this.viewer.markMirrorsDirty();
          this.lastSubtleMirrorAt = now;
        }
      }
      this.physics.clearMoving();
    }
    if (this.physics.ready) {
      this.viewer.setOccluders(this.physics.occluders());
      const touch = this.physics.touchers();
      for (const c of this.cloths) c.setTouchers(touch);
    }

    // board frames: lit while pointed at or open
    let glowing = false;
    for (const b of this.boards) {
      const want = this.hover?.kind === 'board' && this.hover.board === b ? 1 : this.panel.openPath === b.path ? 0.7 : 0;
      b.glow += (want - b.glow) * (1 - Math.exp(-dt * 14));
      b.frame.visible = b.glow > 0.01;
      if (b.frame.visible) glowing = true; // pulses
      b.frame.material.opacity = b.glow * (0.8 + 0.2 * Math.sin(this.time * 5));
    }

    const changing = this.evaluate(dt, false);
    if (changing) this.viewer.markMirrorsDirty();
    if (this.wasChanging && !changing) this.viewer.refreshLighting();
    this.wasChanging = changing;

    // panels: close when walked away from
    if (this.panel.isOpen) {
      const board = this.boards.find((b) => b.path === this.panel.openPath);
      if (!board || board.center.distanceTo(cam.position) > PANEL_CLOSE) this.closePanel();
      else this.panel.update(this.rowsFor(board));
    }
    this.panel.render(cam);
    if (this.linkPanel.isOpen) {
      const spot = this.links.find((l) => l.path === this.linkPanel.openPath);
      const at = spot && this.linkAnchor(spot);
      if (!at || at.distanceTo(cam.position) > PANEL_CLOSE) this.closePanel();
      else this.linkPanel.moveTo(at, cam);
    }
    return changing || physicsMoving || glowing || !!this.hold || this.cloths.some((c) => c.awake);
  }

  private updateHint() {
    const el = this.hintEl;
    const openBoard = this.hover?.kind === 'board' && this.hover.board.path === this.panel.openPath;
    if (!this.hover || this.viewer.planView || openBoard || this.hold) {
      el.hidden = true;
      document.body.classList.remove('pointing');
      return;
    }
    const hint = this.hintFor(this.hover);
    if (this.touchAim) hint.action = touchWords(hint.action);
    const model = this.hover.kind === 'model' ? undefined : this.hover.model;
    // what it is, then what it does: a link keeps its name first when the model is
    // the linked thing itself (the monitors are the blog and the projects); anything
    // else is named by its model, e.g. the keyboard over "Keyboard drawer", the
    // webcam over "Blog"
    const linkFirst = model && this.linkOf(this.hover)?.node === model.node;
    const [title, sub] = !model ? [hint.title, ''] : linkFirst ? [hint.title, model.model] : [model.model, hint.title];
    const key = `${title}|${sub}|${hint.action}`;
    if (el.dataset.key !== key) {
      el.dataset.key = key;
      const line = (cls: string, text: string) => {
        const span = document.createElement('span');
        span.className = cls;
        span.textContent = text;
        return span;
      };
      el.replaceChildren(
        line('ph-title', title),
        ...(sub ? [line('ph-sub', sub)] : []),
        ...(hint.action ? [line('ph-action', hint.action)] : []),
      );
    }
    el.hidden = false;
    // only things that do something on a click get the pointing hand
    document.body.classList.toggle('pointing', this.hover.kind !== 'model');
    const pointer = this.viewer.controls.locked ? null : this.pointer;
    // touch: the label of what is at the dot is a button that uses it
    const tappable = !pointer && this.touchAim && !this.viewer.controls.locked && this.hover.kind !== 'model';
    el.classList.toggle('tappable', tappable);
    if (tappable) {
      el.setAttribute('role', 'button');
      el.tabIndex = 0;
    } else {
      el.removeAttribute('role');
      el.removeAttribute('tabindex');
    }
    if (!pointer) {
      el.style.left = '50%';
      el.style.top = 'calc(var(--view-h, 100dvh) / 2 + 18px)';
    } else {
      const r = this.canvasRect();
      el.style.left = `${r.left + ((pointer.x + 1) / 2) * r.width}px`;
      el.style.top = `${r.top + ((1 - pointer.y) / 2) * r.height + 22}px`;
    }
  }

  /**
   * Applies the electrical state to the scene and advances every animation.
   * `instant` jumps straight to the end state (first load). Returns whether
   * anything that lights or reflects is still changing.
   */
  private evaluate(dt: number, instant: boolean): boolean {
    const s = this.state;
    let changing = false;
    const approach = (cur: number, want: number, rate: number) => {
      if (instant) return want;
      const next = cur + (want - cur) * (1 - Math.exp(-dt * rate));
      return Math.abs(next - want) < 0.002 ? want : next;
    };

    // lights: LEDs reach full brightness in ~0.15 s
    for (const lc of this.lights) {
      const want = s.isOn(lc.name) ? 1 : 0;
      if (lc.level === want && !instant) continue;
      lc.level = approach(lc.level, want, want ? 30 : 22);
      for (const { light, base } of lc.lights) light.intensity = base * lc.level;
      for (const g of lc.glows) g.set(lc.level);
      changing = true;
    }
    for (const ind of this.indicators) ind.glow.set(s.isOn(ind.circuit) ? 1 : 0);

    // rockers and knobs
    for (const r of this.rotating) {
      const want = r.target();
      if (Math.abs(r.angle - want) < 1e-4 && !instant) continue;
      r.angle = instant ? want : r.angle + (want - r.angle) * (1 - Math.exp(-dt * 40));
      if (Math.abs(r.angle - want) < 1e-4) r.angle = want;
      r.obj.rotation[r.axis] = r.angle;
      changing = true;
    }

    // fan: spins up over a few seconds, coasts down slowly
    for (const f of this.fans) {
      const on = s.isOn(f.circuit);
      const step = f.regulator ? s.step(f.regulator) : 3;
      const want = on ? (FAN_RPM[step] * 2 * Math.PI) / 60 : 0;
      f.omega = instant ? want : f.omega + (want - f.omega) * (1 - Math.exp(-dt / (want > f.omega ? 2.2 : 6)));
      if (f.omega < 0.02 && want === 0) f.omega = 0;
      f.rotor.rotation.y -= f.omega * dt; // counter-clockwise seen from below
      f.leds.forEach((g, k) => g.set(on && k < step ? 1 : 0));
      const maxOmega = (FAN_RPM[FAN_RPM.length - 1] * 2 * Math.PI) / 60;
      this.sound.setFan(f.pos, f.omega / maxOmega, (3 * f.omega) / (2 * Math.PI));
      if (f.omega > 0) changing = true;
    }

    // appliances
    const outputOf = (path: string) => this.devices.find((d) => d.path === path)?.out ?? false;
    for (const d of this.devices) {
      const supplied = s.supplied(d.path, outputOf);
      if (supplied !== d.supplied) {
        d.supplied = supplied;
        d.since = instant ? 99 : 0; // on load, already warmed up
        if (!instant) this.onPowerChange(d);
      }
      d.since += dt;
      if (this.updateDevice(d, dt, instant)) changing = true;
    }

    // drawers: a spring onto the target, bumping off the end stops
    for (const d of this.drawers) {
      if (d.follow) continue;
      if (!stepSpring(d, dt, instant, 70, (speed) => speed > 0.4 && this.sound.thud(d.at, Math.min(1, speed / 3)))) continue;
      if (d.stop && (instant || (d.x - d.stop.at) * d.stop.dir >= 0)) {
        // ran into something: bump off it and go back
        if (!instant) {
          this.sound.thud(d.at, Math.min(1, 0.3 + Math.abs(d.v) / 3));
          d.x = d.stop.at;
          d.v = -d.v * 0.3;
        }
        d.target = d.stop.back;
        d.stop = undefined;
      }
      for (const p of d.parts) p.obj.position.copy(p.base).addScaledVector(p.dir, (d.x - d.x0) * d.travel * p.factor);
      changing = true;
      this.viewer.invalidateShadows();
    }
    // pushed along: each follows what pushes it (that one first), never back
    const followed = new Set<Drawer>();
    const follow = (d: Drawer) => {
      const f = d.follow;
      if (!f || followed.has(d)) return;
      followed.add(d);
      follow(f.by);
      const span = f.end - f.start;
      const want = instant ? span : Math.max(0, Math.min(1, ((f.by.x - f.from) * f.ratio) / (span || 1))) * span;
      if ((f.start + want - d.x) * Math.sign(span) > 0) d.x = f.start + want;
      d.v = 0;
      const pusherDone = !f.by.follow && !f.by.stop && f.by.x === f.by.target && f.by.v === 0;
      if (Math.abs(d.x - f.end) < 1e-4 || pusherDone) {
        d.target = d.x; // there, or left where its pusher stopped
        d.follow = undefined;
      }
      for (const p of d.parts) p.obj.position.copy(p.base).addScaledVector(p.dir, (d.x - d.x0) * d.travel * p.factor);
      changing = true;
      this.viewer.invalidateShadows();
    };
    for (const d of this.drawers) follow(d);
    // doors: the same, a little slower; soft-close hinges pull them shut the last bit
    const turn = new THREE.Quaternion();
    for (const d of this.doors) {
      const bump = (speed: number, edge: number) => {
        if (edge === 0) { if (speed > 0.15) this.sound.doorShut(d.at, Math.min(1, 0.4 + speed / 4)); } // not on the little rebounds
        else if (speed > 0.4) this.sound.thud(d.at, Math.min(0.5, speed / 6));
      };
      if (!stepSpring(d, dt, instant, 40, bump)) continue;
      for (const p of d.parts) {
        p.obj.quaternion.copy(p.base).multiply(turn.setFromAxisAngle(Y_AXIS, d.x * d.swing * p.factor));
        p.obj.updateMatrixWorld(); // the curtains read it this frame
      }
      changing = true;
      this.viewer.invalidateShadows();
    }

    this.weighOccluders();

    // curtains
    let clothMoving = false;
    for (const c of this.cloths) {
      c.followColliders(); // a door swinging into it
      if (c.update(dt)) clothMoving = true;
    }
    if (clothMoving) {
      changing = true;
      this.viewer.invalidateShadows();
      this.viewer.setSkyOpenness(this.skyOpenness());
    }
    return changing;
  }

  private onPowerChange(d: Device) {
    const on = d.supplied;
    if (d.def.kind === 'ac') this.sound.beep(d.at, on ? 2600 : 1900, on ? 2 : 1, 0.08);
    if (d.def.kind === 'ups' && on) this.sound.beep(d.at, 1700, 1, 0.25);
    if (d.def.kind === 'stabiliser' && !on) d.out = false;
  }

  /** Returns true while the device's look is changing. */
  private updateDevice(d: Device, dt: number, instant: boolean): boolean {
    const kind = d.def.kind;
    let want = d.supplied ? 1 : 0;
    // screens take a moment to come on
    if (d.supplied && (kind === 'tv' || kind === 'monitor') && d.since < (kind === 'tv' ? 1.1 : 0.4) && !instant) want = 0;
    if (kind === 'stabiliser') {
      // time delay before the output relay closes; the status LED blinks meanwhile
      const ready = d.supplied && (instant || d.since > 3);
      if (ready && !d.out) {
        d.out = true;
        if (!instant) this.sound.click(d.at);
      }
      const blink = d.supplied && !d.out ? (Math.sin(this.time * Math.PI * 4) > 0 ? 1 : 0.15) : d.supplied ? 1 : 0;
      d.leds.forEach((g) => g.set(blink));
      d.digits.forEach((g) => g.set(d.supplied ? 1 : 0));
      return d.supplied && !d.out;
    }
    if (kind === 'ups') {
      d.out = d.supplied;
      d.leds.forEach((g) => g.set(d.supplied ? 1 : 0));
      return false;
    }
    const prev = d.level;
    const rate = want > d.level ? (kind === 'tv' ? 5 : 8) : 25;
    d.level = instant ? want : d.level + (want - d.level) * (1 - Math.exp(-dt * rate));
    if (Math.abs(d.level - want) < 0.003) d.level = want;
    d.screen.forEach((g) => g.set(d.level));
    d.leds.forEach((g) => g.set(d.supplied ? 1 : 0));
    let moving = d.level !== prev;
    if (kind === 'ac') {
      d.display?.set(d.level);
      // the vane swings open after the unit starts and closes when it stops
      const vaneWant = d.supplied && (instant || d.since > 0.6) ? 1 : 0;
      const before = d.vaneOpen;
      d.vaneOpen = instant ? vaneWant : moveTowards(d.vaneOpen, vaneWant, dt / 2.6);
      if (d.vane) d.vane.rotation.x = -58 * DEG * smooth(d.vaneOpen);
      if (d.vaneOpen !== before) {
        moving = true;
        this.viewer.invalidateShadows();
      }
    }
    return moving;
  }

  private skyOpenness() {
    if (this.cloths.length === 0) return 1;
    return this.cloths.reduce((a, c) => a + c.draw, 0) / this.cloths.length;
  }
}

// ------------------------------------------------------------ helpers

function litMaterial(o: THREE.Object3D | undefined): THREE.MeshStandardMaterial | null {
  const mesh = o as THREE.Mesh | undefined;
  if (!mesh?.isMesh || Array.isArray(mesh.material)) return null;
  const m = mesh.material as THREE.MeshStandardMaterial;
  return m.isMeshStandardMaterial && m.emissiveIntensity > 0 && m.emissive.getHex() !== 0 ? m : null;
}

/**
 * A spring onto `m.target` between end stops at `m.lo` (default 0) and 1 (time step capped at 1/30 s);
 * `bump(speed, edge)` when it hits one. False when it was already at rest.
 */
function stepSpring(m: Sprung, dt: number, instant: boolean, k: number, bump: (speed: number, edge: number) => void): boolean {
  if (m.x === m.target && m.v === 0 && !instant) return false;
  if (instant) {
    m.x = m.target;
    m.v = 0;
    return true;
  }
  const h = Math.min(dt, 1 / 30);
  const c = 2 * 0.8 * Math.sqrt(k);
  m.v += (k * (m.target - m.x) - c * m.v) * h;
  m.x += m.v * h;
  for (const [edge, out] of [[m.lo ?? 0, -1], [1, 1]] as const) {
    if ((out < 0 && m.x < edge) || (out > 0 && m.x > edge)) {
      bump(Math.abs(m.v), edge);
      m.x = edge;
      m.v = -m.v * 0.22;
    }
  }
  if (Math.abs(m.x - m.target) < 5e-4 && Math.abs(m.v) < 0.01) {
    m.x = m.target;
    m.v = 0;
  }
  return true;
}

/**
 * What a drawer or door moves: `root` itself if it is movable, else its nearest movable
 * descendants, each with the share of the motion it follows (`movable: 0.5`).
 */
function movingParts(root: THREE.Object3D): { obj: THREE.Object3D; factor: number }[] {
  const out: { obj: THREE.Object3D; factor: number }[] = [];
  const visit = (o: THREE.Object3D) => {
    const mv = o.userData.movable as boolean | number | undefined;
    if (mv) out.push({ obj: o, factor: typeof mv === 'number' ? mv : 1 });
    else for (const c of o.children) visit(c);
  };
  visit(root);
  return out;
}

/**
 * The boxes of the meshes under a moving part, in its own frame, but not those
 * nothing collides with (`collider: none`, e.g. handles another door slides over).
 */
function solidBoxes(part: THREE.Object3D): THREE.Box3[] {
  const inv = part.matrixWorld.clone().invert();
  const out: THREE.Box3[] = [];
  const visit = (o: THREE.Object3D) => {
    if (o.userData.collider === 'none') return;
    const mesh = o as THREE.Mesh;
    if (mesh.isMesh && mesh.geometry) {
      if (!mesh.geometry.boundingBox) mesh.geometry.computeBoundingBox();
      out.push(mesh.geometry.boundingBox!.clone().applyMatrix4(new THREE.Matrix4().multiplyMatrices(inv, mesh.matrixWorld)));
    }
    for (const c of o.children) visit(c);
  };
  visit(part);
  return out;
}

/** Whether any box of one set overlaps any of the other by more than a millimetre. */
function boxesMeet(a: THREE.Box3[], b: THREE.Box3[]) {
  const t = new THREE.Box3();
  for (const p of a) {
    for (const q of b) {
      t.copy(p).intersect(q);
      if (!t.isEmpty() && Math.min(t.max.x - t.min.x, t.max.y - t.min.y, t.max.z - t.min.z) > 0.001) return true;
    }
  }
  return false;
}

function isUnder(o: THREE.Object3D, root: THREE.Object3D) {
  for (let a: THREE.Object3D | null = o; a; a = a.parent) if (a === root) return true;
  return false;
}

function isShown(o: THREE.Object3D) {
  for (let a: THREE.Object3D | null = o; a; a = a.parent) if (!a.visible) return false;
  return true;
}

function roundedRect(w: number, h: number, r: number) {
  const s = new THREE.Shape();
  const x = -w / 2, y = -h / 2;
  s.moveTo(x + r, y);
  s.lineTo(x + w - r, y);
  s.quadraticCurveTo(x + w, y, x + w, y + r);
  s.lineTo(x + w, y + h - r);
  s.quadraticCurveTo(x + w, y + h, x + w - r, y + h);
  s.lineTo(x + r, y + h);
  s.quadraticCurveTo(x, y + h, x, y + h - r);
  s.lineTo(x, y + r);
  s.quadraticCurveTo(x, y, x + r, y);
  return s;
}

/** "Monitor, Monitor, Mac mini" -> "Monitor ×2, Mac mini". */
function group(names: string[]) {
  const counts = new Map<string, number>();
  for (const n of names) counts.set(n, (counts.get(n) ?? 0) + 1);
  return [...counts].map(([n, c]) => (c > 1 ? `${n} ×${c}` : n)).join(', ');
}

const moveTowards = (v: number, to: number, step: number) => (v < to ? Math.min(to, v + step) : Math.max(to, v - step));
const smooth = (t: number) => t * t * (3 - 2 * t);
