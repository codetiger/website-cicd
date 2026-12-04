import * as THREE from 'three';
import { CSS3DObject, CSS3DRenderer } from 'three/addons/renderers/CSS3DRenderer.js';

export type PanelRow =
  | { kind: 'switch'; id: string; label: string; sub?: string; on: boolean; down: boolean; live?: boolean }
  | { kind: 'regulator'; id: string; label: string; step: number; steps: number; on: boolean }
  | { kind: 'info'; label: string; sub?: string; live?: boolean };

export interface PanelHandlers {
  toggle(id: string): void;
  step(id: string, step: number): void;
  close(): void;
}

/** Layout width of the panel in CSS pixels. */
const PX = 300;
/** How wide it should look when opened (CSS px), and its size limits in the room (m). */
const SCREEN_PX = 330;
const MIN_M = 0.16;
const MAX_M = 0.6;

/**
 * Switchboard panel floating in the room next to its board: real DOM drawn by
 * three's CSS3DRenderer on top of the WebGL canvas, so it is crisp while still
 * sitting in 3D (it faces the viewer when opened). Clicks on it are routed from
 * the canvas (see open()). Links use LinkPopover, plain DOM, instead.
 */
export class BoardPanel {
  private renderer = new CSS3DRenderer();
  private scene = new THREE.Scene();
  private obj: CSS3DObject | null = null;
  private el = document.createElement('div');
  private rowsEl = document.createElement('div');
  private titleEl = document.createElement('div');
  private key = '';
  private placement: { anchor: THREE.Vector3; normal: THREE.Vector3; halfH: number; camera: THREE.Camera } | null = null;
  private viewH = 1;
  private camera: THREE.Camera | null = null;
  private raycaster = new THREE.Raycaster();
  /** Path of the board the open panel belongs to. */
  openPath: string | null = null;

  constructor(container: HTMLElement, private handlers: PanelHandlers) {
    const dom = this.renderer.domElement;
    dom.className = 'css3d';
    container.appendChild(dom);
    this.el.className = 'board-panel';
    this.el.setAttribute('role', 'dialog');
    const head = document.createElement('div');
    head.className = 'bp-head';
    this.titleEl.className = 'bp-title';
    const close = document.createElement('button');
    close.className = 'bp-close';
    close.type = 'button';
    close.ariaLabel = 'Close';
    close.textContent = '×';
    close.onclick = () => this.handlers.close();
    head.append(this.titleEl, close);
    this.rowsEl.className = 'bp-rows';
    this.el.append(head, this.rowsEl);
    // keep clicks on the panel from reaching anything underneath
    this.el.addEventListener('pointerdown', (e) => e.stopPropagation());
    this.resize(container.clientWidth, container.clientHeight);
    new ResizeObserver(() => this.resize(container.clientWidth, container.clientHeight)).observe(container);
  }

  get isOpen() {
    return !!this.obj;
  }

  /** Whether a screen point (CSS px) is on the open panel. */
  contains(x: number, y: number) {
    return !!this.localPoint(x, y);
  }

  /**
   * Where a screen point (CSS px) falls on the panel, in the panel's own
   * untransformed CSS px (null when it is off the panel). Exact for a tilted
   * panel, unlike its screen bounding box: the ray through the point meets the
   * panel's plane, whose local units are the element's pixels.
   */
  private localPoint(x: number, y: number): { u: number; v: number } | null {
    const obj = this.obj;
    const w = this.el.offsetWidth, h = this.el.offsetHeight;
    if (!obj || !this.camera || !w || !h || this.placement) return null;
    const r = this.renderer.domElement.getBoundingClientRect();
    this.raycaster.setFromCamera(new THREE.Vector2(((x - r.left) / r.width) * 2 - 1, -((y - r.top) / r.height) * 2 + 1), this.camera);
    obj.updateMatrixWorld();
    const ray = this.raycaster.ray.clone().applyMatrix4(obj.matrixWorld.clone().invert());
    if (Math.abs(ray.direction.z) < 1e-9) return null;
    const t = -ray.origin.z / ray.direction.z;
    if (t < 0) return null;
    const p = ray.at(t, new THREE.Vector3());
    // local +y is up, the element's y runs down; its centre is at the origin
    const u = p.x + w / 2, v = h / 2 - p.y;
    return u >= 0 && u <= w && v >= 0 && v <= h ? { u, v } : null;
  }

  /**
   * A click on the canvas (the panel itself is never hit-tested, see open()):
   * presses the button under the point. With the mouse captured the
   * point is the crosshair. Returns whether the point was on the panel at all
   * (then the click belongs to the panel, even off its buttons, and must not
   * close it or reach what is behind it).
   */
  clickAt(x: number, y: number): boolean {
    const at = this.localPoint(x, y);
    if (!at) return false;
    this.controlAt(at)?.click();
    return true;
  }

  /**
   * Hover for the pointer (or crosshair) at a screen point: highlights the
   * control under it (`is-hover`, as CSS :hover would). Returns 'control' over
   * a button, 'panel' elsewhere on the panel, null off it.
   */
  hoverAt(x: number, y: number): 'control' | 'panel' | null {
    const at = this.localPoint(x, y);
    const c = at ? this.controlAt(at) : null;
    this.setHover(c);
    return c ? 'control' : at ? 'panel' : null;
  }

  private hovered: HTMLElement | null = null;
  private setHover(c: HTMLElement | null) {
    if (c === this.hovered) return;
    this.hovered?.classList.remove('is-hover');
    c?.classList.add('is-hover');
    this.hovered = c;
  }

  /** The button at a point in the panel's own CSS px. */
  private controlAt(at: { u: number; v: number }): HTMLElement | null {
    for (const c of this.el.querySelectorAll<HTMLElement>('button')) {
      const o = offsetIn(c, this.el);
      if (o && at.u >= o.x && at.u <= o.x + c.offsetWidth && at.v >= o.y && at.v <= o.y + c.offsetHeight) return c;
    }
    return null;
  }

  private resize(w: number, h: number) {
    this.viewH = Math.max(h, 1);
    this.renderer.setSize(Math.max(w, 1), Math.max(h, 1));
  }

  /**
   * Opens the panel for a board. `anchor` is the board's centre and `normal`
   * its facing direction (world); the panel floats in front of and above it,
   * turned towards the camera.
   */
  open(path: string, title: string, rows: PanelRow[], anchor: THREE.Vector3, normal: THREE.Vector3, boardHalfHeight: number, camera: THREE.Camera) {
    this.close();
    this.openPath = path;
    this.titleEl.textContent = title;
    this.key = '';
    this.update(rows);
    this.el.classList.remove('bp-in');
    const obj = new CSS3DObject(this.el);
    // Never hit-tested by the browser: Safari hits 3D-transformed elements in the wrong
    // place (a click on a button can land on the × or miss the panel). Every click goes
    // to the canvas instead, and the panel finds the button itself (clickAt, hoverAt).
    this.el.style.pointerEvents = 'none';
    this.scene.add(obj);
    this.obj = obj;
    // placed on the first render, once the panel is in the DOM and its height is known
    this.placement = { anchor: anchor.clone(), normal: normal.clone(), halfH: boardHalfHeight, camera };
    this.camera = camera;
  }

  /**
   * Floats the panel just above the board and a little in front, turned to the
   * viewer, sized to read comfortably from where it was opened.
   */
  private place() {
    const p = this.placement;
    const obj = this.obj;
    if (!p || !obj || this.el.offsetHeight === 0) return;
    const camPos = p.camera.getWorldPosition(new THREE.Vector3());
    // CSS px per metre at the board's distance (projection y scale works for any fov setup)
    const pxPerM = ((this.viewH / 2) * p.camera.projectionMatrix.elements[5]) / Math.max(0.2, camPos.distanceTo(p.anchor));
    const width = THREE.MathUtils.clamp(SCREEN_PX / pxPerM, MIN_M, MAX_M);
    const s = width / PX;
    obj.scale.setScalar(s);
    const h = this.el.offsetHeight * s;
    obj.position
      .copy(p.anchor)
      .addScaledVector(p.normal, 0.05 + width * 0.1)
      .addScaledVector(new THREE.Vector3(0, 1, 0), p.halfH + 0.03 + width * 0.08 + h / 2);
    obj.lookAt(camPos);
    this.placement = null;
    this.el.classList.add('bp-in');
  }

  close() {
    this.placement = null;
    this.setHover(null);
    if (!this.obj) return;
    this.scene.remove(this.obj);
    this.obj = null;
    this.openPath = null;
    this.el.remove();
  }

  /** Re-draws the rows when their state changed. */
  update(rows: PanelRow[]) {
    const key = JSON.stringify(rows);
    if (key === this.key) return;
    this.key = key;
    this.rowsEl.replaceChildren(...rows.map((r) => this.row(r)));
  }

  render(camera: THREE.Camera) {
    if (!this.obj) return;
    this.renderer.render(this.scene, camera);
    if (this.placement) {
      this.place();
      this.renderer.render(this.scene, camera);
    }
  }

  private row(r: PanelRow): HTMLElement {
    const row = document.createElement('div');
    row.className = `bp-row bp-row-${r.kind}`;
    const text = document.createElement('div');
    text.className = 'bp-text';
    const label = document.createElement('div');
    label.className = 'bp-label';
    label.textContent = r.label;
    text.append(label);
    if ('sub' in r && r.sub) {
      const sub = document.createElement('div');
      sub.className = 'bp-sub';
      sub.textContent = r.sub;
      text.append(sub);
    }
    if (r.kind === 'switch') {
      const btn = document.createElement('button');
      btn.type = 'button';
      btn.className = 'bp-switch';
      btn.setAttribute('aria-pressed', String(r.on));
      btn.title = r.on ? 'Turn off' : 'Turn on';
      const rocker = document.createElement('span');
      rocker.className = `bp-rocker${r.down ? ' down' : ''}`;
      const state = document.createElement('span');
      state.className = `bp-state${r.on ? ' on' : ''}`;
      state.textContent = r.on ? 'On' : 'Off';
      btn.append(rocker, text, state);
      btn.onclick = () => this.handlers.toggle(r.id);
      row.append(btn);
    } else if (r.kind === 'regulator') {
      const steps = document.createElement('div');
      steps.className = 'bp-steps';
      steps.setAttribute('role', 'radiogroup');
      steps.ariaLabel = r.label;
      for (let i = 1; i <= r.steps; i++) {
        const b = document.createElement('button');
        b.type = 'button';
        b.className = `bp-step${i <= r.step ? ' lit' : ''}${i === r.step ? ' sel' : ''}${r.on ? '' : ' idle'}`;
        b.setAttribute('role', 'radio');
        b.setAttribute('aria-checked', String(i === r.step));
        b.textContent = String(i);
        b.onclick = () => this.handlers.step(r.id, i);
        steps.append(b);
      }
      row.append(text, steps);
    } else {
      const dot = document.createElement('span');
      dot.className = `bp-info-dot${r.live ? ' live' : ''}`;
      if (r.live !== undefined) dot.title = r.live ? 'Live' : 'Off';
      row.append(dot, text);
    }
    return row;
  }
}

/** An element's layout position inside `root` (CSS px, ignoring transforms), or null if it isn't laid out in it. */
function offsetIn(el: HTMLElement, root: HTMLElement): { x: number; y: number } | null {
  let x = 0, y = 0;
  for (let n: HTMLElement | null = el; n !== root; n = n.offsetParent as HTMLElement | null) {
    if (!n) return null;
    x += n.offsetLeft;
    y += n.offsetTop;
  }
  return { x, y };
}
