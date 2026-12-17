import * as THREE from 'three';
import type { LinkDef } from '../room/schema';

/** Gap kept between the popover and the edges of the view (CSS px). */
const MARGIN = 10;

/**
 * The "go there?" popover of a link (`link:` in the room file): what is there and a
 * button that goes. Unlike the switchboard panel it is plain DOM over the canvas with
 * no CSS 3D transform, kept over the thing it belongs to as the view moves. Safari
 * hit-tests CSS3D elements in the wrong place, and a link is the one control that must
 * always work, so here the browser clicks a normal `<a>` itself.
 *
 * With the mouse captured every click goes to the canvas (at the crosshair) instead;
 * `clickAt` presses what is under a screen point for those.
 */
export class LinkPopover {
  private el = document.createElement('div');
  private anchor = new THREE.Vector3();
  private hovered: HTMLElement | null = null;
  private previousFocus: HTMLElement | null = null;
  /** Path of the node whose link is open. */
  openPath: string | null = null;

  constructor(
    private view: HTMLElement,
    private onClose: () => void,
  ) {
    this.el.className = 'board-panel link-popover';
    this.el.setAttribute('role', 'dialog');
    this.el.hidden = true;
    // presses on it are its own: they neither look around nor grab what is behind it
    for (const type of ['pointerdown', 'click', 'wheel'] as const) this.el.addEventListener(type, (e) => e.stopPropagation());
    document.body.appendChild(this.el);
  }

  get isOpen() {
    return this.openPath !== null;
  }

  /** Whether a free mouse pointer is over it (the browser hovers it, the canvas sees nothing). */
  get pointerOver() {
    return this.isOpen && this.el.matches(':hover');
  }

  /** Follows its anchor (a monitor moves on its arm) and the view (every frame while open). */
  moveTo(anchor: THREE.Vector3, camera: THREE.Camera) {
    this.anchor.copy(anchor);
    this.update(camera);
  }

  /** Opens it for a link, over `anchor` (world). */
  open(path: string, link: LinkDef, anchor: THREE.Vector3, camera: THREE.Camera) {
    this.close();
    const active = document.activeElement;
    this.previousFocus = active instanceof HTMLElement && active !== document.body ? active : null;
    this.openPath = path;
    this.anchor.copy(anchor);
    this.el.setAttribute('aria-label', link.title);

    const head = document.createElement('div');
    head.className = 'bp-head';
    const title = document.createElement('div');
    title.className = 'bp-title';
    title.textContent = link.title;
    const close = document.createElement('button');
    close.className = 'bp-close';
    close.type = 'button';
    close.ariaLabel = 'Close';
    close.textContent = '×';
    close.onclick = () => this.onClose();
    head.append(title, close);

    const row = document.createElement('div');
    row.className = 'bp-row bp-row-link';
    if (link.text) {
      const text = document.createElement('p');
      text.className = 'bp-link-text';
      text.textContent = link.text;
      row.append(text);
    }
    const a = document.createElement('a');
    a.className = 'bp-link';
    a.href = link.href;
    // a new tab, so the room stays where it was
    a.target = '_blank';
    a.rel = 'noopener';
    a.onclick = () => this.onClose();
    a.draggable = false; // a small move while pressing would start dragging the link, and never click
    a.textContent = link.cta ?? `Open ${link.title}`;
    const arrow = document.createElement('span');
    arrow.className = 'bp-link-arrow';
    arrow.ariaHidden = 'true';
    arrow.textContent = '→';
    a.append(arrow);
    const url = document.createElement('div');
    url.className = 'bp-link-url';
    url.textContent = new URL(link.href, location.href).href.replace(/^https?:\/\//, '');
    row.append(a, url);

    this.el.replaceChildren(head, row);
    this.el.classList.remove('bp-in');
    this.el.hidden = false;
    this.update(camera);
    requestAnimationFrame(() => this.el.classList.add('bp-in'));
    // the button takes the focus, so Enter follows it and Esc closes
    a.focus({ preventScroll: true });
  }

  close() {
    if (!this.openPath) return;
    const returnFocus = this.el.contains(document.activeElement) ? this.previousFocus : null;
    this.openPath = null;
    this.setHover(null);
    this.el.hidden = true;
    this.el.replaceChildren();
    this.previousFocus = null;
    if (returnFocus?.isConnected) returnFocus.focus({ preventScroll: true });
  }

  /** Keeps it over its anchor in the current view. */
  private update(camera: THREE.Camera) {
    if (!this.openPath) return;
    const p = this.anchor.clone().project(camera);
    const behind = p.z > 1;
    this.el.style.visibility = behind ? 'hidden' : '';
    if (behind) return;
    const r = this.view.getBoundingClientRect();
    const w = this.el.offsetWidth, h = this.el.offsetHeight;
    const x = r.left + ((p.x + 1) / 2) * r.width;
    const y = r.top + ((1 - p.y) / 2) * r.height;
    // centred over the thing, but always whole on screen
    const left = THREE.MathUtils.clamp(x - w / 2, r.left + MARGIN, Math.max(r.left + MARGIN, r.right - w - MARGIN));
    const top = THREE.MathUtils.clamp(y - h / 2, r.top + MARGIN, Math.max(r.top + MARGIN, r.bottom - h - MARGIN));
    this.el.style.left = `${Math.round(left)}px`;
    this.el.style.top = `${Math.round(top)}px`;
  }

  /** Whether a screen point (CSS px) is on it. */
  contains(x: number, y: number) {
    return this.isOpen && this.el.style.visibility !== 'hidden' && inside(this.el.getBoundingClientRect(), x, y);
  }

  /**
   * A click that reached the canvas at a screen point (the crosshair, with the mouse
   * captured): presses the button or link there. Returns whether the point was on
   * the popover at all (then the click is its own and must not reach the room).
   */
  clickAt(x: number, y: number): boolean {
    if (!this.contains(x, y)) return false;
    this.controlAt(x, y)?.click();
    return true;
  }

  /**
   * Hover for the crosshair (a free pointer gets real :hover): highlights the control
   * under it. Returns 'control' over a button or link, 'panel' elsewhere on it, null off it.
   */
  hoverAt(x: number, y: number): 'control' | 'panel' | null {
    const on = this.contains(x, y);
    const c = on ? this.controlAt(x, y) : null;
    this.setHover(c);
    return c ? 'control' : on ? 'panel' : null;
  }

  private controlAt(x: number, y: number): HTMLElement | null {
    for (const c of this.el.querySelectorAll<HTMLElement>('a, button')) if (inside(c.getBoundingClientRect(), x, y)) return c;
    return null;
  }

  private setHover(c: HTMLElement | null) {
    if (c === this.hovered) return;
    this.hovered?.classList.remove('is-hover');
    c?.classList.add('is-hover');
    this.hovered = c;
  }
}

function inside(r: DOMRect, x: number, y: number) {
  return x >= r.left && x <= r.right && y >= r.top && y <= r.bottom;
}
