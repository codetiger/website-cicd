import * as THREE from 'three';
import type { ResolvedCamera } from '../builder/build';
import { HANDHELD } from './device';

/** Moves the walker's body through the room (the physics capsule). */
export interface BodyMover {
  /** Moves the body from the camera position `from` by `delta`; returns the camera position it gets to. */
  move(from: THREE.Vector3, delta: THREE.Vector3): THREE.Vector3;
  /** Puts the body at the camera position `p`. */
  place(p: THREE.Vector3): void;
}

/**
 * First-person controls.
 *
 * Desktop: click to capture the mouse, WASD/arrows to move, Q/E down/up in
 * fly mode. Dragging (mouse, touch or pen) also
 * looks around without capturing the mouse. Touch: the on-screen stick moves.
 * Walls and furniture stop the walker through `mover` (a physics capsule that
 * slides along them and pushes loose things); the camera also stays inside
 * the schema's `bounds`.
 */
export class BoundedFpsControls {
  private yaw = 0;
  private pitch = 0;
  private keys = new Set<string>();
  private velocity = new THREE.Vector3();
  private dragging: { id: number; x: number; y: number; moved: number } | null = null;
  private lastDrag = 0;
  private unlockedAt = -Infinity;
  private cfg!: ResolvedCamera;
  private stick = new THREE.Vector2();
  private suppressClick = false;
  /** The walker's body; without it the camera only stays inside the bounds. */
  mover: BodyMover | null = null;
  /** False while a focused micro-game (e.g. GameTiger) owns keyboard & pointer input. */
  enabled = true;
  /** Whether a click captures the mouse (pointer lock): not on phones and tablets (or their emulation). */
  readonly captureMouse = !HANDHELD && matchMedia('(pointer: fine)').matches;
  onLockChange?: (locked: boolean) => void;
  /**
   * Called on a click (or tap) on the canvas, before it captures the mouse.
   * Return true if the click was used (e.g. it switched something on), which
   * also leaves the mouse free.
   */
  onActivate?: (e: MouseEvent, locked: boolean) => boolean;
  /**
   * Called when the left button / a finger goes down on the canvas. Return
   * true to take the press (e.g. to grab something): it then doesn't look around.
   */
  onPress?: (e: PointerEvent, locked: boolean) => boolean;

  constructor(private camera: THREE.PerspectiveCamera, private dom: HTMLElement) {
    dom.addEventListener('click', this.onClick);
    dom.addEventListener('pointerdown', this.onPointerDown);
    window.addEventListener('pointermove', this.onPointerMove);
    window.addEventListener('pointerup', this.onPointerUp);
    window.addEventListener('keydown', this.onKeyDown);
    window.addEventListener('keyup', this.onKeyUp);
    window.addEventListener('blur', () => this.keys.clear());
    document.addEventListener('pointerlockchange', () => {
      if (!this.locked) this.unlockedAt = performance.now();
      this.onLockChange?.(this.locked);
    });
  }

  get locked() {
    return document.pointerLockElement === this.dom;
  }

  /** Apply a (new) camera config. Keeps the current pose if `keepPose` and still valid. */
  configure(cfg: ResolvedCamera, keepPose: boolean) {
    this.cfg = cfg;
    if (!keepPose) this.reset();
    else this.constrain(this.camera.position);
    this.pitch = THREE.MathUtils.clamp(this.pitch, cfg.pitchMin, cfg.pitchMax);
    this.applyRotation();
  }

  reset() {
    const { position, lookAt } = this.cfg.start;
    this.setPose(position, lookAt, this.cfg.mode === 'walk');
  }

  /** Place the camera at `position` looking at `lookAt`. Bounds apply again on the next move. */
  setPose(position: THREE.Vector3, lookAt: THREE.Vector3, useEyeHeight = false) {
    this.camera.position.copy(position);
    if (useEyeHeight) this.camera.position.y = this.cfg.eyeHeight;
    this.mover?.place(this.camera.position);
    const d = lookAt.clone().sub(this.camera.position);
    this.yaw = Math.atan2(-d.x, -d.z);
    this.pitch = THREE.MathUtils.clamp(Math.atan2(d.y, Math.hypot(d.x, d.z)), this.cfg.pitchMin, this.cfg.pitchMax);
    this.velocity.set(0, 0, 0);
    this.applyRotation();
  }

  update(dt: number) {
    if (!this.cfg || !this.enabled) return;
    const k = this.keys;
    const input = new THREE.Vector3(
      (k.has('KeyD') || k.has('ArrowRight') ? 1 : 0) - (k.has('KeyA') || k.has('ArrowLeft') ? 1 : 0),
      this.cfg.mode === 'fly' ? (k.has('KeyE') ? 1 : 0) - (k.has('KeyQ') ? 1 : 0) : 0,
      (k.has('KeyS') || k.has('ArrowDown') ? 1 : 0) - (k.has('KeyW') || k.has('ArrowUp') ? 1 : 0),
    );
    input.x += this.stick.x;
    input.z += this.stick.y;
    if (input.lengthSq() > 1) input.normalize();
    const speed = this.cfg.speed;
    // rotate horizontal input by yaw
    const sin = Math.sin(this.yaw), cos = Math.cos(this.yaw);
    const target = new THREE.Vector3(
      (input.x * cos + input.z * sin) * speed,
      input.y * speed,
      (-input.x * sin + input.z * cos) * speed,
    );
    // smooth acceleration
    this.velocity.lerp(target, 1 - Math.exp(-dt * 12));
    if (this.velocity.lengthSq() < 1e-6) return;
    const delta = this.velocity.clone().multiplyScalar(dt);
    if (this.cfg.mode === 'walk') delta.y = 0;
    const next = this.mover ? this.mover.move(this.camera.position, delta) : this.camera.position.clone().add(delta);
    this.constrain(next);
  }

  /** Touch stick: x right, y back (each -1..1). */
  setStick(x: number, y: number) {
    this.stick.set(x, y);
  }

  /** The press that just ended was used (a grab): it is not a click. */
  cancelClick() {
    this.suppressClick = true;
  }

  /** Puts the camera at `next`, at eye height when walking and inside the bounds. */
  private constrain(next: THREE.Vector3) {
    const p = next.clone();
    if (this.cfg.mode === 'walk') p.y = this.cfg.eyeHeight;
    this.cfg.bounds.clampPoint(p, p);
    this.camera.position.copy(p);
  }

  private applyRotation() {
    this.camera.rotation.set(this.pitch, this.yaw, 0, 'YXZ');
  }

  private look(dx: number, dy: number, sens: number) {
    this.yaw -= dx * sens;
    this.pitch = THREE.MathUtils.clamp(this.pitch - dy * sens, this.cfg.pitchMin, this.cfg.pitchMax);
    this.applyRotation();
  }

  private onClick = (e: MouseEvent) => {
    if (!this.enabled) return;
    // a drag to look around (or a grab) is not a click
    if (this.suppressClick) {
      this.suppressClick = false;
      return;
    }
    if (this.lastDrag > 6) return;
    if (this.onActivate?.(e, this.locked)) return;
    // not straight after a release (browsers refuse or, worse, re-capture right after Esc)
    if (!this.locked && this.captureMouse && performance.now() - this.unlockedAt > 1200) {
      this.dom.requestPointerLock?.()?.catch?.(() => {});
    }
  };
  private onPointerDown = (e: PointerEvent) => {
    if (!this.enabled) return;
    this.lastDrag = 0;
    this.suppressClick = false;
    if (e.button !== 0) return;
    if (this.onPress?.(e, this.locked)) return;
    if (this.locked) return;
    this.dragging = { id: e.pointerId, x: e.clientX, y: e.clientY, moved: 0 };
  };
  private onPointerMove = (e: PointerEvent) => {
    if (!this.cfg || !this.enabled) return;
    if (this.locked) this.look(e.movementX, e.movementY, 0.0022);
    else if (this.dragging && e.pointerId === this.dragging.id) {
      this.dragging.moved += Math.hypot(e.clientX - this.dragging.x, e.clientY - this.dragging.y);
      if (this.dragging.moved > 6) document.body.classList.add('dragging');
      this.look(e.clientX - this.dragging.x, e.clientY - this.dragging.y, e.pointerType === 'mouse' ? 0.004 : 0.005);
      this.dragging.x = e.clientX;
      this.dragging.y = e.clientY;
    }
  };
  private onPointerUp = (e: PointerEvent) => {
    if (this.dragging?.id === e.pointerId) {
      this.lastDrag = this.dragging.moved;
      this.dragging = null;
      document.body.classList.remove('dragging');
    }
  };
  private onKeyDown = (e: KeyboardEvent) => {
    if (!this.enabled) return;
    if (!this.locked && e.target instanceof Element && e.target.closest('a, button, input, select, textarea, [contenteditable]')) return;
    this.keys.add(e.code);
  };
  private onKeyUp = (e: KeyboardEvent) => this.keys.delete(e.code);
}
