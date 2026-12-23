import * as THREE from 'three';
import { GLTFLoader } from 'three/examples/jsm/loaders/GLTFLoader.js';
import type { Interactions } from '../interaction/interactions';
import type { Viewer } from '../viewer/viewer';
import { HANDHELD } from '../viewer/device';

const LCD_W = 320;
const LCD_H = 240;
const SCORE_KEY = 'voxelroom:gametiger:scores:v1';

// Matches GameTiger/core/keyboard.h
const KEY_UP = 0;
const KEY_DOWN = 1;
const KEY_LEFT = 2;
const KEY_RIGHT = 3;
const KEY_A = 4;
const KEY_B = 5;
const KEY_START = 6;
const KEY_SELECT = 7;

const BUTTON_KEY_MAP: Record<string, number> = {
  btn_up: KEY_UP,
  btn_down: KEY_DOWN,
  btn_left: KEY_LEFT,
  btn_right: KEY_RIGHT,
  btn_a: KEY_A,
  btn_b: KEY_B,
  btn_start: KEY_START,
  btn_select: KEY_SELECT,
};

const KEYBOARD_MAP: Record<string, number> = {
  ArrowUp: KEY_UP,
  KeyW: KEY_UP,
  ArrowDown: KEY_DOWN,
  KeyS: KEY_DOWN,
  ArrowLeft: KEY_LEFT,
  KeyA: KEY_LEFT,
  ArrowRight: KEY_RIGHT,
  KeyD: KEY_RIGHT,
  KeyZ: KEY_A,
  KeyJ: KEY_A,
  Space: KEY_A,
  KeyX: KEY_B,
  KeyK: KEY_B,
  Backspace: KEY_B,
  Enter: KEY_START,
  KeyM: KEY_START,
  ShiftLeft: KEY_SELECT,
  ShiftRight: KEY_SELECT,
  KeyQ: KEY_SELECT,
};

interface GameTigerWasm {
  HEAPU8: Uint8Array;
  _gt_init(seed: number): void;
  _gt_reset(seed: number): void;
  _gt_set_key(key: number, down: number): void;
  _gt_tick(deltaTimeMs: number): void;
  _gt_get_rgba(): number;
  _gt_get_screen_id(): number;
  _gt_set_highscore(screenId: number, score: number): void;
  _gt_get_highscore(screenId: number): number;
  _gt_consume_score_dirty(): number;
}

type Mode = 'rest' | 'opening' | 'playing' | 'closing';

/**
 * Adds the 3D-printed GameTiger RP2040 handheld onto the desk and runs the real
 * GameTiger C++ OS compiled to WebAssembly on its 320x240 LCD when clicked.
 */
export async function startGameTiger(viewer: Viewer, interactions: Interactions) {
  const loader = new GLTFLoader();
  const gltf = await loader.loadAsync(`${import.meta.env.BASE_URL}models/gametiger.glb`);
  const root = gltf.scene;
  root.name = 'gametiger';

  // Live 320x240 RGBA texture for the ST7789 LCD mesh
  const lcdData = new Uint8Array(LCD_W * LCD_H * 4);
  for (let i = 0; i < lcdData.length; i += 4) {
    lcdData[i] = 10;
    lcdData[i + 1] = 12;
    lcdData[i + 2] = 16;
    lcdData[i + 3] = 255;
  }
  const lcdTex = new THREE.DataTexture(lcdData, LCD_W, LCD_H, THREE.RGBAFormat);
  lcdTex.magFilter = THREE.NearestFilter;
  lcdTex.minFilter = THREE.LinearFilter;
  lcdTex.colorSpace = THREE.SRGBColorSpace;
  lcdTex.flipY = true;
  lcdTex.needsUpdate = true;

  let lcdMat: THREE.MeshBasicMaterial | null = null;
  const buttonMeshes = new Map<string, { obj: THREE.Object3D; restY: number }>();
  const interactiveButtons: THREE.Object3D[] = [];

  // Full-black material differentiation: matte PLA case, satin STL buttons, glossy ABS tactile caps
  const matCasePla = new THREE.MeshPhysicalMaterial({
    color: 0x101114,
    roughness: 0.72,
    metalness: 0.02,
    clearcoat: 0,
  });
  const matBtnSatin = new THREE.MeshPhysicalMaterial({
    color: 0x16181c,
    roughness: 0.36,
    metalness: 0.08,
    clearcoat: 0.28,
    clearcoatRoughness: 0.32,
  });
  const matTactileGloss = new THREE.MeshPhysicalMaterial({
    color: 0x0c0d10,
    roughness: 0.18,
    metalness: 0.05,
    clearcoat: 0.75,
    clearcoatRoughness: 0.16,
  });
  const matPcbObsidian = new THREE.MeshStandardMaterial({
    color: 0x07080a,
    roughness: 0.9,
    metalness: 0.04,
  });

  const TACTILE_BTNS = new Set(['btn_up', 'btn_down', 'btn_left', 'btn_right', 'btn_a', 'btn_b']);
  const STL_BTNS = new Set(['btn_select', 'btn_start', 'btn_reset', 'btn_boot', 'btn_power']);

  root.traverse((o) => {
    const mesh = o as THREE.Mesh;
    if (mesh.isMesh) {
      mesh.castShadow = true;
      mesh.receiveShadow = true;
      if (o.name === 'lcd_screen') {
        // MeshBasicMaterial: zero room/environment reflections, crisp un-washed GameTiger OS pixels
        lcdMat = new THREE.MeshBasicMaterial({
          color: 0x090b0f,
          toneMapped: false,
        });
        mesh.material = lcdMat;
        mesh.castShadow = false;
        mesh.receiveShadow = false;
      } else if (o.name === 'case_front' || o.name === 'case_back') {
        mesh.material = matCasePla;
      } else if (o.name === 'pcb_plate') {
        mesh.material = matPcbObsidian;
      } else if (TACTILE_BTNS.has(o.name)) {
        mesh.material = matTactileGloss;
        buttonMeshes.set(o.name, { obj: o, restY: o.position.y });
        interactiveButtons.push(o);
      } else if (STL_BTNS.has(o.name)) {
        mesh.material = matBtnSatin;
        if (o.name in BUTTON_KEY_MAP || o.name === 'btn_reset' || o.name === 'btn_power') {
          buttonMeshes.set(o.name, { obj: o, restY: o.position.y });
          interactiveButtons.push(o);
        }
      }
    }
  });

  // Subtle dark backdrop behind the handheld in close-up mode (dims the room without dimming the handheld)
  const backdropMat = new THREE.MeshBasicMaterial({
    color: 0x05070b,
    transparent: true,
    opacity: 0,
    depthWrite: false,
    toneMapped: false,
  });
  const backdrop = new THREE.Mesh(new THREE.PlaneGeometry(4, 4), backdropMat);
  backdrop.visible = false;
  backdrop.renderOrder = 1;
  viewer.scene.add(backdrop);

  // Soft close-up rim/key light so the matte black case & glossy buttons show crisp depth
  const keyLight = new THREE.PointLight(0xeef4ff, 0, 1.2, 2);
  keyLight.castShadow = false;
  viewer.scene.add(keyLight);

  // Compute rest pose on the desk (right side of the desk mat, beside the green cutting mat)
  const restPos = new THREE.Vector3();
  const restQuat = new THREE.Quaternion();
  const computeRestPose = () => {
    const desk = viewer.scene.getObjectByName('desk');
    if (desk) {
      desk.updateWorldMatrix(true, false);
      // Desk-local: x = depth (-x = front edge toward user), y = height, z = length (+z = right side)
      // Desk top is 31in (0.7874m) + deskMat 2.4mm = 0.7898m
      restPos.set(-0.11, 0.7898, 0.34).applyMatrix4(desk.matrixWorld);
      const deskQuat = desk.getWorldQuaternion(new THREE.Quaternion());
      // Face the screen toward the user sitting in front (-X in desk frame -> local +Z bottom of handheld)
      const localYaw = new THREE.Quaternion().setFromAxisAngle(new THREE.Vector3(0, 1, 0), THREE.MathUtils.degToRad(-78));
      restQuat.copy(deskQuat).multiply(localYaw);
    } else {
      restPos.set(2.92, 0.79, 4.52);
      restQuat.setFromAxisAngle(new THREE.Vector3(0, 1, 0), THREE.MathUtils.degToRad(-78));
    }
  };
  computeRestPose();
  root.position.copy(restPos);
  root.quaternion.copy(restQuat);
  viewer.addDynamic(root);

  // Runtime state
  let mode: Mode = 'rest';
  let animT = 0;
  const ANIM_DUR = 0.32;
  const startPos = new THREE.Vector3();
  const startQuat = new THREE.Quaternion();
  const targetPos = new THREE.Vector3();
  const targetQuat = new THREE.Quaternion();

  let wasm: GameTigerWasm | null = null;
  let wasmLoading: Promise<void> | null = null;
  const pressedKeys = new Set<number>();
  const pointerButtons = new Map<number, { name: string; key?: number }>();
  const raycaster = new THREE.Raycaster();
  const ndc = new THREE.Vector2();

  // Subtle bottom control bar shown only while holding GameTiger
  const hud = document.createElement('div');
  hud.className = 'gt-hud';
  hud.hidden = true;
  hud.innerHTML = `
    <div class="gt-hud-bar">
      <div class="gt-hud-title">
        <strong>GameTiger OS</strong>
        <span class="gt-hud-sub">${HANDHELD ? 'Tap buttons directly' : 'Arrows/WASD · Z=A · X=B · Enter=Start · Shift=Back · or click 3D buttons'}</span>
      </div>
      <div class="gt-hud-actions">
        <button type="button" class="gt-btn" data-act="reset" title="Reboot GameTiger OS">Reset</button>
        <a class="gt-btn" href="/blog/my-first-attempt-on-pcb-designing-based-on-rp2040/" target="_blank" rel="noopener">Build story ↗</a>
        <button type="button" class="gt-btn gt-btn-primary" data-act="close">Put down</button>
      </div>
    </div>
  `;
  for (const ev of ['pointerdown', 'click', 'wheel'] as const) {
    hud.addEventListener(ev, (e) => e.stopPropagation());
  }
  document.body.appendChild(hud);

  const loadScores = (gt: GameTigerWasm) => {
    try {
      const raw = localStorage.getItem(SCORE_KEY);
      if (!raw) return;
      const arr = JSON.parse(raw) as number[];
      if (Array.isArray(arr)) {
        for (let i = 0; i < Math.min(arr.length, 64); i++) {
          if (Number.isFinite(arr[i]) && arr[i] > 0) gt._gt_set_highscore(i, arr[i] >>> 0);
        }
      }
    } catch { /* ignore storage errors */ }
  };

  const saveScores = (gt: GameTigerWasm) => {
    try {
      const arr: number[] = [];
      for (let i = 0; i < 16; i++) arr.push(gt._gt_get_highscore(i));
      localStorage.setItem(SCORE_KEY, JSON.stringify(arr));
    } catch { /* ignore storage errors */ }
  };

  const ensureWasm = async () => {
    if (wasm) return;
    if (wasmLoading) return wasmLoading;
    wasmLoading = (async () => {
      const base = new URL(import.meta.env.BASE_URL, window.location.origin).href;
      const jsUrl = new URL('gametiger/gametiger.js', base).href;
      const wasmUrl = new URL('gametiger/gametiger.wasm', base).href;
      // Fetch as plain text + Blob ESM so Vite dev server never blocks importing from public/
      const res = await fetch(jsUrl);
      if (!res.ok) throw new Error(`Failed to fetch ${jsUrl}: ${res.status}`);
      const blobUrl = URL.createObjectURL(new Blob([await res.text()], { type: 'text/javascript' }));
      let createGameTiger: (cfg?: Record<string, unknown>) => Promise<GameTigerWasm>;
      try {
        const mod = await import(/* @vite-ignore */ blobUrl);
        createGameTiger = mod.default;
      } finally {
        URL.revokeObjectURL(blobUrl);
      }
      const instance = await createGameTiger({
        locateFile: () => wasmUrl,
        print: () => {},
        printErr: (s: string) => console.warn('[GameTiger]', s),
      });
      loadScores(instance);
      instance._gt_init((Date.now() & 0xffffffff) >>> 0);
      instance._gt_tick(16);
      wasm = instance;
      syncLcd();
      if (lcdMat) {
        lcdMat.map = lcdTex;
        lcdMat.color.setHex(0xffffff);
        lcdMat.needsUpdate = true;
      }
      viewer.requestRender();
    })();
    return wasmLoading;
  };

  const syncLcd = () => {
    if (!wasm) return;
    const ptr = wasm._gt_get_rgba();
    lcdData.set(wasm.HEAPU8.subarray(ptr, ptr + LCD_W * LCD_H * 4));
    lcdTex.needsUpdate = true;
  };

  const updateButtonDepress = (name: string, down: boolean) => {
    const b = buttonMeshes.get(name);
    if (!b) return;
    b.obj.position.y = b.restY - (down ? 0.0014 : 0);
    viewer.requestRender();
  };

  const setKey = (key: number, down: boolean, btnName?: string) => {
    if (down) {
      if (!pressedKeys.has(key)) {
        pressedKeys.add(key);
        interactions.sound.tick(root.position);
      }
    } else {
      pressedKeys.delete(key);
    }
    wasm?._gt_set_key(key, down ? 1 : 0);
    const visualName = btnName ?? Object.entries(BUTTON_KEY_MAP).find(([, k]) => k === key)?.[0];
    if (visualName) updateButtonDepress(visualName, down);
  };

  const releaseAllKeys = () => {
    for (const k of Array.from(pressedKeys)) setKey(k, false);
    pointerButtons.clear();
  };

  /** Compute a clean close-up pose directly in front of the camera lens, plus backdrop & key light. */
  const computePlayPose = (outPos: THREE.Vector3, outQuat: THREE.Quaternion) => {
    const cam = viewer.camera;
    cam.updateMatrixWorld();
    const vFov = THREE.MathUtils.degToRad(cam.fov);
    const hFov = 2 * Math.atan(Math.tan(vFov / 2) * cam.aspect);
    // Handheld extents: 90 mm wide x 108 mm tall. Fit comfortably inside ~68% of viewport.
    const distH = 0.108 / (2 * Math.tan(vFov / 2) * 0.66);
    const distW = 0.090 / (2 * Math.tan(hFov / 2) * 0.72);
    const dist = Math.max(distH, distW, cam.near + 0.08);

    const fwd = new THREE.Vector3(0, 0, -1).applyQuaternion(cam.quaternion);
    const right = new THREE.Vector3(1, 0, 0).applyQuaternion(cam.quaternion);
    const up = new THREE.Vector3(0, 1, 0).applyQuaternion(cam.quaternion);
    outPos.copy(cam.position).addScaledVector(fwd, dist).addScaledVector(up, 0.004);

    // Handheld local +Y (screen normal) -> camera +Z (toward eye); local -Z (top) -> camera +Y (up)
    const faceCam = new THREE.Quaternion().setFromEuler(new THREE.Euler(Math.PI / 2 - 0.04, 0, 0, 'XYZ'));
    outQuat.copy(cam.quaternion).multiply(faceCam);

    // Place the dark backdrop plane just behind the handheld and key light slightly above-left
    backdrop.position.copy(cam.position).addScaledVector(fwd, dist + 0.045);
    backdrop.quaternion.copy(cam.quaternion);
    keyLight.position.copy(cam.position).addScaledVector(fwd, dist - 0.14).addScaledVector(up, 0.16).addScaledVector(right, -0.14);
  };

  const open = () => {
    if (mode === 'opening' || mode === 'playing') return;
    if (document.pointerLockElement) document.exitPointerLock();
    interactions.sound.click(root.position);
    viewer.controls.enabled = false;
    document.body.classList.add('gametiger-open');
    computeRestPose();
    startPos.copy(root.position);
    startQuat.copy(root.quaternion);
    computePlayPose(targetPos, targetQuat);
    mode = 'opening';
    animT = 0;
    hud.hidden = false;
    void ensureWasm();
    viewer.requestRender();
  };

  const close = () => {
    if (mode === 'rest' || mode === 'closing') return;
    releaseAllKeys();
    interactions.sound.click(root.position);
    computeRestPose();
    startPos.copy(root.position);
    startQuat.copy(root.quaternion);
    targetPos.copy(restPos);
    targetQuat.copy(restQuat);
    mode = 'closing';
    animT = 0;
    hud.hidden = true;
    document.body.classList.remove('gametiger-open');
    viewer.requestRender();
  };

  hud.querySelector<HTMLButtonElement>('[data-act="close"]')?.addEventListener('click', () => close());
  hud.querySelector<HTMLButtonElement>('[data-act="reset"]')?.addEventListener('click', () => {
    if (!wasm) return;
    interactions.sound.click(root.position);
    wasm._gt_reset((Date.now() & 0xffffffff) >>> 0);
    syncLcd();
    viewer.requestRender();
  });

  // Keyboard input while playing
  window.addEventListener('keydown', (e) => {
    if (mode !== 'playing' && mode !== 'opening') return;
    if (e.code === 'Escape') {
      e.preventDefault();
      e.stopPropagation();
      close();
      return;
    }
    const key = KEYBOARD_MAP[e.code];
    if (key !== undefined) {
      e.preventDefault();
      e.stopPropagation();
      setKey(key, true);
    }
  }, true);

  window.addEventListener('keyup', (e) => {
    if (mode !== 'playing' && mode !== 'opening') return;
    const key = KEYBOARD_MAP[e.code];
    if (key !== undefined) {
      e.preventDefault();
      e.stopPropagation();
      setKey(key, false);
    }
  }, true);

  window.addEventListener('blur', () => {
    if (mode === 'playing') releaseAllKeys();
  });

  // Pointer / touch raycasting directly onto the 3D buttons while playing
  const canvas = viewer.renderer.domElement;
  const pickFromEvent = (e: PointerEvent) => {
    const r = canvas.getBoundingClientRect();
    ndc.set(((e.clientX - r.left) / r.width) * 2 - 1, -((e.clientY - r.top) / r.height) * 2 + 1);
    raycaster.setFromCamera(ndc, viewer.camera);
  };

  canvas.addEventListener('pointerdown', (e) => {
    if (mode !== 'playing') return;
    pickFromEvent(e);
    const btnHit = raycaster.intersectObjects(interactiveButtons, true)[0];
    if (btnHit) {
      e.stopPropagation();
      let obj: THREE.Object3D | null = btnHit.object;
      while (obj && !(obj.name in BUTTON_KEY_MAP) && obj.name !== 'btn_reset' && obj.name !== 'btn_power') {
        obj = obj.parent;
      }
      if (!obj) return;
      if (obj.name === 'btn_power') {
        close();
        return;
      }
      if (obj.name === 'btn_reset') {
        updateButtonDepress('btn_reset', true);
        pointerButtons.set(e.pointerId, { name: 'btn_reset' });
        wasm?._gt_reset((Date.now() & 0xffffffff) >>> 0);
        interactions.sound.click(root.position);
        return;
      }
      const key = BUTTON_KEY_MAP[obj.name];
      if (key !== undefined) {
        pointerButtons.set(e.pointerId, { name: obj.name, key });
        setKey(key, true, obj.name);
      }
      return;
    }
    // Clicking outside the handheld puts it back down on the desk
    const bodyHit = raycaster.intersectObject(root, true)[0];
    if (!bodyHit) {
      e.stopPropagation();
      close();
    }
  }, true);

  const releasePointer = (e: PointerEvent) => {
    const held = pointerButtons.get(e.pointerId);
    if (!held) return;
    pointerButtons.delete(e.pointerId);
    if (held.key !== undefined) setKey(held.key, false, held.name);
    else updateButtonDepress(held.name, false);
  };
  window.addEventListener('pointerup', releasePointer);
  window.addEventListener('pointercancel', releasePointer);

  // Register clickable prop on the desk
  interactions.registerProp({
    id: 'gametiger',
    object: root,
    title: 'GameTiger · RP2040 Handheld',
    action: 'Click to play',
    onActivate: () => open(),
  });

  // Frame loop: returns false when resting so 32-frame still accumulation runs undisturbed
  viewer.addFrameListener((dt) => {
    if (mode === 'rest') return false;

    if (mode === 'opening' || mode === 'closing') {
      animT = Math.min(1, animT + dt / ANIM_DUR);
      const s = animT < 0.5 ? 4 * animT * animT * animT : 1 - Math.pow(-2 * animT + 2, 3) / 2;
      const openAmt = mode === 'opening' ? s : 1 - s;
      if (mode === 'opening') computePlayPose(targetPos, targetQuat);
      root.position.lerpVectors(startPos, targetPos, s);
      root.quaternion.slerpQuaternions(startQuat, targetQuat, s);
      backdrop.visible = openAmt > 0.005;
      backdropMat.opacity = 0.58 * openAmt;
      keyLight.intensity = 0.22 * openAmt;
      if (animT >= 1) {
        if (mode === 'opening') {
          mode = 'playing';
        } else {
          mode = 'rest';
          backdrop.visible = false;
          backdropMat.opacity = 0;
          keyLight.intensity = 0;
          viewer.controls.enabled = true;
          return false;
        }
      }
    }

    if (mode === 'playing') {
      computePlayPose(targetPos, targetQuat);
      root.position.copy(targetPos);
      root.quaternion.copy(targetQuat);
      backdrop.visible = true;
      backdropMat.opacity = 0.58;
      keyLight.intensity = 0.22;
    }

    if (wasm && (mode === 'playing' || mode === 'opening')) {
      const dtMs = Math.max(1, Math.min(50, Math.round(dt * 1000)));
      wasm._gt_tick(dtMs);
      syncLcd();
      if (wasm._gt_consume_score_dirty()) saveScores(wasm);
    }

    return true;
  });

  viewer.requestRender();
}
