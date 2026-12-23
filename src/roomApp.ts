import * as THREE from 'three';
import type { Diagnostic } from './room/loader';
import * as roomSource from './room/source';
import { nextPaint, Viewer } from './viewer/viewer';
import { Interactions } from './interaction/interactions';
import { initialMinutes, nowMinutes } from './viewer/lighting/sun';
import type { EnvironmentDef } from './room/schema';
import { loadPrebakedFile } from './viewer/lighting/bakeCache';
import { addTouchStick } from './viewer/touchStick';
import { HANDHELD, TOUCH } from './viewer/device';
import { showNoRoom } from './quickLinks';

const $ = <T extends HTMLElement>(id: string) => document.getElementById(id) as T;
const viewer = new Viewer($('app'));
const interactions = new Interactions(viewer, $('app'));
// handy from the dev tools console: viewer.camera, interactions.state.toggle('tvBoard/main/socket23Sw')
if (import.meta.env.DEV) Object.assign(window, { viewer, interactions });
const timePanel = $('time-panel');
const timeInput = $<HTMLInputElement>('time');
const timeLabel = $<HTMLOutputElement>('time-label');
const diagnosticsEl = $('diagnostics');
const loadingEl = $('loading');
const loadingTextEl = $('loading-text');
const params = new URLSearchParams(location.search);
const charParam = params.get('character');
const charDisabled = charParam === '0' || charParam === 'off' || charParam === 'false';
const reducedMotion = matchMedia('(prefers-reduced-motion: reduce)').matches;
let firstLoad = true;
/** The loaded room's sun, if it has one (the time of day only exists with it). */
let currentSun: NonNullable<EnvironmentDef['sun']> | undefined;
/** Bumped by every apply(); a load that was overtaken (live reload mid-load) stops at its next await. */
let applyToken = 0;

/** ?time=18:30 overrides the start time (handy for sharing a view or testing lighting). */
function timeFromUrl(): number | null {
  const m = /^(\d{1,2}):(\d{2})$/.exec(params.get('time') ?? '');
  return m ? Math.min(1439, Number(m[1]) * 60 + Number(m[2])) : null;
}

/** ?cam=x,y,z&look=x,y,z opens the page at a specific viewpoint (metres). */
function vecFromUrl(key: string): THREE.Vector3 | null {
  const v = (params.get(key) ?? '').split(',').map(Number);
  return v.length === 3 && v.every(Number.isFinite) ? new THREE.Vector3(v[0], v[1], v[2]) : null;
}

/** The room: YAML validated in the browser in dev, JSON validated at build time in production (see source.ts). */
type RoomSource = typeof roomSource;

async function apply(source: RoomSource) {
  const token = ++applyToken;
  const current = () => token === applyToken;
  const setStatus = (msg: string) => {
    if (firstLoad && current()) loadingTextEl.textContent = msg;
  };
  // First load only: let the status text paint between the long synchronous phases.
  // On live reload the previous room keeps rendering, so there is nothing to wait for.
  const paint = async () => {
    if (firstLoad) await nextPaint();
    return current();
  };
  try {
    const hideIds = (params.get('hide') ?? '').split(',').filter(Boolean);
    const prebakedPromise =
      hideIds.length > 0 ? Promise.resolve(null) : loadPrebakedFile();

    setStatus('Building room…');
    if (!(await paint())) return;
    const { room, diagnostics } = source.load();
    showDiagnostics(diagnostics);
    for (const d of diagnostics) (d.level === 'error' ? console.error : console.warn)(`[room] ${d.where}: ${d.message}`);
    if (!room) {
      if (firstLoad) showNoRoom(new Error('Room validation failed'));
      return; // on live reload, keep showing the previous room
    }

    // ?hide=id,id hides objects by id (handy for looking behind things)
    for (const id of hideIds) {
      room.root.traverse((o) => { if (o.name === id) o.visible = false; });
    }

    document.body.classList.toggle('fly', room.camera.mode === 'fly');

    const sun = room.def.environment?.sun;
    currentSun = sun;
    timePanel.hidden = !sun;
    if (sun && firstLoad) setTime(timeFromUrl() ?? initialMinutes(sun));

    setStatus('Preparing scene…');
    if (!(await paint())) return;

    // Live reload: keep the previous room on screen until the new one's textures
    // (generated in workers) are ready, so nothing flashes untextured. On first
    // load the viewer waits for them itself, overlapping the merge, compile and bake download.
    if (!firstLoad) {
      await room.texturesReady;
      if (!current()) return;
    }

    // switches, appliances, drawer and curtains read the individual meshes, so
    // they attach before the viewer merges the static ones
    interactions.attach(room);
    await viewer.setRoom(room, !firstLoad, prebakedPromise, setStatus);
    if (!current()) return;
    interactions.ready();

    if (firstLoad && params.has('bounds')) viewer.toggleHelpers();
    if (firstLoad && params.has('stats')) viewer.toggleStats();
    if (firstLoad && params.has('fullres')) viewer.setAdaptiveResolution(false);
    if (firstLoad && params.has('still')) viewer.setStillFrames(Number(params.get('still')) || 0);
    if (firstLoad && params.get('view') === 'plan') viewer.setPlanView(true);
    const saved = firstLoad ? takeSavedPose() : null;
    const cam = vecFromUrl('cam') ?? saved?.cam, look = vecFromUrl('look') ?? saved?.look;
    if (firstLoad && cam && look) viewer.controls.setPose(cam, look);
    if (firstLoad && params.has('rt')) void startPathTrace();
    $('time-now').onclick = () => sun && setTime(nowMinutes());
    // The room has painted once; let the loading overlay clear before fetching the character & desk gadgets.
    if (firstLoad) {
      window.setTimeout(startCharacter, 350);
      window.setTimeout(startHandheld, 200);
    }
    firstLoad = false;
  } catch (err) {
    console.error('[room] failed to load room:', err);
    if (firstLoad && current()) showNoRoom(err);
  } finally {
    if (current()) {
      loadingEl.classList.add('done');
      loadingEl.inert = true;
      window.setTimeout(() => { loadingEl.hidden = true; }, 300);
    }
  }
}

/**
 * Hidden experiment: ?rt path traces the room on WebGPU (T switches back to the
 * normal renderer, [ and ] change the exposure). ?rt=256 stops at 256 samples per
 * pixel (default 1024, 0 = never); ?ev=1 sets the starting exposure (default +2 stops);
 * ?rtscale=0.75 renders at 3/4 of the window's CSS pixels (default 0.5).
 * Its own chunk: nobody else downloads it.
 */
async function startPathTrace() {
  /** A number URL param within [min, max], or the default. */
  const num = (key: string, def: number, min: number, max: number) => {
    const raw = params.get(key);
    const v = raw === null || raw === '' ? NaN : Number(raw);
    return Number.isFinite(v) ? Math.min(max, Math.max(min, v)) : def;
  };
  const opts = {
    maxSamples: Math.floor(num('rt', 1024, 0, 1e6)),
    ev: num('ev', 2, -10, 10),
    scale: num('rtscale', 0.5, 0.1, 2),
  };
  const { startPathTrace } = await import('./viewer/pathtrace/pathTraceMode');
  const mode = await startPathTrace(viewer, $('app'), opts);
  if (import.meta.env.DEV && mode) Object.assign(window, { pathTrace: mode });
}

/**
 * Losing the WebGL context (phones reclaim GPU memory, mostly from background tabs)
 * leaves a black canvas: the room's baked textures can't be rebuilt in place, so the
 * page reloads where it was. Switches and moved things are already in localStorage;
 * the view goes to sessionStorage for the next load (takeSavedPose).
 */
const POSE_KEY = 'voxelroom:pose:v1';
function takeSavedPose(): { cam: THREE.Vector3; look: THREE.Vector3 } | null {
  try {
    const raw = sessionStorage.getItem(POSE_KEY);
    sessionStorage.removeItem(POSE_KEY);
    const v = raw ? (JSON.parse(raw) as number[]) : null;
    if (!Array.isArray(v) || v.length !== 6 || !v.every(Number.isFinite)) return null;
    return { cam: new THREE.Vector3(v[0], v[1], v[2]), look: new THREE.Vector3(v[3], v[4], v[5]) };
  } catch {
    return null;
  }
}
function reloadWhereWeAre() {
  const p = viewer.camera.position;
  const look = p.clone().add(viewer.camera.getWorldDirection(new THREE.Vector3()));
  try {
    sessionStorage.setItem(POSE_KEY, JSON.stringify([p.x, p.y, p.z, look.x, look.y, look.z]));
  } catch { /* private mode: reload at the start view */ }
  location.reload();
}
viewer.renderer.domElement.addEventListener('webglcontextlost', (e) => {
  e.preventDefault();
  console.warn('[room] WebGL context lost');
  // in a background tab: reload as soon as it is looked at again; on screen: say so and offer it
  if (document.visibilityState === 'hidden') {
    document.addEventListener('visibilitychange', () => document.visibilityState === 'visible' && reloadWhereWeAre(), { once: true });
    return;
  }
  $('lost').hidden = false;
  $('lost-reload').focus({ preventScroll: true });
});
$('lost-reload').onclick = () => reloadWhereWeAre();

function setTime(minutes: number) {
  timeInput.value = String(minutes);
  timeLabel.textContent = `${String(Math.floor(minutes / 60)).padStart(2, '0')}:${String(minutes % 60).padStart(2, '0')}`;
  timeInput.setAttribute('aria-valuetext', timeLabel.textContent);
  viewer.setTimeMinutes(minutes);
}
timeInput.addEventListener('input', () => setTime(Number(timeInput.value)));
timeInput.addEventListener('keydown', (e) => {
  if (e.metaKey || e.ctrlKey || e.altKey) return;
  const hour = e.key === 'PageUp' || (e.shiftKey && (e.key === 'ArrowUp' || e.key === 'ArrowRight')) ? 60
    : e.key === 'PageDown' || (e.shiftKey && (e.key === 'ArrowDown' || e.key === 'ArrowLeft')) ? -60 : 0;
  if (!hour) return;
  e.preventDefault();
  setTime(Math.max(0, Math.min(1439, Number(timeInput.value) + hour)));
});

function showDiagnostics(list: Diagnostic[]) {
  diagnosticsEl.hidden = list.length === 0;
  diagnosticsEl.replaceChildren(
    ...list.map((d) => {
      const row = document.createElement('div');
      row.className = `row ${d.level}`;
      const lvl = document.createElement('span');
      lvl.className = 'lvl';
      lvl.textContent = d.level === 'error' ? 'error ' : 'warn  ';
      const where = document.createElement('div');
      where.className = 'where';
      where.textContent = d.where;
      row.append(lvl, document.createTextNode(d.message), where);
      return row;
    }),
  );
}

// the HUD: what moves and what looks, in a word or two; the rest behind "?"
// phones and tablets (also a desktop browser emulating one): the stick, the dot, no HUD
document.body.classList.toggle('touch', HANDHELD);
// no hover on a touch screen: what is at the dot in the middle is pointed at
interactions.touchAim = HANDHELD;
document.body.classList.toggle('capture', viewer.controls.captureMouse);
const lookHint = viewer.controls.captureMouse ? 'click to look' : 'drag to look';
$('hint').textContent = lookHint;
viewer.controls.onLockChange = (locked) => {
  document.body.classList.toggle('locked', locked);
  $('hint').textContent = locked ? 'esc to free mouse' : lookHint;
};
const helpToggle = $('help-toggle');
helpToggle.onclick = () => {
  const more = $('hud-more');
  more.hidden = !more.hidden;
  helpToggle.setAttribute('aria-expanded', String(!more.hidden));
};
window.addEventListener('keydown', (e) => {
  if (!viewer.controls.enabled) return;
  if (!viewer.controls.locked && e.target instanceof Element && e.target.closest('a, button, input, select, textarea, [contenteditable]')) return;
  if (e.code === 'KeyR' && !e.metaKey && !e.ctrlKey && !e.altKey) resetAll();
  if (e.code === 'KeyB') viewer.toggleHelpers();
  if (e.code === 'KeyP') viewer.toggleStats();
});
// touch screens: a stick to walk with (a finger drag elsewhere turns)
if (TOUCH) addTouchStick((x, y) => viewer.controls.setStick(x, y));
/** The ↺ button and R: everything back to how the page opens (view, things, switches, time of day). */
function resetAll() {
  interactions.resetAll();
  viewer.controls.reset();
  if (currentSun) setTime(timeFromUrl() ?? initialMinutes(currentSun));
  viewer.requestRender();
}
$('reset-objects').onclick = () => resetAll();
// touch screens have no HUD: the same reset sits in the bottom bar
$('reset-touch').onclick = () => resetAll();

void apply(roomSource);

// The ragdoll character (src/character/character.ts) loads by default; pass ?character=0 (or
// off/false) to hide it, or ?character=procedural / ?character=limp for alternate modes.
// Setting VITE_CHARACTER=0 at build time leaves its code out of the bundle and public/humans/ out of dist/.
function startCharacter() {
  if ((import.meta.env.DEV || import.meta.env.VITE_CHARACTER !== '0') && !charDisabled && (!reducedMotion || charParam !== null)) {
    void import('./character/character')
      .then((m) => m.startSandbox(viewer, interactions))
      .then(() => { if (charParam !== 'limp') document.body.classList.add('character-controls'); })
      .catch((e) => console.error('[room] character:', e));
  }
}

function startHandheld() {
  void import('./games/gametiger')
    .then((m) => m.startGameTiger(viewer, interactions))
    .catch((e) => console.error('[room] gametiger:', e));
}

// Live reload: editing room/room.yaml or a component file rebuilds the scene and keeps the camera where it is.
if (import.meta.hot) {
  import.meta.hot.accept('./room/source', (mod) => {
    if (mod) void apply(mod as unknown as RoomSource);
  });
}
