import './style.css';
import * as THREE from 'three';
import type { Diagnostic } from './room/loader';
import * as roomSource from './room/source';
import { nextPaint, Viewer } from './viewer/viewer';
import { Interactions } from './interaction/interactions';
import { initialMinutes, nowMinutes } from './viewer/lighting/sun';
import type { EnvironmentDef } from './room/schema';
import { loadPrebakedFile } from './viewer/lighting/bakeCache';
import { addTouchStick } from './viewer/touchStick';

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
    if (!room) return; // keep showing the previous room if the new one fails validation

    // ?hide=id,id hides objects by id (handy for looking behind things)
    for (const id of hideIds) {
      room.root.traverse((o) => { if (o.name === id) o.visible = false; });
    }

    document.title = room.def.name ?? 'Room';
    document.body.classList.toggle('fly', room.camera.mode === 'fly');

    const sun = room.def.environment?.sun;
    currentSun = sun;
    timePanel.hidden = !sun;
    if (sun && firstLoad) setTime(timeFromUrl() ?? initialMinutes(sun));

    const prebaked = await prebakedPromise;
    if (!current()) return;
    setStatus(prebaked ? 'Preparing scene…' : 'Baking room lighting…');
    if (!(await paint())) return;

    // Live reload: keep the previous room on screen until the new one's textures
    // (generated in workers) are ready, so nothing flashes untextured. On first
    // load the viewer waits for them itself, overlapping the merge and compile.
    if (!firstLoad) {
      await room.texturesReady;
      if (!current()) return;
    }

    // switches, appliances, drawer and curtains read the individual meshes, so
    // they attach before the viewer merges the static ones
    interactions.attach(room);
    await viewer.setRoom(room, !firstLoad, prebaked, setStatus);
    if (!current()) return;
    interactions.ready();

    if (firstLoad && params.has('bounds')) viewer.toggleHelpers();
    if (firstLoad && params.has('stats')) viewer.toggleStats();
    if (firstLoad && params.has('fullres')) viewer.setAdaptiveResolution(false);
    if (firstLoad && params.get('view') === 'plan') viewer.setPlanView(true);
    const cam = vecFromUrl('cam'), look = vecFromUrl('look');
    if (firstLoad && cam && look) viewer.controls.setPose(cam, look);
    if (firstLoad && params.has('rt')) void startPathTrace();
    $('time-now').onclick = () => sun && setTime(nowMinutes());
    firstLoad = false;
  } catch (err) {
    console.error('[room] failed to load room:', err);
  } finally {
    if (current()) loadingEl.classList.add('done');
  }
}

/**
 * Hidden experiment: ?rt path traces the room on WebGPU (T switches back to the
 * normal renderer, [ and ] change the exposure). ?rt=256 stops at 256 samples per
 * pixel (default 1024, 0 = never); ?ev=1 sets the starting exposure (default +2 stops);
 * ?rtscale=0.75 renders at 3/4 of the window's CSS pixels (default 0.5); ?rtmin=32 shows
 * the low-res preview until the full image has 32 samples per pixel (default 8).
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
    minSamples: Math.floor(num('rtmin', 8, 0, 1024)),
  };
  const { startPathTrace } = await import('./viewer/pathtrace/pathTraceMode');
  const mode = await startPathTrace(viewer, $('app'), opts);
  if (import.meta.env.DEV && mode) Object.assign(window, { pathTrace: mode });
}

function setTime(minutes: number) {
  timeInput.value = String(minutes);
  timeLabel.textContent = `${String(Math.floor(minutes / 60)).padStart(2, '0')}:${String(minutes % 60).padStart(2, '0')}`;
  viewer.setTimeMinutes(minutes);
}
timeInput.addEventListener('input', () => setTime(Number(timeInput.value)));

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
const touch = matchMedia('(pointer: coarse)').matches || navigator.maxTouchPoints > 0;
document.body.classList.toggle('touch', touch && !viewer.controls.captureMouse);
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
  if ((e.target as HTMLElement)?.tagName === 'INPUT') return;
  if (e.code === 'KeyR' && !e.metaKey && !e.ctrlKey && !e.altKey) resetAll();
  if (e.code === 'KeyB') viewer.toggleHelpers();
  if (e.code === 'KeyP') viewer.toggleStats();
});
// touch screens: a stick to walk with
if (touch) addTouchStick((x, y) => viewer.controls.setStick(x, y));
/** The ↺ button and R: everything back to how the page opens (view, things, switches, time of day). */
function resetAll() {
  interactions.resetAll();
  viewer.controls.reset();
  if (currentSun) setTime(timeFromUrl() ?? initialMinutes(currentSun));
  viewer.requestRender();
}
$('reset-objects').onclick = () => resetAll();

void apply(roomSource);

// Live reload: editing room/room.yaml or a component file rebuilds the scene and keeps the camera where it is.
if (import.meta.hot) {
  import.meta.hot.accept('./room/source', (mod) => {
    if (mod) void apply(mod as unknown as RoomSource);
  });
}
