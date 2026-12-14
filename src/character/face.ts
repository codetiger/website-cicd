import * as THREE from 'three';
import type { Gaze } from './controller';

/** Morph weights (the 52 ARKit names the mesh carries), 0 to 1. */
type Weights = Record<string, number>;

/** The moods a face can be in at once, each with its own level. */
export type Mood = 'alarm' | 'wince' | 'dizzy' | 'smile' | 'effort' | 'annoyed';

const MOODS: Record<Mood, Weights> = {
  alarm: {
    eyeWideLeft: 0.8, eyeWideRight: 0.8, browInnerUp: 0.75, browOuterUpLeft: 0.6, browOuterUpRight: 0.6,
    jawOpen: 0.3, mouthFunnel: 0.35, mouthStretchLeft: 0.2, mouthStretchRight: 0.2,
  },
  wince: {
    eyeSquintLeft: 0.8, eyeSquintRight: 0.8, eyeBlinkLeft: 0.45, eyeBlinkRight: 0.45, browDownLeft: 0.75, browDownRight: 0.75,
    noseSneerLeft: 0.55, noseSneerRight: 0.55, mouthStretchLeft: 0.55, mouthStretchRight: 0.55, mouthFrownLeft: 0.3, mouthFrownRight: 0.3,
    cheekSquintLeft: 0.4, cheekSquintRight: 0.4,
  },
  dizzy: {
    browInnerUp: 0.35, eyeBlinkLeft: 0.25, eyeBlinkRight: 0.15, jawOpen: 0.18, mouthLeft: 0.2, mouthFrownRight: 0.2,
  },
  smile: {
    mouthSmileLeft: 1, mouthSmileRight: 1, cheekSquintLeft: 0.55, cheekSquintRight: 0.55, eyeSquintLeft: 0.25,
    eyeSquintRight: 0.25, mouthDimpleLeft: 0.3, mouthDimpleRight: 0.3, browOuterUpLeft: 0.15, browOuterUpRight: 0.15,
  },
  effort: {
    browDownLeft: 0.5, browDownRight: 0.5, eyeSquintLeft: 0.45, eyeSquintRight: 0.45, mouthPressLeft: 0.6, mouthPressRight: 0.6,
    mouthRollLower: 0.3, noseSneerLeft: 0.25, noseSneerRight: 0.25, cheekPuff: 0.15,
  },
  annoyed: {
    browDownLeft: 0.6, browDownRight: 0.6, browInnerUp: 0.15, mouthPressLeft: 0.35, mouthPressRight: 0.35,
    mouthFrownLeft: 0.35, mouthFrownRight: 0.35, eyeSquintLeft: 0.2, eyeSquintRight: 0.2,
  },
};

/** How fast moods come and go, and the weights follow (s). */
const MOOD_LAG = 0.15;
const WEIGHT_LAG = 0.05;
/** A blink every this many seconds, give or take, while it is awake; how long it lasts (s). */
const BLINK_EVERY = 3.5;
const BLINK_LENGTH = 0.14;

/**
 * The character's face: moods (`set`), the eyes turned by where it looks, blinks, and the
 * jaw opened by its voice. `update` returns true while the face is still changing, so frames
 * keep coming until it settles.
 */
export class Face {
  private meshes: THREE.Mesh[] = [];
  private index = new Map<string, number>();
  private weights: number[] = [];
  private want: number[] = [];
  private level = new Map<Mood, { now: number; to: number; until: number }>();
  private clock = 0;
  private lastBlink = -1;
  private nextBlink = BLINK_EVERY;
  private dizzyPhase = 0;

  constructor(root: THREE.Object3D) {
    root.traverse((o) => {
      const m = o as THREE.Mesh;
      if (m.isMesh && m.morphTargetDictionary && m.morphTargetInfluences) this.meshes.push(m);
    });
    const dict = this.meshes[0]?.morphTargetDictionary ?? {};
    for (const [name, i] of Object.entries(dict)) this.index.set(name, i);
    const n = this.meshes[0]?.morphTargetInfluences?.length ?? 0;
    this.weights = new Array(n).fill(0);
    this.want = new Array(n).fill(0);
    for (const mood of Object.keys(MOODS) as Mood[]) this.level.set(mood, { now: 0, to: 0, until: Infinity });
  }

  /** Puts on a mood at `level` (0: off), for `secs` seconds or until changed. */
  set(mood: Mood, level: number, secs = Infinity) {
    const m = this.level.get(mood)!;
    m.to = level;
    m.until = this.clock + secs;
  }

  /** Per frame: moods, eyes (`gaze`), blinks while `awake`, the jaw from `mouth` (0 to 1). */
  update(dt: number, gaze: Gaze, mouth: number, awake: boolean): boolean {
    this.clock += dt;
    const want = this.want.fill(0);
    const add = (name: string, w: number) => {
      const i = this.index.get(name);
      if (i !== undefined) want[i] = Math.min(1, want[i] + w);
    };
    const k = 1 - Math.exp(-dt / MOOD_LAG);
    for (const [mood, m] of this.level) {
      if (this.clock > m.until) m.to = 0;
      m.now += (m.to - m.now) * k;
      if (m.now < 1e-3) continue;
      for (const [name, w] of Object.entries(MOODS[mood])) add(name, w * m.now);
    }
    // the eyes: where it looks, or rolling round when dizzy
    let yaw = gaze.eyeYaw, pitch = gaze.eyePitch;
    const dizzy = this.level.get('dizzy')!.now;
    if (dizzy > 0.01) {
      this.dizzyPhase += dt * 2 * Math.PI * 0.9;
      yaw = yaw * (1 - dizzy) + Math.sin(this.dizzyPhase) * 0.45 * dizzy;
      pitch = pitch * (1 - dizzy) + Math.cos(this.dizzyPhase) * 0.3 * dizzy;
    }
    const side = THREE.MathUtils.clamp(yaw / THREE.MathUtils.degToRad(30), -1, 1); // + to its left
    const up = THREE.MathUtils.clamp(pitch / THREE.MathUtils.degToRad(25), -1, 1);
    if (side > 0) {
      add('eyeLookOutLeft', side);
      add('eyeLookInRight', side);
    } else {
      add('eyeLookInLeft', -side);
      add('eyeLookOutRight', -side);
    }
    if (up > 0) {
      add('eyeLookUpLeft', up);
      add('eyeLookUpRight', up);
    } else {
      add('eyeLookDownLeft', -up);
      add('eyeLookDownRight', -up);
    }
    // blinks, only while something is happening anyway (a blink alone would draw frames)
    const blinking = this.lastBlink >= 0 && this.clock - this.lastBlink < BLINK_LENGTH;
    if (awake && !blinking && this.clock >= this.nextBlink) {
      this.lastBlink = this.clock;
      this.nextBlink = this.clock + BLINK_EVERY * (0.5 + Math.random());
    }
    if (this.lastBlink >= 0 && this.clock - this.lastBlink < BLINK_LENGTH) {
      const t = (this.clock - this.lastBlink) / BLINK_LENGTH;
      const shut = Math.sin(t * Math.PI);
      add('eyeBlinkLeft', shut);
      add('eyeBlinkRight', shut);
    }
    // talking: the jaw and lips
    if (mouth > 0.01) {
      add('jawOpen', 0.45 * mouth);
      add('mouthLowerDownLeft', 0.25 * mouth);
      add('mouthLowerDownRight', 0.25 * mouth);
    }

    let changed = false;
    const kw = 1 - Math.exp(-dt / WEIGHT_LAG);
    for (let i = 0; i < this.weights.length; i++) {
      const d = want[i] - this.weights[i];
      if (Math.abs(d) < 1e-4) continue;
      this.weights[i] += Math.abs(d) < 2e-3 ? d : d * kw;
      changed = true;
    }
    if (changed) {
      for (const m of this.meshes) {
        const dict = m.morphTargetDictionary!;
        const inf = m.morphTargetInfluences!;
        for (const [name, i] of this.index) {
          const mi = dict[name];
          if (mi !== undefined) inf[mi] = this.weights[i];
        }
      }
    }
    return changed;
  }
}
