import type * as THREE from 'three';
import type { Sound } from '../interaction/sound';

/** What it can say: no words, the noises of a clumsy, good-natured someone. */
export type Line = 'whoa' | 'oof' | 'wee' | 'hey' | 'heh' | 'ugh' | 'hmm';

/** Vowel formants (Hz): F1, F2, F3; `m` is a hum through the nose. */
const FORMANTS: Record<string, [number, number, number]> = {
  a: [750, 1150, 2500],
  e: [500, 1800, 2500],
  i: [300, 2200, 2950],
  o: [500, 850, 2450],
  u: [330, 800, 2250],
  m: [260, 1000, 2200],
};
/** How open the mouth is for each (the face's jaw). */
const OPEN: Record<string, number> = { a: 1, e: 0.6, i: 0.35, o: 0.7, u: 0.4, m: 0 };

/** A syllable: vowels it glides through, length (s), pitch from and to (times the voice's), loudness, breathiness, pause after (s). */
interface Syllable {
  v: string;
  dur: number;
  pitch: [number, number];
  gain?: number;
  breath?: number;
  gap?: number;
}

const LINES: Record<Line, Syllable[]> = {
  whoa: [{ v: 'uoa', dur: 0.5, pitch: [1.25, 0.85] }],
  oof: [{ v: 'ou', dur: 0.2, pitch: [1.15, 0.8], breath: 0.5 }],
  wee: [{ v: 'ui', dur: 0.75, pitch: [1.5, 2.1] }],
  hey: [{ v: 'ei', dur: 0.28, pitch: [1.2, 1.45], breath: 0.3 }],
  heh: [
    { v: 'e', dur: 0.11, pitch: [1.4, 1.3], breath: 0.6, gap: 0.07 },
    { v: 'e', dur: 0.11, pitch: [1.3, 1.2], breath: 0.6, gap: 0.07 },
    { v: 'a', dur: 0.14, pitch: [1.2, 1.05], breath: 0.6 },
  ],
  ugh: [{ v: 'au', dur: 0.4, pitch: [0.95, 0.8], breath: 0.4, gain: 1.2 }],
  hmm: [{ v: 'm', dur: 0.45, pitch: [1, 1.08], gain: 0.3 }],
};

/** The voice's pitch (Hz), loudness, and the least time between two lines (s). */
const PITCH = 135;
const GAIN = 1;
const GAP = 0.35;

/**
 * The character's voice, synthesized (Web Audio, no files): a buzz through three vowel
 * formant filters, gliding in pitch and vowel, with breath noise; positioned at its head.
 * `mouth()` says how open its mouth is now, for the face.
 */
export class Voice {
  private busyUntil = 0;
  /** What is being said: syllables in context time, for `mouth`. */
  private spoken: { t0: number; t1: number; open: number }[] = [];
  private ctx: AudioContext | null = null;
  /** Each line a little higher or lower, like a person's. */
  private wobble = () => 0.94 + Math.random() * 0.12;

  constructor(private sound: Sound) {}

  /** Says a line at `at` (louder or softer by `gain`); false if it is still talking or audio isn't on yet. */
  say(line: Line, at: THREE.Vector3, gain = 1): boolean {
    const o = this.sound.voiceOut(at);
    if (!o) return false;
    const { ctx, out, noise } = o;
    this.ctx = ctx;
    if (ctx.currentTime < this.busyUntil) {
      out.disconnect();
      return false;
    }
    let t = ctx.currentTime + 0.01;
    const base = PITCH * this.wobble();
    const sum = ctx.createGain();
    sum.gain.value = GAIN * gain;
    sum.connect(out);
    for (const syl of LINES[line]) {
      this.syllable(ctx, sum, noise, syl, t, base);
      this.spoken.push({ t0: t, t1: t + syl.dur, open: Math.max(...[...syl.v].map((c) => OPEN[c] ?? 0.5)) });
      t += syl.dur + (syl.gap ?? 0);
    }
    this.busyUntil = t + GAP;
    const cleanupMs = Math.max(0, (t - ctx.currentTime + 0.1) * 1000);
    setTimeout(() => {
      sum.disconnect();
      out.disconnect();
    }, cleanupMs);
    return true;
  }

  /** How open the mouth is now (0 to 1). */
  mouth(): number {
    const now = this.ctx?.currentTime ?? 0;
    this.spoken = this.spoken.filter((s) => s.t1 > now - 0.1);
    let open = 0;
    for (const s of this.spoken) {
      if (now < s.t0 || now > s.t1) continue;
      const k = (now - s.t0) / (s.t1 - s.t0);
      open = Math.max(open, s.open * Math.sin(Math.PI * Math.min(1, k * 1.3)));
    }
    return open;
  }

  private syllable(ctx: AudioContext, dest: AudioNode, noise: AudioBuffer, syl: Syllable, t0: number, base: number) {
    const t1 = t0 + syl.dur;
    // the buzz: a sawtooth with a little vibrato
    const osc = ctx.createOscillator();
    osc.type = 'sawtooth';
    osc.frequency.setValueAtTime(base * syl.pitch[0], t0);
    osc.frequency.exponentialRampToValueAtTime(base * syl.pitch[1], t1);
    const lfo = ctx.createOscillator();
    lfo.frequency.value = 5.5;
    const lfoGain = ctx.createGain();
    lfoGain.gain.value = base * 0.02;
    lfo.connect(lfoGain).connect(osc.frequency);
    // the envelope, and breath noise that leads a little
    const env = ctx.createGain();
    env.gain.setValueAtTime(0.0001, t0);
    env.gain.exponentialRampToValueAtTime(syl.gain ?? 1, t0 + Math.min(0.04, syl.dur * 0.25));
    env.gain.setValueAtTime(syl.gain ?? 1, t0 + syl.dur * 0.6);
    env.gain.exponentialRampToValueAtTime(0.0001, t1);
    const voiced = ctx.createGain();
    voiced.gain.value = 1;
    osc.connect(voiced);
    const breath = syl.breath ?? 0.12;
    const src = ctx.createBufferSource();
    src.buffer = noise;
    src.loop = true;
    const breathGain = ctx.createGain();
    breathGain.gain.setValueAtTime(breath * 0.8, t0);
    breathGain.gain.linearRampToValueAtTime(breath * 0.3, t0 + syl.dur * 0.5);
    src.connect(breathGain);
    // three formants, gliding through the vowels
    const vowels = [...syl.v];
    const shares = [1, 0.5, 0.25];
    for (let f = 0; f < 3; f++) {
      const bp = ctx.createBiquadFilter();
      const nasal = vowels.every((c) => c === 'm');
      bp.type = nasal && f === 0 ? 'lowpass' : 'bandpass';
      bp.Q.value = nasal ? 1 : FORMANTS[vowels[0]][f] / (80 + 40 * f);
      vowels.forEach((c, k) => {
        const at = t0 + (vowels.length > 1 ? (syl.dur * 0.8 * k) / (vowels.length - 1) : 0);
        if (k === 0) bp.frequency.setValueAtTime(FORMANTS[c][f], at);
        else bp.frequency.linearRampToValueAtTime(FORMANTS[c][f], at);
      });
      const g = ctx.createGain();
      g.gain.value = nasal ? (f === 0 ? 1.2 : 0.05) : shares[f];
      voiced.connect(bp);
      breathGain.connect(bp);
      bp.connect(g).connect(env);
    }
    env.connect(dest);
    osc.start(t0);
    lfo.start(t0);
    src.start(t0, Math.random() * 1.5);
    for (const s of [osc, lfo, src]) s.stop(t1 + 0.05);
  }
}
