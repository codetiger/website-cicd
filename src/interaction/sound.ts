import * as THREE from 'three';

/**
 * Small synthesized sound set (Web Audio, no files), positioned in the room:
 * switch clicks, beeps, the drawer's slide and end-stop thud, the curtain's
 * swish and the fan's hum. The context starts on the first user gesture.
 */
export class Sound {
  private ctx: AudioContext | null = null;
  private master: GainNode | null = null;
  private noise: AudioBuffer | null = null;
  private fan: { gain: GainNode; panner: PannerNode; lfo: OscillatorNode; lfoGain: GainNode; filter: BiquadFilterNode } | null = null;
  private fanPos = new THREE.Vector3();

  /** Call from a user gesture (click, key) so the browser lets audio start. */
  unlock() {
    if (!this.ctx) {
      const Ctx = window.AudioContext ?? (window as unknown as { webkitAudioContext?: typeof AudioContext }).webkitAudioContext;
      if (!Ctx) return;
      this.ctx = new Ctx();
      this.master = this.ctx.createGain();
      this.master.gain.value = 0.7;
      this.master.connect(this.ctx.destination);
      const len = this.ctx.sampleRate * 2;
      this.noise = this.ctx.createBuffer(1, len, this.ctx.sampleRate);
      const d = this.noise.getChannelData(0);
      for (let i = 0; i < len; i++) d[i] = Math.random() * 2 - 1;
    }
    if (this.ctx.state === 'suspended') void this.ctx.resume();
  }

  /** Keep the listener on the camera. */
  setListener(camera: THREE.Camera) {
    const ctx = this.ctx;
    if (!ctx) return;
    const l = ctx.listener;
    const p = camera.getWorldPosition(new THREE.Vector3());
    const f = camera.getWorldDirection(new THREE.Vector3());
    const u = new THREE.Vector3(0, 1, 0).applyQuaternion(camera.getWorldQuaternion(new THREE.Quaternion()));
    const t = ctx.currentTime;
    if (l.positionX) {
      l.positionX.setTargetAtTime(p.x, t, 0.02);
      l.positionY.setTargetAtTime(p.y, t, 0.02);
      l.positionZ.setTargetAtTime(p.z, t, 0.02);
      l.forwardX.setTargetAtTime(f.x, t, 0.02);
      l.forwardY.setTargetAtTime(f.y, t, 0.02);
      l.forwardZ.setTargetAtTime(f.z, t, 0.02);
      l.upX.setTargetAtTime(u.x, t, 0.02);
      l.upY.setTargetAtTime(u.y, t, 0.02);
      l.upZ.setTargetAtTime(u.z, t, 0.02);
    } else {
      l.setPosition(p.x, p.y, p.z);
      l.setOrientation(f.x, f.y, f.z, u.x, u.y, u.z);
    }
  }

  private out(at: THREE.Vector3): PannerNode | null {
    if (!this.ctx || !this.master) return null;
    const p = this.ctx.createPanner();
    p.panningModel = 'equalpower';
    p.distanceModel = 'inverse';
    p.refDistance = 0.8;
    p.rolloffFactor = 1.2;
    p.positionX.value = at.x;
    p.positionY.value = at.y;
    p.positionZ.value = at.z;
    p.connect(this.master);
    return p;
  }

  /**
   * For sounds made elsewhere (the character's voice): the context, an output at `at` in
   * the room, and two seconds of noise. Null until audio is unlocked.
   */
  voiceOut(at: THREE.Vector3): { ctx: AudioContext; out: AudioNode; noise: AudioBuffer } | null {
    const out = this.out(at);
    return out && this.ctx && this.noise ? { ctx: this.ctx, out, noise: this.noise } : null;
  }

  private burst(at: THREE.Vector3, opts: { dur: number; type: BiquadFilterType; freq: number; q?: number; gain: number; freqTo?: number; attack?: number; delay?: number }) {
    const ctx = this.ctx, dest = this.out(at);
    if (!ctx || !dest || !this.noise) return;
    const t0 = ctx.currentTime + (opts.delay ?? 0);
    const src = ctx.createBufferSource();
    src.buffer = this.noise;
    src.loop = true;
    const f = ctx.createBiquadFilter();
    f.type = opts.type;
    f.frequency.setValueAtTime(opts.freq, t0);
    if (opts.freqTo) f.frequency.exponentialRampToValueAtTime(opts.freqTo, t0 + opts.dur);
    f.Q.value = opts.q ?? 0.8;
    const g = ctx.createGain();
    const a = opts.attack ?? 0.002;
    g.gain.setValueAtTime(0.0001, t0);
    g.gain.exponentialRampToValueAtTime(opts.gain, t0 + a);
    g.gain.exponentialRampToValueAtTime(0.0001, t0 + opts.dur);
    src.connect(f).connect(g).connect(dest);
    src.onended = () => dest.disconnect();
    src.start(t0, Math.random() * 1.5);
    src.stop(t0 + opts.dur + 0.05);
  }

  private tone(at: THREE.Vector3, freq: number, dur: number, gain: number, delay = 0, type: OscillatorType = 'sine') {
    const ctx = this.ctx, dest = this.out(at);
    if (!ctx || !dest) return;
    const t0 = ctx.currentTime + delay;
    const o = ctx.createOscillator();
    o.type = type;
    o.frequency.value = freq;
    const g = ctx.createGain();
    g.gain.setValueAtTime(0.0001, t0);
    g.gain.exponentialRampToValueAtTime(gain, t0 + 0.006);
    g.gain.setValueAtTime(gain, t0 + dur * 0.7);
    g.gain.exponentialRampToValueAtTime(0.0001, t0 + dur);
    o.connect(g).connect(dest);
    o.onended = () => dest.disconnect();
    o.start(t0);
    o.stop(t0 + dur + 0.02);
  }

  /** Modular rocker switch: a crisp snap with a little body. */
  click(at: THREE.Vector3) {
    this.burst(at, { dur: 0.03, type: 'highpass', freq: 2800, gain: 0.5 });
    this.burst(at, { dur: 0.05, type: 'bandpass', freq: 900, q: 2, gain: 0.25 });
  }

  /** Regulator detent. */
  tick(at: THREE.Vector3) {
    this.burst(at, { dur: 0.02, type: 'highpass', freq: 3500, gain: 0.25 });
  }

  /** Appliance beep(s). */
  beep(at: THREE.Vector3, freq = 2200, count = 1, len = 0.09) {
    for (let i = 0; i < count; i++) this.tone(at, freq, len, 0.12, i * (len + 0.07));
  }

  /** Ball-bearing drawer slide. */
  slide(at: THREE.Vector3, dur = 0.45) {
    this.burst(at, { dur, type: 'bandpass', freq: 700, freqTo: 1400, q: 1.2, gain: 0.18, attack: 0.05 });
  }

  /** Drawer reaching its stop. */
  thud(at: THREE.Vector3, strength = 1) {
    this.tone(at, 95, 0.12, 0.35 * strength, 0, 'sine');
    this.burst(at, { dur: 0.06, type: 'lowpass', freq: 600, gain: 0.3 * strength });
  }

  /** A cupboard door's concealed hinge letting go as it opens: a light, dry click. */
  hinge(at: THREE.Vector3) {
    this.burst(at, { dur: 0.025, type: 'bandpass', freq: 2400, q: 1.5, gain: 0.18 });
    this.burst(at, { dur: 0.05, type: 'lowpass', freq: 500, gain: 0.08, delay: 0.015 });
  }

  /** A laminate door pulled shut by a soft-close hinge: a muffled thump against the carcass. */
  doorShut(at: THREE.Vector3, strength = 1) {
    this.tone(at, 120, 0.1, 0.22 * strength, 0, 'sine');
    this.burst(at, { dur: 0.05, type: 'lowpass', freq: 900, gain: 0.25 * strength });
    this.burst(at, { dur: 0.02, type: 'highpass', freq: 2500, gain: 0.08 * strength, delay: 0.01 });
  }

  /** A ball bouncing: a short, pitched rubber thump with a slap of air. */
  bounce(at: THREE.Vector3, strength = 1) {
    const s = Math.min(1, strength);
    this.tone(at, 150 + 40 * s, 0.09, 0.4 * s, 0, 'sine');
    this.tone(at, 310 + 60 * s, 0.05, 0.12 * s, 0, 'triangle');
    this.burst(at, { dur: 0.04, type: 'bandpass', freq: 900, q: 0.8, gain: 0.25 * s });
  }

  /** Something soft landing (a pillow): a muffled puff, no ring. */
  flump(at: THREE.Vector3, strength = 1) {
    const s = Math.min(1, strength);
    this.burst(at, { dur: 0.09, type: 'lowpass', freq: 380, gain: 0.22 * s });
    this.tone(at, 70, 0.07, 0.08 * s, 0, 'sine');
  }

  /** Curtain runners gliding in the rail and the fabric swishing. */
  swish(at: THREE.Vector3, dur = 2) {
    this.burst(at, { dur, type: 'bandpass', freq: 1800, freqTo: 1100, q: 0.7, gain: 0.08, attack: 0.25 });
    this.burst(at, { dur: dur * 0.8, type: 'highpass', freq: 5000, gain: 0.03, attack: 0.1 });
  }

  /** Continuous fan hum; level 0..1 (with the blade-pass flutter at `bladeHz`). */
  setFan(at: THREE.Vector3, level: number, bladeHz: number) {
    const ctx = this.ctx;
    if (!ctx || !this.master || !this.noise) return;
    if (!this.fan) {
      const src = ctx.createBufferSource();
      src.buffer = this.noise;
      src.loop = true;
      const filter = ctx.createBiquadFilter();
      filter.type = 'lowpass';
      filter.frequency.value = 400;
      const gain = ctx.createGain();
      gain.gain.value = 0;
      const lfo = ctx.createOscillator();
      const lfoGain = ctx.createGain();
      lfoGain.gain.value = 0;
      lfo.connect(lfoGain).connect(gain.gain);
      const panner = this.out(at) as PannerNode;
      src.connect(filter).connect(gain).connect(panner);
      src.start();
      lfo.start();
      this.fan = { gain, panner, lfo, lfoGain, filter };
    }
    if (!this.fanPos.equals(at)) {
      this.fanPos.copy(at);
      this.fan.panner.positionX.value = at.x;
      this.fan.panner.positionY.value = at.y;
      this.fan.panner.positionZ.value = at.z;
    }
    const t = ctx.currentTime;
    const g = 0.16 * level * level;
    this.fan.gain.gain.setTargetAtTime(g, t, 0.1);
    this.fan.lfoGain.gain.setTargetAtTime(g * 0.35, t, 0.1);
    this.fan.lfo.frequency.setTargetAtTime(Math.max(0.1, bladeHz), t, 0.1);
    this.fan.filter.frequency.setTargetAtTime(250 + 500 * level, t, 0.1);
  }
}
