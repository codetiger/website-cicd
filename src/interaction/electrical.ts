import type { CircuitDef, ElectricalDef } from '../room/schema';

const STEPS = 5;

interface Saved {
  down?: Record<string, boolean>;
  steps?: Record<string, number>;
}

/**
 * Runtime state of the room's wiring (`electrical:`): the position of every
 * switch rocker and fan regulator, and from those which circuits are live.
 *
 * A rocker is either `down` (bottom pressed, top edge out: the modelled
 * position) or up. A one-way switch is on when down. Two-way switches only
 * flip their circuit, so the circuit is on when the count of down rockers
 * plus (n - 1) is odd: with two switches, on when both rockers match.
 *
 * Positions survive hot reloads (the same instance is reused) and page loads
 * (localStorage). Circuits that have no saved position start in `on:`.
 */
export class ElectricalState {
  private down = new Map<string, boolean>();
  private steps = new Map<string, number>();
  private circuits = new Map<string, CircuitDef>();
  private switchCircuit = new Map<string, string>();
  /** power-circuit load path (socket module) -> circuit name */
  private powerLoads = new Map<string, string>();
  private regulatorCircuit = new Map<string, string>();
  private feeders = new Map<string, string[]>();
  private feeds = new Map<string, string[]>();
  private listeners = new Set<() => void>();

  constructor(private storageKey: string) {
    try {
      const saved = JSON.parse(localStorage.getItem(storageKey) ?? '{}') as Saved;
      for (const [k, v] of Object.entries(saved.down ?? {})) this.down.set(k, !!v);
      for (const [k, v] of Object.entries(saved.steps ?? {})) this.steps.set(k, clampStep(v));
    } catch {
      /* no storage or bad data: start from the room file */
    }
  }

  private def: ElectricalDef | undefined;

  /** Read the wiring of a (re)built room. Keeps positions already known. */
  configure(def: ElectricalDef | undefined) {
    this.def = def;
    this.circuits.clear();
    this.switchCircuit.clear();
    this.powerLoads.clear();
    this.regulatorCircuit.clear();
    this.feeders.clear();
    this.feeds.clear();
    for (const [name, c] of Object.entries(def?.circuits ?? {})) {
      this.circuits.set(name, c);
      const sw = c.switches ?? [];
      const known = sw.every((p) => this.down.has(p));
      sw.forEach((p, i) => {
        this.switchCircuit.set(p, name);
        if (!known) this.down.set(p, sw.length === 1 || i === 0 ? !!c.on : true);
      });
      if (c.regulator) {
        this.regulatorCircuit.set(c.regulator, name);
        if (!this.steps.has(c.regulator)) this.steps.set(c.regulator, 3);
      }
      if (c.kind === 'power') for (const l of c.loads ?? []) this.powerLoads.set(l, name);
    }
    for (const [src, to] of Object.entries(def?.feeds ?? {})) {
      const list = [to].flat();
      this.feeds.set(src, list);
      for (const t of list) this.feeders.set(t, [...(this.feeders.get(t) ?? []), src]);
    }
  }

  subscribe(fn: () => void) {
    this.listeners.add(fn);
    return () => this.listeners.delete(fn);
  }

  circuit(name: string) {
    return this.circuits.get(name);
  }
  circuitNames() {
    return [...this.circuits.keys()];
  }
  circuitOfSwitch(path: string) {
    return this.switchCircuit.get(path);
  }
  circuitOfRegulator(path: string) {
    return this.regulatorCircuit.get(path);
  }
  /** Circuit whose loads include this path (any kind). */
  circuitOfLoad(path: string) {
    for (const [name, c] of this.circuits) if (c.loads?.includes(path)) return name;
    return undefined;
  }
  /** What a supply path feeds (electrical.feeds). */
  feedsOf(path: string) {
    return this.feeds.get(path) ?? [];
  }

  isDown(switchPath: string) {
    return this.down.get(switchPath) ?? false;
  }

  /** Circuits without switches (TV cable, phone) are always live. */
  isOn(circuit: string) {
    const c = this.circuits.get(circuit);
    if (!c) return false;
    const sw = c.switches ?? [];
    if (sw.length === 0) return true;
    const downs = sw.reduce((n, p) => n + (this.isDown(p) ? 1 : 0), 0);
    return (downs + sw.length - 1) % 2 === 1;
  }

  step(regulatorPath: string) {
    return this.steps.get(regulatorPath) ?? 3;
  }

  /** Every switch and regulator back where the room file starts them (and forgets the saved ones). */
  reset() {
    this.down.clear();
    this.steps.clear();
    this.configure(this.def);
    this.changed();
  }

  toggle(switchPath: string) {
    this.down.set(switchPath, !this.isDown(switchPath));
    this.changed();
  }

  setStep(regulatorPath: string, step: number) {
    this.steps.set(regulatorPath, clampStep(step));
    this.changed();
  }

  /**
   * Whether `path` (an appliance) has power: one of the sockets or devices
   * feeding it is live. `outputOf` answers for devices that pass power on
   * (UPS, stabiliser). Signal outlets never count as supply.
   */
  supplied(path: string, outputOf: (device: string) => boolean) {
    return (this.feeders.get(path) ?? []).some((src) => {
      const circuit = this.powerLoads.get(src);
      return circuit ? this.isOn(circuit) : outputOf(src);
    });
  }

  private changed() {
    try {
      localStorage.setItem(
        this.storageKey,
        JSON.stringify({ down: Object.fromEntries(this.down), steps: Object.fromEntries(this.steps) } satisfies Saved),
      );
    } catch {
      /* private mode etc. */
    }
    this.listeners.forEach((fn) => fn());
  }
}

const clampStep = (v: unknown) => Math.min(STEPS, Math.max(1, Math.round(Number(v) || 3)));
export const FAN_STEPS = STEPS;
