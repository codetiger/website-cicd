/**
 * Generator registry. Each generator lives in its own module; register it here
 * so YAML nodes can use it with `generator: <name>`.
 */
import { basketball } from './basketball';
import { ceilingFan } from './ceilingFan';
import { curtain } from './curtain';
import { cushion } from './cushion';
import { ldtDualArm } from './ldtDualArm';
import { mirror } from './mirror';
import { mxMaster } from './mxMaster';
import { pillow } from './pillow';
import { styluxChair } from './styluxChair';
import { wristRest } from './wristRest';
import type { Generator } from './types';

export type { Generator, GeneratorCtx } from './types';

export const generators: Record<string, Generator> = {
  basketball,
  ceilingFan,
  curtain,
  cushion,
  ldtDualArm,
  mirror,
  mxMaster,
  pillow,
  styluxChair,
  wristRest,
};

/** mulberry32 seeded RNG */
export function rngFrom(seed: number): () => number {
  let a = seed >>> 0;
  return () => {
    a = (a + 0x6d2b79f5) >>> 0;
    let t = a;
    t = Math.imul(t ^ (t >>> 15), t | 1);
    t ^= t + Math.imul(t ^ (t >>> 7), t | 61);
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

export function hashString(s: string): number {
  let h = 2166136261;
  for (let i = 0; i < s.length; i++) h = Math.imul(h ^ s.charCodeAt(i), 16777619);
  return h >>> 0;
}
