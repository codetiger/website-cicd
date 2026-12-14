import type * as THREE from 'three';
import type { ResolvedRoomDef } from '../room/schema';
import type { BuildIssue, YPath } from './build';

/**
 * The wiring record (`electrical:`) refers to built nodes by path: every path
 * must exist, and a switch may belong to one circuit only.
 */
export function checkElectrical(def: ResolvedRoomDef, registry: Map<string, THREE.Object3D>, issues: BuildIssue[]) {
  const e = def.electrical;
  if (!e) return;
  const check = (path: string, yp: YPath) => {
    if (!registry.has(path)) issues.push({ level: 'error', message: `electrical: "${path}" not found`, path: yp });
  };
  const owner = new Map<string, string>();
  for (const [name, c] of Object.entries(e.circuits)) {
    const yp: YPath = ['electrical', 'circuits', name];
    c.switches?.forEach((p, i) => {
      check(p, [...yp, 'switches', i]);
      const prev = owner.get(p);
      if (prev) issues.push({ level: 'error', message: `switch "${p}" is in circuits "${prev}" and "${name}"`, path: [...yp, 'switches', i] });
      else owner.set(p, name);
    });
    if (c.regulator) check(c.regulator, [...yp, 'regulator']);
    c.loads?.forEach((p, i) => check(p, [...yp, 'loads', i]));
  }
  for (const [src, to] of Object.entries(e.feeds ?? {})) {
    const yp: YPath = ['electrical', 'feeds', src];
    check(src, yp);
    if (Array.isArray(to)) to.forEach((p, i) => check(p, [...yp, i]));
    else check(to, yp);
  }
  // every cable should follow a feed: from (or under) a supply, to (or under) what it supplies
  const under = (p: string, base: string) => p === base || p.startsWith(`${base}/`);
  e.cables?.forEach((c, i) => {
    const yp: YPath = ['electrical', 'cables', i];
    check(c.from, [...yp, 'from']);
    check(c.to, [...yp, 'to']);
    const follows = Object.entries(e.feeds ?? {}).some(
      ([src, to]) => under(c.from, src) && [to].flat().some((t) => under(c.to, t)),
    );
    if (!follows) issues.push({ level: 'warning', message: `cable ${c.from} -> ${c.to} does not follow any feed`, path: yp });
  });
}
