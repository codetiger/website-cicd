import * as THREE from 'three';

/**
 * Finding a way over the floor. Cells of `cell` metres; a cell is free if a person could
 * stand at its centre (`free`, asked only for the cells the search reaches, and once each).
 * At most `maxCells` are searched (a room is a few thousand).
 */
export const NAV = { cell: 0.1, maxCells: 12000, startWithin: 0.6 };

/** A small binary heap of cell keys by cost. */
class Heap {
  private keys: number[] = [];
  private costs: number[] = [];
  get size() {
    return this.keys.length;
  }
  push(key: number, cost: number) {
    const k = this.keys, c = this.costs;
    let i = k.length;
    k.push(key);
    c.push(cost);
    while (i > 0) {
      const p = (i - 1) >> 1;
      if (c[p] <= c[i]) break;
      [k[p], k[i]] = [k[i], k[p]];
      [c[p], c[i]] = [c[i], c[p]];
      i = p;
    }
  }
  pop(): number {
    const k = this.keys, c = this.costs;
    const top = k[0];
    const lk = k.pop()!, lc = c.pop()!;
    if (k.length) {
      k[0] = lk;
      c[0] = lc;
      let i = 0;
      for (;;) {
        const l = 2 * i + 1, r = l + 1;
        let m = i;
        if (l < k.length && c[l] < c[m]) m = l;
        if (r < k.length && c[r] < c[m]) m = r;
        if (m === i) break;
        [k[m], k[i]] = [k[i], k[m]];
        [c[m], c[i]] = [c[i], c[m]];
        i = m;
      }
    }
    return top;
  }
}

/**
 * The way from `from` to the free floor nearest `to` that can be walked to (all on the
 * floor at height `floor`): `to` itself if it is free and reachable, else the reachable
 * spot closest to it (clicked on the desk: beside the desk). Corners are not cut, and the
 * path is straightened where the line between two of its points stays on free floor.
 * Null if it can't move at all (no free floor near it).
 */
export function findPath(from: THREE.Vector3, to: THREE.Vector3, floor: number, free: (at: THREE.Vector3) => boolean): THREE.Vector3[] | null {
  const C = NAV.cell;
  // cells by integer coordinates about `from`'s cell, packed into one number
  const ox = Math.round(from.x / C), oz = Math.round(from.z / C);
  const SPAN = 1 << 12, HALF = SPAN >> 1;
  const key = (i: number, j: number) => (i + HALF) * SPAN + (j + HALF);
  const ij = (k: number) => [Math.floor(k / SPAN) - HALF, (k % SPAN) - HALF];
  const at = (i: number, j: number) => new THREE.Vector3((ox + i) * C, floor, (oz + j) * C);
  const known = new Map<number, boolean>();
  const isFree = (i: number, j: number) => {
    const k = key(i, j);
    let f = known.get(k);
    if (f === undefined) known.set(k, (f = free(at(i, j))));
    return f;
  };

  // start: its own cell, or the nearest free one close by (it may stand against the desk)
  let start: number | null = null;
  const reach = Math.ceil(NAV.startWithin / C);
  for (let r = 0; r <= reach && start === null; r++) {
    let best = Infinity;
    for (let i = -r; i <= r; i++)
      for (let j = -r; j <= r; j++) {
        if (Math.max(Math.abs(i), Math.abs(j)) !== r || !isFree(i, j)) continue;
        const d = i * i + j * j;
        if (d < best) {
          best = d;
          start = key(i, j);
        }
      }
  }
  if (start === null) return null;

  // Dijkstra over the free cells (8 ways, no corner cutting), keeping the one nearest `to`
  const tx = to.x / C - ox, tz = to.z / C - oz;
  const near = (k: number) => {
    const [i, j] = ij(k);
    return (i - tx) ** 2 + (j - tz) ** 2;
  };
  const cost = new Map<number, number>([[start, 0]]);
  const prev = new Map<number, number>();
  const heap = new Heap();
  heap.push(start, 0);
  let best = start, bestNear = near(start), seen = 0;
  const done = new Set<number>();
  while (heap.size && seen < NAV.maxCells) {
    const k = heap.pop();
    if (done.has(k)) continue;
    done.add(k);
    seen++;
    const dn = near(k);
    if (dn < bestNear) {
      best = k;
      bestNear = dn;
      if (dn < 0.25) break; // `to`'s own cell
    }
    const [i, j] = ij(k), c = cost.get(k)!;
    for (let di = -1; di <= 1; di++)
      for (let dj = -1; dj <= 1; dj++) {
        if ((!di && !dj) || !isFree(i + di, j + dj)) continue;
        if (di && dj && (!isFree(i + di, j) || !isFree(i, j + dj))) continue;
        const n = key(i + di, j + dj), nc = c + (di && dj ? Math.SQRT2 : 1);
        if (nc < (cost.get(n) ?? Infinity)) {
          cost.set(n, nc);
          prev.set(n, k);
          heap.push(n, nc);
        }
      }
  }

  // back from the best cell, then straightened
  const cells: number[] = [best];
  for (let k = best; prev.has(k); ) cells.push((k = prev.get(k)!));
  cells.reverse();
  const pts = cells.map((k) => at(...(ij(k) as [number, number])));
  pts[0] = from.clone().setY(floor);
  // the exact spot clicked, if it is free and in the best cell
  const end = to.clone().setY(floor);
  if (bestNear < 0.25 && free(end)) pts[pts.length - 1] = end;
  const clear = (a: THREE.Vector3, b: THREE.Vector3) => {
    const n = Math.ceil(a.distanceTo(b) / (C * 0.5));
    for (let s = 1; s < n; s++) {
      const x = a.x + ((b.x - a.x) * s) / n, z = a.z + ((b.z - a.z) * s) / n;
      // the cells either side of the line, too: it passes no closer to things than the grid did
      const i = x / C - ox, j = z / C - oz;
      for (const [fi, fj] of [[Math.floor(i), Math.floor(j)], [Math.ceil(i), Math.floor(j)], [Math.floor(i), Math.ceil(j)], [Math.ceil(i), Math.ceil(j)]])
        if (!isFree(fi, fj)) return false;
    }
    return true;
  };
  const out = [pts[0]];
  for (let a = 0; a < pts.length - 1; ) {
    let b = pts.length - 1;
    while (b > a + 1 && !clear(pts[a], pts[b])) b--;
    out.push(pts[b]);
    a = b;
  }
  return out;
}

/** A path's length, and the point `d` metres along it (clamped to its ends). */
export function pathLength(path: THREE.Vector3[]) {
  let len = 0;
  for (let i = 1; i < path.length; i++) len += path[i].distanceTo(path[i - 1]);
  return len;
}

export function pointAlong(path: THREE.Vector3[], d: number, out: THREE.Vector3) {
  if (d <= 0 || path.length < 2) return out.copy(path[0]);
  for (let i = 1; i < path.length; i++) {
    const seg = path[i].distanceTo(path[i - 1]);
    if (d <= seg) return out.lerpVectors(path[i - 1], path[i], seg > 0 ? d / seg : 1);
    d -= seg;
  }
  return out.copy(path[path.length - 1]);
}
