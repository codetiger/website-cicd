"""Cloth for the fitted garments: what the room simulates so clothes move like cloth.

Skinning a garment with weights copied from the body makes it move like a second skin: it
stretches where the skin stretches, never sways, and where its weights differ from the
skin's under it (the collar, the shoulders) the skin pokes through. Instead each garment
gets a coarse **proxy** (nodes about `SPACING` apart over its surface) that the room steps as
position-based cloth, the way it steps the curtains (`src/character/garment.ts`):

- Each node is **bound to the body**: the nearest point on a skin triangle (preferring
  triangles that move with the same bones as the garment there) plus the node's offset in
  that triangle's frame. Skinning the triangle's three vertices gives where the node would
  be if the cloth were stiff (its *anchor*), and the skin's surface under it. Nodes far
  from the skin (a flared hem) would swing with every turn of that small triangle, so
  their anchor is skinned with the garment's own weights instead (`skinning`, 0..1).
- A node may wander up to `max_distance` from its anchor (painted from how loose the
  garment is there: tight on the thigh, loose at a flared hem, pinned at the collar and
  waistband), is pulled back towards it at `pull` (1/s), and never goes below the skin's
  surface (`backstop`, metres above the triangle's plane). A node over another garment
  (the T-shirt's hem over the jeans) may not sink towards the body by more than its
  clearance from it, and one under another may wander only half of it.
- Nodes are linked along the garment (`edges`, inextensible, so it buckles into folds
  instead of stretching) and two links apart (`bends`, soft).
- Every garment vertex follows up to four nearby nodes (`_CLOTH_NODES`, `_CLOTH_WEIGHTS`):
  its rest offset from each, turned by that node's rotation, the weighted sum.

Garments may be single sheets (the T-shirt) or closed shells with a thickness (CLO3D's
jeans: an outer and an inner layer under a millimetre apart). Vertices closer than
`BRIDGE` are linked across layers, panel seams and separate pieces (pockets, the collar
rib), so a shell moves as one sheet.

Skin that a garment covers is culled (it could only poke through), except within
`MARGIN` of the garment's edges, where an opening shows what is under it.
"""
from __future__ import annotations

import heapq
import re

import numpy as np
import torch

SPACING = {"tshirt": 0.025, "pants": 0.025}  # metres between proxy nodes
# Bones a garment hangs free of: its loose parts are not carried by them but pushed (the
# legs swing under a T-shirt's hem). Matches Mixamo (LeftUpLeg) and Anny (upperleg01.L) names.
HANGS_FREE = {"tshirt": r"leg|foot|toe"}
BRIDGE = 0.003  # vertices closer than this move together (layers, seams)
RESCUE = 0.02  # a separate piece joins the garment where it is this close
BIND_BONES = 0.03  # binding cost: metres per unit of bone-weight difference
SKIN_NEAR, SKIN_FAR = 0.012, 0.03  # nodes this far from the skin are anchored by the triangle .. by skinning
MARGIN = 0.09  # skin kept within this of an uncovered part of the body (after closing gaps)
LAYER_SIDE = 0.015  # a garment within this sideways of a vertex, under it, is a layer below
LAYER_GAP = 0.004  # ... which the vertex stays this far above
LAYERS = ["pants", "tshirt"]  # inner first: the T-shirt is worn over the jeans
COVER_DEPTH = 0.08  # a garment within this of the skin, along its normal, covers it
COVER_SIDE = 0.012  # ... and within this sideways
COVER_UNDER = 0.03  # ... or this far under it (a fit that sank into the skin)
CLOSE = 0.045  # gaps in the cover up to twice this wide are closed (creases the garment bridges)


def _dijkstra(n: int, adj: list[list[tuple[int, float]]], sources: dict[int, int]) -> tuple[np.ndarray, np.ndarray]:
    """Multi-source shortest paths: (distance, label of the nearest source) per vertex."""
    dist = np.full(n, np.inf)
    label = np.full(n, -1, dtype=np.int64)
    heap = []
    for v, l in sources.items():
        dist[v] = 0.0
        label[v] = l
        heap.append((0.0, v))
    heapq.heapify(heap)
    while heap:
        d, v = heapq.heappop(heap)
        if d > dist[v]:
            continue
        for u, w in adj[v]:
            nd = d + w
            if nd < dist[u]:
                dist[u] = nd
                label[u] = label[v]
                heapq.heappush(heap, (nd, u))
    return dist, label


def _pairs_within(p: np.ndarray, r: float, q: np.ndarray | None = None, chunk: int = 4096):
    """(i, j, d) for points p[i], q[j] (q = p: i < j) closer than r."""
    same = q is None
    q = p if q is None else q
    P, Q = torch.tensor(p), torch.tensor(q)
    out = []
    for s in range(0, len(p), chunk):
        d = torch.cdist(P[s : s + chunk], Q)
        i, j = torch.nonzero(d < r, as_tuple=True)
        i = i + s
        if same:
            keep = i < j
            i, j = i[keep], j[keep]
        out.append((i.numpy(), j.numpy(), d[i - s, j].numpy()))
    if not out:
        return np.zeros(0, int), np.zeros(0, int), np.zeros(0)
    return tuple(np.concatenate(a) for a in zip(*out))


def _closest_on_triangles(p: np.ndarray, a: np.ndarray, b: np.ndarray, c: np.ndarray) -> np.ndarray:
    """Barycentric (u, v, w) of the point on each triangle (a, b, c) closest to p (Ericson)."""
    ab, ac, ap = b - a, c - a, p - a
    d1, d2 = (ab * ap).sum(-1), (ac * ap).sum(-1)
    bp = p - b
    d3, d4 = (ab * bp).sum(-1), (ac * bp).sum(-1)
    cp = p - c
    d5, d6 = (ab * cp).sum(-1), (ac * cp).sum(-1)
    va = d3 * d6 - d5 * d4
    vb = d5 * d2 - d1 * d6
    vc = d1 * d4 - d3 * d2
    n = len(a)
    bary = np.zeros((n, 3))
    with np.errstate(divide="ignore", invalid="ignore"):
        den = va + vb + vc
        v = np.where(den != 0, vb / den, 0)
        w = np.where(den != 0, vc / den, 0)
        bary[:] = np.stack([1 - v - w, v, w], -1)
        # edges and corners
        m = (vc <= 0) & (d1 >= 0) & (d3 <= 0)
        t = d1 / (d1 - d3)
        bary[m] = np.stack([1 - t[m], t[m], 0 * t[m]], -1)
        m = (vb <= 0) & (d2 >= 0) & (d6 <= 0)
        t = d2 / (d2 - d6)
        bary[m] = np.stack([1 - t[m], 0 * t[m], t[m]], -1)
        m = (va <= 0) & ((d4 - d3) >= 0) & ((d5 - d6) >= 0)
        t = (d4 - d3) / ((d4 - d3) + (d5 - d6))
        bary[m] = np.stack([0 * t[m], 1 - t[m], t[m]], -1)
    bary[(d1 <= 0) & (d2 <= 0)] = [1, 0, 0]
    bary[(d3 >= 0) & (d4 <= d3)] = [0, 1, 0]
    bary[(d6 >= 0) & (d5 <= d6)] = [0, 0, 1]
    return np.nan_to_num(bary)


def triangle_frame(a: np.ndarray, b: np.ndarray, c: np.ndarray) -> np.ndarray:
    """(..., 3, 3) rows: tangent (a -> b), bitangent, normal. The room builds the same frame."""
    t = b - a
    n = np.cross(b - a, c - a)
    n = n / np.maximum(np.linalg.norm(n, axis=-1, keepdims=True), 1e-12)
    t = t / np.maximum(np.linalg.norm(t, axis=-1, keepdims=True), 1e-12)
    s = np.cross(n, t)
    return np.stack([t, s, n], -2)


def _dense(joints: np.ndarray, weights: np.ndarray, n_bones: int) -> np.ndarray:
    d = np.zeros((len(joints), n_bones))
    np.add.at(d, (np.repeat(np.arange(len(joints)), joints.shape[1]), joints.ravel()), weights.ravel())
    return d


def _seeds(p: np.ndarray, r: float, rng: np.random.Generator) -> np.ndarray:
    """Poisson-disk sample of the points (indices), no two closer than r."""
    order = rng.permutation(len(p))
    cell = {}
    keys = np.floor(p / r).astype(np.int64)
    out = []
    for i in order:
        k = keys[i]
        ok = True
        for dx in (-1, 0, 1):
            for dy in (-1, 0, 1):
                for dz in (-1, 0, 1):
                    for j in cell.get((k[0] + dx, k[1] + dy, k[2] + dz), ()):
                        if ((p[j] - p[i]) ** 2).sum() < r * r:
                            ok = False
                            break
                    if not ok:
                        break
                if not ok:
                    break
            if not ok:
                break
        if ok:
            out.append(i)
            cell.setdefault((k[0], k[1], k[2]), []).append(i)
    return np.asarray(sorted(set(out)), dtype=np.int64)


def _smoothstep(e0: float, e1: float, x: np.ndarray) -> np.ndarray:
    t = np.clip((x - e0) / (e1 - e0), 0, 1)
    return t * t * (3 - 2 * t)


def _garment_proxy(name, gv, faces, P, wd_g, body, start, rng, bones):
    """One garment's proxy. gv: its vertex indices (sorted); faces: its triangles (global indices)."""
    n = len(gv)
    local = {int(v): i for i, v in enumerate(gv)}
    lf = np.vectorize(local.__getitem__)(faces)
    p = P[gv]

    # the garment's graph: its triangles' edges, plus links across layers, seams and pieces
    e = np.concatenate([lf[:, [0, 1]], lf[:, [1, 2]], lf[:, [2, 0]]])
    e = np.unique(np.sort(e, 1), axis=0)
    bi, bj, _ = _pairs_within(p, BRIDGE)
    e = np.unique(np.sort(np.concatenate([e, np.stack([bi, bj], 1)]), 1), axis=0)
    # separate pieces (pockets, the collar rib) join the largest where they come close
    parent = np.arange(n)

    def find(x):
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    for a, b in e:
        ra, rb = find(a), find(b)
        if ra != rb:
            parent[ra] = rb
    roots = np.array([find(i) for i in range(n)])
    ids, counts = np.unique(roots, return_counts=True)
    main = ids[np.argmax(counts)]
    extra = []
    for r in ids:
        if r == main:
            continue
        inside = np.nonzero(roots == r)[0]
        outside = np.nonzero(roots == main)[0]
        i, j, _ = _pairs_within(p[inside], RESCUE, p[outside])
        if len(i):
            extra.append(np.stack([inside[i], outside[j]], 1))
            roots[inside] = main
    if extra:
        e = np.unique(np.sort(np.concatenate([e, *extra]), 1), axis=0)
    loose = roots != main  # pieces nowhere near: they follow the nearest node, unlinked
    length = np.linalg.norm(p[e[:, 0]] - p[e[:, 1]], axis=1)
    adj: list[list[tuple[int, float]]] = [[] for _ in range(n)]
    for (a, b), w in zip(e, length):
        adj[a].append((b, w))
        adj[b].append((a, w))

    # nodes: a Poisson-disk sample; each garment vertex belongs to the nearest along the cloth
    r = SPACING[name]
    on = np.nonzero(~loose)[0]
    seeds = on[_seeds(p[on], r, rng)]
    _, label = _dijkstra(n, adj, {int(s): k for k, s in enumerate(seeds)})
    if loose.any():
        far = np.nonzero(loose)[0]
        d = torch.cdist(torch.tensor(p[far]), torch.tensor(p[seeds])).min(1)
        label[far] = d.indices.numpy()
    m = len(seeds)
    node_p = p[seeds]

    # node links: cells that touch (along the graph), and two apart for bending
    la, lb = label[e[:, 0]], label[e[:, 1]]
    keep = la != lb
    links = np.unique(np.sort(np.stack([la[keep], lb[keep]], 1), 1), axis=0)
    nbr: list[set[int]] = [set() for _ in range(m)]
    for a, b in links:
        nbr[a].add(int(b))
        nbr[b].add(int(a))
    bends = set()
    for a in range(m):
        for b in nbr[a]:
            for c in nbr[b]:
                if c != a and c not in nbr[a]:
                    bends.add((min(a, c), max(a, c)))
    bends = np.array(sorted(bends), dtype=np.int64).reshape(-1, 2)

    # bind each node to the skin: nearest point, preferring triangles with the garment's bones
    bv, bf, bw, vert_faces = body
    node_w = wd_g[seeds]
    near = torch.cdist(torch.tensor(node_p), torch.tensor(P[bv])).topk(24, largest=False).indices.numpy()
    tri = np.zeros((m, 3), dtype=np.int64)
    bary = np.zeros((m, 3))
    for k in range(m):
        cand = np.unique(np.concatenate([vert_faces[bv[j]] for j in near[k]]))
        f = bf[cand]
        a, b, c = P[f[:, 0]], P[f[:, 1]], P[f[:, 2]]
        q = np.broadcast_to(node_p[k], a.shape)
        uvw = _closest_on_triangles(q, a, b, c)
        at = uvw[:, :1] * a + uvw[:, 1:2] * b + uvw[:, 2:] * c
        tw = (uvw[:, :, None] * bw[f]).sum(1)
        cost = np.linalg.norm(at - node_p[k], axis=1) + BIND_BONES * np.abs(tw - node_w[k]).sum(1)
        best = int(np.argmin(cost))
        tri[k] = f[best]
        bary[k] = uvw[best]
    A, B, C = P[tri[:, 0]], P[tri[:, 1]], P[tri[:, 2]]
    frame = triangle_frame(A, B, C)
    on_skin = bary[:, :1] * A + bary[:, 1:2] * B + bary[:, 2:] * C
    rel = node_p - on_skin
    offset = np.einsum("kij,kj->ki", frame, rel)  # in (tangent, bitangent, normal)
    depth = offset[:, 2]
    gap = np.linalg.norm(rel, axis=1)

    # how far each node may wander: with the garment's ease there, pinned at the top band
    # (collar, waistband), freer at the bottom hem
    y = node_p[:, 1]
    top, bottom = np.percentile(p[:, 1], 99.5), np.percentile(p[:, 1], 0.5)
    pin = _smoothstep(0.015, 0.07, top - y)
    hem = _smoothstep(0.10, 0.0, y - bottom)
    max_d = np.clip(0.006 + 0.6 * gap, 0.006, 0.05) + 0.015 * hem
    max_d = np.maximum(max_d * pin, 0.002)
    t = np.clip((max_d - 0.006) / 0.035, 0, 1)
    pull = 14.0 - 10.0 * t
    backstop = np.where(depth > 0, np.minimum(0.7 * depth, 0.004), depth - 0.002)
    # far from the skin a bound node swings with every turn of its small triangle: there the
    # anchor is skinned with the garment's own (smoothed) weights instead
    skinning = _smoothstep(SKIN_NEAR, SKIN_FAR, gap)
    carry = node_w.copy()
    pushed_by: list[str] = []
    if name in HANGS_FREE:
        free = np.array([bool(re.search(HANGS_FREE[name], b, re.I)) for b in bones])
        left = carry[:, ~free].sum(1) > 1e-6
        if (carry[:, free].sum(0) > 0.5).any():
            pushed_by = [bones[b] for b in np.nonzero(free & (carry.sum(0) > 0.5))[0]]
        carry[np.ix_(left, free)] = 0
    order = np.argsort(-carry, axis=1)[:, :4]
    node_j = order
    node_wt = np.take_along_axis(carry, order, 1)
    node_wt /= np.maximum(node_wt.sum(1, keepdims=True), 1e-12)

    # each garment vertex follows the nodes around it
    vn = np.zeros((n, 4), dtype=np.int64)
    vw = np.zeros((n, 4))
    reach = 1.6 * r
    for i in range(n):
        own = int(label[i])
        cand = [own, *nbr[own]]
        d = np.linalg.norm(node_p[cand] - p[i], axis=1)
        w = np.clip(1 - d / reach, 0, None) ** 2
        if w.max() <= 0:
            w = (d == d.min()).astype(float)
        order = np.argsort(-w)[:4]
        ww = w[order]
        vn[i, : len(order)] = np.asarray(cand)[order] + start
        vw[i, : len(order)] = ww / ww.sum()

    node = {
        "position": node_p,
        "tri": tri,
        "bary": bary,
        "offset": offset,
        "max_distance": max_d,
        "pull": pull,
        "backstop": backstop,
        "skinning": skinning,
        "joints": node_j,
        "weights": node_wt,
        "edges": links + start,
        "bends": bends + start,
        # for layering (make_cloth), not exported
        "_on_skin": on_skin,
        "_normal": frame[:, 2],
        "_depth": depth,
    }
    stats = {
        "nodes": int(m),
        "edges": int(len(links)),
        "bends": int(len(bends)),
        "loose_vertices": int(loose.sum()),
        "pushedBy": pushed_by,
        "max_distance_cm": [round(float(max_d.min()) * 100, 1), round(float(np.median(max_d)) * 100, 1), round(float(max_d.max()) * 100, 1)],
    }
    return node, vn, vw, stats


def layer_garments(positions: np.ndarray, normals: np.ndarray, skin_faces: np.ndarray, garments: dict[str, np.ndarray]) -> np.ndarray:
    """Positions with each garment pushed out over the ones under it (`LAYERS`, inner first).

    Fitted separately, garments overlap: the jeans' fly bulges through the T-shirt's hem.
    Each outer garment vertex is moved out along the skin's normal until it clears the
    inner garment by `LAYER_GAP`, and the move is smoothed over the garment so it leaves no
    crease.
    """
    P = np.array(positions, dtype=np.float64)
    N = np.asarray(normals, dtype=np.float64)
    bv = np.unique(skin_faces)
    order = [g for g in LAYERS if g in garments] + [g for g in garments if g not in LAYERS]
    for k, outer in enumerate(order):
        inner = [g for g in order[:k]]
        if not inner:
            continue
        ov = np.unique(garments[outer])
        iv = np.unique(np.concatenate([garments[g].ravel() for g in inner]))
        b = bv[torch.cdist(torch.tensor(P[ov]), torch.tensor(P[bv])).min(1).indices.numpy()]
        n = N[b]
        depth = ((P[ov] - P[b]) * n).sum(1)
        oi, ij, _ = _pairs_within(P[ov], COVER_DEPTH, P[iv])
        rel = P[iv[ij]] - P[b[oi]]
        along = (rel * n[oi]).sum(1)
        side = np.linalg.norm(rel - along[:, None] * n[oi], axis=1)
        near = (side < LAYER_SIDE) & (along < depth[oi] + 0.03)
        top = np.full(len(ov), -np.inf)
        np.maximum.at(top, oi[near], along[near])
        push = np.clip(top + LAYER_GAP - depth, 0, 0.03)
        if not (push > 0).any():
            continue
        # smooth the move over the garment (welded at its seams), keeping at least the push
        f = np.searchsorted(ov, garments[outer])
        e = np.concatenate([f[:, [0, 1]], f[:, [1, 2]], f[:, [2, 0]]])
        si, sj, _ = _pairs_within(P[ov], BRIDGE)
        e = np.concatenate([e, np.stack([si, sj], 1)])
        e = np.unique(np.sort(e, 1), axis=0)
        move = push[:, None] * n
        for _ in range(8):
            acc = np.zeros_like(move)
            cnt = np.zeros(len(ov))
            np.add.at(acc, e[:, 0], move[e[:, 1]])
            np.add.at(acc, e[:, 1], move[e[:, 0]])
            np.add.at(cnt, e[:, 0], 1)
            np.add.at(cnt, e[:, 1], 1)
            avg = acc / np.maximum(cnt, 1)[:, None]
            grow = np.linalg.norm(avg, axis=1) > np.linalg.norm(move, axis=1)
            move[grow] = avg[grow]
        P[ov] += move
    return P


def make_cloth(
    positions: np.ndarray,
    normals: np.ndarray,
    joints: np.ndarray,
    weights: np.ndarray,
    n_bones: int,
    skin_faces: np.ndarray,
    garments: dict[str, np.ndarray],
    bones: list[str],
    seed: int = 1,
):
    """Proxies for the garments (faces in global vertex indices) and the skin faces to cull.

    Returns (cloth, vertex_nodes (V, 4), vertex_weights (V, 4), culled_skin_faces (bool per skin face)).
    """
    P = np.asarray(positions, dtype=np.float64)
    N = np.asarray(normals, dtype=np.float64)
    rng = np.random.default_rng(seed)
    bv = np.unique(skin_faces)
    vert_faces: dict[int, list[int]] = {}
    for fi, f in enumerate(skin_faces):
        for v in f:
            vert_faces.setdefault(int(v), []).append(fi)
    vert_faces_np = {k: np.asarray(v) for k, v in vert_faces.items()}
    wd = _dense(joints, weights, n_bones)
    body = (bv, np.asarray(skin_faces, dtype=np.int64), wd, vert_faces_np)

    vertex_nodes = np.zeros((len(P), 4), dtype=np.uint16)
    vertex_weights = np.zeros((len(P), 4), dtype=np.float32)
    parts, meta = [], []
    start = 0
    for name, faces in garments.items():
        gv = np.unique(faces)
        node, vn, vw, stats = _garment_proxy(name, gv, faces, P, wd[gv], body, start, rng, bones)
        vertex_nodes[gv] = vn
        vertex_weights[gv] = vw
        parts.append(node)
        meta.append({"name": name, "start": start, "count": stats["nodes"], **stats})
        start += stats["nodes"]
    if start > 65535:
        raise ValueError(f"cloth: {start} nodes do not fit 16-bit indices")
    # layers: a node over another garment (the T-shirt's hem over the jeans) may not move
    # towards the body by more than its clearance from that garment at rest
    for g, (name, faces) in zip(parts, garments.items()):
        others = [f.ravel() for o, f in garments.items() if o != name]
        if not others:
            continue
        ov = np.unique(np.concatenate(others))
        node_p = g["position"]
        d, j = torch.cdist(torch.tensor(node_p), torch.tensor(P[ov])).min(1)
        d, j = d.numpy(), j.numpy()
        outside = ((node_p - P[ov[j]]) * g["_normal"]).sum(1) > 0
        over = outside & (d < COVER_DEPTH)
        floor = g["_depth"] - np.maximum(d - LAYER_GAP, 0)
        g["backstop"] = np.where(over, np.maximum(g["backstop"], floor), g["backstop"])
        # ... and one under another garment may not swell through it: half the clearance each
        under = ~outside & (d < COVER_DEPTH)
        reach = np.maximum(0.5 * (d - LAYER_GAP), 0.002)
        g["max_distance"] = np.where(under, np.minimum(g["max_distance"], reach), g["max_distance"])
    cloth = {k: np.concatenate([p[k] for p in parts]) for k in parts[0] if not k.startswith("_")}
    cloth["garments"] = meta

    # skin under a garment: culled, except near where the body shows
    gv_all = np.unique(np.concatenate([f.ravel() for f in garments.values()]))
    bi, gj, _ = _pairs_within(P[bv], COVER_DEPTH, P[gv_all])
    rel = P[gv_all[gj]] - P[bv[bi]]
    along = (rel * N[bv[bi]]).sum(1)
    side = np.linalg.norm(rel - along[:, None] * N[bv[bi]], axis=1)
    hit = (along > -COVER_UNDER) & (side < COVER_SIDE)
    covered = np.zeros(len(P), dtype=bool)
    covered[bv[bi[hit]]] = True
    adj: list[list[tuple[int, float]]] = [[] for _ in range(len(P))]
    se = np.unique(np.sort(np.concatenate([skin_faces[:, [0, 1]], skin_faces[:, [1, 2]], skin_faces[:, [2, 0]]]), 1), axis=0)
    for (a, b), w in zip(se, np.linalg.norm(P[se[:, 0]] - P[se[:, 1]], axis=1)):
        adj[a].append((int(b), w))
        adj[b].append((int(a), w))
    # UV seams split skin vertices: join those at the same place
    si, sj, _ = _pairs_within(P[bv], 1e-6)
    for a, b in zip(bv[si], bv[sj]):
        adj[a].append((int(b), 0.0))
        adj[b].append((int(a), 0.0))
    # close small gaps in the cover (between garment vertices), then keep a margin of skin
    # around what shows
    near, _ = _dijkstra(len(P), adj, {int(v): 0 for v in bv if covered[v]})
    covered = near < CLOSE
    dist, _ = _dijkstra(len(P), adj, {int(v): 0 for v in bv if not covered[v]})
    cull_v = covered & (dist > MARGIN)
    culled = cull_v[skin_faces].all(1)
    return cloth, vertex_nodes, vertex_weights, culled
